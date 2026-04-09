"""
Mamba-inspired SSM (State Space Model) Regressor — Pure PyTorch Implementation.

Implements a simplified Mamba block without requiring CUDA-specific kernels:
  - SSMCore: Discretised A/B/C state space model
  - MambaBlock: Full selective SSM block with gating (Mamba-style)
  - MambaRegressor: End-to-end sequence-to-scalar model for RUL prediction

References:
  - Mamba: Linear-Time Sequence Modeling with Selective State Spaces
    (Gu & Dao, 2023) https://arxiv.org/abs/2312.00752
  - S4: Efficiently Modeling Long Sequences with Structured State Spaces
    (Gu et al., 2021) https://arxiv.org/abs/2111.00396
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class SSMCore(nn.Module):
    """
    Discretised State Space Model core.

    Implements the recurrence:
        h_t = A_bar * h_{t-1} + B_bar * x_t
        y_t = C * h_t + D * x_t

    where A_bar and B_bar are obtained via Zero-Order Hold (ZOH) discretisation.

    Args:
        d_model: Input/output feature dimension.
        d_state: SSM state dimension (N).
    """

    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # A: diagonal negative values (log parameterisation for stability)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # B, C: input/output projections (per-channel, input-dependent in full Mamba)
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)

        # Delta (timescale): input-dependent via a linear + softplus
        self.delta_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.constant_(self.delta_proj.bias, math.log(math.expm1(1)))  # softplus⁻¹(1)

        # Skip connection
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) input tensor.

        Returns:
            y: (B, L, D) output tensor.
        """
        B, L, D = x.shape
        N = self.d_state

        # Continuous-time A (D, N) — always negative
        A = -torch.exp(self.A_log)

        # Input-dependent B (B, L, N) and C (B, L, N)
        B_x = self.B_proj(x)   # (B, L, N)
        C_x = self.C_proj(x)   # (B, L, N)

        # Delta (B, L, D) — positive via softplus
        delta = F.softplus(self.delta_proj(x))  # (B, L, D)

        # ZOH discretisation: A_bar = exp(delta * A), B_bar = (A_bar - 1) / A * B
        # Shape broadcasting: delta (B,L,D,1) * A (D,N) -> (B,L,D,N)
        delta_A = torch.einsum("bld,dn->bldn", delta, A)     # (B,L,D,N)
        A_bar = torch.exp(delta_A)                            # (B,L,D,N)

        # B_bar: (B,L,D,N) — outer product of delta and B_x
        delta_B = torch.einsum("bld,bln->bldn", delta, B_x)  # (B,L,D,N)
        B_bar = (A_bar - 1) / (delta_A + 1e-8) * delta_B     # (B,L,D,N)

        # Sequential scan (scan over L)
        h = torch.zeros(B, D, N, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = A_bar[:, t] * h + B_bar[:, t]           # (B, D, N)
            y_t = (h * C_x[:, t].unsqueeze(1)).sum(-1)  # (B, D)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)   # (B, L, D)
        y = y + self.D * x           # skip
        return y


class MambaBlock(nn.Module):
    """
    Single Mamba block.

    Architecture:
        input → RMSNorm → {x branch: conv1d + SSM, z branch: SiLU gate} → element-wise mul → output proj → residual

    Args:
        d_model: Model dimension.
        d_state: SSM state dimension.
        d_conv: Depthwise conv kernel size.
        expand: Inner expansion factor (default 2 as in the paper).
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Depthwise conv (causal)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        self.ssm = SSMCore(d_model=self.d_inner, d_state=d_state)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) residual stream.

        Returns:
            (B, L, D) updated residual stream.
        """
        residual = x
        x = self.norm(x)

        # Project to 2 * d_inner and split into x/z branches
        xz = self.in_proj(x)                          # (B, L, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)             # each (B, L, d_inner)

        # Causal depthwise conv on x branch (L dimension)
        x_branch = rearrange(x_branch, "b l d -> b d l")
        x_branch = self.conv1d(x_branch)[..., : x.size(1)]  # crop to L
        x_branch = rearrange(x_branch, "b d l -> b l d")
        x_branch = F.silu(x_branch)

        # SSM
        y = self.ssm(x_branch)                        # (B, L, d_inner)

        # Gating
        y = y * F.silu(z)                             # (B, L, d_inner)

        # Output projection + residual
        y = self.out_proj(y)                          # (B, L, D)
        y = self.dropout(y)
        return y + residual


class MambaRegressor(nn.Module):
    """
    End-to-end Mamba-based RUL regressor.

    Stacks *n_layers* MambaBlocks then pools the sequence and
    maps to a single scalar (Remaining Useful Life).

    Args:
        n_features: Number of input sensor features.
        d_model: Internal model dimension.
        d_state: SSM state dimension.
        d_conv: Depthwise conv kernel size.
        n_layers: Number of stacked MambaBlocks.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.layers = nn.ModuleList(
            [
                MambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.ReLU(),  # RUL ≥ 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, n_features) input sequence.

        Returns:
            rul: (B,) predicted Remaining Useful Life.
        """
        x = self.input_proj(x)   # (B, L, D)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)

        # Mean pooling over time
        x = x.mean(dim=1)        # (B, D)
        rul = self.head(x).squeeze(-1)  # (B,)
        return rul

    def predict(self, x: torch.Tensor) -> float:
        """Single-sample inference, returns a Python float."""
        self.eval()
        with torch.no_grad():
            if x.dim() == 2:
                x = x.unsqueeze(0)
            return self.forward(x).item()

    @classmethod
    def from_config(cls, cfg: dict, n_features: int) -> "MambaRegressor":
        """Instantiate from a config dict (keys match constructor args)."""
        return cls(
            n_features=n_features,
            d_model=cfg.get("d_model", 64),
            d_state=cfg.get("d_state", 16),
            d_conv=cfg.get("d_conv", 4),
            n_layers=cfg.get("n_layers", 4),
            dropout=cfg.get("dropout", 0.1),
        )
