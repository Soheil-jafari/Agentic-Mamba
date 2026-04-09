"""
Training module.

Handles the full training loop with early stopping, checkpointing,
and TensorBoard-compatible logging via Loguru.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from src.models.mamba_model import MambaRegressor


class EarlyStopping:
    """Stops training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def build_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """Convert numpy arrays to DataLoader objects."""
    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    return train_loader, val_loader


def train_epoch(
    model: MambaRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one epoch of training, return mean loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(
    model: MambaRegressor,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate on a DataLoader, return mean loss."""
    model.eval()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


def train(
    model: MambaRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    checkpoint_path: str | Path,
) -> Dict[str, list]:
    """
    Full training loop with early stopping and checkpointing.

    Args:
        model: Initialised MambaRegressor.
        X_train: Training windows (N, L, F).
        y_train: Training RUL labels (N,).
        X_val: Validation windows.
        y_val: Validation labels.
        cfg: Training config dict with keys: epochs, batch_size, learning_rate,
             weight_decay, patience.
        checkpoint_path: Path to save the best model weights.

    Returns:
        History dict with 'train_loss' and 'val_loss' lists.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.success(f"GPU detected: {torch.cuda.get_device_name(0)} — training on CUDA")
    else:
        device = torch.device("cpu")
        logger.warning("No GPU detected — training on CPU (will be slower)")
    model.to(device)

    epochs = cfg.get("epochs", 50)
    batch_size = cfg.get("batch_size", 64)
    lr = cfg.get("learning_rate", 1e-3)
    weight_decay = cfg.get("weight_decay", 1e-4)
    patience = cfg.get("patience", 10)

    train_loader, val_loader = build_dataloaders(X_train, y_train, X_val, y_val, batch_size)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 100)
    criterion = nn.MSELoss()
    stopper = EarlyStopping(patience=patience)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: Dict[str, list] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f} | {elapsed:.1f}s"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "model_config": {
                        "n_features": model.input_proj.in_features,
                        "d_model": model.input_proj.out_features,
                    },
                },
                checkpoint_path,
            )
            logger.success(f"  ↳ Checkpoint saved (val_loss={val_loss:.4f})")

        if stopper.step(val_loss):
            logger.warning(f"Early stopping triggered at epoch {epoch}.")
            break

    logger.success(f"Training complete. Best val MSE: {best_val:.4f}")
    return history


def load_checkpoint(checkpoint_path: str | Path, model: MambaRegressor, device: Optional[torch.device] = None) -> MambaRegressor:
    """
    Load model weights from a checkpoint file.

    Args:
        checkpoint_path: Path to the .pt checkpoint.
        model: Uninitialised model instance with correct architecture.
        device: Target device.

    Returns:
        Model with loaded weights in eval mode.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    logger.info(f"Loaded checkpoint from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    return model
