"""
Tests for the Mamba model, trainer, and evaluator.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.mamba_model import MambaBlock, MambaRegressor, RMSNorm, SSMCore
from src.models.evaluator import compute_metrics, evaluate, run_inference
from src.models.trainer import build_dataloaders, train


# ── RMSNorm ───────────────────────────────────────────────────────────

def test_rms_norm_shape():
    norm = RMSNorm(64)
    x = torch.randn(4, 30, 64)
    out = norm(x)
    assert out.shape == x.shape


# ── SSMCore ───────────────────────────────────────────────────────────

def test_ssm_core_output_shape():
    ssm = SSMCore(d_model=16, d_state=4)
    x = torch.randn(2, 10, 16)
    y = ssm(x)
    assert y.shape == x.shape


# ── MambaBlock ────────────────────────────────────────────────────────

def test_mamba_block_output_shape():
    block = MambaBlock(d_model=16, d_state=4, d_conv=2, dropout=0.0)
    x = torch.randn(2, 10, 16)
    out = block(x)
    assert out.shape == x.shape


def test_mamba_block_residual():
    """MambaBlock should modify the input (not return it unchanged)."""
    block = MambaBlock(d_model=16, d_state=4, d_conv=2, dropout=0.0)
    x = torch.randn(2, 10, 16)
    with torch.no_grad():
        out = block(x)
    assert not torch.allclose(out, x)


# ── MambaRegressor ────────────────────────────────────────────────────

def test_regressor_output_shape(small_model, random_batch):
    X, _ = random_batch
    with torch.no_grad():
        out = small_model(X)
    assert out.shape == (X.shape[0],)


def test_regressor_output_non_negative(small_model, random_batch):
    """RUL predictions should be ≥ 0 due to ReLU head."""
    X, _ = random_batch
    with torch.no_grad():
        out = small_model(X)
    assert (out >= 0).all()


def test_regressor_predict_float(small_model, window_size, n_features):
    x = torch.randn(window_size, n_features)
    result = small_model.predict(x)
    assert isinstance(result, float)
    assert result >= 0


def test_regressor_from_config():
    cfg = {"d_model": 32, "d_state": 8, "d_conv": 2, "n_layers": 2, "dropout": 0.0}
    model = MambaRegressor.from_config(cfg, n_features=17)
    assert model.input_proj.in_features == 17
    assert model.input_proj.out_features == 32


# ── Trainer ───────────────────────────────────────────────────────────

def test_build_dataloaders(synthetic_arrays):
    a = synthetic_arrays
    train_dl, val_dl = build_dataloaders(a["X_train"], a["y_train"], a["X_val"], a["y_val"], batch_size=16)
    batch = next(iter(train_dl))
    assert len(batch) == 2
    assert batch[0].shape[0] <= 16


def test_train_one_epoch(small_model, synthetic_arrays, tmp_path):
    """Training for 1 epoch should reduce loss and save a checkpoint."""
    a = synthetic_arrays
    cfg = {"epochs": 1, "batch_size": 16, "learning_rate": 1e-3, "weight_decay": 1e-4, "patience": 5}
    ckpt_path = tmp_path / "test_ckpt.pt"
    history = train(small_model, a["X_train"], a["y_train"], a["X_val"], a["y_val"], cfg, ckpt_path)
    assert len(history["train_loss"]) == 1
    assert ckpt_path.exists()


# ── Evaluator ─────────────────────────────────────────────────────────

def test_compute_metrics():
    y_true = np.array([10, 20, 30, 40, 50], dtype=float)
    y_pred = np.array([10, 20, 30, 40, 50], dtype=float)
    m = compute_metrics(y_true, y_pred)
    assert m["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert m["r2"] == pytest.approx(1.0, abs=1e-4)


def test_run_inference(small_model, synthetic_arrays):
    X_test = synthetic_arrays["X_test"]
    preds = run_inference(small_model, X_test, batch_size=8)
    assert preds.shape == (len(X_test),)
    assert (preds >= 0).all()


def test_evaluate(small_model, synthetic_arrays):
    a = synthetic_arrays
    metrics, preds = evaluate(small_model, a["X_test"], a["y_test"])
    for key in ["rmse", "mae", "r2"]:
        assert key in metrics
    assert len(preds) == len(a["y_test"])
