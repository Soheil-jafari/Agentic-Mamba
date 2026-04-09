"""
Evaluation module.

Computes regression metrics (RMSE, MAE, R²) and runs inference benchmarks.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import torch
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.mamba_model import MambaRegressor


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard regression metrics.

    Args:
        y_true: Ground-truth RUL values.
        y_pred: Predicted RUL values.

    Returns:
        Dict with keys: rmse, mae, r2, mse.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": float(mse), "rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


@torch.no_grad()
def run_inference(
    model: MambaRegressor,
    X: np.ndarray,
    batch_size: int = 256,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Run batch inference over a numpy array.

    Args:
        model: Trained MambaRegressor in eval mode.
        X: Input windows (N, L, F).
        batch_size: Inference batch size.
        device: Target device.

    Returns:
        predictions: (N,) array of predicted RUL values.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    dataset = TensorDataset(torch.from_numpy(X).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds = []
    for (batch,) in loader:
        batch = batch.to(device)
        preds.append(model(batch).cpu().numpy())

    return np.concatenate(preds, axis=0)


def evaluate(
    model: MambaRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 256,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Evaluate a model on a test set.

    Args:
        model: Trained MambaRegressor.
        X_test: Test windows (N, L, F).
        y_test: Ground-truth RUL (N,).
        batch_size: Inference batch size.

    Returns:
        Tuple of (metrics dict, predictions array).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    y_pred = run_inference(model, X_test, batch_size=batch_size, device=device)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    metrics = compute_metrics(y_test, y_pred)
    metrics["inference_ms"] = elapsed_ms
    metrics["samples_per_sec"] = len(X_test) / (elapsed_ms / 1000)

    logger.info(
        f"Evaluation | RMSE: {metrics['rmse']:.3f} | MAE: {metrics['mae']:.3f} | "
        f"R²: {metrics['r2']:.4f} | {elapsed_ms:.1f}ms for {len(X_test)} samples"
    )
    return metrics, y_pred


def benchmark_inference(
    model: MambaRegressor,
    n_features: int,
    window_size: int = 30,
    batch_sizes: list[int] | None = None,
    n_repeats: int = 5,
) -> Dict[int, float]:
    """
    Benchmark inference latency across different batch sizes.

    Args:
        model: Trained MambaRegressor.
        n_features: Number of input features.
        window_size: Sequence length.
        batch_sizes: List of batch sizes to benchmark.
        n_repeats: Number of timing repetitions.

    Returns:
        Dict mapping batch_size → mean latency (ms).
    """
    if batch_sizes is None:
        batch_sizes = [1, 8, 32, 64, 128]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    results = {}
    for bs in batch_sizes:
        dummy = torch.randn(bs, window_size, n_features, device=device)
        # Warm-up
        for _ in range(2):
            with torch.no_grad():
                model(dummy)

        times = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            with torch.no_grad():
                model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

        avg_ms = float(np.mean(times))
        results[bs] = avg_ms
        logger.info(f"  batch_size={bs:4d} → {avg_ms:.2f}ms avg")

    return results
