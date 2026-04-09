"""
Tool 3 — SHAP Explainer Tool.

Runs a SHAP TreeExplainer / KernelExplainer (fallback) on the Mamba model
to explain *why* a particular risk prediction is high.

Since Mamba is a deep learning model, we use a GradientExplainer
(or KernelExplainer on a small background sample) to produce feature
attributions at the last time step.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from langchain.tools import Tool
from loguru import logger

from src.data.database import get_asset_history, init_db
from src.data.ingestion import get_feature_columns
from src.models.mamba_model import MambaRegressor

# Shared model cache (populated by model_inference_tool on first call)
_background_cache: Optional[np.ndarray] = None


def _build_feature_matrix(unit_id: int, window_size: int = 30) -> Optional[np.ndarray]:
    """Retrieve and scale the sensor window for a unit."""
    readings = get_asset_history(unit_id, last_n=window_size)
    if not readings:
        return None

    feature_cols = get_feature_columns()
    sensor_rows = []
    for r in readings:
        sensors = json.loads(r.sensors_json) if r.sensors_json else {}
        row = [r.op_1, r.op_2, r.op_3]
        for col in feature_cols:
            if col.startswith("op_"):
                continue
            row.append(sensors.get(col, 0.0))
        sensor_rows.append(row)

    X = np.array(sensor_rows, dtype=np.float32)
    if len(X) < window_size:
        pad = np.tile(X[0:1], (window_size - len(X), 1))
        X = np.vstack([pad, X])
    return X[-window_size:]


def _load_resources():
    """Load model, scaler, and background data."""
    from src.agents.tools.model_inference_tool import _load_model_and_scaler
    model, scaler = _load_model_and_scaler()

    bg_path = Path("data/processed/X_train.npy")
    if bg_path.exists():
        bg = np.load(bg_path)
        # Sample 50 random background windows
        idx = np.random.default_rng(42).choice(len(bg), size=min(50, len(bg)), replace=False)
        background = bg[idx]  # (50, L, F)
    else:
        background = None

    return model, scaler, background


def _run_shap_explanation(input_str: str) -> str:
    """
    Compute SHAP feature attributions for a given asset's current prediction.

    Input: JSON {"unit_id": 5} or integer unit_id.
    Returns JSON with top contributing features and their SHAP values.
    """
    try:
        try:
            params = json.loads(input_str)
            unit_id = int(params.get("unit_id", input_str))
        except (json.JSONDecodeError, ValueError):
            unit_id = int(input_str.strip())

        init_db()
        import yaml
        with open("config/config.yaml") as fh:
            cfg = yaml.safe_load(fh)
        window_size = cfg.get("data", {}).get("window_size", 30)

        X_window = _build_feature_matrix(unit_id, window_size)
        if X_window is None:
            return json.dumps({"error": f"No data for unit_id={unit_id}"})

        model, scaler, background = _load_resources()

        if scaler is not None:
            X_scaled = scaler.transform(X_window).astype(np.float32)
        else:
            X_scaled = X_window

        device = torch.device("cpu")  # SHAP works best on CPU
        model_cpu = model.cpu()

        try:
            import shap

            # Wrapper: takes (N, L*F) flat array, outputs (N,) predictions
            feature_cols = get_feature_columns()
            n_features = len(feature_cols)

            def model_wrapper(X_flat: np.ndarray) -> np.ndarray:
                X_3d = X_flat.reshape(-1, window_size, n_features)
                t = torch.from_numpy(X_3d.astype(np.float32))
                with torch.no_grad():
                    return model_cpu(t).numpy()

            # Use KernelExplainer with a small background
            if background is not None:
                if scaler is not None:
                    bg_scaled = background.reshape(len(background), -1)
                    # Flatten
                    bg_flat = background.reshape(len(background), -1)
                else:
                    bg_flat = background.reshape(len(background), -1)

                # Only use 10 background samples for speed
                bg_flat = bg_flat[:10].astype(np.float32)
            else:
                bg_flat = np.zeros((5, window_size * n_features), dtype=np.float32)

            explainer = shap.KernelExplainer(model_wrapper, bg_flat, silent=True)
            x_flat = X_scaled.reshape(1, -1).astype(np.float32)
            shap_values = explainer.shap_values(x_flat, nsamples=100, silent=True)

            # shap_values shape: (1, window_size * n_features)
            sv = np.abs(shap_values[0]).reshape(window_size, n_features)
            # Mean importance across time steps
            mean_importance = sv.mean(axis=0)  # (n_features,)

            feature_importance = {
                col: float(mean_importance[i]) for i, col in enumerate(feature_cols)
            }
            # Sort by importance
            sorted_feats = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            top_10 = sorted_feats[:10]

            result = {
                "unit_id": unit_id,
                "method": "SHAP KernelExplainer",
                "top_features": [
                    {"feature": name, "shap_importance": round(val, 6)}
                    for name, val in top_10
                ],
                "explanation": (
                    f"The top contributing features to the risk prediction for unit {unit_id} are: "
                    + ", ".join(f"{name} (SHAP={val:.4f})" for name, val in top_10[:3])
                    + ". High values in these sensors are driving the elevated risk score."
                ),
            }

        except Exception as shap_err:
            logger.warning(f"SHAP failed ({shap_err}), falling back to gradient-based importance.")
            # Gradient-based fallback
            x_tensor = torch.from_numpy(X_scaled).unsqueeze(0).requires_grad_(True)
            output = model_cpu(x_tensor)
            output.backward()
            grads = x_tensor.grad.abs().squeeze(0).mean(dim=0).detach().numpy()

            feature_cols = get_feature_columns()
            importance = {col: float(grads[i]) for i, col in enumerate(feature_cols)}
            sorted_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]

            result = {
                "unit_id": unit_id,
                "method": "Gradient Attribution (fallback)",
                "top_features": [
                    {"feature": name, "importance": round(val, 6)}
                    for name, val in sorted_feats
                ],
                "explanation": (
                    f"Top features driving risk for unit {unit_id}: "
                    + ", ".join(f"{name}" for name, _ in sorted_feats[:3])
                    + ". These sensors show the highest gradient sensitivity."
                ),
            }

        logger.debug(f"SHAP explanation for unit_id={unit_id}: {len(result['top_features'])} features")
        return json.dumps(result, indent=2)

    except Exception as exc:
        logger.error(f"SHAP explainer tool error: {exc}")
        return json.dumps({"error": str(exc)})


def get_shap_explainer_tool() -> Tool:
    """Return the LangChain Tool for SHAP feature importance."""
    return Tool(
        name="explain_risk_with_shap",
        func=_run_shap_explanation,
        description=(
            "Run SHAP feature importance analysis to explain WHY the risk prediction is high. "
            "Input: JSON {\"unit_id\": 5} or integer unit_id. "
            "Returns the top contributing sensor features and their SHAP importance values. "
            "Use this AFTER running model inference to understand the root cause of high risk."
        ),
    )
