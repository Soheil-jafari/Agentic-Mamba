"""
Tool 2 — Model Inference Tool.

Loads the trained Mamba model checkpoint and runs inference
for a given asset's most recent sensor window.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from langchain_classic.tools import Tool
from loguru import logger

from src.data.database import get_asset_history, init_db
from src.data.ingestion import get_feature_columns
from src.models.mamba_model import MambaRegressor

_ROOT = Path(__file__).parent.parent.parent.parent  # project root

_model_cache: Optional[MambaRegressor] = None
_scaler_cache = None


def _load_model_and_scaler():
    """Load model and scaler from disk, with in-process caching."""
    global _model_cache, _scaler_cache

    if _model_cache is not None:
        return _model_cache, _scaler_cache

    checkpoint_path = Path(os.getenv("CHECKPOINT_PATH", str(_ROOT / "checkpoints" / "mamba_rul.pt")))
    scaler_path = _ROOT / "data" / "processed" / "scaler.pkl"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}. "
            "Run `python scripts/train_model.py` first."
        )

    feature_cols = get_feature_columns()
    n_features = len(feature_cols)

    import yaml
    with open(_ROOT / "config" / "config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    model_cfg = cfg.get("model", {})

    model = MambaRegressor.from_config(model_cfg, n_features=n_features)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    _model_cache = model

    if scaler_path.exists():
        with open(scaler_path, "rb") as fh:
            _scaler_cache = pickle.load(fh)

    logger.info("Model and scaler loaded into inference cache.")
    return _model_cache, _scaler_cache


def _run_model_inference(input_str: str) -> str:
    """
    Run Mamba model inference for a given asset.

    Input: JSON string {"unit_id": 5, "window_size": 30}
    or plain integer unit_id.

    Returns JSON with predicted RUL and risk score.
    """
    try:
        try:
            params = json.loads(input_str)
            if isinstance(params, dict):
                unit_id = int(params.get("unit_id", input_str))
                window_size = int(params.get("window_size", 30))
            else:
                unit_id = int(params)
                window_size = 30
        except (json.JSONDecodeError, ValueError, AttributeError):
            unit_id = int(input_str.strip())
            window_size = 30

        init_db()
        readings = get_asset_history(unit_id, last_n=window_size)
        if not readings:
            return json.dumps({"error": f"No sensor readings found for unit_id={unit_id}"})

        feature_cols = get_feature_columns()
        model, scaler = _load_model_and_scaler()

        # Build feature matrix from readings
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

        # Pad if shorter than window_size
        if len(X) < window_size:
            pad = np.tile(X[0:1], (window_size - len(X), 1))
            X = np.vstack([pad, X])
        else:
            X = X[-window_size:]

        # Scale
        if scaler is not None:
            X = scaler.transform(X).astype(np.float32)

        # Inference
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_tensor = torch.from_numpy(X).unsqueeze(0).to(device)  # (1, L, F)
        with torch.no_grad():
            pred_rul = model(x_tensor).item()

        import yaml
        with open(_ROOT / "config" / "config.yaml") as fh:
            cfg = yaml.safe_load(fh)
        max_rul = cfg.get("data", {}).get("max_rul", 125)
        risk_score = max(0.0, min(1.0, 1.0 - (pred_rul / max_rul)))

        current_cycle = readings[-1].cycle

        result = {
            "unit_id": unit_id,
            "current_cycle": current_cycle,
            "predicted_rul": round(pred_rul, 2),
            "risk_score": round(risk_score, 4),
            "risk_level": _risk_level(risk_score),
            "interpretation": (
                f"Asset {unit_id} at cycle {current_cycle} has a predicted RUL of "
                f"{pred_rul:.1f} cycles. Risk level: {_risk_level(risk_score)} "
                f"(score={risk_score:.3f})."
            ),
        }
        logger.debug(f"Inference result for unit_id={unit_id}: {result}")
        return json.dumps(result, indent=2)

    except Exception as exc:
        logger.error(f"Model inference tool error: {exc}")
        return json.dumps({"error": str(exc)})


def _risk_level(score: float) -> str:
    if score >= 0.8:
        return "CRITICAL"
    elif score >= 0.6:
        return "HIGH"
    elif score >= 0.4:
        return "MEDIUM"
    elif score >= 0.2:
        return "LOW"
    return "MINIMAL"


def get_model_inference_tool() -> Tool:
    """Return the LangChain Tool for Mamba model inference."""
    return Tool(
        name="run_mamba_inference",
        func=_run_model_inference,
        description=(
            "Run the trained Mamba SSM model to predict the Remaining Useful Life (RUL) "
            "and risk score for an asset. "
            "Input: JSON string {\"unit_id\": 5} or integer unit_id. "
            "Returns predicted_rul (cycles remaining), risk_score (0-1), and risk_level. "
            "Use this AFTER querying history to get the current risk assessment."
        ),
    )
