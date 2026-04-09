"""
POST /predict — Run Mamba model inference for an asset.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import PredictRequest, PredictResponse
from src.data.database import save_prediction
from src.agents.tools.model_inference_tool import _run_model_inference

router = APIRouter(prefix="/predict", tags=["prediction"])


@router.post("", response_model=PredictResponse)
async def predict_rul(request: PredictRequest) -> PredictResponse:
    """
    Run the Mamba SSM model to predict RUL and risk score for an asset.

    - **unit_id**: Asset unit identifier.
    - **window_size**: Number of most recent cycles to use (default 30).
    """
    input_str = json.dumps({"unit_id": request.unit_id, "window_size": request.window_size})
    raw = _run_model_inference(input_str)
    result = json.loads(raw)

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    # Persist prediction to DB
    try:
        save_prediction(
            unit_id=result["unit_id"],
            cycle=result["current_cycle"],
            predicted_rul=result["predicted_rul"],
            risk_score=result["risk_score"],
        )
    except Exception as exc:
        logger.warning(f"Could not persist prediction: {exc}")

    return PredictResponse(
        unit_id=result["unit_id"],
        current_cycle=result["current_cycle"],
        predicted_rul=result["predicted_rul"],
        risk_score=result["risk_score"],
        risk_level=result["risk_level"],
    )
