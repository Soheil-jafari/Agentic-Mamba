"""
GET /assets — Asset listing and history endpoints.
"""

from __future__ import annotations

import json
from typing import List

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from src.api.schemas import AssetHistoryResponse, AssetListResponse, RiskPredictionSchema, SensorReadingSchema
from src.data.database import (
    Asset,
    get_asset,
    get_asset_history,
    get_prediction_history,
    get_session,
)

router = APIRouter(prefix="/assets", tags=["assets"])


@router.get("", response_model=AssetListResponse)
async def list_assets() -> AssetListResponse:
    """List all registered assets in the database."""
    with get_session() as session:
        assets = session.execute(select(Asset).order_by(Asset.unit_id)).scalars().all()
    return AssetListResponse(
        assets=[{"unit_id": a.unit_id, "name": a.name, "asset_type": a.asset_type} for a in assets],
        total=len(assets),
    )


@router.get("/{unit_id}/history", response_model=AssetHistoryResponse)
async def get_history(
    unit_id: int,
    last_n: int = Query(default=50, ge=1, le=500, description="Number of most recent records"),
) -> AssetHistoryResponse:
    """
    Retrieve the operational history for a specific asset.

    - **unit_id**: Asset unit identifier.
    - **last_n**: Maximum number of most-recent records to return.
    """
    asset = get_asset(unit_id)
    if asset is None:
        raise HTTPException(status_code=404, detail=f"Asset unit_id={unit_id} not found.")

    readings = get_asset_history(unit_id, last_n=last_n)
    predictions = get_prediction_history(unit_id, last_n=last_n)

    sensor_schemas = [
        SensorReadingSchema(
            cycle=r.cycle,
            op_1=r.op_1,
            op_2=r.op_2,
            op_3=r.op_3,
            sensors=json.loads(r.sensors_json) if r.sensors_json else {},
        )
        for r in readings
    ]

    pred_schemas = [
        RiskPredictionSchema(
            cycle=p.cycle,
            predicted_rul=p.predicted_rul,
            risk_score=p.risk_score,
            timestamp=p.timestamp,
        )
        for p in predictions
    ]

    return AssetHistoryResponse(
        unit_id=asset.unit_id,
        name=asset.name,
        asset_type=asset.asset_type,
        sensor_readings=sensor_schemas,
        risk_predictions=pred_schemas,
        total_readings=len(sensor_schemas),
        total_predictions=len(pred_schemas),
    )
