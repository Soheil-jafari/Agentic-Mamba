"""
Pydantic schemas for FastAPI request and response models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Predict ──────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Request body for POST /predict."""

    unit_id: int = Field(..., description="Asset unit identifier", ge=1)
    window_size: Optional[int] = Field(30, description="Sliding window size", ge=5, le=200)


class PredictResponse(BaseModel):
    """Response for POST /predict."""

    unit_id: int
    current_cycle: int
    predicted_rul: float = Field(..., description="Remaining Useful Life in cycles")
    risk_score: float = Field(..., description="Risk score in [0, 1]")
    risk_level: str = Field(..., description="MINIMAL / LOW / MEDIUM / HIGH / CRITICAL")
    model_version: str = "1.0.0"


# ── Agent ─────────────────────────────────────────────────────────────

class AgentInterventionRequest(BaseModel):
    """Request body for POST /agent/intervene."""

    unit_id: int = Field(..., description="Asset unit identifier", ge=1)
    openai_api_key: Optional[str] = Field(None, description="Optional OpenAI API key (overrides env var)")


class AgentInterventionResponse(BaseModel):
    """Response for POST /agent/intervene."""

    unit_id: int
    plan: str = Field(..., description="Natural language maintenance and intervention plan")
    intermediate_steps: Optional[List[Any]] = Field(None, description="Agent reasoning steps")


# ── Assets ────────────────────────────────────────────────────────────

class SensorReadingSchema(BaseModel):
    """Schema for a single sensor reading."""

    cycle: int
    op_1: Optional[float]
    op_2: Optional[float]
    op_3: Optional[float]
    sensors: Dict[str, float] = {}

    class Config:
        from_attributes = True


class RiskPredictionSchema(BaseModel):
    """Schema for a stored risk prediction."""

    cycle: int
    predicted_rul: float
    risk_score: float
    timestamp: Optional[datetime]

    class Config:
        from_attributes = True


class AssetHistoryResponse(BaseModel):
    """Response for GET /assets/{unit_id}/history."""

    unit_id: int
    name: str
    asset_type: str
    sensor_readings: List[SensorReadingSchema]
    risk_predictions: List[RiskPredictionSchema]
    total_readings: int
    total_predictions: int


class AssetListResponse(BaseModel):
    """Response for GET /assets."""

    assets: List[Dict[str, Any]]
    total: int


# ── Health ────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str = "ok"
    version: str = "1.0.0"
    model_loaded: bool
    db_connected: bool
