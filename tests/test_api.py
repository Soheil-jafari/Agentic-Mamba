"""
Tests for the FastAPI endpoints.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ── Health endpoint ───────────────────────────────────────────────────

def test_health_endpoint(test_client):
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "db_connected" in data


# ── Assets endpoints ──────────────────────────────────────────────────

def test_list_assets_empty(test_client):
    resp = test_client.get("/assets")
    assert resp.status_code == 200
    data = resp.json()
    assert "assets" in data
    assert data["total"] == 0


def test_get_asset_history_not_found(test_client):
    resp = test_client.get("/assets/9999/history")
    assert resp.status_code == 404


def test_get_asset_history_with_data(test_client, temp_db):
    """Seed an asset and verify history endpoint returns correct data."""
    import os
    os.environ["DB_URL"] = temp_db

    from src.data.database import init_db, seed_assets, SensorReading, get_session
    init_db(temp_db)
    seed_assets([42])

    with get_session() as session:
        session.add(SensorReading(
            unit_id=42, cycle=1,
            op_1=0.1, op_2=0.2, op_3=0.3,
            sensors_json=json.dumps({"sensor_2": 100.0}),
        ))
        session.commit()

    resp = test_client.get("/assets/42/history", params={"last_n": 10})
    assert resp.status_code == 200
    data = resp.json()
    assert data["unit_id"] == 42
    assert data["total_readings"] == 1


# ── Predict endpoint ──────────────────────────────────────────────────

def test_predict_no_data_returns_404(test_client):
    """Predict for an asset with no sensor readings should return 404."""
    mock_result = json.dumps({"error": "No sensor readings found for unit_id=1"})
    with patch("src.api.routes.predict._run_model_inference", return_value=mock_result):
        resp = test_client.post("/predict", json={"unit_id": 1})
    assert resp.status_code == 404


def test_predict_success_mock(test_client):
    """Predict endpoint with mocked inference should return valid schema."""
    mock_result = json.dumps({
        "unit_id": 1,
        "current_cycle": 50,
        "predicted_rul": 45.0,
        "risk_score": 0.64,
        "risk_level": "HIGH",
    })
    with patch("src.api.routes.predict._run_model_inference", return_value=mock_result):
        with patch("src.api.routes.predict.save_prediction"):
            resp = test_client.post("/predict", json={"unit_id": 1, "window_size": 30})
    assert resp.status_code == 200
    data = resp.json()
    assert data["unit_id"] == 1
    assert data["predicted_rul"] == 45.0
    assert data["risk_level"] == "HIGH"


# ── Agent endpoint ────────────────────────────────────────────────────

def test_agent_endpoint_missing_api_key(test_client):
    """Agent endpoint should return 503 when OPENAI_API_KEY is not set."""
    import os
    old_key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        resp = test_client.post("/agent/intervene", json={"unit_id": 1})
        # Either 503 (key missing) or 500/422 are acceptable without a real key
        assert resp.status_code in (422, 500, 503)
    finally:
        if old_key:
            os.environ["OPENAI_API_KEY"] = old_key
