"""
Tests for the LangChain agent tools (without LLM).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.database import Asset, SensorReading, init_db, seed_assets, get_session
from src.agents.tools.db_query_tool import _query_asset_history
from src.agents.tools.intervention_tool import _generate_intervention_plan


# ── DB Query Tool ─────────────────────────────────────────────────────

def _seed_test_data(db_url: str) -> None:
    """Seed a few records into the test DB."""
    import json as _json
    init_db(db_url)
    with get_session() as session:
        asset = Asset(unit_id=99, name="Test-Engine-099")
        session.add(asset)
        for cycle in range(1, 11):
            reading = SensorReading(
                unit_id=99, cycle=cycle,
                op_1=0.1, op_2=0.2, op_3=0.3,
                sensors_json=_json.dumps({"sensor_2": float(cycle), "sensor_3": float(cycle * 2)}),
            )
            session.add(reading)
        session.commit()


def test_db_query_returns_json(tmp_path):
    db_url = f"sqlite:///{tmp_path}/tools_test.db"
    _seed_test_data(db_url)

    import os
    os.environ["DB_URL"] = db_url

    result_raw = _query_asset_history("99")
    result = json.loads(result_raw)
    assert "asset" in result
    assert result["asset"]["unit_id"] == 99
    assert len(result["sensor_readings"]) == 10


def test_db_query_missing_asset(tmp_path):
    db_url = f"sqlite:///{tmp_path}/tools_missing.db"
    init_db(db_url)

    import os
    os.environ["DB_URL"] = db_url

    result_raw = _query_asset_history("999")
    result = json.loads(result_raw)
    assert "error" in result


def test_db_query_json_input(tmp_path):
    db_url = f"sqlite:///{tmp_path}/tools_json.db"
    _seed_test_data(db_url)

    import os
    os.environ["DB_URL"] = db_url

    result_raw = _query_asset_history(json.dumps({"unit_id": 99, "last_n": 5}))
    result = json.loads(result_raw)
    assert len(result["sensor_readings"]) == 5


# ── Intervention Tool ─────────────────────────────────────────────────

@pytest.mark.parametrize("risk_level,risk_score", [
    ("CRITICAL", 0.92),
    ("HIGH", 0.72),
    ("MEDIUM", 0.51),
    ("LOW", 0.25),
])
def test_intervention_plan_generates(tmp_path, risk_level, risk_score):
    db_url = f"sqlite:///{tmp_path}/intervention_{risk_level}.db"
    init_db(db_url)

    import os
    os.environ["DB_URL"] = db_url

    payload = json.dumps({
        "unit_id": 1,
        "cycle": 50,
        "predicted_rul": 30.0,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "top_features": [
            {"feature": "sensor_2", "shap_importance": 0.05},
            {"feature": "sensor_7", "shap_importance": 0.03},
        ],
    })
    plan = _generate_intervention_plan(payload)
    assert "Maintenance" in plan or "Intervention" in plan
    assert str(1) in plan  # unit_id present


def test_intervention_plan_invalid_input():
    result = _generate_intervention_plan("not valid json at all!!!")
    assert "error" in result.lower() or "Error" in result
