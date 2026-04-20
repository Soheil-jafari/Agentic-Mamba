"""
Tool 1 — DB Query Tool.

Allows the LangChain agent to query the asset history database
and retrieve sensor readings and prediction history.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_classic.tools import Tool
from loguru import logger

from src.data.database import get_asset, get_asset_history, get_prediction_history, init_db


def _query_asset_history(input_str: str) -> str:
    """
    Query the database for an asset's operational history.

    Input format (JSON string): {"unit_id": 5, "last_n": 20}
    Or plain integer: "5" for unit_id with default last_n=20.

    Returns a JSON string with sensor and prediction history.
    """
    try:
        # Try JSON parse first
        try:
            params = json.loads(input_str)
            if isinstance(params, dict):
                unit_id = int(params.get("unit_id", input_str))
                last_n = int(params.get("last_n", 20))
            else:
                unit_id = int(params)
                last_n = 20
        except (json.JSONDecodeError, ValueError, AttributeError):
            unit_id = int(input_str.strip())
            last_n = 20

        init_db()
        asset = get_asset(unit_id)
        if asset is None:
            return json.dumps({"error": f"Asset with unit_id={unit_id} not found in database."})

        readings = get_asset_history(unit_id, last_n=last_n)
        predictions = get_prediction_history(unit_id, last_n=last_n)

        history_data = {
            "asset": {
                "unit_id": asset.unit_id,
                "name": asset.name,
                "asset_type": asset.asset_type,
            },
            "sensor_readings": [
                {
                    "cycle": r.cycle,
                    "op_1": r.op_1,
                    "op_2": r.op_2,
                    "op_3": r.op_3,
                    "sensors": json.loads(r.sensors_json) if r.sensors_json else {},
                }
                for r in readings
            ],
            "risk_predictions": [
                {
                    "cycle": p.cycle,
                    "predicted_rul": round(p.predicted_rul, 2),
                    "risk_score": round(p.risk_score, 4),
                    "timestamp": p.timestamp.isoformat() if p.timestamp else None,
                }
                for p in predictions
            ],
            "summary": {
                "n_readings": len(readings),
                "n_predictions": len(predictions),
                "latest_cycle": readings[-1].cycle if readings else None,
                "latest_rul": predictions[-1].predicted_rul if predictions else None,
                "latest_risk": predictions[-1].risk_score if predictions else None,
            },
        }
        logger.debug(f"DB query for unit_id={unit_id}: {len(readings)} readings, {len(predictions)} predictions")
        return json.dumps(history_data, indent=2)

    except Exception as exc:
        logger.error(f"DB query tool error: {exc}")
        return json.dumps({"error": str(exc)})


def get_db_query_tool() -> Tool:
    """Return the LangChain Tool for database history queries."""
    return Tool(
        name="query_asset_history",
        func=_query_asset_history,
        description=(
            "Query the asset operations database for historical sensor readings and risk predictions. "
            "Input: a JSON string like {\"unit_id\": 5, \"last_n\": 20} or just the integer unit_id. "
            "Returns JSON with the asset's sensor history and prediction history. "
            "Use this tool FIRST to understand the asset's operational context."
        ),
    )
