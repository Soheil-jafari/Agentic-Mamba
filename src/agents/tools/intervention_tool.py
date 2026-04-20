"""
Tool 4 — Intervention Plan Generator.

Produces a structured natural-language Maintenance / Intervention Plan
based on the asset's risk score, predicted RUL, and top SHAP features.
Also persists the plan to the database for audit purposes.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from langchain_classic.tools import Tool
from loguru import logger

from src.data.database import init_db, save_intervention


_PLAN_TEMPLATE = """
# Maintenance & Intervention Plan
**Asset ID:** {unit_id}  |  **Current Cycle:** {cycle}  |  **Risk Level:** {risk_level}

## Executive Summary
Asset **{unit_id}** has a predicted Remaining Useful Life of **{rul:.1f} cycles**
(risk score: **{risk_score:.3f}**). Immediate action is recommended to prevent unplanned failure.

## Risk Drivers (Top Sensor Anomalies)
{risk_drivers}

## Recommended Interventions
{interventions}

## Monitoring Protocol
{monitoring}

## Escalation Triggers
- If RUL drops below **{critical_rul:.0f} cycles**, escalate to emergency maintenance.
- If risk score exceeds **0.90**, initiate immediate shutdown procedure.
- Re-evaluate every **{re_eval_cycles}** cycles with updated sensor data.
""".strip()


def _generate_intervention_plan(input_str: str) -> str:
    """
    Generate a natural-language maintenance plan from risk context.

    Input: JSON string with fields:
        - unit_id (int)
        - cycle (int)
        - predicted_rul (float)
        - risk_score (float)
        - risk_level (str)
        - top_features (list[dict]) — from SHAP output

    Returns: Formatted markdown intervention plan.
    """
    try:
        try:
            params = json.loads(input_str)
        except json.JSONDecodeError:
            return json.dumps({"error": "Input must be a valid JSON string with risk context."})

        unit_id = params.get("unit_id", "UNKNOWN")
        cycle = params.get("cycle", 0)
        rul = float(params.get("predicted_rul", 50.0))
        risk_score = float(params.get("risk_score", 0.5))
        risk_level = params.get("risk_level", "MEDIUM")
        top_features = params.get("top_features", [])

        # Build risk drivers section
        if top_features:
            drivers_lines = []
            for i, feat in enumerate(top_features[:5], 1):
                name = feat.get("feature", "unknown")
                val = feat.get("shap_importance", feat.get("importance", 0))
                drivers_lines.append(f"{i}. **{name}** — Anomaly contribution: {val:.4f}")
            risk_drivers = "\n".join(drivers_lines)
        else:
            risk_drivers = "- No specific sensor features identified. Inspect all critical sensors."

        # Build interventions based on risk level
        interventions = _build_interventions(risk_level, top_features, rul)

        # Build monitoring protocol
        monitoring = _build_monitoring(risk_level, rul)

        # Critical RUL threshold
        critical_rul = max(5.0, rul * 0.3)
        re_eval_cycles = 5 if risk_score >= 0.7 else 10 if risk_score >= 0.4 else 20

        plan = _PLAN_TEMPLATE.format(
            unit_id=unit_id,
            cycle=cycle,
            risk_level=risk_level,
            rul=rul,
            risk_score=risk_score,
            risk_drivers=risk_drivers,
            interventions=interventions,
            monitoring=monitoring,
            critical_rul=critical_rul,
            re_eval_cycles=re_eval_cycles,
        )

        # Persist to DB
        try:
            init_db()
            save_intervention(
                unit_id=int(unit_id),
                cycle=int(cycle),
                risk_score=risk_score,
                plan_text=plan,
            )
            logger.info(f"Intervention plan saved for unit_id={unit_id}")
        except Exception as db_err:
            logger.warning(f"Could not save intervention to DB: {db_err}")

        return plan

    except Exception as exc:
        logger.error(f"Intervention tool error: {exc}")
        return json.dumps({"error": str(exc)})


def _build_interventions(risk_level: str, top_features: list, rul: float) -> str:
    """Generate tiered intervention recommendations."""
    feature_names = [f.get("feature", "") for f in top_features[:3]]
    sensor_str = ", ".join(feature_names) if feature_names else "all critical sensors"

    if risk_level == "CRITICAL":
        return f"""1. **IMMEDIATE (within 24h):** Schedule emergency maintenance inspection.
2. **Sensor Audit:** Physically inspect and recalibrate {sensor_str}.
3. **Load Reduction:** Reduce operating load by 30% until maintenance is complete.
4. **Spare Parts:** Pre-order replacement components. Estimated cycles remaining: {rul:.0f}.
5. **Shutdown Readiness:** Prepare standby unit for failover activation."""

    elif risk_level == "HIGH":
        return f"""1. **SHORT-TERM (within 1 week):** Schedule preventive maintenance window.
2. **Sensor Inspection:** Prioritise inspection of {sensor_str}.
3. **Performance Monitoring:** Increase monitoring frequency to every cycle.
4. **Lubrication Check:** Verify lubrication systems and cooling parameters.
5. **Spare Parts:** Begin procurement of likely replacement components."""

    elif risk_level == "MEDIUM":
        return f"""1. **NEAR-TERM (within 2 weeks):** Plan routine maintenance review.
2. **Sensor Trending:** Monitor {sensor_str} for continued degradation.
3. **Baseline Comparison:** Compare current readings against healthy unit baselines.
4. **Filter Inspection:** Check and replace filters if applicable.
5. **Documentation:** Update maintenance log with current risk status."""

    else:  # LOW / MINIMAL
        return f"""1. **ROUTINE:** Continue standard maintenance schedule.
2. **Awareness:** Note elevated readings in {sensor_str} for trending.
3. **Next Scheduled Check:** No immediate action required beyond routine inspection.
4. **Data Quality:** Verify sensor calibration at next service interval."""


def _build_monitoring(risk_level: str, rul: float) -> str:
    """Generate monitoring frequency recommendations."""
    if risk_level in ("CRITICAL", "HIGH"):
        return (
            "- Collect sensor data at **every cycle**.\n"
            "- Run Mamba inference after each data collection.\n"
            "- Alert on-call engineer if risk score changes by >0.05.\n"
            f"- Hard deadline for maintenance: **{max(1, int(rul * 0.5))} cycles**."
        )
    elif risk_level == "MEDIUM":
        return (
            "- Collect sensor data every **5 cycles**.\n"
            "- Run Mamba inference every **10 cycles**.\n"
            "- Alert engineer if risk score exceeds 0.75.\n"
            f"- Schedule maintenance review in **{int(rul * 0.6)} cycles**."
        )
    else:
        return (
            "- Continue standard sensor collection schedule.\n"
            "- Run Mamba inference every **20 cycles**.\n"
            "- Alert engineer if risk score exceeds 0.60."
        )


def get_intervention_tool() -> Tool:
    """Return the LangChain Tool for generating maintenance plans."""
    return Tool(
        name="generate_intervention_plan",
        func=_generate_intervention_plan,
        description=(
            "Generate a structured natural-language Maintenance and Intervention Plan "
            "based on the asset's risk context. "
            "Input: JSON string with keys: unit_id, cycle, predicted_rul, risk_score, "
            "risk_level, and top_features (list from SHAP output). "
            "Returns a formatted markdown plan with specific maintenance recommendations. "
            "Use this as the FINAL step after gathering history, inference, and SHAP results."
        ),
    )
