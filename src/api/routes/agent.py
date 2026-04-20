"""
POST /agent/intervene — Run the full LangChain ReAct risk agent.
Falls back to direct tool execution when OPENAI_API_KEY is not set.
"""

from __future__ import annotations

import json
import os

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import AgentInterventionRequest, AgentInterventionResponse
from src.agents.tools.db_query_tool import _query_asset_history
from src.agents.tools.model_inference_tool import _run_model_inference
from src.agents.tools.shap_explainer_tool import _run_shap_explanation
from src.agents.tools.intervention_tool import _generate_intervention_plan

router = APIRouter(prefix="/agent", tags=["agent"])

# Module-level agent executor (lazy-initialised to avoid startup cost)
_executor = None


def _get_executor():
    global _executor
    if _executor is None:
        from src.agents.risk_agent import build_risk_agent
        try:
            _executor = build_risk_agent()
        except EnvironmentError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return _executor


def _run_no_llm_assessment(unit_id: int) -> dict:
    """Run the 4 tools directly without an LLM orchestrator."""
    steps = []

    # Step 1 — DB history
    history_raw = _query_asset_history(str(unit_id))
    steps.append(("query_asset_history", history_raw))

    # Step 2 — Mamba inference
    inference_raw = _run_model_inference(str(unit_id))
    steps.append(("run_mamba_inference", inference_raw))
    inference = json.loads(inference_raw)

    # Step 3 — SHAP explanation
    shap_raw = _run_shap_explanation(str(unit_id))
    steps.append(("explain_risk_with_shap", shap_raw))
    shap = json.loads(shap_raw)

    # Step 4 — Intervention plan
    plan_input = json.dumps({
        "unit_id": unit_id,
        "cycle": inference.get("current_cycle", 0),
        "predicted_rul": inference.get("predicted_rul", 50.0),
        "risk_score": inference.get("risk_score", 0.5),
        "risk_level": inference.get("risk_level", "MEDIUM"),
        "top_features": shap.get("top_features", []),
    })
    plan = _generate_intervention_plan(plan_input)
    steps.append(("generate_intervention_plan", plan))

    return {"output": plan, "intermediate_steps": steps}


@router.post("/intervene", response_model=AgentInterventionResponse)
def agent_intervene(request: AgentInterventionRequest) -> AgentInterventionResponse:
    """
    Run the full Agentic pipeline for an asset:
    1. Query asset history
    2. Run Mamba inference
    3. Explain with SHAP
    4. Generate intervention plan

    - **unit_id**: Asset unit identifier.

    When OPENAI_API_KEY is set, uses the LangChain ReAct agent (LLM-orchestrated).
    Otherwise, runs the four tools directly in sequence (no LLM required).
    """
    # Key from request body takes priority over environment variable
    api_key = request.openai_api_key or os.getenv("OPENAI_API_KEY")
    has_llm = bool(api_key)
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    try:
        if has_llm:
            from src.agents.risk_agent import run_risk_assessment
            executor = _get_executor()
            result = run_risk_assessment(unit_id=request.unit_id, executor=executor)
        else:
            logger.info(f"No OPENAI_API_KEY — using direct tool pipeline for unit_id={request.unit_id}")
            result = _run_no_llm_assessment(request.unit_id)
    except Exception as exc:
        logger.error(f"Agent error for unit_id={request.unit_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

    return AgentInterventionResponse(
        unit_id=request.unit_id,
        plan=result.get("output", "No plan generated."),
        intermediate_steps=[str(s) for s in result.get("intermediate_steps", [])],
    )
