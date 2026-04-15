"""
POST /agent/intervene — Run the full LangChain ReAct risk agent.
"""

from __future__ import annotations
import os

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from src.api.schemas import AgentInterventionRequest, AgentInterventionResponse
from src.agents.risk_agent import build_risk_agent, run_risk_assessment

router = APIRouter(prefix="/agent", tags=["agent"])

# Module-level agent executor (lazy-initialised to avoid startup cost)
_executor = None


def _get_executor():
    global _executor
    if _executor is None:
        try:
            _executor = build_risk_agent()
        except EnvironmentError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return _executor


@router.post("/intervene", response_model=AgentInterventionResponse)
async def agent_intervene(request: AgentInterventionRequest) -> AgentInterventionResponse:
    # Temporarily set the environment variable if the user provided one
    if request.api_key:
        os.environ["OPENAI_API_KEY"] = request.api_key

    executor = _get_executor()

    try:
        result = run_risk_assessment(unit_id=request.unit_id, executor=executor)
    except Exception as exc:
        logger.error(f"Agent error for unit_id={request.unit_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

    return AgentInterventionResponse(
        unit_id=request.unit_id,
        plan=result.get("output", "No plan generated."),
        intermediate_steps=[str(s) for s in result.get("intermediate_steps", [])],
    )
