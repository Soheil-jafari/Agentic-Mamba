"""
MAS bus and simulation endpoints.

Exposes the BlackboardBus as HTTP endpoints (for the HttpBus client in
distributed deployments) and provides a /mas/run endpoint to trigger a
full Multi-Agent System negotiation simulation via the dashboard or API.

Endpoints:
    POST /mas/bus/reset           — reset the blackboard for a new cycle
    POST /mas/bus/bid             — EngineAgent submits a bid
    GET  /mas/bus/bids            — Coordinator reads all bids
    POST /mas/bus/decision        — Coordinator posts its decision
    GET  /mas/bus/decision        — Any agent reads the decision
    GET  /mas/bus/status          — Inspect current bus state
    POST /mas/run                 — Run a full MAS simulation cycle
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from loguru import logger
from pydantic import BaseModel

from src.mas.communication_bus import (
    BusStatus,
    EngineBid,
    MaintenanceDecision,
    get_global_bus,
)

router = APIRouter(prefix="/mas", tags=["multi-agent-system"])


# ── Blackboard Bus HTTP endpoints (used by HttpBus client) ────────────

@router.post(
    "/bus/reset",
    summary="Reset the blackboard bus for a new negotiation cycle",
)
def bus_reset(
    cycle: int = Query(..., ge=0, description="Cycle number to reset to"),
) -> dict:
    """Clear all bids and the current decision — call before each new cycle."""
    get_global_bus().reset(cycle)
    return {"status": "reset", "cycle": cycle}


@router.post(
    "/bus/bid",
    summary="Submit an engine bid to the blackboard",
)
def bus_submit_bid(bid: EngineBid) -> dict:
    """
    EngineAgent submits its compact bid (metadata only — no raw sensor data).

    This enforces partial observability: the Coordinator never sees raw tensors.
    """
    get_global_bus().submit_bid(bid)
    return {"status": "accepted", "unit_id": bid.unit_id}


@router.get(
    "/bus/bids",
    response_model=List[EngineBid],
    summary="Retrieve all current bids from the blackboard",
)
def bus_get_bids() -> List[EngineBid]:
    """Return all bids currently posted to the blackboard (Coordinator reads this)."""
    return get_global_bus().get_all_bids()


@router.post(
    "/bus/decision",
    summary="Post the Coordinator's maintenance decision",
)
def bus_post_decision(decision: MaintenanceDecision) -> dict:
    """Coordinator broadcasts the winning engine and its maintenance plan."""
    get_global_bus().post_decision(decision)
    return {"status": "posted", "winning_unit_id": decision.winning_unit_id}


@router.get(
    "/bus/decision",
    response_model=MaintenanceDecision,
    summary="Read the Coordinator's current decision",
)
def bus_get_decision() -> MaintenanceDecision:
    """Any agent can read the Coordinator's decision for the current cycle."""
    decision = get_global_bus().get_decision()
    if decision is None:
        raise HTTPException(
            status_code=404,
            detail="No decision posted yet for this cycle. Run /mas/run first.",
        )
    return decision


@router.get(
    "/bus/status",
    response_model=BusStatus,
    summary="Inspect the current blackboard bus state",
)
def bus_status() -> BusStatus:
    """Return how many bids are posted and whether a decision has been made."""
    return get_global_bus().status()


# ── MAS Simulation endpoint ───────────────────────────────────────────

class MASRunRequest(BaseModel):
    """Request body for POST /mas/run."""

    unit_ids: Optional[List[int]] = None
    """
    Engine unit IDs to include in the simulation.
    Defaults to the first 10 assets in the database.
    """

    cycle: int = 1
    """Operational cycle number (for logging and decision timestamping)."""

    n_workers: int = 4
    """Thread-pool size for parallel agent execution (1–16)."""

    use_llm: bool = False
    """
    If True and OPENAI_API_KEY is set, the Coordinator uses an LLM to
    generate the decision rationale. Otherwise uses rule-based logic.
    """


@router.post(
    "/run",
    summary="Run a complete MAS negotiation cycle",
)
def run_mas_simulation(request: MASRunRequest) -> dict:
    """
    Execute a full Multi-Agent System negotiation cycle:

    1. **Sense** — each EngineAgent reads its own local sensor history (DB)
    2. **Infer** — each agent runs local Mamba-SSM inference (edge intelligence)
    3. **Explain** — each agent computes SHAP urgency (only metadata crosses the bus)
    4. **Bid** — each agent composes a natural-language bid and posts to the blackboard
    5. **Negotiate** — CoordinatorAgent scores all bids using the priority formula
    6. **Decide** — Coordinator selects the winning engine and generates a maintenance plan

    Steps 1–4 run in parallel threads, simulating independent edge devices.

    Returns the winning engine and the Coordinator's full maintenance plan.
    """
    try:
        from sqlalchemy import select

        from src.data.database import Asset, get_session, init_db
        from src.mas.agent_fleet import build_fleet, run_fleet_cycle
        from src.mas.coordinator import CoordinatorAgent

        init_db()
        bus = get_global_bus()
        bus.reset(request.cycle)

        # Resolve unit_ids: default to first 10 assets in database
        unit_ids = request.unit_ids
        if not unit_ids:
            with get_session() as session:
                unit_ids = list(
                    session.execute(
                        select(Asset.unit_id).order_by(Asset.unit_id).limit(10)
                    )
                    .scalars()
                    .all()
                )

        if not unit_ids:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No assets found in database. "
                    "Run `python scripts/setup_data.py` first."
                ),
            )

        # Clamp worker count to available agents
        n_workers = max(1, min(request.n_workers, len(unit_ids), 16))

        # Build fleet of EngineAgents sharing one checkpoint
        fleet = build_fleet(unit_ids=unit_ids, bus=bus)

        # Run all agents concurrently — each accesses only its own data
        bid_results = run_fleet_cycle(
            fleet=fleet,
            current_cycle=request.cycle,
            n_workers=n_workers,
        )
        bids_submitted = sum(1 for b in bid_results.values() if b is not None)

        # Coordinator negotiates and broadcasts a decision
        coordinator = CoordinatorAgent(bus=bus, use_llm=request.use_llm)
        decision = coordinator.decide(cycle=request.cycle)

        if decision is None:
            return {
                "status": "no_eligible_bids",
                "cycle": request.cycle,
                "n_agents": len(unit_ids),
                "bids_submitted": bids_submitted,
                "message": (
                    "All engines have risk scores below the bid threshold. "
                    "No maintenance crew dispatch needed this cycle."
                ),
            }

        return {
            "status": "decision_made",
            "cycle": request.cycle,
            "n_agents": len(unit_ids),
            "bids_submitted": bids_submitted,
            "winning_unit_id": decision.winning_unit_id,
            "rationale": decision.rationale,
            "runner_up_ids": decision.runner_up_ids,
            "deferred_units": decision.deferred_units,
            "coordinator_plan": decision.coordinator_plan,
            "priority_scores": decision.priority_scores,
        }

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"MAS simulation error: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"MAS simulation failed: {exc}",
        )
