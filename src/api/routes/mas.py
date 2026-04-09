"""
FastAPI routes for the MAS communication bus.

These endpoints expose the BlackboardBus over HTTP, enabling distributed
deployments where engine agents run on separate machines/containers.

Routes:
    POST /mas/bus/bid        — engine agent submits a bid
    GET  /mas/bus/bids       — read all current bids (coordinator only)
    POST /mas/bus/decision   — coordinator posts decision
    GET  /mas/bus/decision   — any agent reads the decision
    GET  /mas/bus/status     — bus health and state
    POST /mas/bus/reset      — start a new negotiation cycle
    POST /mas/negotiate      — trigger full negotiation cycle (convenience)
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from loguru import logger

from src.mas.communication_bus import (
    BlackboardBus,
    BusStatus,
    EngineBid,
    MaintenanceDecision,
    get_global_bus,
)

router = APIRouter(prefix="/mas", tags=["multi-agent"])


def _bus() -> BlackboardBus:
    return get_global_bus()


# ── Blackboard Bus Endpoints ──────────────────────────────────────────

@router.post("/bus/bid", response_model=dict)
async def submit_bid(bid: EngineBid) -> dict:
    """
    Engine agent submits its bid to the blackboard.

    Only bid metadata is accepted — raw sensor data is NOT part of the schema.
    This enforces partial observability at the protocol level.
    """
    _bus().submit_bid(bid)
    return {"status": "accepted", "unit_id": bid.unit_id}


@router.get("/bus/bids", response_model=List[EngineBid])
async def get_all_bids() -> List[EngineBid]:
    """
    Read all current bids from the blackboard.

    Intended for the Coordinator Agent. Each bid contains only metadata
    (RUL, risk score, argument) — no raw sensor data.
    """
    return _bus().get_all_bids()


@router.post("/bus/decision", response_model=dict)
async def post_decision(decision: MaintenanceDecision) -> dict:
    """Coordinator posts the final maintenance decision."""
    _bus().post_decision(decision)
    return {"status": "posted", "winning_unit_id": decision.winning_unit_id}


@router.get("/bus/decision", response_model=MaintenanceDecision)
async def get_decision() -> MaintenanceDecision:
    """Any agent reads the coordinator's decision for this cycle."""
    decision = _bus().get_decision()
    if decision is None:
        raise HTTPException(status_code=404, detail="No decision posted yet for this cycle.")
    return decision


@router.get("/bus/status", response_model=BusStatus)
async def get_bus_status() -> BusStatus:
    """Return current blackboard state."""
    return _bus().status()


@router.post("/bus/reset", response_model=dict)
async def reset_bus(cycle: int = Query(..., description="New cycle number")) -> dict:
    """Reset the blackboard for a new negotiation cycle."""
    _bus().reset(cycle)
    return {"status": "reset", "cycle": cycle}


# ── Convenience: Trigger Full Negotiation ─────────────────────────────

@router.post("/negotiate", response_model=Optional[MaintenanceDecision])
async def run_negotiation(cycle: int = Query(..., description="Current cycle")) -> Optional[MaintenanceDecision]:
    """
    Trigger the Coordinator Agent to run the full negotiation workflow.

    Reads all bids currently on the bus, scores them, and posts a decision.
    Requires at least one bid to be present.
    """
    from src.mas.coordinator import CoordinatorAgent

    bus = _bus()
    if bus.status().n_bids == 0:
        raise HTTPException(
            status_code=400,
            detail="No bids on the bus. Engine agents must submit bids first via POST /mas/bus/bid."
        )

    coordinator = CoordinatorAgent(bus=bus)
    decision = coordinator.decide(cycle=cycle)

    if decision is None:
        raise HTTPException(
            status_code=200,
            detail="No eligible bids above risk threshold. No decision needed."
        )
    return decision


# ── Full Fleet Simulation Endpoint ────────────────────────────────────

@router.post("/simulate", response_model=Optional[MaintenanceDecision])
async def simulate_fleet_cycle(
    unit_ids: List[int],
    cycle: int = Query(..., description="Current operational cycle"),
) -> Optional[MaintenanceDecision]:
    """
    Simulate a full fleet cycle in one API call:
    1. Reset the bus
    2. Run all engine agents (in-process)
    3. Run coordinator negotiation
    4. Return the decision

    Note: Requires model checkpoint and DB to be populated.
    This endpoint is primarily for demo/testing purposes.
    """
    from src.mas.agent_fleet import build_fleet, run_fleet_cycle
    from src.mas.coordinator import CoordinatorAgent
    from src.data.database import init_db

    init_db()
    bus = _bus()
    bus.reset(cycle)

    try:
        fleet = build_fleet(unit_ids=unit_ids, bus=bus)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    logger.info(f"Running fleet cycle {cycle} for units {unit_ids}")
    run_fleet_cycle(fleet, current_cycle=cycle)

    coordinator = CoordinatorAgent(bus=bus)
    decision = coordinator.decide(cycle=cycle)
    return decision
