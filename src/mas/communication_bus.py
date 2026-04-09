"""
Communication Bus — Shared Blackboard for Agent Message Passing.

Implements the Blackboard architectural pattern for MAS coordination:
  - Agents POST bids (only metadata, not raw sensor data → partial observability)
  - Coordinator READs all bids and POSTs the final decision
  - All agents can READ the decision

Two implementations:
  1. BlackboardBus  — in-process thread-safe store (used by demo scripts)
  2. HttpBus        — HTTP client that talks to the FastAPI /mas/bus endpoints
                      (used in distributed / Docker deployments)

Partial Observability Enforcement:
    Each EngineAgent only submits EngineBid (metadata).
    Coordinator never sees raw sensor tensors — only RUL, risk_score,
    cost_of_failure, shap_urgency, and the bid_argument string.
    This simulates Edge Intelligence: heavy ML runs at the edge (engine),
    only compact signals cross the network.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Dict, List, Optional

import httpx
from loguru import logger
from pydantic import BaseModel, Field


# ── Message Models ────────────────────────────────────────────────────

class EngineBid(BaseModel):
    """
    Compact bid submitted by each EngineAgent.

    Intentionally excludes raw sensor data to enforce partial observability.
    The Coordinator never sees what sensor_7 reads — only that shap_urgency
    is 0.87 and the engine argues it should be prioritised.
    """
    unit_id: int
    cycle: int
    predicted_rul: float
    risk_score: float
    risk_level: str
    cost_of_failure: float      # estimated $k cost if engine fails unplanned
    shap_urgency: float         # mean |SHAP| of top degrading feature [0-1]
    top_features: List[str]     # names only — NOT values
    bid_argument: str           # NL argument composed by the engine agent
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MaintenanceDecision(BaseModel):
    """Decision broadcast by the Coordinator after negotiation."""
    winning_unit_id: int
    cycle: int
    rationale: str                      # why this engine won
    priority_scores: Dict[int, float]   # score for every bidding engine
    runner_up_ids: List[int]            # next in queue if crew frees up
    coordinator_plan: str               # full NL maintenance plan
    deferred_units: List[int]           # engines deferred to next cycle
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BusStatus(BaseModel):
    """Current state of the blackboard."""
    cycle: int
    n_bids: int
    bidding_unit_ids: List[int]
    decision_posted: bool


# ── In-Process Blackboard ─────────────────────────────────────────────

class BlackboardBus:
    """
    Thread-safe in-memory blackboard bus.

    Used for single-process demos and tests. Each agent runs in its own
    thread and communicates through this shared object.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bids: Dict[int, EngineBid] = {}
        self._decision: Optional[MaintenanceDecision] = None
        self._cycle: int = 0

    def reset(self, cycle: int) -> None:
        """Clear all bids and decisions for a new negotiation cycle."""
        with self._lock:
            self._bids.clear()
            self._decision = None
            self._cycle = cycle
        logger.debug(f"Bus reset for cycle {cycle}")

    def submit_bid(self, bid: EngineBid) -> None:
        """Engine agent submits its bid to the blackboard."""
        with self._lock:
            self._bids[bid.unit_id] = bid
        logger.debug(f"Bid received from unit_id={bid.unit_id} | risk={bid.risk_score:.3f}")

    def get_all_bids(self) -> List[EngineBid]:
        """Coordinator reads all current bids (snapshot)."""
        with self._lock:
            return list(self._bids.values())

    def get_bid(self, unit_id: int) -> Optional[EngineBid]:
        """Read a single engine's bid."""
        with self._lock:
            return self._bids.get(unit_id)

    def post_decision(self, decision: MaintenanceDecision) -> None:
        """Coordinator broadcasts its decision."""
        with self._lock:
            self._decision = decision
        logger.info(f"Decision posted: unit {decision.winning_unit_id} wins cycle {decision.cycle}")

    def get_decision(self) -> Optional[MaintenanceDecision]:
        """Any agent reads the coordinator's decision."""
        with self._lock:
            return self._decision

    def status(self) -> BusStatus:
        with self._lock:
            return BusStatus(
                cycle=self._cycle,
                n_bids=len(self._bids),
                bidding_unit_ids=sorted(self._bids.keys()),
                decision_posted=self._decision is not None,
            )


# ── HTTP Bus (for distributed / FastAPI deployments) ─────────────────

class HttpBus:
    """
    HTTP-based bus client that talks to the FastAPI /mas/bus endpoints.

    Used when agents run as separate processes or Docker containers.
    Drop-in replacement for BlackboardBus — same interface.
    """

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self.base_url = base_url.rstrip("/")

    def reset(self, cycle: int) -> None:
        httpx.post(f"{self.base_url}/mas/bus/reset", params={"cycle": cycle}, timeout=10)

    def submit_bid(self, bid: EngineBid) -> None:
        httpx.post(f"{self.base_url}/mas/bus/bid", content=bid.model_dump_json(), timeout=10)

    def get_all_bids(self) -> List[EngineBid]:
        resp = httpx.get(f"{self.base_url}/mas/bus/bids", timeout=10)
        resp.raise_for_status()
        return [EngineBid(**b) for b in resp.json()]

    def post_decision(self, decision: MaintenanceDecision) -> None:
        httpx.post(
            f"{self.base_url}/mas/bus/decision",
            content=decision.model_dump_json(),
            timeout=10,
        )

    def get_decision(self) -> Optional[MaintenanceDecision]:
        resp = httpx.get(f"{self.base_url}/mas/bus/decision", timeout=10)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return MaintenanceDecision(**resp.json())

    def status(self) -> BusStatus:
        resp = httpx.get(f"{self.base_url}/mas/bus/status", timeout=10)
        resp.raise_for_status()
        return BusStatus(**resp.json())


# ── Singleton for in-process use ──────────────────────────────────────

_global_bus: Optional[BlackboardBus] = None


def get_global_bus() -> BlackboardBus:
    """Return the process-wide BlackboardBus singleton."""
    global _global_bus
    if _global_bus is None:
        _global_bus = BlackboardBus()
    return _global_bus
