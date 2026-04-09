"""
Maintenance Coordinator Agent.

The Coordinator is the sole decision-maker in the MAS. It:
  1. Reads all engine bids from the BlackboardBus (partial observability —
     it sees metadata only, no raw sensor tensors)
  2. Runs the priority scoring via the negotiation module
  3. Optionally calls an LLM to generate human-readable rationale
  4. Posts the MaintenanceDecision back to the bus

Multi-Agent Workflow (custom coordinator loop):

    ┌─────────────────────────────────────────────┐
    │           COORDINATOR WORKFLOW               │
    │                                              │
    │  Phase 1: COLLECT                            │
    │    Read all bids from blackboard             │
    │    Filter: only engines with risk > threshold│
    │                                              │
    │  Phase 2: SCORE                              │
    │    Apply weighted priority formula           │
    │    Build ranked queue                        │
    │                                              │
    │  Phase 3: NEGOTIATE (optional LLM)           │
    │    Pass summary to LLM for rationale         │
    │    LLM confirms or challenges the ranking    │
    │                                              │
    │  Phase 4: DECIDE                             │
    │    Select winner (top-ranked engine)         │
    │    Generate maintenance plan                 │
    │    Broadcast MaintenanceDecision             │
    └─────────────────────────────────────────────┘

Resource Constraint:
    Exactly 1 maintenance crew per cycle.
    All other bidding engines are deferred to the next cycle.
"""

from __future__ import annotations

import os
from typing import List, Optional

from loguru import logger

from src.mas.communication_bus import BlackboardBus, EngineBid, MaintenanceDecision
from src.mas.negotiation import (
    ScoredBid,
    build_negotiation_summary,
    rank_bids,
    rule_based_rationale,
)

# Minimum risk score to even enter the bidding process
BID_THRESHOLD = 0.15


class CoordinatorAgent:
    """
    Central Maintenance Coordinator.

    Reads bids from the BlackboardBus, runs the negotiation protocol,
    and broadcasts a single MaintenanceDecision per cycle.

    Args:
        bus: Shared BlackboardBus instance.
        use_llm: Whether to use the OpenAI LLM for rationale generation.
                 Falls back to rule_based_rationale if False or no key set.
        model_name: LLM model name (default: gpt-4o).
        temperature: LLM temperature.
    """

    def __init__(
        self,
        bus: BlackboardBus,
        use_llm: bool = True,
        model_name: str = "gpt-4o",
        temperature: float = 0.1,
    ) -> None:
        self.bus = bus
        self.use_llm = use_llm and bool(os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name
        self.temperature = temperature
        self._llm = None

        if self.use_llm:
            try:
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    api_key=os.getenv("OPENAI_API_KEY"),
                )
                logger.info(f"Coordinator LLM: {model_name}")
            except Exception as exc:
                logger.warning(f"LLM setup failed ({exc}), using rule-based rationale.")
                self.use_llm = False

    # ── Phase 1: Collect ──────────────────────────────────────────────

    def _collect_bids(self) -> List[EngineBid]:
        """
        Read all bids from the blackboard.
        Filter out engines with risk below BID_THRESHOLD.
        """
        all_bids = self.bus.get_all_bids()
        eligible = [b for b in all_bids if b.risk_score >= BID_THRESHOLD]

        logger.info(
            f"Coordinator collected {len(all_bids)} bids, "
            f"{len(eligible)} eligible (risk >= {BID_THRESHOLD})"
        )

        if len(all_bids) > len(eligible):
            skipped = [b.unit_id for b in all_bids if b.risk_score < BID_THRESHOLD]
            logger.info(f"  Skipped low-risk engines: {skipped}")

        return eligible

    # ── Phase 2: Score ────────────────────────────────────────────────

    def _score_and_rank(self, bids: List[EngineBid]) -> List[ScoredBid]:
        """Apply priority scoring and rank bids."""
        return rank_bids(bids)

    # ── Phase 3: Negotiate (LLM or rule-based) ────────────────────────

    def _generate_rationale(self, scored_bids: List[ScoredBid]) -> str:
        """
        Generate decision rationale.

        With LLM: passes the full negotiation summary and asks the LLM to
        confirm the ranking and produce a maintenance plan.

        Without LLM: uses rule_based_rationale (deterministic, fast).
        """
        summary = build_negotiation_summary(scored_bids)

        if not self.use_llm or self._llm is None:
            return rule_based_rationale(scored_bids)

        prompt = f"""You are a Maintenance Coordinator AI managing a fleet of turbofan engines.
You have just received maintenance bids from multiple engines competing for the single available maintenance crew.

{summary}

Your tasks:
1. Confirm whether the priority ranking is correct, or argue for a different order.
2. Provide a clear, concise rationale for your final decision (2-3 sentences).
3. Write a brief maintenance plan for the winning engine (3-5 bullet points).
4. State what monitoring actions should be taken for the deferred engines.

Be direct and technical. Output a structured plan."""

        try:
            from langchain_core.messages import HumanMessage
            response = self._llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as exc:
            logger.warning(f"LLM call failed ({exc}), falling back to rule-based.")
            return rule_based_rationale(scored_bids)

    # ── Phase 4: Decide and Broadcast ────────────────────────────────

    def decide(self, cycle: int) -> Optional[MaintenanceDecision]:
        """
        Run the full coordinator workflow for one cycle.

        Args:
            cycle: Current operational cycle number.

        Returns:
            MaintenanceDecision posted to the bus, or None if no eligible bids.
        """
        logger.info(f"Coordinator starting negotiation for cycle {cycle} …")

        # Phase 1: Collect
        eligible_bids = self._collect_bids()
        if not eligible_bids:
            logger.info("No eligible bids this cycle. No decision needed.")
            return None

        # Phase 2: Score
        scored_bids = self._score_and_rank(eligible_bids)
        winner = scored_bids[0]
        runner_ups = scored_bids[1:3]
        deferred = [s.bid.unit_id for s in scored_bids[1:]]

        # Phase 3: Negotiate / Generate rationale
        coordinator_plan = self._generate_rationale(scored_bids)

        # Phase 4: Decide
        priority_scores = {s.bid.unit_id: s.priority_score for s in scored_bids}
        decision = MaintenanceDecision(
            winning_unit_id=winner.bid.unit_id,
            cycle=cycle,
            rationale=(
                f"Engine {winner.bid.unit_id} wins with priority score "
                f"{winner.priority_score:.4f} "
                f"(RUL={winner.bid.predicted_rul:.1f}, "
                f"risk={winner.bid.risk_score:.3f}, "
                f"level={winner.bid.risk_level})."
            ),
            priority_scores=priority_scores,
            runner_up_ids=[s.bid.unit_id for s in runner_ups],
            coordinator_plan=coordinator_plan,
            deferred_units=deferred,
        )

        self.bus.post_decision(decision)
        logger.success(
            f"Decision: Engine {winner.bid.unit_id} selected | "
            f"Deferred: {deferred}"
        )
        return decision
