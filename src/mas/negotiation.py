"""
Negotiation Protocol — Bid Scoring and Priority Queue.

Implements the weighted priority scoring function that the Coordinator uses
to rank competing engine bids when multiple agents request the single
maintenance crew simultaneously.

Priority Score Formula:
    P(bid) = w_risk  * risk_score
           + w_rul   * (1 - predicted_rul / MAX_RUL)   # inverse RUL
           + w_cost  * normalised_cost_of_failure
           + w_shap  * shap_urgency

Weights are configurable and reflect the operational policy:
  - risk_score    : 0.35  (model confidence that failure is imminent)
  - inverse_rul   : 0.30  (time pressure — lower RUL = higher urgency)
  - cost_factor   : 0.20  (business impact of unplanned failure)
  - shap_urgency  : 0.15  (explainability-grounded certainty of degradation)

The formula is intentionally transparent so the Coordinator LLM can
reference it in its rationale and humans can audit the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from loguru import logger

from src.mas.communication_bus import EngineBid, MaintenanceDecision

# ── Scoring weights (sum to 1.0) ──────────────────────────────────────
WEIGHTS = {
    "risk_score":   0.35,
    "inverse_rul":  0.30,
    "cost_factor":  0.20,
    "shap_urgency": 0.15,
}

MAX_RUL = 125.0


@dataclass
class ScoredBid:
    bid: EngineBid
    priority_score: float
    score_breakdown: Dict[str, float] = field(default_factory=dict)

    def __lt__(self, other: "ScoredBid") -> bool:
        return self.priority_score > other.priority_score  # higher = more urgent


def _normalise_costs(bids: List[EngineBid]) -> Dict[int, float]:
    """Min-max normalise cost_of_failure across all bids to [0, 1]."""
    costs = [b.cost_of_failure for b in bids]
    min_c, max_c = min(costs), max(costs)
    if max_c == min_c:
        return {b.unit_id: 0.5 for b in bids}
    return {b.unit_id: (b.cost_of_failure - min_c) / (max_c - min_c) for b in bids}


def score_bid(bid: EngineBid, normalised_cost: float) -> ScoredBid:
    """
    Compute the priority score for a single bid.

    Args:
        bid: Engine's submitted bid.
        normalised_cost: Cost of failure normalised across all bids.

    Returns:
        ScoredBid with total score and per-component breakdown.
    """
    inverse_rul = max(0.0, min(1.0, 1.0 - bid.predicted_rul / MAX_RUL))

    breakdown = {
        "risk_score":   WEIGHTS["risk_score"]   * bid.risk_score,
        "inverse_rul":  WEIGHTS["inverse_rul"]  * inverse_rul,
        "cost_factor":  WEIGHTS["cost_factor"]  * normalised_cost,
        "shap_urgency": WEIGHTS["shap_urgency"] * bid.shap_urgency,
    }
    total = sum(breakdown.values())
    return ScoredBid(bid=bid, priority_score=round(total, 6), score_breakdown=breakdown)


def rank_bids(bids: List[EngineBid]) -> List[ScoredBid]:
    """
    Score and rank all bids from highest to lowest priority.

    Args:
        bids: All bids collected from the blackboard in this cycle.

    Returns:
        List of ScoredBid sorted by priority_score descending.
    """
    if not bids:
        return []

    norm_costs = _normalise_costs(bids)
    scored = [score_bid(b, norm_costs[b.unit_id]) for b in bids]
    scored.sort(key=lambda s: s.priority_score, reverse=True)

    logger.info("=== Bid Rankings ===")
    for rank, s in enumerate(scored, 1):
        logger.info(
            f"  #{rank} Unit {s.bid.unit_id:3d} | "
            f"P={s.priority_score:.4f} | "
            f"RUL={s.bid.predicted_rul:.1f} | "
            f"Risk={s.bid.risk_score:.3f} | "
            f"Cost=${s.bid.cost_of_failure:.0f}k | "
            f"SHAP={s.bid.shap_urgency:.3f}"
        )
    return scored


def build_negotiation_summary(scored_bids: List[ScoredBid]) -> str:
    """
    Build a plain-text summary of the negotiation for the Coordinator LLM.

    This is passed as context so the LLM can reason about the ranking
    and generate a human-readable rationale.
    """
    lines = [
        "=== MAINTENANCE NEGOTIATION SUMMARY ===",
        f"Total bidding engines: {len(scored_bids)}",
        f"Available crews this cycle: 1",
        "",
        "RANKED BIDS (highest priority first):",
    ]
    for rank, s in enumerate(scored_bids, 1):
        b = s.bid
        lines.append(
            f"\n  [{rank}] Engine {b.unit_id} | Priority Score: {s.priority_score:.4f}"
        )
        lines.append(f"      RUL: {b.predicted_rul:.1f} cycles | Risk: {b.risk_score:.3f} ({b.risk_level})")
        lines.append(f"      Est. failure cost: ${b.cost_of_failure:.0f}k")
        lines.append(f"      SHAP urgency: {b.shap_urgency:.3f} | Key sensors: {', '.join(b.top_features[:3])}")
        lines.append(f"      Engine argues: \"{b.bid_argument}\"")
        lines.append(
            f"      Score breakdown: risk={s.score_breakdown['risk_score']:.3f} | "
            f"rul={s.score_breakdown['inverse_rul']:.3f} | "
            f"cost={s.score_breakdown['cost_factor']:.3f} | "
            f"shap={s.score_breakdown['shap_urgency']:.3f}"
        )

    winner = scored_bids[0].bid
    deferred = [s.bid.unit_id for s in scored_bids[1:]]
    lines.append(f"\nWINNER: Engine {winner.unit_id} (score={scored_bids[0].priority_score:.4f})")
    lines.append(f"DEFERRED to next cycle: {deferred}")
    return "\n".join(lines)


def rule_based_rationale(scored_bids: List[ScoredBid]) -> str:
    """
    Generate a rule-based decision rationale without an LLM.
    Used as fallback when OPENAI_API_KEY is not set.
    """
    winner = scored_bids[0]
    w = winner.bid
    others = scored_bids[1:]

    reasons = []
    dominant_component = max(winner.score_breakdown, key=winner.score_breakdown.get)
    component_labels = {
        "risk_score": f"critically high risk score ({w.risk_score:.3f})",
        "inverse_rul": f"low remaining useful life ({w.predicted_rul:.1f} cycles)",
        "cost_factor": f"high failure cost (${w.cost_of_failure:.0f}k)",
        "shap_urgency": f"strong SHAP-confirmed degradation (urgency={w.shap_urgency:.3f})",
    }
    reasons.append(f"Primary driver: {component_labels[dominant_component]}.")
    if others:
        gap = winner.priority_score - others[0].priority_score
        reasons.append(
            f"Engine {w.unit_id} leads Engine {others[0].bid.unit_id} by "
            f"{gap:.4f} priority points."
        )
    if w.risk_level in ("CRITICAL", "HIGH"):
        reasons.append(
            f"Risk level {w.risk_level} triggers immediate crew dispatch protocol."
        )

    deferred_str = ", ".join(str(s.bid.unit_id) for s in others)
    plan = (
        f"DECISION: Dispatch maintenance crew to Engine {w.unit_id} this cycle.\n\n"
        f"Justification: {' '.join(reasons)}\n\n"
        f"Deferred engines ({deferred_str}) are queued in priority order "
        f"and will be re-evaluated next cycle with updated sensor readings.\n\n"
        f"Monitoring: Engines {deferred_str} should increase sensor reporting "
        f"frequency to every cycle until serviced."
    )
    return plan
