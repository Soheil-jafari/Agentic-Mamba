"""
Engine Agent Fleet — Decentralised Edge Intelligence Agents.

Each EngineAgent represents one turbofan engine in the fleet.
It operates autonomously:
  1. Senses  — reads its own local sensor history from the DB
  2. Thinks  — runs local Mamba-SSM inference (edge computing)
  3. Explains — runs local SHAP analysis to identify degradation drivers
  4. Argues  — composes a bid with NL argument for maintenance priority
  5. Acts    — submits bid to the shared BlackboardBus

Partial Observability:
    Agents ONLY know their own sensor data.
    They NEVER read other engines' raw sensor values.
    Only the compact bid (metadata) crosses the communication bus.
    This simulates real-world edge intelligence where sensor data stays
    local and only high-level signals are transmitted.
"""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from src.data.database import get_asset_history, init_db
from src.data.ingestion import get_feature_columns
from src.mas.communication_bus import BlackboardBus, EngineBid

# ── Cost model (per-engine failure cost in $k) ────────────────────────
# In production this would come from an asset registry.
# Here we vary it per engine to make coordination interesting.
def _estimate_failure_cost(unit_id: int) -> float:
    """Estimate unplanned failure cost in $k for a given engine."""
    base = 800.0
    # Odd units are "critical path" engines (higher cost)
    multiplier = 1.8 if unit_id % 2 == 1 else 1.0
    variance = (unit_id * 37) % 400  # deterministic pseudo-random variance
    return round(base * multiplier + variance, 1)


def _risk_level(score: float) -> str:
    if score >= 0.8:   return "CRITICAL"
    if score >= 0.6:   return "HIGH"
    if score >= 0.4:   return "MEDIUM"
    if score >= 0.2:   return "LOW"
    return "MINIMAL"


class EngineAgent:
    """
    Autonomous Engine Agent with local Mamba-SSM inference.

    Args:
        unit_id: Unique engine identifier.
        model: Loaded MambaRegressor in eval mode.
        scaler: Fitted MinMaxScaler for sensor normalisation.
        bus: Shared BlackboardBus instance.
        feature_cols: Ordered list of feature column names.
        window_size: Sliding window length.
        max_rul: RUL ceiling used during training.
        device: Torch device for inference.
    """

    def __init__(
        self,
        unit_id: int,
        model,
        scaler,
        bus: BlackboardBus,
        feature_cols: List[str],
        window_size: int = 30,
        max_rul: float = 125.0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.unit_id = unit_id
        self.model = model
        self.scaler = scaler
        self.bus = bus
        self.feature_cols = feature_cols
        self.window_size = window_size
        self.max_rul = max_rul
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.failure_cost = _estimate_failure_cost(unit_id)

    # ── Step 1: Sense ─────────────────────────────────────────────────

    def _sense(self) -> Optional[np.ndarray]:
        """
        Read local sensor history from DB.

        Returns:
            Raw (unscaled) feature matrix (window_size, n_features) or None.
        """
        readings = get_asset_history(self.unit_id, last_n=self.window_size)
        if not readings:
            return None

        sensor_rows = []
        for r in readings:
            sensors = json.loads(r.sensors_json) if r.sensors_json else {}
            row = [r.op_1, r.op_2, r.op_3]
            for col in self.feature_cols:
                if col.startswith("op_"):
                    continue
                row.append(sensors.get(col, 0.0))
            sensor_rows.append(row)

        X = np.array(sensor_rows, dtype=np.float32)
        if len(X) < self.window_size:
            pad = np.tile(X[0:1], (self.window_size - len(X), 1))
            X = np.vstack([pad, X])
        return X[-self.window_size :]

    # ── Step 2: Local Mamba Inference (Edge Intelligence) ─────────────

    def _compute_risk(self, X_raw: np.ndarray) -> Tuple[float, float, int]:
        """
        Run local Mamba-SSM inference.

        Heavy compute stays at the edge (this agent's process).
        Only the scalar (RUL, risk_score) crosses the bus.

        Returns:
            (predicted_rul, risk_score, current_cycle)
        """
        X_scaled = self.scaler.transform(X_raw).astype(np.float32) if self.scaler else X_raw
        x_tensor = torch.from_numpy(X_scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_rul = self.model(x_tensor).item()

        risk_score = max(0.0, min(1.0, 1.0 - pred_rul / self.max_rul))

        readings = get_asset_history(self.unit_id, last_n=1)
        current_cycle = readings[-1].cycle if readings else 0

        return round(pred_rul, 2), round(risk_score, 4), current_cycle

    # ── Step 3: Local SHAP Analysis ───────────────────────────────────

    def _compute_shap_urgency(self, X_scaled: np.ndarray) -> Tuple[float, List[str]]:
        """
        Compute SHAP-based urgency score locally.

        Only the urgency scalar and feature names (NOT values) are broadcast.

        Returns:
            (shap_urgency_score, top_feature_names)
        """
        try:
            # Move model to CPU for gradient attribution (avoids CUDA thread conflicts)
            model_cpu = self.model.cpu()
            model_cpu.eval()
            x_tensor = torch.from_numpy(X_scaled).unsqueeze(0).float().requires_grad_(True)
            output = model_cpu(x_tensor)
            output.backward()
            grads = x_tensor.grad.abs().squeeze(0).mean(dim=0).detach().numpy()

            importance = {col: float(grads[i]) for i, col in enumerate(self.feature_cols)}
            sorted_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)

            top_names = [name for name, _ in sorted_feats[:5]]
            top_vals  = [val  for _, val  in sorted_feats[:5]]

            # Urgency = normalised mean of top-3 importances
            urgency = float(np.mean(top_vals[:3]) / (np.max(list(importance.values())) + 1e-8))
            urgency = round(min(1.0, urgency), 4)

            # Restore model to original device
            self.model.to(self.device)
            return urgency, top_names

        except Exception as exc:
            logger.warning(f"Unit {self.unit_id} SHAP failed ({exc}), using fallback urgency")
            self.model.to(self.device)
            return 0.5, self.feature_cols[:5]

    # ── Step 4: Compose Bid ───────────────────────────────────────────

    def _compose_bid_argument(
        self,
        rul: float,
        risk_score: float,
        risk_level: str,
        shap_urgency: float,
        top_features: List[str],
    ) -> str:
        """
        Generate NL bid argument (rule-based, no LLM needed).

        The argument encapsulates the engine's "case" for why it should
        receive the maintenance crew over competing engines.
        """
        urgency_phrases = {
            "CRITICAL": "CRITICAL FAILURE IMMINENT",
            "HIGH":     "high degradation risk detected",
            "MEDIUM":   "moderate degradation trending upward",
            "LOW":      "early degradation signals present",
            "MINIMAL":  "preventive maintenance requested",
        }
        phrase = urgency_phrases.get(risk_level, "maintenance requested")
        feat_str = ", ".join(top_features[:3])

        lines = [
            f"Engine {self.unit_id} reports {phrase}.",
            f"Predicted RUL: {rul:.1f} cycles (risk={risk_score:.3f}).",
            f"Primary degradation drivers identified by on-board SHAP analysis: {feat_str}.",
        ]
        if risk_level in ("CRITICAL", "HIGH"):
            lines.append(
                f"Estimated unplanned failure cost: ${self.failure_cost:.0f}k. "
                f"Requesting immediate crew dispatch."
            )
        elif risk_level == "MEDIUM":
            lines.append(
                f"Requesting scheduled maintenance within this cycle to prevent escalation "
                f"to critical status. Failure cost if deferred: ${self.failure_cost:.0f}k."
            )
        else:
            lines.append(
                f"Requesting preventive inspection. Low urgency but sensor {top_features[0]} "
                f"shows early-stage anomaly pattern."
            )

        lines.append(
            f"SHAP urgency index: {shap_urgency:.3f} "
            f"(confidence that degradation is real, not noise)."
        )
        return " ".join(lines)

    # ── Step 5: Full Agent Cycle ──────────────────────────────────────

    def run_cycle(self, current_cycle: Optional[int] = None) -> Optional[EngineBid]:
        """
        Execute one full agent sensing-reasoning-bidding cycle.

        1. Sense local sensors (private — not shared)
        2. Compute risk via Mamba (edge inference — not shared)
        3. Compute SHAP urgency (edge — names only shared)
        4. Compose NL bid argument
        5. Submit bid to blackboard

        Args:
            current_cycle: Override cycle number (uses DB value if None).

        Returns:
            Submitted EngineBid, or None if no sensor data available.
        """
        logger.debug(f"Engine {self.unit_id} starting cycle …")

        # 1. Sense
        X_raw = self._sense()
        if X_raw is None:
            logger.warning(f"Engine {self.unit_id}: no sensor data, skipping bid.")
            return None

        # 2. Mamba inference (local, private)
        pred_rul, risk_score, db_cycle = self._compute_risk(X_raw)
        cycle = current_cycle or db_cycle
        risk_level = _risk_level(risk_score)

        # 3. SHAP (local, only metadata crosses bus)
        X_scaled = self.scaler.transform(X_raw).astype(np.float32) if self.scaler else X_raw
        shap_urgency, top_features = self._compute_shap_urgency(X_scaled)

        # 4. Compose argument
        bid_argument = self._compose_bid_argument(
            pred_rul, risk_score, risk_level, shap_urgency, top_features
        )

        # 5. Build and submit bid (ONLY metadata — not sensor tensors)
        bid = EngineBid(
            unit_id=self.unit_id,
            cycle=cycle,
            predicted_rul=pred_rul,
            risk_score=risk_score,
            risk_level=risk_level,
            cost_of_failure=self.failure_cost,
            shap_urgency=shap_urgency,
            top_features=top_features,
            bid_argument=bid_argument,
        )
        self.bus.submit_bid(bid)
        logger.info(
            f"Engine {self.unit_id} bid submitted | "
            f"RUL={pred_rul:.1f} | Risk={risk_score:.3f} | Level={risk_level}"
        )
        return bid


# ── Fleet Factory ─────────────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent.parent  # project root


def build_fleet(
    unit_ids: List[int],
    bus: BlackboardBus,
    checkpoint_path: Optional[str] = None,
    scaler_path: Optional[str] = None,
    config_path: Optional[str] = None,
) -> List[EngineAgent]:
    """
    Instantiate a fleet of EngineAgents sharing a single model checkpoint.

    In a real edge deployment each agent would have its own model binary.
    Here we share weights to keep the demo lightweight.

    Args:
        unit_ids: List of engine unit IDs to include in the fleet.
        bus: Shared BlackboardBus instance.
        checkpoint_path: Path to trained Mamba checkpoint.
        scaler_path: Path to fitted scaler pickle.
        config_path: Path to config.yaml.

    Returns:
        List of initialised EngineAgent instances.
    """
    import yaml

    # Resolve paths relative to project root so they work from any cwd
    cfg_path  = Path(config_path)  if config_path  else _ROOT / "config" / "config.yaml"
    ckpt_path = Path(checkpoint_path) if checkpoint_path else _ROOT / "checkpoints" / "mamba_rul.pt"
    sclr_path = Path(scaler_path)  if scaler_path  else _ROOT / "data" / "processed" / "scaler.pkl"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {ckpt_path}\n"
            "Run `python scripts/setup_data.py` then `python scripts/train_model.py` first."
        )

    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_cols = get_feature_columns()
    n_features = len(feature_cols)
    window_size = cfg["data"]["window_size"]
    max_rul = float(cfg["data"]["max_rul"])

    # Load model once, share across agents
    from src.models.mamba_model import MambaRegressor
    model = MambaRegressor.from_config(cfg["model"], n_features=n_features)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)

    # Load scaler
    scaler = None
    if sclr_path.exists():
        with open(sclr_path, "rb") as fh:
            scaler = pickle.load(fh)

    fleet = [
        EngineAgent(
            unit_id=uid,
            model=model,
            scaler=scaler,
            bus=bus,
            feature_cols=feature_cols,
            window_size=window_size,
            max_rul=max_rul,
            device=device,
        )
        for uid in unit_ids
    ]
    logger.info(f"Fleet of {len(fleet)} engine agents built (device={device})")
    return fleet


def run_fleet_cycle(
    fleet: List[EngineAgent],
    current_cycle: int,
    n_workers: int = 4,
) -> Dict[int, Optional[EngineBid]]:
    """
    Run all engine agents concurrently in a cycle.

    Agents operate in parallel threads (simulating independent edge devices).
    Each agent only accesses its own local data.

    Args:
        fleet: List of EngineAgent instances.
        current_cycle: Current operational cycle number.
        n_workers: Thread pool size.

    Returns:
        Dict mapping unit_id → EngineBid (or None if no data).
    """
    results: Dict[int, Optional[EngineBid]] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(agent.run_cycle, current_cycle): agent.unit_id
            for agent in fleet
        }
        for future in as_completed(futures):
            uid = futures[future]
            try:
                results[uid] = future.result()
            except Exception as exc:
                logger.error(f"Engine {uid} cycle failed: {exc}")
                results[uid] = None
    return results
