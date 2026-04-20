"""
Agentic-Mamba Streamlit Dashboard.

Provides an interactive UI for:
  - Selecting an asset and viewing its sensor history
  - Running the Mamba model for real-time RUL / risk prediction
  - Triggering the LangChain agent for a full intervention plan
  - Visualising SHAP feature importance
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import requests
import streamlit as st

from dashboard.components.intervention_panel import render_intervention_panel, render_no_plan_prompt
from dashboard.components.risk_chart import render_risk_chart, render_sensor_chart
from dashboard.components.shap_chart import render_risk_gauge, render_shap_bar_chart

# ── Config ────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
st.set_page_config(
    page_title="Agentic-Mamba | Risk Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────

def api_get(endpoint: str, **params) -> dict | None:
    try:
        r = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API error ({endpoint}): {exc}")
        return None


def api_post(endpoint: str, payload: dict, timeout: int = 120) -> dict | None:
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API error ({endpoint}): {exc}")
        return None


# ── Sidebar ───────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.shields.io/badge/Agentic--Mamba-v1.0-blue?style=for-the-badge", use_container_width=True)
    st.title("⚙️ Agentic-Mamba")
    st.caption("Autonomous Risk & Intervention Engine")
    st.divider()

    # Asset selection
    st.subheader("🏭 Asset Selection")
    assets_data = api_get("/assets")
    if assets_data and assets_data.get("assets"):
        asset_options = {f"Engine-{a['unit_id']:03d}": a["unit_id"] for a in assets_data["assets"]}
        selected_name = st.selectbox("Select Asset", list(asset_options.keys()))
        unit_id = asset_options[selected_name]
    else:
        unit_id = st.number_input("Unit ID (manual)", min_value=1, value=1, step=1)
        selected_name = f"Engine-{unit_id:03d}"

    st.divider()

    # Quick prediction
    st.subheader("⚡ Quick Prediction")
    if st.button("▶ Run Mamba Inference", use_container_width=True, type="primary"):
        with st.spinner("Running Mamba model …"):
            pred = api_post("/predict", {"unit_id": unit_id, "window_size": 30})
            if pred:
                st.session_state["last_prediction"] = pred
                st.success(f"RUL: {pred['predicted_rul']:.1f} | Risk: {pred['risk_score']:.3f}")

    # Full agent assessment
    st.subheader("🤖 Agent Assessment")
    openai_key = st.text_input(
        "OpenAI API Key (optional)",
        type="password",
        placeholder="sk-... (leave blank for local mode)",
        help="If provided, uses GPT-4o for LLM-orchestrated reasoning. Leave blank to run fully locally.",
    )
    st.caption("Works without API key — runs local tools only.")
    if st.button("▶ Run Full Agent Assessment", use_container_width=True):
        with st.spinner("Running agent pipeline … (may take 15–60s)"):
            payload = {"unit_id": unit_id}
            if openai_key.strip():
                payload["openai_api_key"] = openai_key.strip()
            agent_result = api_post("/agent/intervene", payload, timeout=120)
            if agent_result:
                st.session_state["agent_result"] = agent_result
                st.success("Agent assessment complete!")

    st.divider()
    st.caption(f"API: {API_BASE}")


# ── Main Content ──────────────────────────────────────────────────────

st.title("⚙️ Agentic-Mamba — Autonomous Risk Dashboard")
st.caption(f"Monitoring: **{selected_name}** (unit_id={unit_id})")

# ── Row 1: KPI metrics ────────────────────────────────────────────────
pred = st.session_state.get("last_prediction", {})
col1, col2, col3, col4 = st.columns(4)

with col1:
    rul_val = pred.get("predicted_rul", "—")
    st.metric("Predicted RUL", f"{rul_val:.1f} cycles" if isinstance(rul_val, float) else rul_val)
with col2:
    risk_val = pred.get("risk_score", "—")
    st.metric("Risk Score", f"{risk_val:.3f}" if isinstance(risk_val, float) else risk_val)
with col3:
    risk_level = pred.get("risk_level", "—")
    st.metric("Risk Level", risk_level)
with col4:
    cycle = pred.get("current_cycle", "—")
    st.metric("Current Cycle", cycle)

st.divider()

# ── Row 2: Risk gauge + SHAP chart ───────────────────────────────────
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("🎯 Risk Gauge")
    if pred:
        gauge_fig = render_risk_gauge(pred.get("risk_score", 0), pred.get("risk_level", "UNKNOWN"))
        st.plotly_chart(gauge_fig, use_container_width=True)
    else:
        st.info("Run Mamba inference to see the risk gauge.")

with col_right:
    st.subheader("🔍 SHAP Feature Importance")
    agent_result = st.session_state.get("agent_result", {})
    shap_features = []
    if agent_result:
        # Try to extract SHAP features from intermediate steps
        for step in agent_result.get("intermediate_steps", []):
            step_str = str(step)
            if "top_features" in step_str:
                try:
                    start = step_str.find('"top_features"')
                    # Quick extraction — in production, parse properly
                    import re
                    match = re.search(r'"top_features":\s*(\[.*?\])', step_str, re.DOTALL)
                    if match:
                        shap_features = json.loads(match.group(1))
                        break
                except Exception:
                    pass

    if shap_features:
        shap_fig = render_shap_bar_chart(shap_features)
        st.plotly_chart(shap_fig, use_container_width=True)
    else:
        st.info("Run the full agent assessment to see SHAP feature importance.")

st.divider()

# ── Row 3: Risk timeline ──────────────────────────────────────────────
st.subheader("📈 Risk & RUL Timeline")
history_data = api_get(f"/assets/{unit_id}/history", last_n=100)
if history_data and history_data.get("risk_predictions"):
    timeline_fig = render_risk_chart(history_data["risk_predictions"])
    st.plotly_chart(timeline_fig, use_container_width=True)
else:
    st.info(
        "No prediction history yet. Run the Mamba inference multiple times "
        "across cycles to build the timeline."
    )

st.divider()

# ── Row 4: Intervention Plan ──────────────────────────────────────────
st.subheader("🔧 Intervention Plan")
if agent_result and agent_result.get("plan"):
    render_intervention_panel(
        plan_text=agent_result["plan"],
        unit_id=unit_id,
        risk_level=pred.get("risk_level", "UNKNOWN"),
    )
else:
    render_no_plan_prompt()

st.divider()

# ── Row 5: Raw sensor history table ───────────────────────────────────
with st.expander("📊 Raw Sensor History"):
    if history_data and history_data.get("sensor_readings"):
        import pandas as pd
        rows = history_data["sensor_readings"]
        df = pd.DataFrame([
            {
                "cycle": r["cycle"],
                "op_1": r.get("op_1"),
                "op_2": r.get("op_2"),
                "op_3": r.get("op_3"),
                **r.get("sensors", {}),
            }
            for r in rows
        ])
        st.dataframe(df, use_container_width=True, height=300)

        # Sensor selector for detail chart
        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
        if sensor_cols:
            selected_sensor = st.selectbox("Plot sensor", sensor_cols)
            sensor_fig = render_sensor_chart(rows, selected_sensor)
            st.plotly_chart(sensor_fig, use_container_width=True)
    else:
        st.info("No sensor readings available for this asset.")
