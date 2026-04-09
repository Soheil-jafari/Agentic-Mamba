"""
Intervention plan display component.

Renders the LangChain agent's natural-language maintenance plan
in a styled Streamlit panel.
"""

from __future__ import annotations

import streamlit as st


def render_intervention_panel(plan_text: str, unit_id: int, risk_level: str) -> None:
    """
    Display the intervention plan with styled containers.

    Args:
        plan_text: Markdown-formatted maintenance plan.
        unit_id: Asset identifier for context.
        risk_level: Current risk level string.
    """
    COLOR_MAP = {
        "CRITICAL": "#EF4444",
        "HIGH": "#F97316",
        "MEDIUM": "#EAB308",
        "LOW": "#22C55E",
        "MINIMAL": "#6B7280",
    }
    color = COLOR_MAP.get(risk_level, "#6B7280")

    st.markdown(
        f"""
        <div style="
            border-left: 5px solid {color};
            background: rgba(0,0,0,0.02);
            padding: 12px 20px;
            border-radius: 4px;
            margin-bottom: 12px;
        ">
            <h4 style="color:{color}; margin:0;">
                🔧 Intervention Plan — Asset {unit_id} [{risk_level}]
            </h4>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not plan_text or plan_text.strip() == "":
        st.info("No intervention plan generated yet. Click 'Run Agent' to generate one.")
        return

    st.markdown(plan_text)

    with st.expander("📋 Copy Raw Plan"):
        st.code(plan_text, language="markdown")


def render_no_plan_prompt() -> None:
    """Placeholder when no plan has been generated yet."""
    st.info(
        "No intervention plan generated yet.\n\n"
        "Click **▶ Run Full Agent Assessment** in the sidebar to generate "
        "a complete risk assessment and maintenance plan for the selected asset.",
        icon="ℹ️",
    )
