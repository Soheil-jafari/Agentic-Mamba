"""
Risk time-series chart component.

Renders a Plotly line chart showing predicted RUL and risk score over cycles.
"""

from __future__ import annotations

from typing import List

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def render_risk_chart(prediction_history: List[dict]) -> go.Figure:
    """
    Render a dual-axis Plotly chart: RUL (left axis) and Risk Score (right axis).

    Args:
        prediction_history: List of dicts with keys: cycle, predicted_rul, risk_score.

    Returns:
        Plotly Figure object.
    """
    if not prediction_history:
        fig = go.Figure()
        fig.add_annotation(text="No prediction data available.", showarrow=False, font_size=16)
        return fig

    cycles = [p["cycle"] for p in prediction_history]
    ruls = [p["predicted_rul"] for p in prediction_history]
    risks = [p["risk_score"] for p in prediction_history]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # RUL line
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=ruls,
            name="Predicted RUL",
            mode="lines+markers",
            line=dict(color="#3B82F6", width=2),
            marker=dict(size=5),
        ),
        secondary_y=False,
    )

    # Risk score line
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=risks,
            name="Risk Score",
            mode="lines+markers",
            line=dict(color="#EF4444", width=2, dash="dot"),
            marker=dict(size=5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.08)",
        ),
        secondary_y=True,
    )

    # Risk threshold lines
    fig.add_hline(y=0.6, line=dict(color="orange", dash="dash", width=1), secondary_y=True, annotation_text="HIGH")
    fig.add_hline(y=0.8, line=dict(color="red", dash="dash", width=1), secondary_y=True, annotation_text="CRITICAL")

    fig.update_layout(
        title="Asset Risk Timeline",
        xaxis_title="Cycle",
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=400,
    )
    fig.update_yaxes(title_text="Predicted RUL (cycles)", secondary_y=False, gridcolor="rgba(128,128,128,0.2)")
    fig.update_yaxes(title_text="Risk Score [0-1]", range=[0, 1.05], secondary_y=True)

    return fig


def render_sensor_chart(sensor_history: List[dict], sensor_name: str) -> go.Figure:
    """
    Render a single sensor's reading over cycles.

    Args:
        sensor_history: List of dicts with 'cycle' and sensor value keys.
        sensor_name: Sensor key name.

    Returns:
        Plotly Figure.
    """
    cycles = [r.get("cycle", i) for i, r in enumerate(sensor_history)]
    values = [r.get("sensors", {}).get(sensor_name, r.get(sensor_name, 0)) for r in sensor_history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cycles,
            y=values,
            name=sensor_name,
            mode="lines",
            line=dict(color="#8B5CF6", width=2),
        )
    )
    fig.update_layout(
        title=f"Sensor: {sensor_name}",
        xaxis_title="Cycle",
        yaxis_title="Value",
        height=300,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
