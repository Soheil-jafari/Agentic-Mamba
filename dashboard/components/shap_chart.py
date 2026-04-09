"""
SHAP feature importance chart component.

Renders horizontal bar charts of SHAP feature attributions.
"""

from __future__ import annotations

from typing import List

import plotly.graph_objects as go


def render_shap_bar_chart(top_features: List[dict]) -> go.Figure:
    """
    Render a horizontal bar chart of SHAP feature importance.

    Args:
        top_features: List of dicts with 'feature' and 'shap_importance' (or 'importance') keys.

    Returns:
        Plotly Figure.
    """
    if not top_features:
        fig = go.Figure()
        fig.add_annotation(text="No SHAP data available. Run agent first.", showarrow=False, font_size=14)
        return fig

    features = [f["feature"] for f in top_features]
    values = [f.get("shap_importance", f.get("importance", 0)) for f in top_features]
    colors = [
        f"rgba({int(255 * v / max(values))}, {int(80 + 100 * (1 - v / max(values)))}, 200, 0.85)"
        for v in values
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.5f}" for v in values],
            textposition="outside",
        )
    )

    fig.update_layout(
        title="SHAP Feature Importance (Mean |SHAP value|)",
        xaxis_title="Mean |SHAP value|",
        yaxis=dict(autorange="reversed"),
        height=max(300, len(features) * 35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=160, r=60),
    )
    return fig


def render_risk_gauge(risk_score: float, risk_level: str) -> go.Figure:
    """
    Render a gauge chart for the current risk score.

    Args:
        risk_score: Float in [0, 1].
        risk_level: String label.

    Returns:
        Plotly Figure.
    """
    color = (
        "#EF4444" if risk_score >= 0.8
        else "#F97316" if risk_score >= 0.6
        else "#EAB308" if risk_score >= 0.4
        else "#22C55E"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=risk_score,
            number={"suffix": "", "font": {"size": 36}},
            title={"text": f"Risk Score — {risk_level}", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 1], "tickformat": ".1f"},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 0.2], "color": "rgba(34, 197, 94, 0.2)"},
                    {"range": [0.2, 0.4], "color": "rgba(34, 197, 94, 0.1)"},
                    {"range": [0.4, 0.6], "color": "rgba(234, 179, 8, 0.2)"},
                    {"range": [0.6, 0.8], "color": "rgba(249, 115, 22, 0.2)"},
                    {"range": [0.8, 1.0], "color": "rgba(239, 68, 68, 0.2)"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 0.8,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=60, b=20))
    return fig
