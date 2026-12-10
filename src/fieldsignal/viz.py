"""Palette D "Petrol & Copper" (light mode) and a Plotly theme helper."""

from __future__ import annotations

from collections.abc import Iterable

import plotly.graph_objects as go

PALETTE: dict[str, str] = {
    "bg": "#F2F5F4",
    "surface": "#FFFFFF",
    "surface_alt": "#DCE5E2",
    "text": "#102A2B",
    "text_muted": "#46595A",
    "accent": "#A4521B",
    "secondary": "#0E5A5C",
    "emphasis": "#0E4A4C",
    "on_emphasis": "#F2F5F4",
    "emphasis_accent": "#F2A46B",
}
CHART: list[str] = ["#A4521B", "#0E5A5C", "#8A6A12", "#5B4E7A", "#758482"]
CONTEXT_GRAY: str = CHART[4]
FONT: str = '"Fira Sans Extra Condensed", "Roboto Condensed", "Arial Narrow", sans-serif'


def apply_theme(fig: go.Figure) -> go.Figure:
    """Apply palette, font and a light grid to a Plotly figure."""
    fig.update_layout(
        font={"family": FONT, "color": PALETTE["text"], "size": 16},
        colorway=CHART,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        margin={"l": 48, "r": 16, "t": 56, "b": 40},
    )
    axis = {"gridcolor": PALETTE["surface_alt"], "linecolor": PALETTE["text_muted"]}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def highlight_colors(keys: Iterable[str], highlight: str) -> dict[str, str]:
    """Map the highlighted key to the accent and every other key to context gray."""
    return {k: PALETTE["accent"] if k == highlight else CONTEXT_GRAY for k in keys}
