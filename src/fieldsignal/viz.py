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


# Panel mode for the apps (Paso 8). The Streamlit side lives in .streamlit/config.toml; these
# values are repeated for the charts and for the layout helpers in ui.py.
PANEL: dict[str, str] = {
    "canvas": "#E6ECEA",
    "card": "#FFFFFF",
    "panel": "#F3F6F5",
    "border": "#C9D5D2",
    "sidebar": "#0E3B3D",
    "sidebar_raised": "#174B4D",
    "on_sidebar": "#E8F0EE",
    "on_sidebar_muted": "#CFE0DD",
}
# "Brasa" heat ramp, low -> high, for magnitudes where more is worse (risk, consumption, excess).
# OKLab lightness falls from 0.96 to 0.30 and stays monotonic under simulated protanopia,
# deuteranopia and tritanopia; low values fade into the white card.
BRASA: list[str] = [
    "#FDF2DD",
    "#FAD9A6",
    "#FBB86D",
    "#F69445",
    "#E37035",
    "#C15136",
    "#9B3640",
    "#712448",
    "#461943",
]
# Cell labels: black up to this fraction of the scale, white above; both keep >= 4.5:1.
BRASA_TEXT_SWITCH: float = 0.62
# Simple charts hide Plotly's toolbar (it covers titles on phones); maps and scatters keep zoom.
PLOTLY_CONFIG: dict[str, object] = {"displaylogo": False, "displayModeBar": False}
PLOTLY_CONFIG_ZOOM: dict[str, object] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
}


def brasa_scale() -> list[list[float | str]]:
    """BRASA as an evenly spaced Plotly colorscale."""
    last = len(BRASA) - 1
    return [[i / last, color] for i, color in enumerate(BRASA)]


def brasa_text(fraction: float) -> str:
    """Label ink for a cell at `fraction` (0 to 1) of the Brasa scale."""
    return "#FFFFFF" if fraction > BRASA_TEXT_SWITCH else "#000000"
