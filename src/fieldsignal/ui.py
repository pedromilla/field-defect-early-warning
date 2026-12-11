"""Streamlit layout helpers for the panel mode (Paso 8): page style, hero, sections, side panel.

Each section is a white card: a numbered title with its conclusion in one sentence, then a side
panel (controls, three "how to read" bullets, the full text on demand) next to the chart. Chart
titles live in the page, so they wrap on narrow screens instead of being cut off by Plotly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from html import escape

import plotly.graph_objects as go
import streamlit as st

from fieldsignal.viz import PALETTE, PANEL, PLOTLY_CONFIG, PLOTLY_CONFIG_ZOOM

CSS = f"""
.block-container {{ padding-top: 2.2rem; max-width: 1320px; }}
[class*="st-key-card-"] {{
  background: {PANEL["card"]}; border: 1px solid {PANEL["border"]}; border-radius: 12px;
  padding: 1.1rem 1.3rem 1.2rem; box-shadow: 0 1px 2px rgba(16, 42, 43, 0.06);
}}
[class*="st-key-side-"] {{
  background: {PANEL["panel"]}; border-radius: 10px; padding: 0.9rem 1rem;
}}
.pm-hero {{
  background: {PANEL["sidebar"]}; color: {PANEL["on_sidebar"]}; border-radius: 14px;
  padding: 1.4rem 1.6rem;
}}
.pm-hero h1 {{ color: {PANEL["on_sidebar"]}; font-size: 2.1rem; margin: 0 0 0.2rem; padding: 0; }}
.pm-hero p {{ color: {PANEL["on_sidebar_muted"]}; margin: 0 0 1rem; font-size: 1.1rem; }}
.pm-kpis {{ display: flex; gap: 0.8rem; flex-wrap: wrap; }}
.pm-kpi {{
  background: {PANEL["sidebar_raised"]}; border-radius: 10px; padding: 0.6rem 0.9rem;
  min-width: 11rem; flex: 1;
}}
.pm-kpi b {{
  display: block; font-size: 1.8rem; line-height: 1.1; color: {PALETTE["emphasis_accent"]};
}}
.pm-kpi span {{ color: {PANEL["on_sidebar"]}; font-size: 0.95rem; }}
.pm-sec {{ display: flex; align-items: baseline; gap: 0.6rem; margin: 0 0 0.2rem; }}
.pm-sec .pm-n {{
  background: {PALETTE["accent"]}; color: #FFFFFF; border-radius: 999px; padding: 0 0.6rem;
  font-weight: 700; font-size: 1rem;
}}
.pm-sec h2 {{ margin: 0; padding: 0; font-size: 1.6rem; }}
.pm-insight {{ font-size: 1.12rem; margin: 0.2rem 0 0.8rem; }}
.pm-chart-title {{ font-weight: 600; font-size: 1.12rem; margin: 0.1rem 0 0; }}
.pm-chart-sub {{ color: {PALETTE["text_muted"]}; margin: 0 0 0.2rem; }}
[class*="st-key-card-"] table {{ display: block; overflow-x: auto; }}
[class*="st-key-note-"] {{
  background: {PANEL["panel"]}; border-left: 4px solid {PALETTE["accent"]}; border-radius: 8px;
  padding: 0.5rem 0.9rem;
}}
"""


def page_style() -> None:
    """Inject the panel-mode CSS once per run."""
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def b(text: str) -> str:
    """Bold, escaped text for the HTML snippets below (insights, KPIs)."""
    return f"<b>{escape(text)}</b>"


def hero(title: str, question: str, kpis: Iterable[tuple[str, str]]) -> None:
    """Dark band at the top: app name, the question it answers and up to three result figures."""
    cards = "".join(
        f'<div class="pm-kpi"><b>{escape(value)}</b><span>{escape(label)}</span></div>'
        for value, label in kpis
    )
    st.markdown(
        f'<div class="pm-hero"><h1>{escape(title)}</h1><p>{escape(question)}</p>'
        f'<div class="pm-kpis">{cards}</div></div>',
        unsafe_allow_html=True,
    )


@contextmanager
def card(key: str) -> Iterator[None]:
    """A white section card (styled through the container's st-key-card-* class)."""
    with st.container(key=f"card-{key}"):
        yield


def section_head(number: int, title: str, anchor: str, insight: str = "") -> None:
    """Numbered section title plus its conclusion; `insight` is HTML built with b() or escape."""
    html = (
        f'<div class="pm-sec" id="{escape(anchor)}"><span class="pm-n">{number}</span>'
        f"<h2>{escape(title)}</h2></div>"
    )
    if insight:
        html += f'<p class="pm-insight">{insight}</p>'
    st.markdown(html, unsafe_allow_html=True)


def columns() -> tuple:
    """Side panel (30 %) and chart (70 %); on phones Streamlit stacks them in this order."""
    return st.columns([3, 7], gap="medium")


@contextmanager
def side_panel(key: str, bullets: Iterable[str], detail: str) -> Iterator[None]:
    """Controls first (the body of the with block), then how to read it and the full text."""
    with st.container(key=f"side-{key}"):
        yield
        st.markdown("**Cómo leerlo**\n" + "\n".join(f"- {line}" for line in bullets))
        with st.popover("Más detalle", width="stretch"):
            st.markdown(detail)


def chart_title(title: str, sub: str = "") -> None:
    """Chart title and subtitle as page text (they wrap; Plotly titles get cut on phones)."""
    html = f'<p class="pm-chart-title">{escape(title)}</p>' if title else ""
    if sub:
        html += f'<p class="pm-chart-sub">{escape(sub)}</p>'
    st.markdown(html, unsafe_allow_html=True)


def plot(
    fig: go.Figure,
    sub: str = "",
    *,
    height: int | None = None,
    zoom: bool = False,
    key: str | None = None,
    **selection: object,
) -> object:
    """Full-width Plotly chart in the app style; returns what st.plotly_chart returns.

    The figure's own title (kept for the static report and the PNG figures) moves into the page
    as chart_title(), so it wraps instead of being cut on phones; the legend goes on top, where
    it cannot collide with the x-axis title. `zoom` keeps the toolbar (maps, scatters);
    `selection` passes on_select and selection_mode to st.plotly_chart.
    """
    title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fig.layout.title.text or "")).strip()
    if title or sub:
        chart_title(title, sub)
    # 14 px keeps axis titles and tick labels inside a phone-wide chart.
    fig.update_layout(title=None, margin={"t": 16, "l": 8, "r": 8}, font={"size": 14})
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    if fig.layout.showlegend is not False:
        fig.update_layout(
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "xanchor": "left"}
        )
    if height:
        fig.update_layout(height=height)
    config = PLOTLY_CONFIG_ZOOM if zoom else PLOTLY_CONFIG
    if selection:
        config = {"displaylogo": False}  # selecting needs the lasso and box buttons
    return st.plotly_chart(fig, width="stretch", theme=None, config=config, key=key, **selection)


@contextmanager
def note(key: str) -> Iterator[None]:
    """A slim note with a copper edge (data notices), styled through st-key-note-*."""
    with st.container(key=f"note-{key}"):
        yield


def sidebar(name: str, tagline: str, sections: Iterable[tuple[str, str]], note: str) -> None:
    """Sidebar: app name, what it does, links to each section and a note on the data."""
    with st.sidebar:
        st.markdown(f"## {name}")
        st.caption(tagline)
        items = "\n".join(
            f"{i}. [{title}](#{anchor})" for i, (title, anchor) in enumerate(sections, 1)
        )
        st.markdown("**En esta app**\n\n" + items)
        st.divider()
        st.markdown(note)
