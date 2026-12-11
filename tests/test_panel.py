"""Panel mode (Paso 8): theme, served font, Brasa ramp and the layout helpers."""

from __future__ import annotations

import tomllib
from itertools import pairwise
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fieldsignal.viz import BRASA, BRASA_TEXT_SWITCH, PANEL, brasa_scale, brasa_text

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _at(fraction: float) -> tuple[float, float, float]:
    """Color at `fraction` of the scale, interpolated in sRGB as Plotly does."""
    steps = [_rgb(c) for c in BRASA]
    i = min(int(fraction * (len(steps) - 1)), len(steps) - 2)
    f = fraction * (len(steps) - 1) - i
    return tuple(a + (b - a) * f for a, b in zip(steps[i], steps[i + 1], strict=True))  # type: ignore[return-value]


def test_theme_matches_panel_tokens() -> None:
    theme = CONFIG["theme"]
    assert theme["backgroundColor"] == PANEL["canvas"]
    assert theme["secondaryBackgroundColor"] == PANEL["panel"]
    assert theme["sidebar"]["backgroundColor"] == PANEL["sidebar"]
    assert theme["font"] == theme["headingFont"] == "Fira Sans Extra Condensed"


def test_font_is_served_by_the_app() -> None:
    assert CONFIG["server"]["enableStaticServing"] is True
    faces = CONFIG["theme"]["fontFaces"]
    assert sorted(f["weight"] for f in faces) == [400, 500, 600, 700]
    for face in faces:
        assert face["url"].startswith("app/static/")
        assert (ROOT / "app" / face["url"].removeprefix("app/")).is_file()
    assert (ROOT / "app" / "static" / "OFL.txt").is_file()


def test_brasa_gets_darker_and_labels_stay_readable() -> None:
    lum = [_luminance(_rgb(c)) for c in BRASA]
    assert all(b < a for a, b in pairwise(lum))
    for k in range(101):
        cell = _at(k / 100)
        assert _contrast(cell, _rgb(brasa_text(k / 100))) >= 4.5, k
    assert brasa_text(BRASA_TEXT_SWITCH) == "#000000"
    scale = brasa_scale()
    assert scale[0] == [0.0, BRASA[0]] and scale[-1] == [1.0, BRASA[-1]]


def _layout_demo() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    from fieldsignal import ui

    ui.page_style()
    ui.sidebar("Demo", "Para qué sirve.", [("Primera", "primera")], "**Datos.** Nota.")
    ui.hero("Demo", "¿Qué responde?", [("1.234", "cifra de ejemplo")])
    with ui.card("demo"):
        ui.section_head(1, "Primera", "primera", "Conclusión con " + ui.b("12 %") + ".")
        side, main = ui.columns()
        with side, ui.side_panel("demo", ["Una viñeta."], "Texto completo."):
            st.slider("Valor", 0, 10, 5, key="v")
        with main:
            fig = go.Figure(go.Bar(x=[1, 2], y=[st.session_state["v"], 1], name="barras"))
            fig.update_layout(title="Título <b>del</b> gráfico", height=500)
            ui.plot(fig, "Subtítulo", height=320)
    with ui.note("aviso"):
        st.markdown("**Aviso.** Texto.")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_layout_helpers_render() -> None:
    at = AppTest.from_function(_layout_demo).run(timeout=30)
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "pm-hero" in html and 'id="primera"' in html and "<b>12 %</b>" in html
    assert '<p class="pm-chart-title">Título del gráfico</p>' in html
    spec = at.get("plotly_chart")[0].proto.spec
    assert "Título" not in spec and '"height":320' in spec.replace(" ", "")
    at.slider(key="v").set_value(8).run(timeout=30)
    assert not at.exception
