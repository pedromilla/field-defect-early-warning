"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest (versioned data/app)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def _text(at: AppTest) -> str:
    return " ".join(md.value for md in at.markdown)


def test_app_renders_every_section_with_the_disclaimer(at: AppTest) -> None:
    assert not at.exception
    text = _text(at)
    assert '<div class="pm-hero"><h1>FieldSignal</h1>' in text
    titles = [
        "Qué revisar este mes",
        "Buscar un vehículo",
        "Mapa de modos de falla (por parecido del texto)",
        "¿Con cuánta anticipación?",
        "Resultados contra los métodos habituales",
        "¿Cómo se aplicaría en Chile y Latinoamérica?",
    ]
    positions = [
        text.index(f'<span class="pm-n">{i}</span><h2>{t}</h2>') for i, t in enumerate(titles, 1)
    ]
    assert positions == sorted(positions)
    assert "no afirma defectos de ninguna marca" in text
    labels = [e.label for e in at.expander]
    assert labels[0].startswith("Guía rápida") and "Cómo leer y usar este gráfico" not in labels
    assert text.count("**Cómo leerlo**") == 5


def test_hero_figures_come_from_the_metrics(at: AppTest) -> None:
    hero = next(md.value for md in at.markdown if md.value.startswith('<div class="pm-hero"'))
    nbsp = "\u00a0"  # fmt.pct keeps the number and its % together
    assert f"<b>12,8{nbsp}%</b>" in hero and f"7,8{nbsp}%" in hero and "<b>68 recalls</b>" in hero


def test_results_capacity_changes_the_conclusion(at: AppTest) -> None:
    at.radio(key="k_results").set_value(10).run()
    assert not at.exception
    expected = "Revisando 10 combinaciones al mes, el modelo acierta en <b>15,8\u00a0%</b>"
    assert expected in _text(at)


def test_capacity_slider_sets_the_number_of_rows(at: AppTest) -> None:
    at.slider(key="k").set_value(10).run()
    assert not at.exception
    assert at.dataframe[0].value.shape[0] == 10


def test_search_follows_the_selected_cell(at: AppTest) -> None:
    make = at.selectbox(key="make").options[-1]
    at.selectbox(key="make").set_value(make).run()
    assert not at.exception
    assert "quejas desde 2017" in _text(at)


def test_lead_chart_switches_method(at: AppTest) -> None:
    at.selectbox(key="method").set_value("zscore").run()
    assert not at.exception
    assert "este método detectó" in _text(at)
