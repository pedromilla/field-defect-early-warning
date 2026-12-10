"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest (versioned data/app)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def test_app_renders_every_section_with_the_disclaimer(at: AppTest) -> None:
    assert not at.exception
    assert len(at.title) == 1
    assert [h.value for h in at.header] == [
        "1. Qué revisar este mes",
        "2. Buscar un vehículo",
        "3. Mapa de modos de falla (por parecido del texto)",
        "4. ¿Con cuánta anticipación?",
        "5. Resultados contra los métodos habituales",
        "6. ¿Cómo se aplicaría en Chile y Latinoamérica?",
    ]
    assert "no afirma defectos de ninguna marca" in at.warning[0].value
    labels = [e.label for e in at.expander]
    assert (
        labels[0].startswith("Guía rápida") and labels.count("Cómo leer y usar este gráfico") == 5
    )


def test_capacity_slider_sets_the_number_of_rows(at: AppTest) -> None:
    at.slider(key="k").set_value(10).run()
    assert not at.exception
    assert at.dataframe[0].value.shape[0] == 10


def test_search_follows_the_selected_cell(at: AppTest) -> None:
    make = at.selectbox(key="make").options[-1]
    at.selectbox(key="make").set_value(make).run()
    assert not at.exception
    assert any(
        md.value.startswith("**Resumen:**") and "quejas desde 2017" in md.value
        for md in at.markdown
    )


def test_lead_chart_switches_method(at: AppTest) -> None:
    at.selectbox(key="method").set_value("zscore").run()
    assert not at.exception
    assert any("este método detectó" in md.value for md in at.markdown)
