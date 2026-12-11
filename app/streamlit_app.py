"""FieldSignal: early warning of field defects from NHTSA complaints (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.

Layout (panel mode, docs/evaluacion-ux.md of the portfolio): a hero band with the result, then
one card per section with its conclusion first, the controls and reading tips on the left and
the chart on the right.
"""

from __future__ import annotations

import importlib
import json
from html import escape
from pathlib import Path

import polars as pl
import streamlit as st

from fieldsignal import charts, fmt, guide, ui, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, guide, ui):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
CELL = ["make", "model", "model_year", "system"]
REPO = "https://github.com/pedromilla/field-defect-early-warning"
SECTIONS = [
    ("Qué revisar este mes", "revisar"),
    ("Buscar un vehículo", "buscar"),
    ("Mapa de modos de falla", "modos"),
    ("¿Con cuánta anticipación?", "anticipacion"),
    ("Resultados contra los métodos habituales", "resultados"),
    ("En Chile y Latinoamérica", "chile"),
]

st.set_page_config(page_title="FieldSignal", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    """The precomputed tables and metrics."""
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def best_baseline(ev: dict, k: int) -> str:
    """The usual method (volume or z-score) with the higher precision at capacity k."""
    return max(("volume3", "zscore"), key=lambda x: ev["methods"][x][f"k{k}"]["precision"])


def hero(m: dict) -> None:
    b = m["backtest"]
    ev, k = b["evaluation"], b["config"]["headline_k"]
    model = ev["methods"]["probability"][f"k{k}"]
    base = ev["methods"][best_baseline(ev, k)][f"k{k}"]
    ui.hero(
        "FieldSignal",
        "Qué combinaciones de marca, modelo, año y sistema revisar primero cada mes, a partir de "
        "las quejas de los conductores, para anticipar defectos en campo.",
        [
            (
                pct(model["precision"]),
                f"de las {k} revisadas al mes tuvieron recall en 6 meses, frente a "
                f"{pct(base['precision'])} del mejor método habitual",
            ),
            (
                f"{num(model['detected'])} recalls",
                f"señalados a tiempo, con {num(model['median_lead_months'])} meses de "
                "anticipación (mediana)",
            ),
            (
                f"{num(model['precision'] / ev['prevalence'])} veces",
                f"más acierto que elegir al azar ({pct(ev['prevalence'], decimals=2)})",
            ),
        ],
    )
    st.caption(f"Prueba con datos reales de NHTSA, {b['test_first']} a {b['test_last']}.")


def quick_guide(m: dict) -> None:
    with ui.note("aviso"):
        st.markdown(guide.DISCLAIMER)
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla"):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_topk(d: dict) -> None:
    m = d["metrics"]
    with ui.card("topk"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("topk", guide.TIPS["topk"], guide.TOPK):
            k = st.slider(
                "Capacidad de revisión (combinaciones por mes)", 5, 50, 25, step=5, key="k"
            )
            top = d["topk"].head(k)
            table = top.select(
                pl.col("rank").alias("puesto"),
                pl.col("make").alias("marca"),
                pl.col("model").alias("modelo"),
                pl.col("model_year").alias("año"),
                pl.col("system").alias("sistema"),
                (pl.col("probability") * 100).round(1).alias("probabilidad (%)"),
                (pl.col("severity") * 100).round(1).alias("severidad (%)"),
                pl.col("drivers")
                .map_elements(charts.drivers_es, return_dtype=pl.String)
                .alias("qué pesó"),
            )
            st.download_button(
                "Descargar la lista (CSV)",
                table.write_csv().encode(),
                "fieldsignal_prioridades.csv",
                "text/csv",
                width="stretch",
            )
        with head.container():
            ui.section_head(
                1,
                "Qué revisar este mes",
                "revisar",
                f"{ui.b(num(k))} combinaciones priorizadas para {m['last_month']}; probabilidad "
                f"media de recall en 6 meses {ui.b(pct(top['probability'].mean()))}.",
            )
        with main:
            tab_table, tab_map = st.tabs(["Lista priorizada", "Mapa de calor"])
            with tab_table:
                st.dataframe(table, hide_index=True, width="stretch")
            with tab_map:
                rows = top.head(15).with_columns(
                    label=pl.concat_str(
                        "make", pl.lit(" "), "model", pl.lit(" "),
                        pl.col("model_year").cast(pl.String), pl.lit(" · "), "system",
                    )
                )  # fmt: skip
                series = d["series"].join(rows.select(*CELL, "label"), on=CELL)
                ui.plot(
                    charts.heatmap_figure(series, rows["label"].to_list()),
                    "Las 15 primeras de la lista, mes a mes; en desviaciones estándar.",
                )


def section_search(d: dict) -> None:
    cells = d["cells"]
    with ui.card("search"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("search", guide.TIPS["series"], guide.SERIES):
            make = st.selectbox("Marca", sorted(cells["make"].unique().to_list()), key="make")
            sub = cells.filter(pl.col("make") == make)
            model = st.selectbox("Modelo", sorted(sub["model"].unique().to_list()), key="model")
            sub = sub.filter(pl.col("model") == model)
            year = st.selectbox(
                "Año modelo", sorted(sub["model_year"].unique().to_list()), key="year"
            )
            sub = sub.filter(pl.col("model_year") == year)
            system = st.selectbox("Sistema", sorted(sub["system"].unique().to_list()), key="system")
        cell = sub.filter(pl.col("system") == system).row(0, named=True)
        series = d["series"].filter(
            (pl.col("make") == make)
            & (pl.col("model") == model)
            & (pl.col("model_year") == year)
            & (pl.col("system") == system)
        )
        parts = [f"{ui.b(num(cell['complaints']))} quejas desde 2017"]
        if cell["first_alarm"] is not None:
            parts.append(f"primera alerta en {str(cell['first_alarm'])[:7]}")
        if cell["recall_month"] is not None:
            grave = " (grave)" if cell["recall_severe"] else ""
            parts.append(
                f"recall {escape(cell['campaign_number'])}{grave} en "
                f"{str(cell['recall_month'])[:7]}"
            )
        if cell["probability"] is not None:
            parts.append(
                f"probabilidad de recall en 6 meses {ui.b(pct(cell['probability']))}, severidad "
                f"{pct(cell['severity'])}"
            )
        if cell["pattern"] is not None:
            parts.append(
                f"millas a la falla: {charts.PATTERN_LABEL[cell['pattern']]}, "
                f"β = {num(cell['beta'], decimals=2)} con {num(cell['weibull_n'])} quejas"
            )
        if cell["failure_modes"] is not None:
            parts.append(f"modos de falla más frecuentes: {escape(cell['failure_modes'])}")
        with head.container():
            # Insight HTML: data strings are escaped above, figures go through ui.b().
            ui.section_head(2, "Buscar un vehículo", "buscar", "; ".join(parts) + ".")
        with main:
            ui.plot(
                charts.series_figure(series, cell["recall_month"], cell["campaign_number"]),
                f"{make} {model} {year} · {system}",
                height=420,
            )


def section_map(d: dict) -> None:
    points = d["failure_map"]
    modes = d["topics"].filter(pl.col("failure_mode")).sort("sample_size", descending=True)
    labels = modes["label"].to_list()
    m = d["metrics"]["topics"]
    with ui.card("modes"):
        ui.section_head(
            3,
            "Mapa de modos de falla (por parecido del texto)",
            "modos",
            f"{ui.b(num(m['failure_modes']))} modos de falla encontrados en una muestra de "
            f"{num(m['sample'])} quejas; el mapa muestra {num(points.height)}. Un clasificador "
            f"asigna un modo de falla a {ui.b(pct(m['assigned_share']))} de las "
            f"{num(m['complaints'])} quejas.",
        )
        side, main = ui.columns()
        with side, ui.side_panel("modes", guide.TIPS["map"], guide.MAP):
            chosen = st.multiselect(
                "Modos de falla resaltados", labels, default=labels[:8], key="modes"
            )
        with main:
            ui.plot(
                charts.map_figure(points, chosen or None, compact=True),
                "No es un mapa geográfico: cada punto es una queja y la cercanía indica textos "
                "parecidos. Los nombres son las palabras más típicas de cada grupo (en inglés).",
                zoom=True,
            )


def section_leads(d: dict) -> None:
    k = d["metrics"]["backtest"]["config"]["headline_k"]
    ev = d["metrics"]["backtest"]["evaluation"]
    leads = d["leads"]
    methods = [m for m in ("probability", "zscore", "volume3", "cusum") if m in leads["method"]]
    with ui.card("leads"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("leads", guide.TIPS["leads"], guide.LEADS.format(k=k)):
            method = st.selectbox(
                "Método", methods, format_func=lambda x: charts.METHOD_LABEL[x], key="method"
            )
            n = st.slider("Recalls a mostrar (los más recientes)", 5, 30, 10, 5, key="n_leads")
        rows = leads.filter(pl.col("method") == method)
        with head.container():
            ui.section_head(
                4,
                "¿Con cuánta anticipación?",
                "anticipacion",
                f"Con {k} combinaciones revisadas al mes, este método detectó "
                f"{ui.b(num(rows.height))} de {num(ev['recalls_evaluated'])} recalls en los 12 "
                "meses previos; anticipación mediana "
                f"{ui.b(num(rows['lead'].median() if rows.height else 0) + ' meses')}.",
            )
        with main:
            ui.plot(charts.dumbbell_figure(rows, n=n), f"Los {num(n)} recalls más recientes.")


def section_results(d: dict) -> None:
    m = d["metrics"]
    b = m["backtest"]
    ev = b["evaluation"]
    with ui.card("results"):
        head = st.empty()
        side, main = ui.columns()
        with (
            side,
            ui.side_panel(
                "results", guide.TIPS["results"], guide.RESULTS + "\n\n" + guide.results_text(m)
            ),
        ):
            k = st.radio(
                "Capacidad de revisión (al mes)",
                b["config"]["ks"],
                index=b["config"]["ks"].index(b["config"]["headline_k"]),
                horizontal=True,
                key="k_results",
            )
        model = ev["methods"]["probability"][f"k{k}"]["precision"]
        base = best_baseline(ev, k)
        with head.container():
            ui.section_head(
                5,
                "Resultados contra los métodos habituales",
                "resultados",
                f"Revisando {num(k)} combinaciones al mes, el modelo acierta en "
                f"{ui.b(pct(model))}, frente a {pct(ev['methods'][base][f'k{k}']['precision'])} "
                f"del mejor método habitual ({charts.METHOD_LABEL[base].split(': ')[-1]}) y "
                f"{pct(ev['prevalence'], decimals=2)} al azar.",
            )
        with main:
            ui.plot(charts.precision_figure(ev, k), "Más larga es mejor.")


def section_chile() -> None:
    with ui.card("chile"):
        ui.section_head(6, "¿Cómo se aplicaría en Chile y Latinoamérica?", "chile")
        st.markdown(guide.CHILE)


def main() -> None:
    d = load()
    ui.page_style()
    ui.sidebar(
        "FieldSignal",
        "Alerta temprana de defectos en campo a partir de quejas.",
        SECTIONS,
        "**Datos.** Quejas y recalls de NHTSA (EE. UU., dominio público). Una queja no prueba un "
        "defecto: la app no afirma defectos de ninguna marca.\n\n"
        f"[Código]({REPO}) · [Portafolio](https://pedromilla.github.io)",
    )
    hero(d["metrics"])
    quick_guide(d["metrics"])
    section_topk(d)
    section_search(d)
    section_map(d)
    section_leads(d)
    section_results(d)
    section_chile()
    st.caption(
        "Datos: quejas y recalls de NHTSA ODI (U.S. DOT), dominio público, hasta "
        f"{d['metrics']['last_month']}. Embeddings: all-MiniLM-L6-v2 (Apache 2.0). Código: "
        "licencia MIT. La app lee resultados precalculados y no entrena modelos."
    )


main()
