"""FieldSignal: early warning of field defects from NHTSA complaints (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import polars as pl
import streamlit as st

from fieldsignal import charts, fmt, guide, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, guide):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
CELL = ["make", "model", "model_year", "system"]
PLOTLY_CONFIG = {"displaylogo": False}

st.set_page_config(page_title="FieldSignal", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    """The precomputed tables and metrics."""
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def how_to_read(text: str) -> None:
    with st.expander("Cómo leer y usar este gráfico"):
        st.markdown(text)


def quick_guide(m: dict) -> None:
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla", expanded=True):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_topk(d: dict) -> None:
    st.header("1. Qué revisar este mes")
    how_to_read(guide.TOPK)
    m = d["metrics"]
    k = st.slider("Capacidad de revisión (combinaciones por mes)", 5, 50, 25, step=5, key="k")
    top = d["topk"].head(k)
    table = top.select(
        pl.col("rank").alias("puesto"),
        pl.col("make").alias("marca"),
        pl.col("model").alias("modelo"),
        pl.col("model_year").alias("año"),
        pl.col("system").alias("sistema"),
        (pl.col("probability") * 100).round(1).alias("probabilidad (%)"),
        (pl.col("severity") * 100).round(1).alias("severidad (%)"),
        pl.col("drivers").map_elements(charts.drivers_es, return_dtype=pl.String).alias("qué pesó"),
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        f"**Resumen:** {num(k)} combinaciones priorizadas para {m['last_month']}; probabilidad "
        f"media de recall en 6 meses {pct(top['probability'].mean())}."
    )
    st.download_button(
        "Descargar la lista (CSV)",
        table.write_csv().encode(),
        "fieldsignal_prioridades.csv",
        "text/csv",
    )
    rows = top.head(15).with_columns(
        label=pl.concat_str(
            "make", pl.lit(" "), "model", pl.lit(" "), pl.col("model_year").cast(pl.String),
            pl.lit(" · "), "system",
        )
    )  # fmt: skip
    series = d["series"].join(rows.select(*CELL, "label"), on=CELL)
    st.plotly_chart(
        charts.heatmap_figure(series, rows["label"].to_list()),
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
    )


def section_search(d: dict) -> None:
    st.header("2. Buscar un vehículo")
    how_to_read(guide.SERIES)
    cells = d["cells"]
    c1, c2, c3, c4 = st.columns(4)
    make = c1.selectbox("Marca", sorted(cells["make"].unique().to_list()), key="make")
    sub = cells.filter(pl.col("make") == make)
    model = c2.selectbox("Modelo", sorted(sub["model"].unique().to_list()), key="model")
    sub = sub.filter(pl.col("model") == model)
    year = c3.selectbox("Año modelo", sorted(sub["model_year"].unique().to_list()), key="year")
    sub = sub.filter(pl.col("model_year") == year)
    system = c4.selectbox("Sistema", sorted(sub["system"].unique().to_list()), key="system")
    cell = sub.filter(pl.col("system") == system).row(0, named=True)
    series = d["series"].filter(
        (pl.col("make") == make)
        & (pl.col("model") == model)
        & (pl.col("model_year") == year)
        & (pl.col("system") == system)
    )
    st.plotly_chart(
        charts.series_figure(series, cell["recall_month"], cell["campaign_number"]),
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
    )
    parts = [f"{num(cell['complaints'])} quejas desde 2017"]
    if cell["first_alarm"] is not None:
        parts.append(f"primera alerta en {str(cell['first_alarm'])[:7]}")
    if cell["recall_month"] is not None:
        grave = " (grave)" if cell["recall_severe"] else ""
        parts.append(f"recall {cell['campaign_number']}{grave} en {str(cell['recall_month'])[:7]}")
    if cell["probability"] is not None:
        parts.append(
            f"probabilidad de recall en 6 meses {pct(cell['probability'])}, severidad "
            f"{pct(cell['severity'])}"
        )
    if cell["pattern"] is not None:
        parts.append(
            f"millas a la falla: {charts.PATTERN_LABEL[cell['pattern']]}, "
            f"β = {num(cell['beta'], decimals=2)} con {num(cell['weibull_n'])} quejas"
        )
    if cell["failure_modes"] is not None:
        parts.append(f"modos de falla más frecuentes: {cell['failure_modes']}")
    st.markdown("**Resumen:** " + "; ".join(parts) + ".")


def section_map(d: dict) -> None:
    st.header("3. Mapa de modos de falla (por parecido del texto)")
    how_to_read(guide.MAP)
    points = d["failure_map"]
    modes = d["topics"].filter(pl.col("failure_mode")).sort("sample_size", descending=True)
    labels = modes["label"].to_list()
    chosen = st.multiselect("Modos de falla resaltados", labels, default=labels[:8], key="modes")
    st.plotly_chart(
        charts.map_figure(points, chosen or None),
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
    )
    m = d["metrics"]["topics"]
    st.markdown(
        f"**Resumen:** {num(m['failure_modes'])} modos de falla encontrados en una muestra de "
        f"{num(m['sample'])} quejas; el mapa muestra {num(points.height)}. Un clasificador asigna "
        f"un modo de falla a {pct(m['assigned_share'])} de las {num(m['complaints'])} quejas."
    )


def section_leads(d: dict) -> None:
    st.header("4. ¿Con cuánta anticipación?")
    k = d["metrics"]["backtest"]["config"]["headline_k"]
    how_to_read(guide.LEADS.format(k=k))
    leads = d["leads"]
    methods = [m for m in ("probability", "zscore", "volume3", "cusum") if m in leads["method"]]
    method = st.selectbox(
        "Método", methods, format_func=lambda x: charts.METHOD_LABEL[x], key="method"
    )
    rows = leads.filter(pl.col("method") == method)
    st.plotly_chart(charts.dumbbell_figure(rows), width="stretch", theme=None, config=PLOTLY_CONFIG)
    ev = d["metrics"]["backtest"]["evaluation"]
    st.markdown(
        f"**Resumen:** con {k} combinaciones revisadas al mes, este método detectó "
        f"{num(rows.height)} de {num(ev['recalls_evaluated'])} recalls en los 12 meses previos; "
        f"anticipación mediana {num(rows['lead'].median() if rows.height else 0)} meses. El "
        "gráfico muestra los 40 más recientes."
    )


def section_results(d: dict) -> None:
    st.header("5. Resultados contra los métodos habituales")
    how_to_read(guide.RESULTS)
    b = d["metrics"]["backtest"]
    st.plotly_chart(
        charts.precision_figure(b["evaluation"]), width="stretch", theme=None, config=PLOTLY_CONFIG
    )
    st.markdown("**Resumen:**\n" + guide.results_text(d["metrics"]))


def section_chile() -> None:
    st.header("6. ¿Cómo se aplicaría en Chile y Latinoamérica?")
    st.markdown(guide.CHILE)


def main() -> None:
    d = load()
    st.title("FieldSignal: alerta temprana de defectos en campo")
    st.warning(guide.DISCLAIMER)
    st.markdown(guide.INTRO)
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
