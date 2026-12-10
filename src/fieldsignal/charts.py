"""App charts with Spanish labels, shared by the app, `make figures` and the static report.

Light module (plotly and polars only): no model is trained or loaded here.
"""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl

from fieldsignal.fmt import num, pct
from fieldsignal.viz import CHART, CONTEXT_GRAY, PALETTE, apply_theme

METHOD_LABEL = {
    "probability": "LightGBM: probabilidad de recall",
    "priority": "Prioridad (probabilidad por severidad)",
    "cusum": "CUSUM de las alertas",
    "volume3": "Baseline: quejas de los últimos 3 meses",
    "zscore": "Baseline: z-score contra 12 meses",
}
FEATURE_LABEL = {
    "y": "quejas del mes",
    "mu": "quejas esperadas",
    "residual": "exceso sobre lo esperado",
    "cusum": "CUSUM acumulado",
    "volume3": "quejas de 3 meses",
    "zscore": "z-score de 12 meses",
    "log_total": "quejas acumuladas",
    "age": "edad del vehículo",
    "model_year": "año modelo",
    "severity": "severidad de las quejas",
    "severe12": "quejas graves de 12 meses",
    "vehicle_recalls": "recalls previos del vehículo",
    "make_recalls24": "recalls de la marca en 24 meses",
    "system_code": "sistema",
}
PATTERN_LABEL = {
    "early-life": "falla temprana (β < 1)",
    "wear-out": "desgaste (β > 1)",
    "random or unclear": "aleatoria o sin patrón claro",
}


def cell_label(row: dict) -> str:
    """'MAKE MODEL 2021 · SYSTEM' for tables and charts."""
    return f"{row['make']} {row['model']} {row['model_year']} · {row['system']}"


def drivers_es(drivers: str) -> str:
    """Translate the SHAP driver names of a cell."""
    return ", ".join(FEATURE_LABEL.get(d.strip(), d.strip()) for d in drivers.split(","))


def _finish(fig: go.Figure) -> go.Figure:
    fig.update_layout(separators=",.")
    return apply_theme(fig)


def series_figure(series: pl.DataFrame, recall_month=None, campaign: str | None = None):
    """V1: monthly complaints, expected count with its 95 % band, alarm months and the recall."""
    x = series["month"].to_list()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x + x[::-1],
            y=series["upper"].to_list() + series["lower"].to_list()[::-1],
            fill="toself",
            fillcolor="rgba(14,90,92,0.18)",
            line={"width": 0},
            hoverinfo="skip",
            name="Banda esperada 95 %",
        )
    )
    fig.add_trace(
        go.Bar(x=x, y=series["y"].to_list(), name="Quejas recibidas", marker_color=CONTEXT_GRAY)
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=series["mu"].to_list(), name="Quejas esperadas (GLM)",
            line={"color": PALETTE["secondary"], "width": 2},
        )
    )  # fmt: skip
    alarms = series.filter(pl.col("alarm"))
    if alarms.height:
        fig.add_trace(
            go.Scatter(
                x=alarms["month"].to_list(),
                y=(alarms["y"].cast(pl.Float64) + series["y"].max() * 0.04 + 0.3).to_list(),
                mode="markers",
                marker={"symbol": "triangle-up", "size": 9, "color": PALETTE["accent"]},
                name="Mes en alerta (CUSUM > 5)",
            )
        )
    if recall_month is not None:
        fig.add_vline(x=recall_month, line={"color": PALETTE["accent"], "dash": "dash", "width": 2})
        fig.add_annotation(
            x=recall_month, y=1, yref="paper", showarrow=False, xanchor="left", yanchor="top",
            text=f"Recall {campaign}" if campaign else "Recall", font={"color": PALETTE["accent"]},
        )  # fmt: skip
    fig.update_layout(
        title="Quejas por mes frente a lo esperado",
        xaxis={"title": "Mes de recepción", "tickformat": "%Y-%m"},
        yaxis={"title": "Quejas", "rangemode": "tozero"},
        legend={"orientation": "h", "y": -0.25},
        barmode="overlay",
    )
    return _finish(fig)


def heatmap_figure(series: pl.DataFrame, labels: list[str], months: int = 36) -> go.Figure:
    """V1 for the top k: exceso sobre lo esperado (residual) per cell and month, newest right."""
    last = series["month"].max()
    start = last.replace(year=last.year - months // 12)
    recent = series.filter(pl.col("month") > start)
    z, y = [], []
    month_axis = sorted(recent["month"].unique().to_list())
    for label in labels:
        part = recent.filter(pl.col("label") == label).sort("month")
        values = dict(zip(part["month"], part["residual"], strict=True))
        z.append([None if values.get(m) is None else max(-3.0, min(6.0, values[m]))
                  for m in month_axis])  # fmt: skip
        y.append(label)
    fig = go.Figure(
        go.Heatmap(
            z=z, x=month_axis, y=y, zmin=-3, zmax=6, zmid=0,
            colorscale=[[0, PALETTE["secondary"]], [1 / 3, PALETTE["surface"]],
                        [1, PALETTE["accent"]]],
            colorbar={"title": "Exceso<br>(desv. est.)"},
            hovertemplate="%{y}<br>%{x|%Y-%m}: %{z:.1f}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_layout(
        title=f"Exceso de quejas sobre lo esperado, últimos {months} meses",
        xaxis={"title": "Mes", "tickformat": "%Y-%m"},
        yaxis={"autorange": "reversed", "automargin": True},
        height=max(320, 26 * len(labels) + 140),
    )
    return _finish(fig)


def map_figure(points: pl.DataFrame, highlight: list[str] | None = None) -> go.Figure:
    """V2: UMAP map of the sampled narratives, colored by failure mode, excerpts on hover."""
    fig = go.Figure()
    modes = points.filter(pl.col("failure_mode"))
    order = modes["label"].value_counts().sort("count", descending=True)["label"].to_list()
    shown = highlight or order[:8]
    other = points.filter(~pl.col("label").is_in(shown))
    fig.add_trace(
        go.Scattergl(
            x=other["x"].to_list(), y=other["y"].to_list(), mode="markers",
            marker={"size": 4, "color": "rgba(117,132,130,0.35)"},
            name="Otros temas o sin modo de falla claro",
            text=other["excerpt"].to_list(),
            customdata=other.select("label", "system", "model_year").rows(),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}, año modelo "
            "%{customdata[2]}<br>%{text}<extra></extra>",
        )
    )  # fmt: skip
    for i, label in enumerate(shown):
        part = points.filter(pl.col("label") == label)
        fig.add_trace(
            go.Scattergl(
                x=part["x"].to_list(), y=part["y"].to_list(), mode="markers",
                marker={"size": 6, "color": (CHART * 4)[i]}, name=label,
                text=part["excerpt"].to_list(),
                customdata=part.select("label", "system", "model_year").rows(),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}, año modelo "
                "%{customdata[2]}<br>%{text}<extra></extra>",
            )
        )  # fmt: skip
    span = {}
    for axis in ("x", "y"):  # a few far points would squeeze the main cloud
        lo, hi = points[axis].quantile(0.01), points[axis].quantile(0.99)
        pad = (hi - lo) * 0.05
        span[axis] = [lo - pad, hi + pad]
    fig.update_layout(
        title="Mapa de modos de falla: cada punto es una queja (muestra)",
        xaxis={"visible": False, "range": span["x"]},
        yaxis={"visible": False, "range": span["y"]},
        legend={"title": "Modo de falla (palabras en inglés)", "orientation": "h", "y": -0.05},
        height=720,
    )  # fmt: skip
    return _finish(fig)


def dumbbell_figure(leads: pl.DataFrame, n: int = 40, anonymous: bool = False) -> go.Figure:
    """V3: first flag and recall month of each detected recall (latest n), lead in months.

    anonymous: label rows by model year and system only (for static pages).
    """
    rows = leads.sort("recall_month", descending=True).head(n).sort("recall_month")
    labels = [
        f"#{i + 1} · {r['model_year']} · {r['system']}" if anonymous else cell_label(r)
        for i, r in enumerate(rows.iter_rows(named=True))
    ]
    fig = go.Figure()
    for r, label in zip(rows.iter_rows(named=True), labels, strict=True):
        fig.add_trace(
            go.Scatter(
                x=[r["first_flag"], r["recall_month"]], y=[label, label], mode="lines",
                line={"color": PALETTE["surface_alt"], "width": 4}, showlegend=False,
                hoverinfo="skip",
            )
        )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=rows["first_flag"].to_list(), y=labels, mode="markers", name="Primera señal",
            marker={"size": 10, "color": PALETTE["secondary"]},
            customdata=rows["lead"].to_list(),
            hovertemplate="%{y}<br>Primera señal: %{x|%Y-%m}<br>%{customdata} meses antes"
            "<extra></extra>",
        )
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=rows["recall_month"].to_list(), y=labels, mode="markers", name="Recall",
            marker={"size": 10, "color": PALETTE["accent"], "symbol": "diamond"},
            customdata=rows["campaign_number"].to_list(),
            hovertemplate="%{y}<br>Recall %{customdata}: %{x|%Y-%m}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_layout(
        title="¿Cuánto antes apareció la señal? Recalls detectados",
        xaxis={"title": "Mes", "tickformat": "%Y-%m"},
        yaxis={"automargin": True},
        height=max(360, 24 * len(labels) + 140),
        legend={"orientation": "h", "y": -0.12},
    )
    return _finish(fig)


def precision_figure(evaluation: dict, ks: tuple[int, ...] = (10, 25, 50)) -> go.Figure:
    """Precision@k of each method by review capacity, with the base rate for reference."""
    fig = go.Figure()
    colors = {"probability": PALETTE["accent"], "priority": CHART[2], "cusum": CHART[3],
              "volume3": CONTEXT_GRAY, "zscore": PALETTE["secondary"]}  # fmt: skip
    for method, res in evaluation["methods"].items():
        fig.add_trace(
            go.Bar(
                x=[f"{k} por mes" for k in ks],
                y=[res[f"k{k}"]["precision"] for k in ks],
                name=METHOD_LABEL[method],
                marker_color=colors[method],
                text=[pct(res[f"k{k}"]["precision"], decimals=1) for k in ks],
                textposition="outside",
            )
        )
    fig.add_hline(
        y=evaluation["prevalence"], line={"dash": "dot", "color": PALETTE["text_muted"]},
        annotation_text=f"Al azar: {pct(evaluation['prevalence'], decimals=2)}",
    )  # fmt: skip
    fig.update_layout(
        title="De las celdas revisadas, ¿cuántas tuvieron un recall en los 6 meses siguientes?",
        xaxis={"title": "Capacidad de revisión"},
        yaxis={"title": "Precisión", "tickformat": ".0%", "rangemode": "tozero"},
        barmode="group",
        legend={"orientation": "h", "y": -0.25},
    )
    return _finish(fig)


def summary_number(value: float) -> str:
    """Spanish thousands separator for counts in the app text."""
    return num(value)
