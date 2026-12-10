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
# Eight distinct colors for the failure-mode map: palette D plus lighter tones of the same hues
# (no gray: gray is the background cloud).
MAP_COLORS = [
    "#A4521B",
    "#0E5A5C",
    "#8A6A12",
    "#5B4E7A",
    "#D0884F",
    "#3E9894",
    "#C29E3A",
    "#9A86C0",
]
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
            x=x,
            y=series["mu"].to_list(),
            name="Quejas esperadas (GLM)",
            line={"color": PALETTE["secondary"], "width": 2},
        )
    )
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
            x=recall_month,
            y=1,
            yref="paper",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            text=f"Recall {campaign}" if campaign else "Recall",
            font={"color": PALETTE["accent"]},
        )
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
        z.append(
            [None if values.get(m) is None else max(-3.0, min(6.0, values[m])) for m in month_axis]
        )
        y.append(label)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=month_axis,
            y=y,
            zmin=-3,
            zmax=6,
            zmid=0,
            colorscale=[
                [0, PALETTE["secondary"]],
                [1 / 3, PALETTE["surface"]],
                [1, PALETTE["accent"]],
            ],
            colorbar={"title": "Exceso<br>(desv. est.)"},
            hovertemplate="%{y}<br>%{x|%Y-%m}: %{z:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Exceso de quejas sobre lo esperado, últimos {months} meses",
        xaxis={"title": "Mes", "tickformat": "%Y-%m"},
        yaxis={"autorange": "reversed", "automargin": True},
        height=max(320, 26 * len(labels) + 140),
    )
    return _finish(fig)


def map_figure(points: pl.DataFrame, highlight: list[str] | None = None) -> go.Figure:
    """V2: map of the sampled complaints by text similarity (UMAP), not a geographic map.

    Nearby points describe similar failures; axes have no units. Highlighted failure modes get a
    label at their median position; excerpts show on hover.
    """
    fig = go.Figure()
    modes = points.filter(pl.col("failure_mode"))
    order = modes["label"].value_counts().sort("count", descending=True)["label"].to_list()
    shown = highlight or order[:8]
    other = points.filter(~pl.col("label").is_in(shown))
    hover = (
        "<b>%{customdata[0]}</b><br>%{customdata[1]}, año modelo %{customdata[2]}"
        "<br>%{text}<extra></extra>"
    )
    fig.add_trace(
        go.Scattergl(
            x=other["x"].to_list(),
            y=other["y"].to_list(),
            mode="markers",
            marker={"size": 5, "color": "rgba(70,89,90,0.30)"},
            name="Otros temas o sin modo de falla claro",
            text=other["excerpt"].to_list(),
            customdata=other.select("label", "system", "model_year").rows(),
            hovertemplate=hover,
        )
    )
    colors = MAP_COLORS * 3
    for i, label in enumerate(shown):
        part = points.filter(pl.col("label") == label)
        fig.add_trace(
            go.Scattergl(
                x=part["x"].to_list(),
                y=part["y"].to_list(),
                mode="markers",
                marker={"size": 7, "color": colors[i], "opacity": 0.85},
                name=label,
                text=part["excerpt"].to_list(),
                customdata=part.select("label", "system", "model_year").rows(),
                hovertemplate=hover,
            )
        )
        if part.height:
            fig.add_annotation(
                x=part["x"].median(),
                y=part["y"].median(),
                showarrow=False,
                text="<b>" + " · ".join(label.split(" · ")[:2]) + "</b>",
                font={"size": 13, "color": PALETTE["text"]},
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor=colors[i],
                borderwidth=1.5,
                borderpad=3,
            )
    span = {}
    for axis in ("x", "y"):  # a few far points would squeeze the main cloud
        lo, hi = points[axis].quantile(0.02), points[axis].quantile(0.98)
        pad = (hi - lo) * 0.06
        span[axis] = [lo - pad, hi + pad]
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0,
        y=-0.02,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font={"size": 13, "color": PALETTE["text_muted"]},
        text="No es un mapa geográfico: cada punto es una queja y la cercanía indica textos "
        "parecidos (UMAP). Los ejes no tienen unidades.",
    )
    fig.update_layout(
        title="Quejas agrupadas por parecido del texto (no es un mapa geográfico)",
        xaxis={"visible": False, "range": span["x"]},
        yaxis={"visible": False, "range": span["y"]},
        legend={"title": "Modo de falla (palabras en inglés)", "orientation": "h", "y": -0.09},
        height=720,
        margin={"b": 150},
    )
    fig = _finish(fig)
    fig.update_layout(plot_bgcolor=PALETTE["bg"])  # frame the cloud on the white page
    return fig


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
                x=[r["first_flag"], r["recall_month"]],
                y=[label, label],
                mode="lines",
                line={"color": PALETTE["surface_alt"], "width": 4},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=rows["first_flag"].to_list(),
            y=labels,
            mode="markers",
            name="Primera señal",
            marker={"size": 10, "color": PALETTE["secondary"]},
            customdata=rows["lead"].to_list(),
            hovertemplate="%{y}<br>Primera señal: %{x|%Y-%m}<br>%{customdata} meses antes"
            "<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rows["recall_month"].to_list(),
            y=labels,
            mode="markers",
            name="Recall",
            marker={"size": 10, "color": PALETTE["accent"], "symbol": "diamond"},
            customdata=rows["campaign_number"].to_list(),
            hovertemplate="%{y}<br>Recall %{customdata}: %{x|%Y-%m}<extra></extra>",
        )
    )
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
    colors = {
        "probability": PALETTE["accent"],
        "priority": CHART[2],
        "cusum": CHART[3],
        "volume3": CONTEXT_GRAY,
        "zscore": PALETTE["secondary"],
    }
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
        y=evaluation["prevalence"],
        line={"dash": "dot", "color": PALETTE["text_muted"]},
        annotation_text=f"Al azar: {pct(evaluation['prevalence'], decimals=2)}",
    )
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
