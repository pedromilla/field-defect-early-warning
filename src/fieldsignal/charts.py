"""App charts with Spanish labels, shared by the app, `make figures` and the static report.

Light module (plotly and polars only): no model is trained or loaded here.
"""

from __future__ import annotations

import textwrap

import plotly.graph_objects as go
import polars as pl

from fieldsignal.fmt import num, pct
from fieldsignal.viz import BRASA, CONTEXT_GRAY, PALETTE, apply_theme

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
# Results: copper for this project's model (light copper for its severity-weighted variant),
# grays for the usual methods and the alerts alone.
METHOD_COLOR = {
    "probability": PALETTE["accent"],
    "priority": "#D0884F",
    "cusum": PALETTE["text_muted"],
    "volume3": CONTEXT_GRAY,
    "zscore": "#B3C0BD",
}
# Excess over the expected count: none or negative is a flat neutral gray (nothing to act on);
# above zero the Brasa heat ramp, so only the excess draws the eye.
EXCESS_MIN, EXCESS_MAX = -3.0, 6.0
NO_EXCESS = "#E3E8E6"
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


def wrap(label: str, width: int = 26) -> str:
    """Break a long label into short lines so charts keep their width on phones."""
    return "<br>".join(textwrap.wrap(label, width))


def excess_scale() -> list[list[float | str]]:
    """Plotly colorscale for the excess heat map: gray up to 0, then Brasa up to EXCESS_MAX."""
    zero = -EXCESS_MIN / (EXCESS_MAX - EXCESS_MIN)
    last = len(BRASA) - 1
    ramp = [[zero + (1 - zero) * i / last, c] for i, c in enumerate(BRASA)]
    ramp[0][0] = zero + 1e-6
    return [[0.0, NO_EXCESS], [zero, NO_EXCESS], *ramp]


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


def row_label(vehicle: str, system: str) -> str:
    """Two-line row label: the vehicle, then its system smaller and muted.

    The fixed two lines keep the rows even on phones; the muted second line ties each system to
    the vehicle above it instead of to the next row.
    """
    style = f"font-size:12px;color:{PALETTE['text_muted']}"
    return f'{vehicle}<br><span style="{style}">{system}</span>'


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
            [
                None if values.get(m) is None else max(EXCESS_MIN, min(EXCESS_MAX, values[m]))
                for m in month_axis
            ]
        )
        y.append(row_label(*label.rsplit(" · ", 1)))
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=month_axis,
            y=y,
            zmin=EXCESS_MIN,
            zmax=EXCESS_MAX,
            colorscale=excess_scale(),
            xgap=1,
            ygap=2,
            colorbar={
                "title": {"text": "Exceso"},
                "thickness": 10,
                "tickvals": [0, 2, 4, 6],
                "ticktext": ["0 o menos", "2", "4", "6 o más"],
            },
            hovertemplate="%{y}<br>%{x|%Y-%m}: %{z:.1f} desv. est.<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Exceso de quejas sobre lo esperado, últimos {months} meses",
        xaxis={"tickformat": "%Y-%m", "showgrid": False},
        yaxis={"autorange": "reversed", "automargin": True, "showgrid": False},
        height=40 * len(labels) + 110,
    )
    return _finish(fig)


def map_figure(
    points: pl.DataFrame, highlight: list[str] | None = None, compact: bool = False
) -> go.Figure:
    """V2: map of the sampled complaints by text similarity (UMAP), not a geographic map.

    Nearby points describe similar failures; axes have no units. Highlighted failure modes get a
    label at their median position; excerpts show on hover. `compact` (the app) drops the legend
    and the note under the chart: the labels on each group and the page text carry them.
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
    if not compact:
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
    if compact:
        fig.update_layout(showlegend=False, height=520, margin={"b": 8})
    return fig


def dumbbell_figure(leads: pl.DataFrame, n: int = 40, anonymous: bool = False) -> go.Figure:
    """V3: first flag and recall month of each detected recall (latest n), lead in months.

    anonymous: label rows by model year and system only (for static pages).
    """
    rows = leads.sort("recall_month", descending=True).head(n).sort("recall_month")
    labels = [
        row_label(f"#{i + 1} · {r['model_year']}", r["system"])
        if anonymous
        else row_label(f"{r['make']} {r['model']} {r['model_year']}", r["system"])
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
        xaxis={"title": "Mes", "tickformat": "%Y-%m", "dtick": "M6"},
        # No row grid: a line between a label's two lines would split the vehicle from its system.
        yaxis={"automargin": True, "showgrid": False},
        height=48 * len(labels) + 120,
        # Legend on top, under the title: below a tall chart a fraction of its height leaves a gap.
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0, "xanchor": "left"},
    )
    return _finish(fig).update_layout(margin={"t": 96})  # room for title and legend


def precision_figure(evaluation: dict, k: int = 25) -> go.Figure:
    """Precision@k of each method for one review capacity, best first, with the random rate."""
    rows = sorted(
        ((method, res[f"k{k}"]["precision"]) for method, res in evaluation["methods"].items()),
        key=lambda r: r[1],
    )
    fig = go.Figure(
        go.Bar(
            x=[r[1] for r in rows],
            y=[wrap(METHOD_LABEL[r[0]], 24) for r in rows],
            orientation="h",
            marker_color=[METHOD_COLOR[r[0]] for r in rows],
            text=[pct(r[1], decimals=1) for r in rows],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vline(
        x=evaluation["prevalence"],
        line={"dash": "dot", "color": PALETTE["text_muted"]},
        annotation_text=f"Al azar: {pct(evaluation['prevalence'], decimals=2)}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Revisando {k} combinaciones al mes: ¿cuántas tuvieron un recall en 6 meses?",
        xaxis={
            "title": "Precisión",
            "tickformat": ".0%",
            "range": [0, max(r[1] for r in rows) * 1.3],
        },
        yaxis={"automargin": True},
        height=60 * len(rows) + 120,
    )
    return _finish(fig)


def summary_number(value: float) -> str:
    """Spanish thousands separator for counts in the app text."""
    return num(value)
