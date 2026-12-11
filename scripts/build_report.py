"""Static backup of the app: a Quarto page built from data/app/ (no Jupyter needed).

Writes report/index.qmd with the app's charts as embedded Plotly HTML; then
`quarto render report` produces report/_site/ for GitHub Pages.

    python scripts/build_report.py && quarto render report
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl

from fieldsignal import charts, guide
from fieldsignal.fmt import num, pct

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "app"
OUT = ROOT / "report"
CELL = ["make", "model", "model_year", "system"]
# The app's own font files, copied next to the report: readers see the same type as in the app
# (charts included) without a request to a font service.
FONTS = ROOT / "app" / "static"
FONT_FACES = "".join(
    f'@font-face {{ font-family: "Fira Sans Extra Condensed"; font-weight: {w}; '
    f'font-display: swap;\n  src: url("fonts/fira-sans-extra-condensed-latin-{w}-normal.woff2") '
    'format("woff2"); }\n'
    for w in (400, 500, 600, 700)
)
STYLE = (
    FONT_FACES
    + """/* Palette D (Petrol & Copper), as in the app and the portfolio */
body { font-family: "Fira Sans Extra Condensed", "Roboto Condensed", "Arial Narrow", sans-serif;
       color: #102A2B; background: #F2F5F4; }
h1, h2, h3, .title { font-family: inherit; color: #0E4A4C; }
a { color: #A4521B; }
table { font-size: 0.92rem; }
/* Wide tables scroll sideways inside the page on phones instead of widening it */
@media (max-width: 575.98px) { main table { display: block; max-width: 100%; overflow-x: auto; } }
"""
)


def html(fig, first: bool = False) -> str:
    """A Plotly figure as a raw HTML block (plotly.js from the CDN once)."""
    div = fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False)
    return f"```{{=html}}\n{div}\n```\n"


def build() -> Path:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    m = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    k = m["backtest"]["config"]["headline_k"]
    top = tables["topk"].head(k)
    rows = top.head(15).with_columns(
        label=pl.concat_str(
            "make", pl.lit(" "), "model", pl.lit(" "), pl.col("model_year").cast(pl.String),
            pl.lit(" · "), "system",
        )
    )  # fmt: skip
    series = tables["series"].join(rows.select(*CELL, "label"), on=CELL)
    table = [
        "| Puesto | Combinación | Probabilidad | Severidad | Qué pesó |",
        "|--:|---|--:|--:|---|",
    ]
    for r in top.iter_rows(named=True):
        table.append(
            f"| {r['rank']} | {charts.cell_label(r)} | {pct(r['probability'])} | "
            f"{pct(r['severity'])} | {charts.drivers_es(r['drivers'])} |"
        )
    leads = tables["leads"].filter(pl.col("method") == "probability")
    parts = [
        "---",
        'title: "FieldSignal: alerta temprana de defectos en campo"',
        'subtitle: "Respaldo estático de la app (sin filtros interactivos)"',
        "lang: es",
        "format:",
        "  html:",
        "    theme: cosmo",
        "    css: style.css",
        "    toc: true",
        "    toc-title: Contenido",
        "---",
        "",
        "::: {.callout-warning}",
        guide.DISCLAIMER,
        ":::",
        "",
        guide.INTRO,
        "",
        "## En palabras simples",
        "",
        guide.why(m),
        "",
        f"## Qué revisar en {m['last_month']}",
        "",
        f"Las {k} combinaciones con más prioridad (probabilidad de recall en 6 meses "
        "multiplicada por la severidad de sus quejas).",
        "",
        *table,
        "",
        html(charts.heatmap_figure(series, rows["label"].to_list()), first=True),
        "## Anticipación de los recalls detectados",
        "",
        f"Método: {charts.METHOD_LABEL['probability']}; {num(leads.height)} recalls detectados "
        f"en los 12 meses previos, anticipación mediana {num(leads['lead'].median())} meses.",
        "",
        html(charts.dumbbell_figure(leads, n=25)),
        "## Mapa de modos de falla (por parecido del texto, no geográfico)",
        "",
        guide.MAP.split("**Cómo usarlo.**")[0],
        "",
        html(charts.map_figure(tables["failure_map"])),
        "## Resultados contra los métodos habituales",
        "",
        html(charts.precision_figure(m["backtest"]["evaluation"])),
        guide.results_text(m),
        "",
        "---",
        "",
        "Datos: quejas y recalls de NHTSA ODI (U.S. DOT), dominio público. Embeddings: "
        "all-MiniLM-L6-v2 (Apache 2.0). Código: licencia MIT. La app interactiva permite buscar "
        "cualquier combinación de marca, modelo, año y sistema.",
        "",
    ]
    OUT.mkdir(exist_ok=True)
    path = OUT / "index.qmd"
    path.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    (OUT / "style.css").write_text(STYLE, encoding="utf-8", newline="\n")
    (OUT / "fonts").mkdir(exist_ok=True)
    for font in FONTS.glob("*.woff2"):
        shutil.copy2(font, OUT / "fonts" / font.name)
    (OUT / "_quarto.yml").write_text(
        'project:\n  type: website\n  output-dir: _site\n  resources:\n    - "fonts/*.woff2"\n'
        'website:\n  title: "FieldSignal"\n',
        encoding="utf-8",
        newline="\n",
    )
    return path


if __name__ == "__main__":
    print(build())
