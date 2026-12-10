"""Static PNG versions of the app charts for the README and the portfolio (`make figures`).

Brand-neutral: the example series carries no campaign number and the lead chart labels rows by
model year and system only. Needs kaleido and a local Chrome or Chromium.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import polars as pl

from fieldsignal import charts
from fieldsignal.config import APP_DATA, FIGURES

log = logging.getLogger(__name__)
CELL = ["make", "model", "model_year", "system"]


def example_cell(tables: dict) -> dict:
    """The detected recall (LightGBM) with the longest lead among cells with 30+ complaints."""
    leads = tables["leads"].filter(pl.col("method") == "probability")
    cells = tables["cells"].filter(pl.col("complaints") >= 30)
    return (
        leads.join(cells.select(CELL), on=CELL)
        .sort("lead", "recall_month", descending=[True, False])
        .row(0, named=True)
    )


def build(data_dir: Path = APP_DATA) -> dict:
    """The four figures, keyed by file name."""
    tables = {p.stem: pl.read_parquet(p) for p in data_dir.glob("*.parquet")}
    metrics = json.loads((data_dir / "metrics.json").read_text(encoding="utf-8"))
    cell = example_cell(tables)
    series = tables["series"].join(pl.DataFrame([{k: cell[k] for k in CELL}]), on=CELL)
    first = series["month"].min()
    series = series.filter(pl.col("month") >= first)
    serie = charts.series_figure(series, cell["recall_month"], None)
    serie.update_layout(title="Ejemplo: quejas por mes frente a lo esperado, alertas y recall")
    leads = tables["leads"].filter(pl.col("method") == "probability")
    return {
        "f1_serie": serie,
        "f2_mapa": charts.map_figure(tables["failure_map"]),
        "f3_anticipacion": charts.dumbbell_figure(leads, n=25, anonymous=True),
        "f4_precision": charts.precision_figure(metrics["backtest"]["evaluation"]),
    }


def run(out_dir: Path = FIGURES, copy_to: Path | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in build().items():
        path = out_dir / f"{name}.png"
        fig.write_image(path, width=1100, height=fig.layout.height or 560, scale=2)
        paths.append(path)
        if copy_to:
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy_to / path.name)
    log.info("wrote %s", [p.name for p in paths])
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy-to", type=Path, help="also copy the PNGs to this folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(copy_to=args.copy_to)


if __name__ == "__main__":
    main()
