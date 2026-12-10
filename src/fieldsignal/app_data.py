"""Precomputed tables the app reads from data/app/ (versioned, under 5 MB). The app never trains.

- cells: the searchable cells (top priority, detected recalls, then most complaints) with their
  recall, first alarm, probability, severity, Weibull pattern and main failure modes;
- series: monthly complaints, expected count and its 95 % negative binomial band for those cells;
- topk: the last month's cells ranked by priority, with their SHAP drivers;
- failure_map: a sample of the UMAP map with redacted excerpts of at most 200 characters;
- topics: the failure-mode table; leads: detected recalls (first flag and recall month);
- metrics.json: headline figures from the reports.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal import backtest, pii
from fieldsignal.alerts import CELL, CELL_MONTHS_FILE, month_date, month_index, system_family
from fieldsignal.config import APP_DATA, MAX_VERSIONED_MB, PROCESSED, REPORTS, SEED
from fieldsignal.schemas import APP_FAILURE_MAP_SCHEMA, APP_TOPK_SCHEMA

log = logging.getLogger(__name__)

N_SEARCH = 2_000
N_MAP = 5_000
TOPK_ROWS = 200
LEAD_METHODS = ("probability", "zscore", "volume3", "cusum")
FILES = ("cells", "series", "topk", "failure_map", "topics", "leads")


def nb_band(mu: np.ndarray, alpha: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, ...]:
    """Central interval of a negative binomial with mean mu and NB2 overdispersion alpha."""
    from scipy.stats import nbinom, poisson

    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    mu = np.clip(mu, 1e-9, None)
    size = 1 / np.clip(alpha, 1e-6, None)
    p = size / (size + mu)
    lo, hi = nbinom.ppf(lo_q, size, p), nbinom.ppf(hi_q, size, p)
    poisson_like = alpha < 1e-6
    lo = np.where(poisson_like, poisson.ppf(lo_q, mu), lo)
    hi = np.where(poisson_like, poisson.ppf(hi_q, mu), hi)
    return lo.astype(np.float32), hi.astype(np.float32)


def topic_mix(
    complaints: pl.DataFrame, assigned: pl.DataFrame, topics: pl.DataFrame, cells: pl.DataFrame
) -> pl.DataFrame:
    """Top three failure modes of each chosen cell, with their share of its assigned complaints."""
    modes = topics.filter(pl.col("failure_mode")).select("topic", "label")
    per = (
        complaints.select(
            "complaint_id",
            "make",
            "model",
            "model_year",
            system_family(pl.col("component")).alias("system"),
        )
        .join(cells, on=CELL, how="semi")
        .join(assigned.select("complaint_id", "topic"), on="complaint_id")
        .join(modes, on="topic")
        .group_by([*CELL, "label"])
        .agg(n=pl.len())
    )
    total = per.group_by(CELL).agg(total=pl.col("n").sum())
    return (
        per.join(total, on=CELL)
        .sort("n", descending=True)
        .group_by(CELL, maintain_order=True)
        .head(3)
        .group_by(CELL)
        .agg(
            failure_modes=pl.concat_str(
                pl.col("label"),
                pl.lit(" ("),
                (pl.col("n") / pl.col("total") * 100).round(0).cast(pl.Int32).cast(pl.String),
                pl.lit(" %)"),
            ).str.join("; ")
        )
    )


def choose_cells(totals, priority, leads, n: int = N_SEARCH) -> pl.DataFrame:
    """Top-priority cells and detected recalls first, then the cells with most complaints."""
    first = pl.concat(
        [priority.head(TOPK_ROWS).select(CELL), leads.select(CELL)], how="vertical_relaxed"
    ).unique()
    rest = totals.join(first, on=CELL, how="anti").sort("complaints", descending=True)
    return pl.concat([first, rest.head(max(n - first.height, 0)).select(CELL)])


def build(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS) -> dict[str, object]:
    """All app tables in memory (written by run)."""
    cell_months = pl.read_parquet(processed_dir / CELL_MONTHS_FILE)
    priority = pl.read_parquet(processed_dir / backtest.PRIORITY_FILE).with_row_index(
        "rank", offset=1
    )
    scores = pl.read_parquet(processed_dir / backtest.SCORES_FILE).with_columns(
        m=month_index(pl.col("month"))
    )
    events = backtest.recall_events(pl.read_parquet(processed_dir / backtest.RECALLS_FILE))
    complaints = pl.read_parquet(
        processed_dir / "complaints.parquet",
        columns=["complaint_id", "make", "model", "model_year", "component", "description"],
    )
    topics = pl.read_parquet(processed_dir / "topics.parquet")
    assigned = pl.read_parquet(processed_dir / "complaint_topics.parquet")
    weibull = pl.read_parquet(processed_dir / "weibull.parquet")
    cfg = backtest.CONFIG

    leads = pl.concat(
        [
            backtest.detections(
                scores,
                backtest.eligible_recalls(scores, events, cfg.lookback),
                method,
                cfg.headline_k,
                cfg.lookback,
            ).with_columns(method=pl.lit(method))
            for method in LEAD_METHODS
        ]
    ).join(events.select(*CELL, "campaign_number", "severe"), on=CELL)
    leads = leads.select(
        "method",
        *CELL,
        "campaign_number",
        "severe",
        "lead",
        month_date(pl.col("first_flag")).alias("first_flag"),
        month_date(pl.col("rm")).alias("recall_month"),
    ).sort("method", "recall_month", *CELL)

    totals = cell_months.group_by(CELL).agg(complaints=pl.col("y").sum())
    chosen = choose_cells(totals, priority, leads)
    first_alarm = (
        cell_months.filter(pl.col("alarm")).group_by(CELL).agg(first_alarm=pl.col("month").min())
    )
    cells = (
        chosen.join(totals, on=CELL, how="left")
        .join(first_alarm, on=CELL, how="left")
        .join(
            events.select(
                *CELL,
                month_date(pl.col("rm")).alias("recall_month"),
                "campaign_number",
                pl.col("severe").alias("recall_severe"),
            ),
            on=CELL,
            how="left",
        )
        .join(
            priority.select(*CELL, "rank", "probability", "severity", "priority"),
            on=CELL,
            how="left",
        )
        .join(weibull.select(*CELL, "n", "beta", "pattern"), on=CELL, how="left")
        .join(topic_mix(complaints, assigned, topics, chosen), on=CELL, how="left")
        .rename({"n": "weibull_n"})
        .sort(CELL)
    )

    series = cell_months.join(chosen, on=CELL, how="semi").sort([*CELL, "month"])
    lo, hi = nb_band(series["mu"].to_numpy(), series["alpha"].to_numpy())
    series = series.select(
        *CELL,
        "month",
        pl.col("y").cast(pl.Int16),
        pl.col("mu").cast(pl.Float32),
        pl.Series("lower", lo),
        pl.Series("upper", hi),
        pl.col("residual").cast(pl.Float32),
        "alarm",
    )

    topk = priority.head(TOPK_ROWS).select(
        "rank",
        *CELL,
        "probability",
        "severity",
        "priority",
        pl.col("cusum").cast(pl.Float32),
        "drivers",
    )

    labels = topics.select("topic", "label", "failure_mode")
    sample = pl.read_parquet(processed_dir / "topic_map.parquet").join(labels, on="topic")
    share = N_MAP / sample.height
    picked = sample.filter(
        pl.int_range(pl.len()).shuffle(seed=SEED).over("topic")
        < (pl.len().over("topic").cast(pl.Float64) * share).ceil()
    )
    failure_map = (
        picked.join(
            complaints.select(
                "complaint_id",
                "model_year",
                system_family(pl.col("component")).alias("system"),
                "description",
            ),
            on="complaint_id",
        )
        .with_columns(
            excerpt=pl.col("description").map_elements(pii.excerpt, return_dtype=pl.String)
        )
        .select(
            pl.col("x").cast(pl.Float32),
            pl.col("y").cast(pl.Float32),
            "topic",
            "label",
            "failure_mode",
            "system",
            "model_year",
            "excerpt",
        )
        .sort("topic")
    )

    metrics = app_metrics(reports_dir, complaints_last=cell_months["month"].max())
    return {
        "cells": cells,
        "series": series,
        "topk": topk,
        "failure_map": failure_map,
        "topics": topics.select(
            "topic",
            "label",
            "words",
            "sample_size",
            "dominant_system",
            "system_share",
            "failure_mode",
        ),
        "leads": leads,
        "metrics": metrics,
    }


def app_metrics(reports_dir: Path, complaints_last) -> dict:
    """Headline figures for the app, read from the generated reports."""
    back = json.loads((reports_dir / backtest.METRICS_FILE).read_text(encoding="utf-8"))
    alerts = json.loads((reports_dir / "alerts.json").read_text(encoding="utf-8"))
    topics = json.loads((reports_dir / "topics.json").read_text(encoding="utf-8"))
    keep_alerts = [
        "cells",
        "alarmed_cells",
        "alarmed_share",
        "first_month",
        "last_month",
        "weibull_cells",
        "weibull_patterns",
    ]
    keep_topics = [
        "sample",
        "topics",
        "failure_modes",
        "holdout_accuracy",
        "assigned_share",
        "complaints",
    ]
    return {
        "last_month": str(complaints_last)[:7],
        "backtest": {
            k: back[k]
            for k in (
                "link",
                "test_first",
                "test_last",
                "evaluation",
                "threshold",
                "shap",
                "config",
            )
        },
        "alerts": {k: alerts[k] for k in keep_alerts},
        "topics": {k: topics[k] for k in keep_topics},
    }


def run(
    processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, out_dir: Path = APP_DATA
) -> dict[str, int]:
    """Write data/app/ and check it stays under the versioning limit."""
    tables = build(processed_dir, reports_dir)
    APP_FAILURE_MAP_SCHEMA.validate(tables["failure_map"])  # excerpts: 200 chars, no PII
    APP_TOPK_SCHEMA.validate(tables["topk"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        if old.stem not in FILES:
            old.unlink()  # e.g. the template's demo table
    sizes = {}
    for name in FILES:
        path = out_dir / f"{name}.parquet"
        tables[name].write_parquet(path, compression="zstd", compression_level=19)
        sizes[name] = path.stat().st_size
    (out_dir / "metrics.json").write_text(
        json.dumps(tables["metrics"], indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    total_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    if total_mb >= MAX_VERSIONED_MB:
        raise ValueError(f"data/app is {total_mb:.1f} MB, over {MAX_VERSIONED_MB} MB")
    log.info("data/app: %.2f MB %s", total_mb, sizes)
    return sizes
