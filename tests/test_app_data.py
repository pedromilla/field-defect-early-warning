"""The versioned app tables: size, contracts and the privacy limits on excerpts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal import app_data
from fieldsignal.config import MAX_VERSIONED_MB
from fieldsignal.schemas import APP_FAILURE_MAP_SCHEMA, APP_TOPK_SCHEMA

DATA = Path(__file__).resolve().parents[1] / "data" / "app"


def test_app_files_exist_and_stay_small() -> None:
    names = {p.stem for p in DATA.glob("*.parquet")}
    assert names == set(app_data.FILES)
    assert (DATA / "metrics.json").exists()
    assert sum(p.stat().st_size for p in DATA.iterdir()) / 1e6 < MAX_VERSIONED_MB


def test_app_tables_pass_their_contracts() -> None:
    points = APP_FAILURE_MAP_SCHEMA.validate(pl.read_parquet(DATA / "failure_map.parquet"))
    assert points["excerpt"].str.len_chars().max() <= 200
    APP_TOPK_SCHEMA.validate(pl.read_parquet(DATA / "topk.parquet"))


def test_series_band_contains_the_expected_count() -> None:
    s = pl.read_parquet(DATA / "series.parquet")
    assert (s["lower"] <= s["mu"] + 1e-6).all() and (s["mu"] <= s["upper"] + 1).all()
    _, hi = app_data.nb_band(np.array([5.0, 5.0]), np.array([0.0, 1.0]))
    assert hi[1] > hi[0]  # overdispersion widens the band


def test_metrics_match_the_reports() -> None:
    m = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    reports = Path(__file__).resolve().parents[1] / "reports"
    back = json.loads((reports / "backtest.json").read_text(encoding="utf-8"))
    assert m["backtest"]["evaluation"] == back["evaluation"]
