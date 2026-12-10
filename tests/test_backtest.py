"""Backtest: recall linkage, labels without look-ahead, features, ranking metrics, LightGBM."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from fieldsignal import backtest as bt
from fieldsignal.alerts import CELL


def _recalls(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema=[
            "make",
            "model",
            "model_year",
            "component",
            "report_received_date",
            "campaign_number",
            "consequence_summary",
            "do_not_drive",
            "park_outside",
        ],
        orient="row",
    )


def _cell_months(cells: list[tuple], months: range) -> pl.DataFrame:
    rows = []
    for make, model, year, system in cells:
        for m in months:
            rows.append((make, model, year, system, date(2015 + m // 12, m % 12 + 1, 1), 1))
    return pl.DataFrame(
        rows, schema=[*CELL, "month", "y"], orient="row", schema_overrides={"model_year": pl.Int32}
    )


def test_first_recall_per_cell_uses_system_families_and_flags_severity() -> None:
    events = bt.recall_events(
        _recalls(
            [
                (
                    "A",
                    "X",
                    2018,
                    "SERVICE BRAKES, HYDRAULIC:ABS",
                    date(2020, 5, 3),
                    "20V1",
                    "INCREASING THE RISK OF A CRASH.",
                    False,
                    False,
                ),
                (
                    "A",
                    "X",
                    2018,
                    "SERVICE BRAKES:FOUNDATION",
                    date(2019, 2, 1),
                    "19V9",
                    "A FIRE MAY OCCUR.",
                    False,
                    False,
                ),
                ("A", "X", 2018, "AIR BAGS", date(2021, 1, 1), "21V1", "CRASH.", True, False),
            ]
        )
    ).sort("system")
    assert events.select("system", "campaign_number", "severe").rows() == [
        ("AIR BAGS", "21V1", True),  # do-not-drive advisory
        ("SERVICE BRAKES", "19V9", True),  # earliest of the brake family; fire
    ]
    assert events.filter(pl.col("system") == "SERVICE BRAKES")["rm"][0] == 4 * 12 + 1


def test_rows_stop_at_the_recall_and_labels_look_six_months_ahead() -> None:
    cm = _cell_months([("A", "X", 2018, "ENGINE"), ("A", "Y", 2018, "ENGINE")], range(24, 48))
    events = pl.DataFrame(
        {
            "make": ["A"],
            "model": ["X"],
            "model_year": [2018],
            "system": ["ENGINE"],
            "rm": [40],
            "campaign_number": ["19V1"],
            "severe": [False],
        },
        schema_overrides={"model_year": pl.Int32, "rm": pl.Int32},
    )
    rows = bt.label_rows(cm, events, horizon=6)
    x = rows.filter(pl.col("model") == "X")
    assert x["m"].max() == 39  # nothing from the recall month on
    assert x.filter(pl.col("label"))["m"].to_list() == list(range(34, 40))
    assert not rows.filter(pl.col("model") == "Y")["label"].any()


def test_features_at_a_month_ignore_later_complaints_and_recalls() -> None:
    cm = _cell_months([("A", "X", 2018, "ENGINE")], range(24, 40))
    rows = bt.label_rows(
        cm,
        pl.DataFrame(
            schema={
                **dict.fromkeys(CELL, pl.String),
                "rm": pl.Int32,
                "campaign_number": pl.String,
                "severe": pl.Boolean,
            }
        ).with_columns(pl.col("model_year").cast(pl.Int32)),
        horizon=6,
    )

    def monthly(extra: bool) -> pl.DataFrame:
        data = {
            "make": ["A", "A"],
            "model": ["X", "X"],
            "model_year": [2018, 2018],
            "system": ["ENGINE", "ENGINE"],
            "m": [20, 30],
            "cnt": [5, 2],
            "sev": [1, 0],
        }
        frame = pl.DataFrame(
            data,
            schema_overrides={
                "model_year": pl.Int32,
                "m": pl.Int32,
                "cnt": pl.Int32,
                "sev": pl.Int32,
            },
        )
        if extra:  # a burst of severe complaints in month 35
            frame = pl.concat(
                [
                    frame,
                    frame.head(1).with_columns(
                        m=pl.lit(35, pl.Int32), cnt=pl.lit(9, pl.Int32), sev=pl.lit(9, pl.Int32)
                    ),
                ]
            )
        return frame

    def events(extra: bool) -> pl.DataFrame:
        rm = [33, 36] if extra else [33]
        return pl.DataFrame(
            {
                "make": ["A"] * len(rm),
                "model": ["X"] * len(rm),
                "model_year": [2018] * len(rm),
                "system": ["AIR BAGS", "SEATS"][: len(rm)],
                "rm": rm,
            },
            schema_overrides={"model_year": pl.Int32, "rm": pl.Int32},
        )

    cols = ["m", "log_total", "severity", "severe12", "vehicle_recalls", "make_recalls24"]
    a = bt.add_features(rows, monthly(False), events(False), 0.05, 10.0).filter(pl.col("m") < 35)
    b = bt.add_features(rows, monthly(True), events(True), 0.05, 10.0).filter(pl.col("m") < 35)
    assert a.select(cols).equals(b.select(cols))
    at = a.filter(pl.col("m") == 33).row(0, named=True)
    assert at["vehicle_recalls"] == 1 and at["log_total"] == pytest.approx(np.log1p(7))
    assert at["severity"] == pytest.approx((1 + 10 * 0.05) / (7 + 10))


def test_precision_at_k_breaks_ties_deterministically() -> None:
    scored = pl.DataFrame(
        {
            "make": list("ABCD") * 2,
            "model": ["M"] * 8,
            "model_year": [2020] * 8,
            "system": ["S"] * 8,
            "m": [1] * 4 + [2] * 4,
            "volume3": [5, 5, 1, 0, 3, 2, 1, 0],
            "label": [False, True, False, False, True, False, False, True],
        },
    )
    # month 1: tie A/B at 5 -> A first (cell order) -> 0/1; month 2: C... top1 is A -> 1/1
    assert bt.precision_at_k(scored, "volume3", 1) == pytest.approx(0.5)
    assert bt.precision_at_k(scored, "volume3", 2) == pytest.approx((0.5 + 0.5) / 2)


def test_detection_counts_flags_in_the_look_back_window() -> None:
    scored = pl.DataFrame(
        {
            "make": ["A", "B", "A", "B", "A", "B"],
            "model": ["M"] * 6,
            "model_year": [2020] * 6,
            "system": ["S"] * 6,
            "m": [10, 10, 11, 11, 12, 12],
            "cusum": [9.0, 1.0, 8.0, 2.0, 1.0, 9.0],
        },
    )
    events = pl.DataFrame(
        {"make": ["A"], "model": ["M"], "model_year": [2020], "system": ["S"], "rm": [13]}
    )
    hits, lead = bt.detection(scored, events, "cusum", k=1, lookback=12)
    assert (hits, lead) == (1, 3.0)  # first top-1 flag at month 10, recall at 13


def test_lgbm_year_ahead_ignores_labels_it_could_not_know() -> None:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    n_cells, months = 300, range(60, 96)  # 2020-01 .. 2022-12
    rows = []
    for c in range(n_cells):
        risk = rng.random()
        for m in months:
            feats = {f: float(rng.normal()) for f in bt.FEATURES}
            feats["cusum"] = risk * 10 + rng.normal()
            feats["system_code"] = int(c % 5)
            rows.append(
                {
                    "make": f"K{c}",
                    "model": "M",
                    "model_year": 2018,
                    "system": "S",
                    "m": m,
                    "label": bool(rng.random() < 0.02 + 0.3 * risk),
                    **feats,
                }
            )
    frame = pl.DataFrame(rows)
    cfg = bt.BacktestConfig(test_start="2022-01", negative_rate=0.5)
    base, fits = bt.rolling_probability(frame, cfg)
    assert fits[0]["train_rows"] == frame.filter(pl.col("m") <= 84 - 1 - 6).height
    # Flipping labels of rows the January-2022 model must not see leaves its predictions alone.
    flipped = frame.with_columns(
        label=pl.when(pl.col("m") > 84 - 1 - 6).then(~pl.col("label")).otherwise(pl.col("label"))
    )
    other, _ = bt.rolling_probability(flipped, cfg)
    assert np.allclose(
        base.sort("make", "m")["probability"], other.sort("make", "m")["probability"]
    )
    assert base.select(pl.corr("probability", "cusum")).item() > 0.5


def test_paired_difference_is_the_mean_monthly_gap() -> None:
    rows = []
    for m in range(1, 21):
        for c, (a, b, label) in enumerate([(2.0, 1.0, m % 2 == 0), (1.0, 2.0, False)]):
            rows.append(
                {
                    "make": f"C{c}",
                    "model": "M",
                    "model_year": 2020,
                    "system": "S",
                    "m": m,
                    "a": a,
                    "b": b,
                    "label": label,
                }
            )
    out = bt.paired_difference(pl.DataFrame(rows), "a", "b", k=1)
    assert out["difference"] == pytest.approx(0.5) and out["months"] == 20
    assert out["ci_low"] <= 0.5 <= out["ci_high"]
