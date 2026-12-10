"""Alert signals: panel, past-only features, rolling GLM, CUSUM and the Weibull diagnostic."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from fieldsignal import alerts as al

CFG = al.AlertConfig(first_scored_year=2017)
PAST_ONLY = ["own_base", "mmy_other", "system_trend", "national", "age", "moy"]


def _complaints(jump_cell: int | None = 3, jump_from: date = date(2018, 6, 1), seed: int = 0):
    """Monthly Poisson complaints, 2015-01 to 2019-12, for 24 cells (4 models x 6 systems)."""
    rng = np.random.default_rng(seed)
    rows = []
    systems = ["ENGINE", "STEERING", "AIR BAGS", "SEATS", "WHEELS", "UNKNOWN OR OTHER"]
    for k in range(24):
        model, system = f"M{k // 6}", systems[k % 6]
        base = 0.5 + (k % 5)
        for year in range(2015, 2020):
            for month in range(1, 13):
                day = date(year, month, 15)
                rate = base * (6 if k == jump_cell and day >= jump_from else 1)
                for _ in range(rng.poisson(rate)):
                    rows.append(("ACME", model, 2014, f"{system}:PART", day, 40_000))
    return pl.DataFrame(
        rows,
        schema=["make", "model", "model_year", "component", "received_date", "miles"],
        orient="row",
    )


def _features(cmpl: pl.DataFrame) -> pl.DataFrame:
    last = al.last_complete_month(pl.Series([date(2019, 12, 31)]))
    return al.add_features(al.build_panel(al.monthly_counts(cmpl), last), CFG)


def test_last_complete_month_skips_a_partial_month() -> None:
    assert al.last_complete_month(pl.Series([date(2026, 12, 7)])) == 11 * 12 + 10  # 2026-11
    assert al.last_complete_month(pl.Series([date(2026, 11, 30)])) == 11 * 12 + 10


def test_panel_fills_zero_months_from_sales_start() -> None:
    counts = pl.DataFrame(
        {
            "make": ["A", "A"],
            "model": ["X", "X"],
            "model_year": [2018, 2018],
            "system": ["ENGINE", "ENGINE"],
            "m": [40, 45],
            "y": [2, 1],
        },
        schema_overrides={"model_year": pl.Int32, "m": pl.Int32, "y": pl.Int32},
    )
    panel = al.build_panel(counts, last_m=47)
    assert panel["m"].to_list() == list(range(32, 48))  # sales start: 2017-09 = month 32
    assert panel["y"].sum() == 3 and (panel["y"] == 0).sum() == 14


def test_features_only_use_the_past() -> None:
    """Changing complaints from a month on leaves every earlier month's features unchanged."""
    before = _features(_complaints())
    cut = date(2018, 3, 1)
    changed = pl.concat([_complaints(), _complaints(seed=9).filter(pl.col("received_date") >= cut)])
    after = _features(changed)
    m = (cut.year - al.BASE_YEAR) * 12 + cut.month - 1
    keys = [*al.CELL, "m"]
    a = before.filter(pl.col("m") <= m).sort(keys).select(keys + PAST_ONLY)
    b = after.filter(pl.col("m") <= m).sort(keys).select(keys + PAST_ONLY)
    assert a.equals(b)


def test_expected_counts_do_not_see_the_future() -> None:
    pytest.importorskip("sklearn")
    cut = date(2018, 3, 1)
    base, _ = al.fit_expected(_features(_complaints()), CFG)
    noisy = pl.concat([_complaints(), _complaints(seed=9).filter(pl.col("received_date") >= cut)])
    other, _ = al.fit_expected(_features(noisy), CFG)
    m = (cut.year - al.BASE_YEAR) * 12 + cut.month - 1
    keys = [*al.CELL, "m"]
    a = base.filter(pl.col("m") <= m).sort(keys)["mu"].to_numpy()
    b = other.filter(pl.col("m") <= m).sort(keys)["mu"].to_numpy()
    assert np.allclose(a, b)


def test_cusum_flags_the_planted_jump_and_spares_stable_cells() -> None:
    pytest.importorskip("sklearn")
    predicted, fits = al.fit_expected(_features(_complaints()), CFG)
    assert [f["year"] for f in fits] == [2017, 2018, 2019]
    scored = al.score(predicted.filter(~pl.col("system").is_in(list(al.NOT_A_COMPONENT))), CFG)
    alerts = al.first_alerts(scored).sort("peak_cusum", descending=True)
    top = alerts.row(0, named=True)
    assert (top["model"], top["system"]) == ("M0", "SEATS")  # the planted jump ranks first
    assert date(2018, 6, 1) <= top["first_alarm"] <= date(2018, 9, 1)
    assert alerts["peak_cusum"][1] < top["peak_cusum"] / 3  # stable cells stay far below
    assert alerts.height <= 5  # of 20 monitored cells
    assert scored.filter(pl.col("system") == "UNKNOWN OR OTHER").is_empty()


def test_cusum_restarts_for_each_cell() -> None:
    z = np.array([3.0, 3.0, 3.0, 0.0, 3.0])
    new_cell = np.array([True, False, False, True, False])
    assert al.cusum(z, new_cell, k=0.5).tolist() == [2.5, 5.0, 7.5, 0.0, 2.5]


def test_overdispersion_estimate() -> None:
    rng = np.random.default_rng(0)
    mu = np.full(200_000, 4.0)
    assert al.nb_alpha(rng.poisson(mu), mu) == pytest.approx(0.0, abs=0.01)
    lam = rng.gamma(shape=1 / 0.5, scale=0.5 * mu)  # NB2 with alpha 0.5
    assert al.nb_alpha(rng.poisson(lam), mu) == pytest.approx(0.5, abs=0.03)


def test_weibull_pattern_separates_early_life_from_wear_out() -> None:
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    rows = []
    for model, beta in (("EARLY", 0.6), ("WEAR", 3.0), ("FEW", 2.0)):
        n = 10 if model == "FEW" else 400
        miles = 60_000 * rng.weibull(beta, size=n)
        rows += [("ACME", model, 2018, "ENGINE:X", int(x) + 1) for x in miles]
    cmpl = pl.DataFrame(
        rows, schema=["make", "model", "model_year", "component", "miles"], orient="row"
    )
    table = al.weibull_table(cmpl)
    got = dict(zip(table["model"], table["pattern"], strict=True))
    assert got == {"EARLY": "early-life", "WEAR": "wear-out"}  # FEW has under 30 mileages
    wear = table.filter(pl.col("model") == "WEAR").row(0, named=True)
    assert wear["beta_lo"] < 3.0 < wear["beta_hi"]
