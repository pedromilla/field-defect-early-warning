"""Monthly early-warning signals per cell: make, model, model year and NHTSA system.

For every cell and month the expected complaint count comes from a Poisson GLM refitted each
January on the previous 36 months, with features that look only at the past: the cell's own
history with a 3-month guard band (an emerging defect must not raise its own baseline), the
same vehicle's complaints about other systems (fleet size and visibility), the system's trend,
the national volume, vehicle age and the month of the year. Residuals are standardized with a
negative binomial variance and accumulated by a one-sided CUSUM; a cell alarms when it exceeds h.

Two baselines are scored on the same months for step 4.5: complaints in the last three months
(volume) and a z-score of the month against the cell's previous twelve months.
"""

from __future__ import annotations

import calendar
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal.config import PROCESSED, REPORTS

log = logging.getLogger(__name__)

CELL = ["make", "model", "model_year", "system"]
BASE_YEAR = 2015  # month index 0 = 2015-01
NOT_A_COMPONENT = frozenset({"UNKNOWN OR OTHER", "OTHER/UNKNOWN", "OTHER/I AM NOT SURE", "NONE"})
# NHTSA renamed components over time and both names appear in complaints and recalls:
# one family per system so a cell's complaints and its recalls meet.
SYSTEM_FAMILIES = {
    "ENGINE AND ENGINE COOLING": "ENGINE",
    "SERVICE BRAKES, HYDRAULIC": "SERVICE BRAKES",
    "SERVICE BRAKES, AIR": "SERVICE BRAKES",
    "SERVICE BRAKES, ELECTRIC": "SERVICE BRAKES",
    "FUEL SYSTEM, GASOLINE": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, DIESEL": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, OTHER": "FUEL/PROPULSION SYSTEM",
    "HYBRID PROPULSION SYSTEM": "FUEL/PROPULSION SYSTEM",
    "VISIBILITY": "VISIBILITY/WIPER",
    "TRACTION CONTROL SYSTEM": "ELECTRONIC STABILITY CONTROL (ESC)",
    "COMMUNICATIONS": "COMMUNICATION",
    "OTHER": "UNKNOWN OR OTHER",
}
COMPLAINTS_FILE = "complaints.parquet"
CELL_MONTHS_FILE = "cell_months.parquet"
ALERTS_FILE = "alerts.parquet"
REPORT_FILE = "alerts.md"
METRICS_FILE = "alerts.json"
AGE_EDGES = (6, 12, 24, 48, 96)  # months since sales start; bins for the GLM
FEATURES_NUMERIC = ("own_base", "mmy_other", "system_trend", "national")


@dataclass(frozen=True)
class AlertConfig:
    """Fixed before looking at recalls (step 4.5 evaluates them, it does not tune them)."""

    train_months: int = 36
    first_scored_year: int = 2017
    guard: int = 3  # months between the cell's baseline window and the scored month
    base_window: int = 12
    cusum_k: float = 0.5  # allowance, in standard deviations
    cusum_h: float = 5.0  # alarm threshold
    min_sd: float = 1.0  # one complaint: tiny expected counts cannot make huge residuals
    l2: float = 1e-4


CONFIG = AlertConfig()


def system_family(component: pl.Expr) -> pl.Expr:
    """First level of an NHTSA component, upper case, with old and new names merged."""
    first = component.str.split(":").list.first().str.strip_chars().str.to_uppercase()
    first = first.str.replace(r"^SERVICE BRAKES, HYDRAULIC;.*$", "SERVICE BRAKES, HYDRAULIC")
    return first.replace(SYSTEM_FAMILIES)


def month_index(date: pl.Expr) -> pl.Expr:
    """Months since 2015-01 (0-based)."""
    return (date.dt.year() - BASE_YEAR) * 12 + date.dt.month() - 1


def month_date(index: pl.Expr) -> pl.Expr:
    """First day of the month for a month index."""
    return pl.date(BASE_YEAR + index // 12, index % 12 + 1, 1)


def last_complete_month(received: pl.Series) -> int:
    """Index of the last month fully covered by the snapshot."""
    last = received.max()
    m = (last.year - BASE_YEAR) * 12 + last.month - 1
    return m if last.day == calendar.monthrange(last.year, last.month)[1] else m - 1


def monthly_counts(complaints: pl.DataFrame) -> pl.DataFrame:
    """Complaint rows per cell and month of receipt (a complaint can name several systems)."""
    return (
        complaints.select(
            "make",
            "model",
            "model_year",
            system_family(pl.col("component")).alias("system"),
            month_index(pl.col("received_date")).alias("m"),
        )
        .group_by([*CELL, "m"])
        .agg(y=pl.len().cast(pl.Int32))
    )


def build_panel(counts: pl.DataFrame, last_m: int) -> pl.DataFrame:
    """Every month of every cell from its sales start (September of model year - 1) or first
    complaint, whichever is earlier, through the last complete month; missing months are 0."""
    first = counts.group_by(CELL).agg(first=pl.col("m").min())
    sales = ((pl.col("model_year") - 1 - BASE_YEAR) * 12 + 8).clip(lower_bound=0)
    cells = first.with_columns(start=pl.min_horizontal(sales, pl.col("first"))).drop("first")
    months = pl.DataFrame({"m": np.arange(last_m + 1, dtype=np.int32)})
    return (
        cells.join(months, how="cross")
        .filter(pl.col("m") >= pl.col("start"))
        .join(counts.filter(pl.col("m") <= last_m), on=[*CELL, "m"], how="left")
        .with_columns(pl.col("y").fill_null(0))
        .sort([*CELL, "m"])
    )


def _window(total: pl.Expr, by: list[str], oldest: int, newest: int) -> pl.Expr:
    """Sum over months [t - oldest, t - newest] from a per-group cumulative sum."""
    upper = total.shift(newest).over(by).fill_null(0) if newest else total
    return upper - total.shift(oldest + 1).over(by).fill_null(0)


def _group_windows(panel: pl.DataFrame, by: list[str], name: str, oldest: int, newest: int):
    """Window sums of a coarser group (vehicle, system or nation), joined back on (by, m)."""
    keys = [*by, "m"]
    grouped = panel.group_by(keys).agg(y=pl.col("y").sum()).sort(keys)
    if by:  # fill missing months inside each group so rows stay contiguous
        span = grouped.group_by(by).agg(lo=pl.col("m").min(), hi=pl.col("m").max())
        full = span.with_columns(m=pl.int_ranges("lo", pl.col("hi") + 1)).explode("m")
        grouped = full.select(keys).join(grouped, on=keys, how="left").fill_null(0).sort(keys)
    cum = pl.col("y").cum_sum().over(by) if by else pl.col("y").cum_sum()
    out = grouped.with_columns(cs=cum)
    shift = (lambda e, k: e.shift(k).over(by)) if by else (lambda e, k: e.shift(k))
    upper = shift(pl.col("cs"), newest).fill_null(0) if newest else pl.col("cs")
    lower = shift(pl.col("cs"), oldest + 1).fill_null(0)
    return out.select(*keys, (upper - lower).alias(name))


def add_features(panel: pl.DataFrame, cfg: AlertConfig = CONFIG) -> pl.DataFrame:
    """Past-only features of each cell-month, plus the two baseline scores."""
    panel = panel.with_columns(
        cs=pl.col("y").cum_sum().over(CELL),
        sq=(pl.col("y").cast(pl.Float64) ** 2).cum_sum().over(CELL),
    )
    cs, sq = pl.col("cs"), pl.col("sq")
    oldest = cfg.guard + cfg.base_window
    panel = panel.with_columns(
        own_base=_window(cs, CELL, oldest, cfg.guard + 1),
        own12=_window(cs, CELL, cfg.base_window, 1),
        own12_sq=_window(sq, CELL, cfg.base_window, 1),
        volume3=_window(cs, CELL, 2, 0),
    )
    vehicle = ["make", "model", "model_year"]
    panel = (
        panel.join(_group_windows(panel, vehicle, "mmy12", 12, 1), on=[*vehicle, "m"])
        .join(_group_windows(panel, ["system"], "system12", 12, 1), on=["system", "m"])
        .join(_group_windows(panel, [], "national3", 3, 1), on=["m"])
    )
    mean12 = pl.col("own12") / cfg.base_window
    sd12 = (pl.col("own12_sq") / cfg.base_window - mean12**2).clip(lower_bound=0).sqrt()
    age = pl.col("m") - ((pl.col("model_year") - 1 - BASE_YEAR) * 12 + 8)
    return panel.with_columns(
        own_base=pl.col("own_base").log1p(),
        mmy_other=(pl.col("mmy12") - pl.col("own12")).clip(lower_bound=0).log1p(),
        system_trend=pl.col("system12").log1p(),
        national=pl.col("national3").log1p(),
        age=age.clip(lower_bound=0),
        moy=pl.col("m") % 12,
        zscore=(pl.col("y") - mean12) / pl.max_horizontal(sd12, pl.lit(cfg.min_sd)),
    ).drop("cs", "sq", "own12_sq", "mmy12", "system12", "national3")


def design(frame: pl.DataFrame) -> np.ndarray:
    """GLM design matrix: numeric features, age bins and month-of-year dummies."""
    numeric = frame.select(FEATURES_NUMERIC).to_numpy().astype(np.float64)
    age = frame["age"].to_numpy()
    age_bins = np.digitize(age, AGE_EDGES)
    age_dummies = np.eye(len(AGE_EDGES) + 1)[age_bins][:, 1:]
    month_dummies = np.eye(12)[frame["moy"].to_numpy()][:, 1:]
    return np.hstack([numeric, age_dummies, month_dummies])


def nb_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    """NB2 overdispersion by moments: Var = mu + alpha mu^2 (0 means Poisson)."""
    return float(max(0.0, ((y - mu) ** 2 - mu).sum() / (mu**2).sum()))


def fit_expected(panel: pl.DataFrame, cfg: AlertConfig = CONFIG) -> tuple[pl.DataFrame, list]:
    """Rolling origin: each January, fit on the previous months and predict the year ahead."""
    from sklearn.linear_model import PoissonRegressor

    first_feature_m = cfg.guard + cfg.base_window  # earliest month with a full baseline window
    last_m = int(panel["m"].max())
    parts, fits = [], []
    for year in range(cfg.first_scored_year, BASE_YEAR + last_m // 12 + 1):
        y0 = (year - BASE_YEAR) * 12
        lo = max(first_feature_m, y0 - cfg.train_months)
        train = panel.filter(pl.col("m").is_between(lo, y0 - 1))
        test = panel.filter(pl.col("m").is_between(y0, y0 + 11))
        if test.is_empty():
            break
        model = PoissonRegressor(alpha=cfg.l2, max_iter=500)
        y_train = train["y"].to_numpy()
        model.fit(design(train), y_train)
        alpha = nb_alpha(y_train, model.predict(design(train)))
        mu = model.predict(design(test))
        parts.append(test.with_columns(mu=pl.Series(mu), alpha=pl.lit(alpha)))
        fits.append({"year": year, "train_rows": train.height, "alpha": alpha})
        log.info("GLM %d: %d training rows, alpha %.3f", year, train.height, alpha)
    return pl.concat(parts), fits


def cusum(z: np.ndarray, new_cell: np.ndarray, k: float) -> np.ndarray:
    """One-sided CUSUM S_t = max(0, S_{t-1} + z_t - k), restarted at each cell's first row."""
    out = np.empty_like(z)
    s = 0.0
    for i in range(len(z)):
        if new_cell[i]:
            s = 0.0
        s = max(0.0, s + z[i] - k)
        out[i] = s
    return out


def score(scored: pl.DataFrame, cfg: AlertConfig = CONFIG) -> pl.DataFrame:
    """Standardized residuals, CUSUM and alarm flag (cells sorted by month)."""
    scored = scored.sort([*CELL, "m"])
    sd = (pl.col("mu") + pl.col("alpha") * pl.col("mu") ** 2).sqrt()
    scored = scored.with_columns(
        residual=(pl.col("y") - pl.col("mu")) / pl.max_horizontal(sd, pl.lit(cfg.min_sd))
    )
    new_cell = scored.select(pl.struct(CELL).is_first_distinct()).to_series().to_numpy()
    s = cusum(scored["residual"].to_numpy(), new_cell, cfg.cusum_k)
    return scored.with_columns(cusum=pl.Series(s), alarm=pl.Series(s > cfg.cusum_h))


def first_alerts(scored: pl.DataFrame) -> pl.DataFrame:
    """One row per alarmed cell: first alarm month, alarmed months and peak CUSUM."""
    return (
        scored.filter(pl.col("alarm"))
        .group_by(CELL)
        .agg(
            first_alarm=month_date(pl.col("m").min()),
            alarm_months=pl.len(),
            peak_cusum=pl.col("cusum").max(),
        )
        .sort("first_alarm", *CELL)
    )


def calibration(scored: pl.DataFrame) -> list[dict]:
    """Observed vs expected complaints and Poisson deviance vs a naive mean, by scored year."""
    from sklearn.metrics import mean_poisson_deviance

    rows = []
    for (year,), part in scored.group_by((pl.col("m") // 12 + BASE_YEAR).alias("year")):
        y, mu = part["y"].to_numpy(), part["mu"].to_numpy().clip(1e-3)
        naive = (np.expm1(part["own_base"].to_numpy()) / 12).clip(1e-3)
        rows.append(
            {
                "year": int(year),
                "observed": int(y.sum()),
                "expected": float(mu.sum()),
                "deviance_glm": float(mean_poisson_deviance(y, mu)),
                "deviance_naive": float(mean_poisson_deviance(y, naive)),
            }
        )
    return sorted(rows, key=lambda r: r["year"])


def weibull_shape(miles: np.ndarray) -> tuple[float, float]:
    """Weibull MLE (location 0) of mileage at failure: shape beta and scale eta."""
    from scipy.stats import weibull_min

    beta, _, eta = weibull_min.fit(miles, floc=0)
    return float(beta), float(eta)


def weibull_table(complaints: pl.DataFrame, min_n: int = 30) -> pl.DataFrame:
    """Per cell with enough mileages: beta, 95 % interval and early / random / wear-out.

    Var(ln beta_hat) ~ 0.608 / n for the Weibull MLE. Mileage comes from complaints only (no
    surviving vehicles, no censoring), so beta describes the failure-mileage distribution,
    not the hazard of the whole fleet: a diagnostic, not a reliability estimate.
    """
    data = (
        complaints.filter(pl.col("miles").is_between(1, 500_000))
        .select(
            "make",
            "model",
            "model_year",
            system_family(pl.col("component")).alias("system"),
            "miles",
        )
        .group_by(CELL)
        .agg(pl.col("miles"))
        .filter(pl.col("miles").list.len() >= min_n)
    )
    rows = []
    for row in data.iter_rows(named=True):
        x = np.asarray(row.pop("miles"), dtype=np.float64)
        beta, eta = weibull_shape(x)
        half = 1.96 * np.sqrt(0.608 / len(x))
        lo, hi = beta * np.exp(-half), beta * np.exp(half)
        kind = "early-life" if hi < 1 else "wear-out" if lo > 1 else "random or unclear"
        rows.append(row | {"n": len(x), "beta": beta, "beta_lo": lo, "beta_hi": hi,
                           "eta_miles": eta, "pattern": kind})  # fmt: skip
    return pl.DataFrame(rows).sort(CELL)


def report(metrics: dict) -> str:
    """Markdown summary for reports/alerts.md."""
    cal = metrics["calibration"]
    lines = [
        "# Early-warning signals (step 4.4)",
        "",
        "Generated by `make train` (`src/fieldsignal/alerts.py`). Expected counts come from a "
        "Poisson GLM refitted every January on the previous 36 months with past-only features; "
        f"CUSUM with k = {metrics['config']['cusum_k']} and h = {metrics['config']['cusum_h']} "
        "on negative binomial standardized residuals. Thresholds were fixed before looking at "
        "recalls.",
        "",
        "| Measure | Value |",
        "|---|--:|",
        f"| Cells (make, model, model year, system) monitored | {metrics['cells']:,} |",
        f"| Cell-months scored ({metrics['first_month']} to {metrics['last_month']}) | "
        f"{metrics['cell_months']:,} |",
        f"| Cells with at least one alarm | {metrics['alarmed_cells']:,} "
        f"({metrics['alarmed_share']:.1%}) |",
        f"| Alarmed cell-months | {metrics['alarm_months']:,} ({metrics['alarm_rate']:.2%}) |",
        f"| Cells with a Weibull diagnostic (30+ mileages) | {metrics['weibull_cells']:,} |",
        "",
        "## Expected vs observed, out of sample",
        "",
        "| Year | Observed | Expected | Ratio | Deviance GLM | Deviance naive |",
        "|--:|--:|--:|--:|--:|--:|",
    ]
    for r in cal:
        lines.append(
            f"| {r['year']} | {r['observed']:,} | {r['expected']:,.0f} | "
            f"{r['expected'] / r['observed']:.2f} | {r['deviance_glm']:.4f} | "
            f"{r['deviance_naive']:.4f} |"
        )
    lines += [
        "",
        "Naive: the cell's own baseline window divided by 12. Mean Poisson deviance per "
        "cell-month (lower is better).",
        "",
        "## Weibull pattern of mileage at failure",
        "",
        "| Pattern | Cells |",
        "|---|--:|",
        *[f"| {k} | {v:,} |" for k, v in metrics["weibull_patterns"].items()],
        "",
    ]
    return "\n".join(lines)


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    """Panel, features, rolling GLM, CUSUM, baselines and Weibull; write tables and report."""
    cmpl = pl.read_parquet(
        processed_dir / COMPLAINTS_FILE,
        columns=["make", "model", "model_year", "component", "received_date", "miles"],
    )
    last_m = last_complete_month(cmpl["received_date"])
    panel = add_features(build_panel(monthly_counts(cmpl), last_m), cfg)
    predicted, fits = fit_expected(panel, cfg)
    monitored = predicted.filter(~pl.col("system").is_in(list(NOT_A_COMPONENT)))
    scored = score(monitored, cfg)
    alerts = first_alerts(scored)
    weibull = weibull_table(cmpl).filter(~pl.col("system").is_in(list(NOT_A_COMPONENT)))
    keep = [*CELL, "m", "y", "mu", "alpha", "residual", "cusum", "alarm", "volume3", "zscore"]
    out = scored.select(keep).with_columns(month=month_date(pl.col("m"))).drop("m")
    out.write_parquet(processed_dir / CELL_MONTHS_FILE)
    alerts.write_parquet(processed_dir / ALERTS_FILE)
    weibull.write_parquet(processed_dir / "weibull.parquet")
    metrics = {
        "config": asdict(cfg),
        "fits": fits,
        "cells": scored.select(CELL).n_unique(),
        "cell_months": scored.height,
        "first_month": str(out["month"].min())[:7],
        "last_month": str(out["month"].max())[:7],
        "alarmed_cells": alerts.height,
        "alarmed_share": alerts.height / scored.select(CELL).n_unique(),
        "alarm_months": int(scored["alarm"].sum()),
        "alarm_rate": float(scored["alarm"].mean()),
        "calibration": calibration(scored),
        "weibull_cells": weibull.height,
        "weibull_patterns": dict(weibull["pattern"].value_counts().sort("pattern").iter_rows()),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / REPORT_FILE).write_text(report(metrics), encoding="utf-8", newline="\n")
    (reports_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("alerts: %d cells alarmed of %d", alerts.height, metrics["cells"])
    return metrics
