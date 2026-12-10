"""Backtest against recalls, recall probability and priority (step 4.5).

A cell's recall date is the first Part 573 report received by NHTSA for its make, model, model
year and system family. A cell is scored only before that month (complaints that follow a
recall notice never count) and the label of month t is "recall reported in months t+1 to t+6".

Every method ranks the cells of each month and the team reviews the top k:
- CUSUM (step 4.4), complaint volume of the last 3 months and the 12-month z-score;
- LightGBM P(recall within 6 months), refitted every January on rows whose labels were already
  known (month <= January - 7), with fixed parameters;
- priority = P x severity, where severity is the cell's share of complaints with a crash, fire,
  injury or death, shrunk toward the national share.

All methods are compared on the same test months. SHAP values come from LightGBM's TreeSHAP.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal.alerts import BASE_YEAR, CELL, CELL_MONTHS_FILE, month_index, system_family
from fieldsignal.config import PROCESSED, REPORTS, SEED

log = logging.getLogger(__name__)

RECALLS_FILE = "recalls.parquet"
COMPLAINTS_FILE = "complaints.parquet"
SCORES_FILE = "backtest_scores.parquet"
PRIORITY_FILE = "priority_latest.parquet"
REPORT_FILE = "backtest.md"
METRICS_FILE = "backtest.json"
METHODS = ("cusum", "volume3", "zscore", "probability", "priority")
METHOD_LABEL = {
    "cusum": "CUSUM on GLM residuals (step 4.4)",
    "volume3": "Baseline: complaints in the last 3 months",
    "zscore": "Baseline: z-score vs the previous 12 months",
    "probability": "LightGBM P(recall within 6 months)",
    "priority": "Priority = P x severity",
}
FEATURES = (
    "y",
    "mu",
    "residual",
    "cusum",
    "volume3",
    "zscore",
    "log_total",
    "age",
    "model_year",
    "severity",
    "severe12",
    "vehicle_recalls",
    "make_recalls24",
    "system_code",
)


@dataclass(frozen=True)
class BacktestConfig:
    """Fixed before the first run: no tuning on the test months."""

    horizon: int = 6  # months ahead for the label
    test_start: str = "2022-01"
    ks: tuple[int, ...] = (10, 25, 50)
    headline_k: int = 25  # about six cells a week
    lookback: int = 12  # months before a recall in which a flag counts as detection
    shrink: float = 10.0  # pseudo-complaints of national severity in the severity estimate
    negative_rate: float = 0.1  # negatives kept for training (weighted back)
    seed: int = SEED


CONFIG = BacktestConfig()


def _month(s: str) -> int:
    year, month = (int(x) for x in s.split("-"))
    return (year - BASE_YEAR) * 12 + month - 1


def recall_events(recalls: pl.DataFrame) -> pl.DataFrame:
    """First recall per cell: month index, campaign and whether it is severe.

    Severe: fire in the consequence summary, or a do-not-drive or park-outside advisory (almost
    every summary mentions a crash, so crash is not discriminating).
    """
    severe = (
        pl.col("consequence_summary").str.contains(r"(?i)\bfire")
        | pl.col("do_not_drive").fill_null(False)
        | pl.col("park_outside").fill_null(False)
    )
    return (
        recalls.with_columns(
            system=system_family(pl.col("component")),
            rm=month_index(pl.col("report_received_date")),
            severe=severe.fill_null(False),
        )
        .sort("report_received_date")
        .group_by(CELL)
        .agg(pl.col("rm").first(), pl.col("campaign_number").first(), pl.col("severe").first())
    )


def label_rows(cell_months: pl.DataFrame, events: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """Months before each cell's first recall, with the label 'recall in t+1..t+horizon'."""
    rows = cell_months.with_columns(m=month_index(pl.col("month"))).join(
        events.select(*CELL, "rm", "severe"), on=CELL, how="left"
    )
    rows = rows.filter(pl.col("rm").is_null() | (pl.col("m") < pl.col("rm")))
    ahead = pl.col("rm") - pl.col("m")
    return rows.with_columns(
        label=ahead.is_between(1, horizon).fill_null(False),
        label_severe=(ahead.is_between(1, horizon) & pl.col("severe")).fill_null(False),
    )


def complaint_monthly(complaints: pl.DataFrame) -> pl.DataFrame:
    """Complaints and severe complaints (crash, fire, injury or death) per cell-month."""
    severe = (
        pl.col("crash").fill_null(False)
        | pl.col("fire").fill_null(False)
        | (pl.col("injured").fill_null(0) > 0)
        | (pl.col("deaths").fill_null(0) > 0)
    )
    return (
        complaints.select(
            "make",
            "model",
            "model_year",
            system_family(pl.col("component")).alias("system"),
            month_index(pl.col("received_date")).alias("m"),
            severe.alias("severe"),
        )
        .group_by([*CELL, "m"])
        .agg(cnt=pl.len().cast(pl.Int32), sev=pl.col("severe").sum().cast(pl.Int32))
    )


def add_features(
    rows: pl.DataFrame, monthly: pl.DataFrame, events_all: pl.DataFrame, p0: float, shrink: float
) -> pl.DataFrame:
    """Features known at the end of month t: complaints received up to t (since 2015) and
    recalls reported up to t."""
    cum = (
        monthly.sort([*CELL, "m"])
        .with_columns(
            cnt_cum=pl.col("cnt").cum_sum().over(CELL), sev_cum=pl.col("sev").cum_sum().over(CELL)
        )
        .sort("m")
    )
    rows = rows.sort("m").join_asof(
        cum.select(*CELL, "m", "cnt_cum", "sev_cum"), on="m", by=CELL, strategy="backward"
    )
    rows = rows.with_columns(m12=pl.col("m") - 12).join_asof(
        cum.select(*CELL, pl.col("m").alias("mm"), pl.col("sev_cum").alias("sev_cum12")),
        left_on="m12",
        right_on="mm",
        by=CELL,
        strategy="backward",
    )
    total, sev_total = pl.col("cnt_cum").fill_null(0), pl.col("sev_cum").fill_null(0)
    rows = rows.with_columns(
        log_total=total.log1p(),
        severity=(sev_total + shrink * p0) / (total + shrink),
        severe12=sev_total - pl.col("sev_cum12").fill_null(0),
        age=pl.col("m") - ((pl.col("model_year") - 1 - BASE_YEAR) * 12 + 8),
        system_code=pl.col("system").cast(pl.Categorical).to_physical().cast(pl.Int32),
    )
    # Recalls already reported (any system) for the same vehicle, and by the make in 24 months.
    vehicle = ["make", "model", "model_year"]
    by_vehicle = (
        events_all.group_by([*vehicle, "rm"])
        .agg(n=pl.len())
        .sort([*vehicle, "rm"])
        .with_columns(vehicle_recalls=pl.col("n").cum_sum().over(vehicle))
        .sort("rm")
    )
    make_cum = (
        events_all.group_by(["make", "rm"])
        .agg(n=pl.len())
        .sort(["make", "rm"])
        .with_columns(cum=pl.col("n").cum_sum().over("make"))
        .sort("rm")
    )
    rows = rows.join_asof(
        by_vehicle.select(*vehicle, "rm", "vehicle_recalls"),
        left_on="m",
        right_on="rm",
        by=vehicle,
        strategy="backward",
    )
    rows = rows.join_asof(
        make_cum.select("make", pl.col("rm").alias("rm_a"), pl.col("cum").alias("make_all")),
        left_on="m",
        right_on="rm_a",
        by="make",
        strategy="backward",
    )
    rows = rows.with_columns(m24=pl.col("m") - 24).join_asof(
        make_cum.select("make", pl.col("rm").alias("rm_b"), pl.col("cum").alias("make_old")),
        left_on="m24",
        right_on="rm_b",
        by="make",
        strategy="backward",
    )
    rows = rows.with_columns(
        pl.col("vehicle_recalls").fill_null(0),
        make_recalls24=pl.col("make_all").fill_null(0) - pl.col("make_old").fill_null(0),
    )
    drop = [
        "cnt_cum",
        "sev_cum",
        "sev_cum12",
        "m12",
        "mm",
        "make_all",
        "make_old",
        "m24",
        "rm_right",
        "rm_a",
        "rm_b",
    ]
    return rows.drop(drop, strict=False).sort(["m", *CELL])


def _lgbm_params(seed: int) -> dict:
    return {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": seed,
        "verbose": -1,
        "num_threads": 4,
    }


def train_lgbm(train: pl.DataFrame, cfg: BacktestConfig = CONFIG):
    """LightGBM on all positives and a weighted sample of negatives."""
    import lightgbm as lgb

    rng = np.random.default_rng(cfg.seed)
    label = train["label"].to_numpy()
    keep = label | (rng.random(len(label)) < cfg.negative_rate)
    weight = np.where(label[keep], 1.0, 1.0 / cfg.negative_rate)
    x = train.select(FEATURES).to_numpy()[keep]
    data = lgb.Dataset(
        x,
        label[keep].astype(int),
        weight=weight,
        feature_name=list(FEATURES),
        categorical_feature=["system_code"],
        free_raw_data=True,
    )
    return lgb.train(_lgbm_params(cfg.seed), data, num_boost_round=300)


def rolling_probability(rows: pl.DataFrame, cfg: BacktestConfig = CONFIG):
    """Each January from the test start: fit on labeled past rows, predict the year."""
    start = _month(cfg.test_start)
    last = int(rows["m"].max())
    parts, fits = [], []
    for y0 in range(start, last + 1, 12):
        train = rows.filter(pl.col("m") <= y0 - 1 - cfg.horizon)
        test = rows.filter(pl.col("m").is_between(y0, y0 + 11))
        booster = train_lgbm(train, cfg)
        p = booster.predict(test.select(FEATURES).to_numpy())
        parts.append(test.with_columns(probability=pl.Series(p)))
        fits.append(
            {
                "year": BASE_YEAR + y0 // 12,
                "train_rows": train.height,
                "train_positives": int(train["label"].sum()),
            }
        )
        log.info(
            "LightGBM %d: %d rows, %d positives",
            fits[-1]["year"],
            train.height,
            fits[-1]["train_positives"],
        )
    return pl.concat(parts), fits


def precision_at_k(scored: pl.DataFrame, method: str, k: int, label: str = "label") -> float:
    """Mean over months of the share of the top-k cells with a recall in the next 6 months."""
    top = (
        scored.sort([method, *CELL], descending=[True, *[False] * len(CELL)], nulls_last=True)
        .group_by("m", maintain_order=True)
        .head(k)
    )
    return float(top.group_by("m").agg(pl.col(label).mean())[label].mean())


def monthly_precision(scored: pl.DataFrame, method: str, k: int) -> pl.DataFrame:
    """Precision of the top k of each month (one row per month)."""
    top = (
        scored.sort([method, *CELL], descending=[True, *[False] * len(CELL)], nulls_last=True)
        .group_by("m", maintain_order=True)
        .head(k)
    )
    return top.group_by("m").agg(pl.col("label").mean().alias(method)).sort("m")


def paired_difference(scored: pl.DataFrame, a: str, b: str, k: int, seed: int = SEED) -> dict:
    """Mean monthly precision@k of a minus b, with a 95 % bootstrap interval over months."""
    both = monthly_precision(scored, a, k).join(monthly_precision(scored, b, k), on="m")
    diff = (both[a] - both[b]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(4000, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "a": a,
        "b": b,
        "k": k,
        "difference": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "months": len(diff),
    }


def detections(
    scored: pl.DataFrame, events: pl.DataFrame, method: str, k: int, lookback: int
) -> pl.DataFrame:
    """One row per detected recall: first top-k month in the look-back window and the lead."""
    ranked = (
        scored.sort([method, *CELL], descending=[True, *[False] * len(CELL)], nulls_last=True)
        .group_by("m", maintain_order=True)
        .head(k)
    )
    flagged = ranked.join(events.select(*CELL, "rm"), on=CELL).filter(
        pl.col("m").is_between(pl.col("rm") - lookback, pl.col("rm") - 1)
    )
    return (
        flagged.group_by([*CELL, "rm"])
        .agg(first_flag=pl.col("m").min())
        .with_columns(lead=pl.col("rm") - pl.col("first_flag"))
    )


def detection(scored: pl.DataFrame, events: pl.DataFrame, method: str, k: int, lookback: int):
    """Number of detected recalls and their median lead in months."""
    first = detections(scored, events, method, k, lookback)
    return first.height, (float(first["lead"].median()) if first.height else None)


def eligible_recalls(scored: pl.DataFrame, events: pl.DataFrame, lookback: int):
    """Recalls of scored cells whose whole look-back window lies inside the test months."""
    first, last = int(scored["m"].min()), int(scored["m"].max())
    return events.filter(pl.col("rm").is_between(first + lookback, last + 1)).join(
        scored.select(CELL).unique(), on=CELL, how="semi"
    )


def evaluate(scored: pl.DataFrame, events: pl.DataFrame, cfg: BacktestConfig = CONFIG) -> dict:
    """Precision@k (any and severe recalls), detected recalls and median lead per method."""
    eligible = eligible_recalls(scored, events, cfg.lookback)
    out = {
        "recalls_evaluated": eligible.height,
        "severe_recalls_evaluated": int(eligible["severe"].sum()),
        "methods": {},
    }
    for method in METHODS:
        res = {}
        for k in cfg.ks:
            hits, lead = detection(scored, eligible, method, k, cfg.lookback)
            res[f"k{k}"] = {
                "precision": precision_at_k(scored, method, k),
                "precision_severe": precision_at_k(scored, method, k, "label_severe"),
                "detected": hits,
                "detected_share": hits / max(eligible.height, 1),
                "median_lead_months": lead,
            }
        out["methods"][method] = res
    out["prevalence"] = float(scored["label"].mean())
    k = cfg.headline_k
    best = max(("volume3", "zscore"), key=lambda m: out["methods"][m][f"k{k}"]["precision"])
    out["comparisons"] = [
        paired_difference(scored, "probability", best, k, cfg.seed),
        paired_difference(scored, "cusum", best, k, cfg.seed),
        paired_difference(scored, "priority", "probability", k, cfg.seed),
    ]
    return out


def threshold_alarms(scored: pl.DataFrame, events: pl.DataFrame, lookback: int) -> dict:
    """CUSUM above h (step 4.4 alarm) as a yes/no rule, without a capacity limit."""
    eligible = eligible_recalls(scored, events, lookback)
    alarmed = scored.filter(pl.col("alarm")).join(eligible.select(*CELL, "rm"), on=CELL)
    hit = alarmed.filter(pl.col("m").is_between(pl.col("rm") - lookback, pl.col("rm") - 1))
    lead = hit.group_by(CELL).agg(lead=(pl.col("rm") - pl.col("m")).max())
    onsets = scored.sort([*CELL, "m"]).filter(
        pl.col("alarm") & ~pl.col("alarm").shift(1).over(CELL).fill_null(False)
    )
    return {
        "alarmed_cell_months_per_month": float(scored["alarm"].sum() / scored["m"].n_unique()),
        "recalls_detected": lead.height,
        "recalls_detected_share": lead.height / max(eligible.height, 1),
        "median_lead_months": float(lead["lead"].median()) if lead.height else None,
        "alarm_onsets": onsets.height,
        "onsets_followed_by_recall_6m": float(onsets["label"].mean()) if onsets.height else None,
    }


def shap_summary(booster, rows: pl.DataFrame, n: int = 50_000, seed: int = SEED) -> list:
    """Mean |SHAP| per feature on a sample of rows (TreeSHAP from LightGBM)."""
    sample = rows.sample(min(n, rows.height), seed=seed)
    contrib = booster.predict(sample.select(FEATURES).to_numpy(), pred_contrib=True)[:, :-1]
    imp = np.abs(contrib).mean(axis=0)
    return sorted(
        ({"feature": f, "mean_abs_shap": float(v)} for f, v in zip(FEATURES, imp, strict=True)),
        key=lambda d: -d["mean_abs_shap"],
    )


def latest_priority(booster, rows: pl.DataFrame) -> pl.DataFrame:
    """Every cell of the last month ranked by priority, with P, severity and top SHAP drivers."""
    last = rows.filter(pl.col("m") == rows["m"].max())
    x = last.select(FEATURES).to_numpy()
    p = booster.predict(x)
    contrib = booster.predict(x, pred_contrib=True)[:, :-1]
    order = np.argsort(-contrib, axis=1)[:, :3]
    drivers = [", ".join(FEATURES[j] for j in row) for row in order]
    out = last.select(*CELL, "month", "y", "cusum", "severity").with_columns(
        probability=pl.Series(p), drivers=pl.Series(drivers)
    )
    return out.with_columns(priority=pl.col("probability") * pl.col("severity")).sort(
        "priority", descending=True
    )


def report(metrics: dict, cfg: BacktestConfig = CONFIG) -> str:
    """Markdown summary for reports/backtest.md."""
    k = f"k{cfg.headline_k}"
    lines = [
        "# Backtest against recalls (step 4.5)",
        "",
        "Generated by `make evaluate` (`src/fieldsignal/backtest.py`). Test months "
        f"{metrics['test_first']} to {metrics['test_last']}; a cell counts only before its first "
        f"recall; label: recall reported in the next {cfg.horizon} months. Each month every "
        f"method ranks the cells and the team reviews the top k (headline k = {cfg.headline_k}, "
        "about six a week). Detected: the cell reached the top k in the "
        f"{cfg.lookback} months before its recall; lead: months from the first such flag.",
        "",
        f"Recall linkage: {metrics['link']['recalled_cells']:,} recalled cells (make, model, year, "
        f"system); {metrics['link']['monitored_share']:.1%} of them have complaints (the rest are "
        "mostly trailers, motorhomes and equipment nobody complained about). "
        f"{metrics['evaluation']['recalls_evaluated']:,} recalls fall in the test period "
        f"({metrics['evaluation']['severe_recalls_evaluated']:,} severe: fire, do not drive or "
        f"park outside). Base rate: {metrics['evaluation']['prevalence']:.3%} of cell-months.",
        "",
        f"| Method | Precision@{cfg.headline_k} | Severe precision@{cfg.headline_k} | "
        f"Recalls detected | Median lead (months) |",
        "|---|--:|--:|--:|--:|",
    ]
    for method, res in metrics["evaluation"]["methods"].items():
        r = res[k]
        lead = "—" if r["median_lead_months"] is None else f"{r['median_lead_months']:.0f}"
        lines.append(
            f"| {METHOD_LABEL[method]} | {r['precision']:.1%} | {r['precision_severe']:.1%} | "
            f"{r['detected']:,} ({r['detected_share']:.1%}) | {lead} |"
        )
    lines += [
        "",
        "Precision by capacity (any recall):",
        "",
        "| Method | " + " | ".join(f"k = {x}" for x in cfg.ks) + " |",
        "|---|" + "--:|" * len(cfg.ks),
    ]
    for method, res in metrics["evaluation"]["methods"].items():
        cells = " | ".join(f"{res[f'k{x}']['precision']:.1%}" for x in cfg.ks)
        lines.append(f"| {METHOD_LABEL[method]} | {cells} |")
    lines += [
        "",
        f"Paired by month (difference in precision@{cfg.headline_k}, 95 % bootstrap interval "
        "over test months):",
        "",
    ]
    for c in metrics["evaluation"]["comparisons"]:
        lines.append(
            f"- {METHOD_LABEL[c['a']]} minus {METHOD_LABEL[c['b']].lower()}: "
            f"{c['difference']:+.1%} ({c['ci_low']:+.1%} to {c['ci_high']:+.1%})."
        )
    t = metrics["threshold"]
    lines += [
        "",
        "## CUSUM alarm as a yes/no rule (no capacity limit)",
        "",
        f"- Alarmed cell-months per month: {t['alarmed_cell_months_per_month']:,.0f}.",
        f"- Recalls with an alarm in the {cfg.lookback} months before: "
        f"{t['recalls_detected']:,} ({t['recalls_detected_share']:.1%}), median lead "
        f"{t['median_lead_months']:.0f} months.",
        f"- Alarm onsets: {t['alarm_onsets']:,}; followed by a recall within "
        f"{cfg.horizon} months: {t['onsets_followed_by_recall_6m']:.1%}.",
        "",
        "## What drives P (mean |SHAP|, last model)",
        "",
        "| Feature | Mean abs SHAP |",
        "|---|--:|",
        *[f"| `{d['feature']}` | {d['mean_abs_shap']:.3f} |" for d in metrics["shap"][:10]],
        "",
    ]
    return "\n".join(lines)


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    """Link recalls, label, add features, score every method, evaluate and write outputs."""
    recalls = pl.read_parquet(processed_dir / RECALLS_FILE)
    complaints = pl.read_parquet(
        processed_dir / COMPLAINTS_FILE,
        columns=[
            "make",
            "model",
            "model_year",
            "component",
            "received_date",
            "crash",
            "fire",
            "injured",
            "deaths",
        ],
    )
    cell_months = pl.read_parquet(processed_dir / CELL_MONTHS_FILE)
    events = recall_events(recalls)
    monitored = cell_months.select(CELL).unique()
    linked = events.join(monitored, on=CELL, how="semi")
    rows = label_rows(cell_months, events, cfg.horizon)
    test_start = _month(cfg.test_start)
    monthly = complaint_monthly(complaints)
    before = monthly.filter(pl.col("m") < test_start)
    p0 = float(before["sev"].sum() / before["cnt"].sum())  # national share, pre-test only
    rows = add_features(rows, monthly, events, p0, cfg.shrink)
    last_labeled = int(rows["m"].max()) - cfg.horizon
    labeled = rows.filter(pl.col("m") <= last_labeled)
    test, fits = rolling_probability(labeled, cfg)
    test = test.with_columns(priority=pl.col("probability") * pl.col("severity"))
    evaluation = evaluate(test, linked, cfg)
    threshold = threshold_alarms(test, linked, cfg.lookback)
    final = train_lgbm(labeled, cfg)
    priority = latest_priority(final, rows)
    month = lambda e: e.cast(pl.String).str.slice(0, 7)  # noqa: E731
    metrics = {
        "config": asdict(cfg),
        "link": {
            "recall_records": recalls.height,
            "recalled_cells": events.height,
            "monitored_recalled_cells": linked.height,
            "monitored_share": linked.height / events.height,
        },
        "test_first": test.select(month(pl.col("month").min())).item(),
        "test_last": test.select(month(pl.col("month").max())).item(),
        "test_cell_months": test.height,
        "fits": fits,
        "evaluation": evaluation,
        "threshold": threshold,
        "shap": shap_summary(final, labeled),
        "latest_month": priority.select(month(pl.col("month").max())).item(),
    }
    keep = [
        *CELL,
        "month",
        "label",
        "label_severe",
        "cusum",
        "volume3",
        "zscore",
        "probability",
        "severity",
        "priority",
    ]
    test.select(keep).write_parquet(processed_dir / SCORES_FILE)
    priority.write_parquet(processed_dir / PRIORITY_FILE)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / REPORT_FILE).write_text(report(metrics, cfg), encoding="utf-8", newline="\n")
    (reports_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("backtest: %s", json.dumps(evaluation["methods"]["probability"][f"k{cfg.headline_k}"]))
    return metrics
