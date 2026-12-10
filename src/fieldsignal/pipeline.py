"""Pipeline stages run by `python -m fieldsignal <stage>` (see the Makefile)."""

from __future__ import annotations

import logging

from fieldsignal import ingest

log = logging.getLogger(__name__)


def run_data() -> dict[str, object]:
    """Snapshot NHTSA complaints and recalls and write the processed Parquet tables (4.1-4.2)."""
    return ingest.run()


def run_features() -> dict[str, object]:
    """Failure-mode topics: embed a sample, fit BERTopic, assign every complaint (step 4.3)."""
    from fieldsignal import topics  # needs the nlp extra

    return topics.run()


def run_train() -> dict[str, object]:
    """Early-warning signals: rolling GLM, CUSUM, baselines and Weibull (step 4.4)."""
    from fieldsignal import alerts

    return alerts.run()


def run_evaluate() -> dict[str, object]:
    """Backtest against recalls (4.5), then the app tables and the generated docs (4.6)."""
    from fieldsignal import app_data, backtest, docs

    metrics = backtest.run()
    app_data.run()
    docs.run()
    return metrics
