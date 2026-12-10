"""Data contracts (pandera) for the project tables."""

from __future__ import annotations

from datetime import date

import pandera.polars as pap
import polars as pl

from fieldsignal.pii import LEAK_PATTERNS

# ---------------------------------------------------------------- NHTSA tables (Polars)

_YEAR = pap.Column(pl.Int32, pap.Check.in_range(2010, 2030))
_FLAG = pap.Column(pl.Boolean, nullable=True)
_COUNT = pap.Column(pl.Int64, pap.Check.ge(0), nullable=True)
_DATE = pap.Column(pl.Date, nullable=True)
_TEXT = pap.Column(pl.String, nullable=True)


def _no_match(pattern: str, name: str) -> pap.Check:
    """Column check: no value contains the pattern (personal data left after redaction)."""
    return pap.Check(
        lambda data: data.lazyframe.select(
            ~pl.col(data.key).str.contains(pattern).fill_null(False)
        ),
        name=f"no_{name}",
    )


_NO_LEAKS = [_no_match(pattern, name) for name, pattern in LEAK_PATTERNS.items()]

COMPLAINTS_SCHEMA = pap.DataFrameSchema(
    {
        "complaint_id": pap.Column(pl.String, pap.Check.str_matches(r"^\d+$"), unique=True),
        "odi_number": pap.Column(pl.String, pap.Check.str_matches(r"^\d+$")),
        "manufacturer": _TEXT,
        "make": pap.Column(pl.String),
        "model": pap.Column(pl.String),
        "model_year": _YEAR,
        "component": pap.Column(pl.String),
        "fail_date": _DATE,
        "received_date": pap.Column(pl.Date, pap.Check.ge(date(2015, 1, 1))),
        "miles": _COUNT,
        "crash": _FLAG,
        "fire": _FLAG,
        "injured": _COUNT,
        "deaths": _COUNT,
        "medical_attention": _FLAG,
        "towed": _FLAG,
        "police_report": _FLAG,
        "complaint_type": _TEXT,
        "product_type": pap.Column(pl.String, pap.Check.eq("V")),
        "description": pap.Column(pl.String, _NO_LEAKS, nullable=True),
        "pii_redactions": pap.Column(pl.Int32, pap.Check.ge(0)),
    },
    checks=[
        pap.Check(
            lambda data: data.lazyframe.select(
                pl.col("fail_date").is_null() | (pl.col("fail_date") <= pl.col("received_date"))
            ),
            name="fail_date_not_after_received_date",
        )
    ],
    strict=True,
    ordered=True,
)

RECALLS_SCHEMA = pap.DataFrameSchema(
    {
        "record_id": pap.Column(pl.String, pap.Check.str_matches(r"^\d+$"), unique=True),
        "campaign_number": pap.Column(pl.String, pap.Check.str_matches(r"^\d{2}V[0-9A-Z]+$")),
        "manufacturer": _TEXT,
        "make": pap.Column(pl.String),
        "model": pap.Column(pl.String),
        "model_year": _YEAR,
        "component": pap.Column(pl.String),
        "recall_type": pap.Column(pl.String, pap.Check.eq("V")),
        "report_received_date": pap.Column(pl.Date, pap.Check.ge(date(2015, 1, 1))),
        "owner_notification_date": _DATE,
        "mfg_begin_date": _DATE,
        "mfg_end_date": _DATE,
        "potentially_affected": _COUNT,
        "influenced_by": _TEXT,
        "defect_summary": _TEXT,
        "consequence_summary": _TEXT,
        "do_not_drive": _FLAG,
        "park_outside": _FLAG,
    },
    strict=True,
    ordered=True,
)


# ---------------------------------------------------------------- app tables (data/app)

APP_FAILURE_MAP_SCHEMA = pap.DataFrameSchema(
    {
        "x": pap.Column(pl.Float32),
        "y": pap.Column(pl.Float32),
        "topic": pap.Column(pl.Int64),
        "label": pap.Column(pl.String),
        "failure_mode": pap.Column(pl.Boolean),
        "system": pap.Column(pl.String),
        "model_year": _YEAR,
        "excerpt": pap.Column(
            pl.String,
            [pap.Check.str_length(max_value=200), *_NO_LEAKS],  # restriction: 200 characters
            nullable=True,
        ),
    },
    strict=True,
)
APP_TOPK_SCHEMA = pap.DataFrameSchema(
    {
        "rank": pap.Column(pl.UInt32, pap.Check.ge(1), unique=True),
        "make": pap.Column(pl.String),
        "model": pap.Column(pl.String),
        "model_year": _YEAR,
        "system": pap.Column(pl.String),
        "probability": pap.Column(pl.Float64, pap.Check.in_range(0, 1)),
        "severity": pap.Column(pl.Float64, pap.Check.in_range(0, 1)),
        "priority": pap.Column(pl.Float64, pap.Check.ge(0)),
        "cusum": pap.Column(pl.Float32, pap.Check.ge(0)),
        "drivers": pap.Column(pl.String),
    },
    strict=True,
)
