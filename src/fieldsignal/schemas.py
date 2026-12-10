"""Data contracts (pandera) for the project tables."""

from __future__ import annotations

from datetime import date

import pandera.pandas as pa
import pandera.polars as pap
import polars as pl

from fieldsignal.pii import LEAK_PATTERNS

DEMO_SCHEMA = pa.DataFrameSchema(
    {
        "asset_id": pa.Column(str, pa.Check.str_matches(r"^A\d{2}$")),
        "period": pa.Column("datetime64[ns]"),
        "value": pa.Column(float, pa.Check.ge(0)),
    },
    unique=["asset_id", "period"],
    strict=True,
    coerce=True,
)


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
