"""Download and read NHTSA ODI complaints and recalls (public data of the U.S. government).

The flat files are tab-separated, with no header and no quoting; field names come from the
published dictionaries (CMPL.txt, RCL.txt). NHTSA refreshes the files daily, so a download is a
snapshot: data/raw/manifest.json records each file's SHA256, size and download time, and the
cached snapshot is reused while its checksum matches (`refresh=True` takes a new one).

Reading is lazy (Polars scan_csv on the extracted text). Personal fields (city, VIN, dealer
details, operator name) are never selected, so they never reach data/processed.
"""

from __future__ import annotations

import json
import logging
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from fieldsignal import pii
from fieldsignal.config import INTERIM, PROCESSED, RAW
from fieldsignal.io import download, sha256sum
from fieldsignal.schemas import COMPLAINTS_SCHEMA, RECALLS_SCHEMA

log = logging.getLogger(__name__)

BASE_URL = "https://static.nhtsa.gov/odi/ffdd/"
COMPLAINT_ZIPS = (
    "cmpl/COMPLAINTS_RECEIVED_2015-2019.zip",
    "cmpl/COMPLAINTS_RECEIVED_2020-2024.zip",
    "cmpl/COMPLAINTS_RECEIVED_2025-2026.zip",
)
RECALL_ZIP = "rcl/FLAT_RCL_POST_2010.zip"
DICTIONARIES = ("cmpl/CMPL.txt", "rcl/RCL.txt")
MANIFEST = "manifest.json"
COMPLAINTS_FILE = "complaints.parquet"
RECALLS_FILE = "recalls.parquet"

# Field order of CMPL.txt (51 fields, last updated 2026-04-30).
CMPL_FIELDS = [
    "CMPLID",
    "ODINO",
    "MFR_NAME",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "CRASH",
    "FAILDATE",
    "FIRE",
    "INJURED",
    "DEATHS",
    "COMPDESC",
    "CITY",
    "STATE",
    "VIN",
    "DATEA",
    "LDATE",
    "MILES",
    "OCCURENCES",
    "CDESCR",
    "CMPL_TYPE",
    "POLICE_RPT_YN",
    "PURCH_DT",
    "ORIG_OWNER_YN",
    "ANTI_BRAKES_YN",
    "CRUISE_CONT_YN",
    "NUM_CYLS",
    "DRIVE_TRAIN",
    "FUEL_SYS",
    "FUEL_TYPE",
    "TRANS_TYPE",
    "VEH_SPEED",
    "DOT",
    "TIRE_SIZE",
    "LOC_OF_TIRE",
    "TIRE_FAIL_TYPE",
    "ORIG_EQUIP_YN",
    "MANUF_DT",
    "SEAT_TYPE",
    "RESTRAINT_TYPE",
    "DEALER_NAME",
    "DEALER_TEL",
    "DEALER_CITY",
    "DEALER_STATE",
    "DEALER_ZIP",
    "PROD_TYPE",
    "REPAIRED_YN",
    "MEDICAL_ATTN",
    "VEHICLES_TOWED_YN",
    "STATE_OF_INCIDENT",
    "VEHICLE_OPERATOR",
]
# Field order of RCL.txt (29 fields, last updated 2025-05).
RCL_FIELDS = [
    "RECORD_ID",
    "CAMPNO",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "MFGCAMPNO",
    "COMPNAME",
    "MFGNAME",
    "BGMAN",
    "ENDMAN",
    "RCLTYPECD",
    "POTAFF",
    "ODATE",
    "INFLUENCED_BY",
    "MFGTXT",
    "RCDATE",
    "DATEA",
    "RPNO",
    "FMVSS",
    "DESC_DEFECT",
    "CONEQUENCE_DEFECT",
    "CORRECTIVE_ACTION",
    "NOTES",
    "RCL_CMPT_ID",
    "MFR_COMP_NAME",
    "MFR_COMP_DESC",
    "MFR_COMP_PTNO",
    "DO_NOT_DRIVE",
    "PARK_OUTSIDE",
]

# Kept fields: source name -> (snake_case name, kind). Everything else is dropped.
COMPLAINT_COLUMNS = {
    "CMPLID": ("complaint_id", "str"),
    "ODINO": ("odi_number", "str"),
    "MFR_NAME": ("manufacturer", "str"),
    "MAKETXT": ("make", "str"),
    "MODELTXT": ("model", "str"),
    "YEARTXT": ("model_year", "year"),
    "COMPDESC": ("component", "str"),
    "FAILDATE": ("fail_date", "date"),
    "LDATE": ("received_date", "date"),
    "MILES": ("miles", "int"),
    "CRASH": ("crash", "yn"),
    "FIRE": ("fire", "yn"),
    "INJURED": ("injured", "int"),
    "DEATHS": ("deaths", "int"),
    "MEDICAL_ATTN": ("medical_attention", "yn"),
    "VEHICLES_TOWED_YN": ("towed", "yn"),
    "POLICE_RPT_YN": ("police_report", "yn"),
    "CMPL_TYPE": ("complaint_type", "str"),
    "PROD_TYPE": ("product_type", "str"),
    "CDESCR": ("description", "str"),
}
RECALL_COLUMNS = {
    "RECORD_ID": ("record_id", "str"),
    "CAMPNO": ("campaign_number", "str"),
    "MFGNAME": ("manufacturer", "str"),
    "MAKETXT": ("make", "str"),
    "MODELTXT": ("model", "str"),
    "YEARTXT": ("model_year", "year"),
    "COMPNAME": ("component", "str"),
    "RCLTYPECD": ("recall_type", "str"),
    "RCDATE": ("report_received_date", "date"),
    "ODATE": ("owner_notification_date", "date"),
    "BGMAN": ("mfg_begin_date", "date"),
    "ENDMAN": ("mfg_end_date", "date"),
    "POTAFF": ("potentially_affected", "int"),
    "INFLUENCED_BY": ("influenced_by", "str"),
    "DESC_DEFECT": ("defect_summary", "str"),
    "CONEQUENCE_DEFECT": ("consequence_summary", "str"),
    "DO_NOT_DRIVE": ("do_not_drive", "yn"),
    "PARK_OUTSIDE": ("park_outside", "yn"),
}
PERSONAL_FIELDS = frozenset(
    {"CITY", "VIN", "DEALER_NAME", "DEALER_TEL", "DEALER_CITY", "DEALER_ZIP", "VEHICLE_OPERATOR"}
)


@dataclass(frozen=True)
class Scope:
    """What enters the project: vehicles, recent model years, complaints received since 2015."""

    since: date = date(2015, 1, 1)
    min_model_year: int = 2010
    product_type: str = "V"


SCOPE = Scope()


# ---------------------------------------------------------------- download


def snapshot(raw_dir: Path = RAW, refresh: bool = False) -> dict[str, dict]:
    """Download the files (or reuse the cached snapshot) and write the manifest."""
    path = raw_dir / MANIFEST
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest = {}
    for rel in (*DICTIONARIES, *COMPLAINT_ZIPS, RECALL_ZIP):
        name = rel.split("/")[-1]
        dest, entry = raw_dir / name, old.get(name)
        if refresh or entry is None or not dest.exists() or sha256sum(dest) != entry["sha256"]:
            download(BASE_URL + rel, dest, timeout=600)
            entry = {
                "url": BASE_URL + rel,
                "sha256": sha256sum(dest),
                "bytes": dest.stat().st_size,
                "downloaded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            log.info("downloaded %s (%d bytes)", name, entry["bytes"])
        manifest[name] = entry
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def extract(zip_path: Path, out_dir: Path = INTERIM) -> Path:
    """Extract the single text member of a ZIP (skipped when already extracted)."""
    with zipfile.ZipFile(zip_path) as zf:
        (info,) = zf.infolist()
        out = out_dir / info.filename
        if not (out.exists() and out.stat().st_size == info.file_size):
            out_dir.mkdir(parents=True, exist_ok=True)
            zf.extract(info, out_dir)
    return out


# ---------------------------------------------------------------- lazy reading


def scan_flat(paths: Path | list[Path], fields: list[str]) -> pl.LazyFrame:
    """Lazy scan of NHTSA flat files: tab-separated, no header, no quoting, all text."""
    return pl.scan_csv(
        paths,
        separator="\t",
        has_header=False,
        quote_char=None,
        schema=dict.fromkeys(fields, pl.String),
        encoding="utf8-lossy",
    )


def _typed(columns: dict[str, tuple[str, str]]) -> list[pl.Expr]:
    """Rename to snake_case and cast: dates YYYYMMDD, Y/N or Yes/No flags, counts, year."""
    out = []
    for source, (name, kind) in columns.items():
        text = pl.col(source).str.strip_chars()
        text = pl.when(text == "").then(None).otherwise(text)
        if kind == "date":
            expr = text.str.to_date("%Y%m%d", strict=False)
        elif kind == "yn":
            flag = text.str.to_uppercase()
            expr = pl.when(flag.is_in(["Y", "YES"])).then(True)
            expr = expr.when(flag.is_in(["N", "NO"])).then(False)
        elif kind == "int":
            expr = text.cast(pl.Int64, strict=False)
        elif kind == "year":
            year = text.cast(pl.Int32, strict=False)
            expr = pl.when(year == 9999).then(None).otherwise(year)
        else:
            expr = text
        out.append(expr.alias(name))
    return out


def plausible_fail_date() -> pl.Expr:
    """Failure date, null when before the year preceding the model year or after receipt."""
    earliest = pl.date(pl.col("model_year") - 1, 1, 1)
    fail = pl.col("fail_date")
    return pl.when(fail.is_between(earliest, pl.col("received_date"))).then(fail).alias("fail_date")


def complaints(lf: pl.LazyFrame, scope: Scope = SCOPE) -> pl.LazyFrame:
    """Vehicle complaints in scope, without personal fields, with implausible fail dates nulled."""
    return (
        lf.select(_typed(COMPLAINT_COLUMNS))
        .filter(
            (pl.col("product_type") == scope.product_type)
            & (pl.col("received_date") >= scope.since)
            & (pl.col("model_year") >= scope.min_model_year)
        )
        .with_columns(plausible_fail_date())
        .sort("received_date", "complaint_id")
    )


def recalls(lf: pl.LazyFrame, scope: Scope = SCOPE) -> pl.LazyFrame:
    """Vehicle recall records (one per campaign, make, model, year and component) in scope."""
    return (
        lf.select(_typed(RECALL_COLUMNS))
        .filter(
            (pl.col("recall_type") == scope.product_type)
            & (pl.col("report_received_date") >= scope.since)
            & (pl.col("model_year") >= scope.min_model_year)
        )
        .sort("report_received_date", "record_id")
    )


def summarize(cmpl: pl.DataFrame, rcl: pl.DataFrame) -> dict[str, object]:
    """Headline figures of the processed tables (for logs and data/README)."""
    return {
        "complaints": cmpl.height,
        "received": f"{cmpl['received_date'].min()} to {cmpl['received_date'].max()}",
        "model_years": f"{cmpl['model_year'].min()}-{cmpl['model_year'].max()}",
        "makes": cmpl["make"].n_unique(),
        "recall_records": rcl.height,
        "recall_campaigns": rcl["campaign_number"].n_unique(),
        "redacted_complaints": int((cmpl["pii_redactions"] > 0).sum()),
    }


def run(
    raw_dir: Path = RAW,
    interim_dir: Path = INTERIM,
    processed_dir: Path = PROCESSED,
    refresh: bool = False,
) -> dict[str, object]:
    """Snapshot, extract, scan lazily, scope, redact, validate and write the Parquet tables."""
    snapshot(raw_dir, refresh)
    texts = [extract(raw_dir / rel.split("/")[-1], interim_dir) for rel in COMPLAINT_ZIPS]
    cmpl = complaints(scan_flat(texts, CMPL_FIELDS)).collect(engine="streaming")
    rcl_text = extract(raw_dir / RECALL_ZIP.split("/")[-1], interim_dir)
    rcl = recalls(scan_flat(rcl_text, RCL_FIELDS)).collect(engine="streaming")
    cmpl, redactions = pii.redact(cmpl)
    log.info("redactions per rule (rows, matches): %s", redactions)
    cmpl, rcl = COMPLAINTS_SCHEMA.validate(cmpl), RECALLS_SCHEMA.validate(rcl)
    processed_dir.mkdir(parents=True, exist_ok=True)
    cmpl.write_parquet(processed_dir / COMPLAINTS_FILE)
    rcl.write_parquet(processed_dir / RECALLS_FILE)
    summary = summarize(cmpl, rcl)
    log.info("wrote %s and %s %s", COMPLAINTS_FILE, RECALLS_FILE, summary)
    return summary
