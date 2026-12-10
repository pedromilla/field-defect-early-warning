"""NHTSA ingestion: flat-file parsing, scope, personal fields, contracts and the snapshot cache."""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

import pandera.errors
import polars as pl
import pytest

from fieldsignal import ingest, pii
from fieldsignal.schemas import COMPLAINTS_SCHEMA, RECALLS_SCHEMA


def _line(fields: list[str], values: dict[str, str]) -> str:
    return "\t".join(values.get(f, "") for f in fields)


def _complaint(cmplid: str, **values: str) -> str:
    base = {
        "CMPLID": cmplid,
        "ODINO": "1" + cmplid,
        "MFR_NAME": "Maker Inc.",
        "MAKETXT": "MAKER",
        "MODELTXT": "SEDAN",
        "YEARTXT": "2018",
        "CRASH": "N",
        "FAILDATE": "20190301",
        "FIRE": "Y",
        "INJURED": "1",
        "DEATHS": "0",
        "COMPDESC": "ENGINE:COOLING",
        "CITY": "SPRINGFIELD",
        "VIN": "1ABCDEFGHIJ",
        "LDATE": "20190315",
        "MILES": "42000",
        "CDESCR": 'THE "ENGINE" STALLED.',
        "PROD_TYPE": "V",
        "DEALER_TEL": "5551234567",
        "VEHICLE_OPERATOR": "JANE DOE",
    }
    return _line(ingest.CMPL_FIELDS, base | values)


def _recall(record_id: str, **values: str) -> str:
    base = {
        "RECORD_ID": record_id,
        "CAMPNO": "19V123000",
        "MAKETXT": "MAKER",
        "MODELTXT": "SEDAN",
        "YEARTXT": "2018",
        "COMPNAME": "ENGINE:COOLING",
        "MFGNAME": "Maker Inc.",
        "RCLTYPECD": "V",
        "POTAFF": "1200",
        "RCDATE": "20190601",
        "DESC_DEFECT": "Coolant may leak.",
        "DO_NOT_DRIVE": "No",
        "PARK_OUTSIDE": "Yes",
    }
    return _line(ingest.RCL_FIELDS, base | values)


@pytest.fixture()
def flat(tmp_path: Path) -> tuple[Path, Path]:
    cmpl = tmp_path / "cmpl.txt"
    cmpl.write_text(
        "\n".join(
            [
                _complaint("1"),
                _complaint("2", PROD_TYPE="T"),  # tire: out of scope
                _complaint("3", LDATE="20141231"),  # received before 2015
                _complaint("4", YEARTXT="9999"),  # unknown model year
                _complaint("5", YEARTXT="2009"),  # model year before 2010
                _complaint("6", FAILDATE="02010210"),  # typo: implausible fail date
                _complaint("7", FAILDATE="20190401", CRASH="", MILES=""),  # fails after receipt
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rcl = tmp_path / "rcl.txt"
    rows = [_recall("10"), _recall("11", RCLTYPECD="E"), _recall("12", RCDATE="20141120")]
    rcl.write_bytes(("\r\n".join(rows) + "\r\n").encode("utf-8"))  # recalls use CRLF
    return cmpl, rcl


def test_complaints_scope_types_and_privacy(flat) -> None:
    cmpl = ingest.complaints(ingest.scan_flat(flat[0], ingest.CMPL_FIELDS)).collect()
    assert cmpl["complaint_id"].to_list() == ["1", "6", "7"]
    assert not {"city", "vin", "dealer_tel", "vehicle_operator"} & set(cmpl.columns)
    first = cmpl.row(0, named=True)
    assert first["received_date"] == date(2019, 3, 15) and first["model_year"] == 2018
    assert (first["fire"], first["crash"], first["injured"]) == (True, False, 1)
    assert first["description"] == 'THE "ENGINE" STALLED.'  # quotes are text, not quoting
    assert cmpl["fail_date"].to_list()[1:] == [None, None]
    assert cmpl.row(2, named=True)["crash"] is None and cmpl.row(2, named=True)["miles"] is None
    COMPLAINTS_SCHEMA.validate(pii.redact(cmpl)[0])


def test_recalls_scope_and_yes_no_flags(flat) -> None:
    rcl = ingest.recalls(ingest.scan_flat(flat[1], ingest.RCL_FIELDS)).collect()
    assert rcl["record_id"].to_list() == ["10"]
    row = rcl.row(0, named=True)
    assert (row["do_not_drive"], row["park_outside"]) == (False, True)  # last field before CRLF
    assert row["potentially_affected"] == 1200
    RECALLS_SCHEMA.validate(rcl)


def test_personal_fields_are_never_selected() -> None:
    assert set(ingest.CMPL_FIELDS) >= ingest.PERSONAL_FIELDS
    assert not ingest.PERSONAL_FIELDS & set(ingest.COMPLAINT_COLUMNS)
    assert len(ingest.CMPL_FIELDS) == 51 and len(ingest.RCL_FIELDS) == 29


def test_contract_rejects_duplicates_and_fail_after_receipt(flat) -> None:
    cmpl = ingest.complaints(ingest.scan_flat(flat[0], ingest.CMPL_FIELDS)).collect()
    cmpl = pii.redact(cmpl)[0]
    with pytest.raises(pandera.errors.SchemaError):
        COMPLAINTS_SCHEMA.validate(pl.concat([cmpl, cmpl.head(1)]))
    late = cmpl.with_columns(fail_date=pl.col("received_date") + pl.duration(days=1))
    with pytest.raises(pandera.errors.SchemaError):
        COMPLAINTS_SCHEMA.validate(late)


def test_snapshot_reuses_a_verified_file_and_refreshes_on_demand(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_download(url: str, dest: Path, **_) -> Path:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(f"{url} {len(calls)}", encoding="utf-8")
        return dest

    monkeypatch.setattr(ingest, "download", fake_download)
    first = ingest.snapshot(tmp_path)
    files = len(ingest.DICTIONARIES) + len(ingest.COMPLAINT_ZIPS) + 1
    assert len(calls) == files and set(first) == {
        "CMPL.txt",
        "RCL.txt",
        *(rel.split("/")[-1] for rel in (*ingest.COMPLAINT_ZIPS, ingest.RECALL_ZIP)),
    }
    assert ingest.snapshot(tmp_path) == first and len(calls) == files  # cached
    (tmp_path / "RCL.txt").write_text("changed", encoding="utf-8")
    ingest.snapshot(tmp_path)
    assert len(calls) == files + 1  # a file that no longer matches is downloaded again
    ingest.snapshot(tmp_path, refresh=True)
    assert len(calls) == 2 * files + 1
    saved = json.loads((tmp_path / ingest.MANIFEST).read_text(encoding="utf-8"))
    assert saved["RCL.txt"]["url"].endswith("rcl/RCL.txt") and len(saved["RCL.txt"]["sha256"]) == 64


def test_extract_writes_the_member_once(tmp_path) -> None:
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("A.txt", "x\ty\n")
    out = ingest.extract(zpath, tmp_path / "interim")
    mtime = out.stat().st_mtime_ns
    assert out.read_text(encoding="utf-8") == "x\ty\n"
    assert ingest.extract(zpath, tmp_path / "interim").stat().st_mtime_ns == mtime


def test_run_writes_redacted_tables_without_personal_fields(flat, tmp_path, monkeypatch) -> None:
    """End to end on synthetic ZIPs: scope, redaction, contracts and the two Parquet files."""
    raw, interim, processed = tmp_path / "raw", tmp_path / "interim", tmp_path / "processed"
    raw.mkdir()
    others = [tmp_path / f"other{i}.txt" for i in range(len(ingest.COMPLAINT_ZIPS) - 1)]
    for path in others:  # one complaint each, received before the scope starts
        path.write_text(_complaint("99", LDATE="20100101") + "\n", encoding="utf-8")
    pii_row = _complaint("8", CDESCR="CALL ME AT (555) 123-4567 OR JANE@EXAMPLE.COM. *TR")
    flat[0].write_text(flat[0].read_text(encoding="utf-8") + pii_row + "\n", encoding="utf-8")
    sources = [flat[0], *others, flat[1]]
    for rel, src in zip((*ingest.COMPLAINT_ZIPS, ingest.RECALL_ZIP), sources, strict=True):
        name = rel.split("/")[-1]
        with zipfile.ZipFile(raw / name, "w") as zf:
            zf.write(src, name.replace(".zip", ".txt"))
    monkeypatch.setattr(ingest, "snapshot", lambda *_: {})
    summary = ingest.run(raw, interim, processed)
    assert (summary["complaints"], summary["recall_records"], summary["redacted_complaints"]) == (
        4,
        1,
        1,
    )
    cmpl = pl.read_parquet(processed / ingest.COMPLAINTS_FILE)
    assert not {"city", "vin", "dealer_tel", "vehicle_operator"} & set(cmpl.columns)
    row = cmpl.filter(pl.col("complaint_id") == "8").row(0, named=True)
    assert row["description"] == "CALL ME AT [phone] OR [email]."
    assert row["pii_redactions"] == 3
    assert "JANE" not in " ".join(cmpl["description"].drop_nulls().to_list())
