"""Redaction of personal data in narratives, prefilter soundness and excerpts."""

from __future__ import annotations

import pandera.errors
import polars as pl
import pytest

from fieldsignal import pii
from fieldsignal.schemas import COMPLAINTS_SCHEMA

REDACT = [
    ("WRITE TO JANE.DOE@EXAMPLE.COM TODAY", "WRITE TO [email] TODAY", "email"),
    ("photos at https://imgur.com/a/xyz and www.site.org/p", "photos at [url] and [url]", "url"),
    ("SEEhttps://x.io/1", "SEE[url]", "url"),
    ("MY VIN IS 1HGCM82633A004352 OK", "MY VIN IS [vin] OK", "vin"),
    ("VIN: 1HGCM8263 STARTS", "VIN: [vin] STARTS", "vin_label"),
    ("CASE NUMBER: CAS-12345678 OPENED", "CASE NUMBER: [case] OPENED", "case_number"),
    ("Claim #98765432 denied", "Claim #[case] denied", "case_number"),
    ("CALL (555) 123-4567 NOW", "CALL [phone] NOW", "phone"),
    ("CALL (555)  123-4567 NOW", "CALL [phone] NOW", "phone"),  # two spaces
    ("CALL 555-123-4567 OR 555.123.4567", "CALL [phone] OR [phone]", "phone"),
    ("DIAL 1-800-555-1234.", "DIAL [phone].", "phone"),
    ("TEXT 5551234567", "TEXT [phone]", "phone"),
    ("AT (555) 123-45678) LATER", "AT [phone]) LATER", "phone"),  # a digit too many
    ("CARD 4111111111111111 CHARGED", "CARD [number] CHARGED", "long_number"),
    ("SPOKE WITH MR. SMITH AND Mrs Garcia", "SPOKE WITH [name] AND [name]", "name"),
    ("DEALER AT 4500 AUTO CENTER DR. FIXED IT", "DEALER AT [address] FIXED IT", "address"),
    ("towed to 1234 N Main St yesterday", "towed to [address] yesterday", "address"),
    ("THE CAR STALLED. *TR", "THE CAR STALLED.", "analyst_tag"),
]

KEEP = [
    "2019 FORD EXPLORER ST LOST POWER",
    "AT 45 MPH ROAD NOISE",
    "A 10 MINUTE DRIVE",
    "ENGINE MISS FIRE AT IDLE",
    "HAD A DR. APPOINTMENT",
    "IN CASE 2015 MODELS ARE AFFECTED",
    "THE VIN NUMBER WAS CHECKED",
    "AT 120,000 MILES",
    "RECALL 19V123000 WAS ISSUED",
    "MODEL YEARS 2015-2019",
    "THE DEALER (XXX) REFUSED",
]


@pytest.mark.parametrize(("raw", "clean", "rule"), REDACT)
def test_each_rule_redacts_its_pattern(raw: str, clean: str, rule: str) -> None:
    text, counts = pii.scrub(raw)
    assert text == clean
    assert rule in counts


@pytest.mark.parametrize("raw", KEEP)
def test_ordinary_vehicle_text_is_kept(raw: str) -> None:
    assert pii.scrub(raw) == (raw, {})


def test_prefilters_never_miss_a_python_match() -> None:
    """Each Rust prefilter is a superset of its rule: no match is skipped by the fast path."""
    texts = [r for r, _, _ in REDACT] + KEEP
    for rule in pii.RULES:
        flagged = pl.Series([pii._squeeze(t) for t in texts]).str.contains(rule.prefilter)
        for text, hit in zip(texts, flagged, strict=True):
            if rule.regex.search(pii._squeeze(text)):
                assert hit, (rule.name, text)


def test_series_matches_single_text_and_counts_rows() -> None:
    texts = [r for r, _, _ in REDACT] + KEEP + [None, "   "]
    clean, per_row, stats = pii.scrub_series(pl.Series(texts, dtype=pl.String))
    expected = [pii.scrub(t)[0] if t and t.strip() else None for t in texts]
    assert clean.to_list() == expected
    assert per_row.to_list()[: len(REDACT)] == [sum(pii.scrub(r)[1].values()) for r, _, _ in REDACT]
    assert per_row.to_list()[len(REDACT) :] == [0] * (len(KEEP) + 2)
    assert stats["phone"][0] == 6


def test_redaction_is_idempotent() -> None:
    for raw, _, _ in REDACT:
        once = pii.scrub(raw)[0]
        assert pii.scrub(once) == (once, {})


def test_excerpt_is_short_and_never_cuts_a_placeholder() -> None:
    words = " ".join(["BRAKE"] * 60)
    out = pii.excerpt(words)
    assert len(out) <= pii.EXCERPT_CHARS and out.endswith("…") and "BRAK…" not in out
    assert pii.excerpt("X" * 190 + " [phone] AND MORE TEXT").endswith("[phone]…")
    cut_inside = pii.excerpt("X" * 195 + " [phone] AND MORE TEXT")  # limit falls in "[phone]"
    assert "[" not in cut_inside and len(cut_inside) <= pii.EXCERPT_CHARS
    assert pii.excerpt("SHORT  TEXT ") == "SHORT TEXT"
    assert pii.excerpt(None) == ""


def test_contract_rejects_a_narrative_with_personal_data() -> None:
    df = pl.DataFrame(
        {"description": ["CALL 555-123-4567"], "pii_redactions": [0]},
        schema={"description": pl.String, "pii_redactions": pl.Int32},
    )
    leak_check = COMPLAINTS_SCHEMA.columns["description"]
    with pytest.raises(pandera.errors.SchemaError):
        leak_check.validate(df)
    leak_check.validate(pii.redact(df)[0])
