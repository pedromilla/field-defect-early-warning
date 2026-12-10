"""Personal data in complaint narratives: regex redaction and short excerpts.

Each rule has a Python pattern (lookarounds allowed) and a Rust-regex prefilter that is a superset
of it: Polars marks candidate rows fast and Python rewrites only those, so the full table takes
seconds instead of minutes. Rules run in order on the text left by the previous ones.

Redacted: e-mail addresses, URLs, VINs (17 characters, or a code after the word VIN), case and
claim numbers, phone numbers, long digit runs, street addresses and titled names (Mr. Smith).
NHTSA analyst initials (*TR) are removed. Names without a title are not detected (no NER), and
NHTSA's own redactions (XXX) are kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import polars as pl

EXCERPT_CHARS = 200
_STOP = (
    r"(?:THE|A|AN|TO|IN|ON|AT|OF|FOR|AND|OR|WHILE|I|MY|WAS|WERE|IS|IT|WITH|FROM|BY|MPH|MILES?|"
    r"MINUTES?|MINS?|HOURS?|HRS?|TIMES?|DAYS?|WEEKS?|MONTHS?|YEARS?|SECONDS?|FEET|FT|KM|KPH|"
    r"DEGREES?|PERCENT|LBS?|POUNDS?|"
    # makes: "2019 FORD EXPLORER ST" is a model year and a trim, not an address
    r"FORD|CHEVROLET|CHEVY|GMC|BUICK|CADILLAC|CHRYSLER|DODGE|JEEP|RAM|LINCOLN|TESLA|HONDA|"
    r"ACURA|TOYOTA|LEXUS|NISSAN|INFINITI|SUBARU|MAZDA|MITSUBISHI|HYUNDAI|KIA|GENESIS|"
    r"VOLKSWAGEN|VW|AUDI|BMW|MINI|MERCEDES|VOLVO|PORSCHE|FIAT)"
)
_SUFFIX = (
    r"(?:ST|STREET|AVE|AVENUE|RD|ROAD|BLVD|BOULEVARD|DR|DRIVE|LN|LANE|HWY|HIGHWAY|PKWY|PARKWAY|"
    r"CT|COURT|PL|PLACE|CIR|CIRCLE|TER|TERRACE|TRL|TRAIL)"
)
_TITLES = r"(?:MR|MRS|MS|DR|Mr|Mrs|Ms|Dr)"
_NOT_NAME = r"(?!(?i:APPTS?|APPOINTMENTS?|AND|OFFICES?|VISITS?|TIRE|GASKET)\b)"  # not a person
_LABEL = r"(?:CASE|CLAIM|REFERENCE|REF|TICKET|FILE|CONFIRMATION)"


@dataclass(frozen=True)
class Rule:
    """A redaction: Python pattern, replacement and a Rust prefilter that finds every match."""

    name: str
    pattern: str
    replacement: str
    prefilter: str
    flags: int = 0
    regex: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regex", re.compile(self.pattern, self.flags))


RULES = (
    Rule("email", r"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", "[email]", "@", re.I),
    Rule("url", r"(?:https?://|www\.)\S*", "[url]", r"(?i)https?://|www\.", re.I),
    Rule(
        "vin_label",
        r"\b(VIN\b\s{0,3}(?:NUMBER|NO\.?|#)?\s{0,3}[:#]?\s{0,3})"
        r"(?=[A-HJ-NPR-Z]*\d)[A-HJ-NPR-Z0-9]{6,16}\b",
        r"\1[vin]",
        r"(?is)\bVIN\b.{0,32}\d",  # the code starts at most 16 characters after VIN
        re.I,
    ),
    Rule(
        "vin",
        r"\b(?=[A-HJ-NPR-Z]*\d)(?=\d*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{17}\b",
        "[vin]",
        r"[A-HJ-NPR-Z0-9]{17}",
    ),
    Rule(
        "case_number",
        rf"\b({_LABEL}\s{{0,3}}(?:NUMBER|NO\.?|#|ID)?\s{{0,3}}[:#]?\s{{0,3}})"
        r"[A-Z]{0,5}-?[A-Z0-9\-]{0,12}\d{5,}[A-Z0-9\-]*",
        r"\1[case]",
        rf"(?is)\b{_LABEL}.{{0,40}}\d{{5}}",  # the digits start at most 34 characters after it
        re.I,
    ),
    Rule("long_number", r"\b\d{12,19}\b", "[number]", r"\d{12}"),
    Rule(
        "phone",
        r"(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\b\d{3})[\s.\-]?\d{3}[\s.\-]\d{4,6}\b|\b1?\d{10}\b",
        "[phone]",
        r"\d{3}\)?[\s.\-]?\d{3}[\s.\-]\d{4}|\d{10}",
    ),
    Rule(
        "address",
        rf"\b\d{{2,6}}\s+(?:(?!{_STOP}\b)[A-Z][A-Z0-9'.]*\s+){{1,3}}{_SUFFIX}\b\.?",
        "[address]",
        # ASCII word boundaries: same rows as Unicode ones (a superset), six times faster.
        rf"(?i)(?-u:\b)\d{{2,6}}\s+(?:[A-Z][A-Z0-9'.]*\s+){{1,3}}{_SUFFIX}(?-u:\b)",
        re.I,
    ),
    Rule(
        "name",
        rf"\b{_TITLES}\.\s*{_NOT_NAME}[A-Z][A-Za-z'\-]+"
        rf"|\b(?:Mr|Mrs|Ms|Dr)\s+{_NOT_NAME}[A-Z][a-z][A-Za-z'\-]*",
        "[name]",
        rf"\b{_TITLES}\b",
    ),
    Rule("analyst_tag", r"\s*\*[A-Z]{2,3}\b", "", r"\*[A-Z]{2,3}\b"),
)

# Rust-regex guards for the data contract: none of these may survive redaction.
LEAK_PATTERNS = {
    "email": r"(?i)[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}",
    "url": r"(?i)https?://",
    "phone": r"\(\d{3}\)\s?\d{3}-\d{4}|\b\d{3}-\d{3}-\d{4}\b",
    "long_number": r"\b\d{12,19}\b",
}


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """Redacted text (whitespace collapsed first) and the number of matches per rule."""
    counts, text = {}, _squeeze(text)
    for rule in RULES:
        text, n = rule.regex.subn(rule.replacement, text)
        if n:
            counts[rule.name] = n
    return _squeeze(text), counts


def scrub_series(text: pl.Series) -> tuple[pl.Series, pl.Series, dict[str, tuple[int, int]]]:
    """Redact a text column: clean text, redactions per row, and (rows, matches) per rule.

    Whitespace is collapsed before the rules (a phone split by two spaces must still match).
    """
    text = text.fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    per_row = pl.Series("pii_redactions", [0] * text.len(), dtype=pl.Int32)
    stats = {}
    for rule in RULES:
        idx = text.str.contains(rule.prefilter).arg_true()
        if idx.len() == 0:
            continue
        done = [rule.regex.subn(rule.replacement, s) for s in text.gather(idx).to_list()]
        hits = pl.Series([n for _, n in done], dtype=pl.Int32)
        text = text.scatter(idx, pl.Series([s for s, _ in done], dtype=pl.String))
        per_row = per_row.scatter(idx, per_row.gather(idx) + hits)
        stats[rule.name] = (int((hits > 0).sum()), int(hits.sum()))
    clean = text.str.replace_all(r"\s+", " ").str.strip_chars().to_frame("text")
    clean = clean.select(pl.when(pl.col("text") != "").then(pl.col("text"))).to_series()
    return clean, per_row, stats


def redact(df: pl.DataFrame, column: str = "description") -> tuple[pl.DataFrame, dict]:
    """Replace the narrative with its redacted version and add pii_redactions."""
    clean, per_row, stats = scrub_series(df[column])
    return df.with_columns(clean.alias(column), per_row), stats


def excerpt(text: str | None, limit: int = EXCERPT_CHARS) -> str:
    """At most `limit` characters, cut at a word boundary, never inside a [placeholder]."""
    if not text:
        return ""
    text = _squeeze(text)
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    if cut.rfind("[") > cut.rfind("]"):
        cut = cut[: cut.rfind("[")]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:.-") + "…"
