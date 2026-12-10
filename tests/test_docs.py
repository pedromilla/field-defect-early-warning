"""Generated docs: blocks are injected in place and every figure comes from the reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fieldsignal import docs

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_inject_replaces_exactly_one_block() -> None:
    text = "a\n<!-- results:x:start -->\nold\n<!-- results:x:end -->\nb"
    assert docs.inject(text, "x", "new") == (
        "a\n<!-- results:x:start -->\nnew\n<!-- results:x:end -->\nb"
    )
    with pytest.raises(ValueError):
        docs.inject(text + text, "x", "new")


def test_blocks_quote_the_backtest_figures() -> None:
    r = docs.load(REPORTS)
    ev = r["backtest"]["evaluation"]
    k = r["backtest"]["config"]["headline_k"]
    precision = ev["methods"]["probability"][f"k{k}"]["precision"]
    assert f"{precision:.1%}" in docs.tldr(r, "en")
    assert f"{precision:.1%}".replace(".", ",").replace("%", "\xa0%") in docs.tldr(r, "es")
    table = docs.results(r, "en")
    assert all(docs.LABEL["en"][m] in table for m in docs.METHODS)


def test_readmes_are_in_sync_with_the_reports(tmp_path) -> None:
    """Refreshing a README copy changes nothing: the committed blocks are current."""
    root = REPORTS.parent
    r = docs.load(REPORTS)
    for name, lang in (("README.md", "en"), ("README.es.md", "es")):
        copy = tmp_path / name
        copy.write_text((root / name).read_text(encoding="utf-8"), encoding="utf-8")
        docs.refresh(copy, r, lang)
        assert copy.read_text(encoding="utf-8") == (root / name).read_text(encoding="utf-8")
    key = json.loads((REPORTS / "key_result.json").read_text(encoding="utf-8"))
    assert key["es"] == docs.key_result(r, "es")
