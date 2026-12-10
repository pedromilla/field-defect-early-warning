"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _run() -> AppTest:
    """Run the app script once and return the test handle."""
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_renders_without_errors() -> None:
    """App runs without exceptions and has exactly one title (single h1)."""
    at = _run()
    assert not at.exception
    assert len(at.title) == 1


def test_app_summary_follows_selection() -> None:
    """Changing the highlighted asset updates the text summary."""
    at = _run()
    at.selectbox[0].select("A02").run()
    assert not at.exception
    assert any("A02 averaged" in md.value for md in at.markdown)
