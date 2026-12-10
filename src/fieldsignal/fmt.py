"""Number formats for the docs and the app: 88.8% / 192,032 (en) or 88,8 % / 192.032 (es)."""

from __future__ import annotations

MINUS = chr(0x2212)  # typographic minus
NBSP = chr(0xA0)  # keeps "88,8 %" on one line


def pct(value: float, lang: str = "es", signed: bool = False, decimals: int = 1) -> str:
    """Percentage, e.g. 88.8% (en) or 88,8 % (es)."""
    text = f"{value:+.{decimals}%}" if signed else f"{value:.{decimals}%}"
    if lang == "es":
        text = text.replace(".", ",").replace("%", NBSP + "%")
    return text.replace("-", MINUS)


def num(value: float, lang: str = "es", decimals: int = 0) -> str:
    """Number with thousands separators, e.g. 192,032 (en) or 192.032 (es)."""
    text = f"{value:,.{decimals}f}"
    if lang == "es":
        text = text.replace(",", "_").replace(".", ",").replace("_", ".")
    return text.replace("-", MINUS)
