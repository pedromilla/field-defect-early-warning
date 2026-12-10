"""CLI entry point of the pipeline."""

from __future__ import annotations

import pytest

from fieldsignal.__main__ import STAGES, main


def test_cli_offers_the_four_stages() -> None:
    assert list(STAGES) == ["data", "features", "train", "evaluate"]


def test_cli_rejects_an_unknown_stage() -> None:
    """The CLI only runs the four pipeline stages."""
    with pytest.raises(SystemExit):
        main(["deploy"])
