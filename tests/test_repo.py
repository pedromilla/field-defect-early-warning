"""Repository hygiene: pinned deps, exported requirements, versioned data size."""

from __future__ import annotations

import importlib.util
import re
import tomllib
from pathlib import Path

from fieldsignal.config import APP_DATA, MAX_VERSIONED_MB

ROOT = Path(__file__).resolve().parents[1]


def _export_module():
    """Load scripts/export_requirements.py as a module."""
    script = ROOT / "scripts" / "export_requirements.py"
    spec = importlib.util.spec_from_file_location("export_requirements", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_dependencies_are_pinned() -> None:
    """Every runtime and optional dependency uses an exact == pin."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = [d for group in project["optional-dependencies"].values() for d in group]
    deps = project["dependencies"] + extras
    unpinned = [d for d in deps if not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[\w.]+", d)]
    assert not unpinned


def test_requirements_txt_in_sync() -> None:
    """requirements.txt equals what `make requirements` would generate."""
    expected = _export_module().render()
    assert (ROOT / "requirements.txt").read_text(encoding="utf-8") == expected


def test_versioned_app_data_is_small() -> None:
    """Files under data/app/ stay below the versioning limit."""
    size_mb = sum(p.stat().st_size for p in APP_DATA.rglob("*") if p.is_file()) / 1e6
    assert size_mb < MAX_VERSIONED_MB
