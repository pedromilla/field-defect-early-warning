"""Project paths and global settings."""

from __future__ import annotations

import os
from pathlib import Path

SEED: int = 42
MAX_VERSIONED_MB: float = 5.0

ROOT: Path = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA: Path = ROOT / "data"
RAW: Path = DATA / "raw"
INTERIM: Path = DATA / "interim"
PROCESSED: Path = DATA / "processed"
APP_DATA: Path = DATA / "app"
REPORTS: Path = ROOT / "reports"
FIGURES: Path = REPORTS / "figures"
