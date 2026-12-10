"""CLI entry point: python -m fieldsignal {data,features,train,evaluate}."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from fieldsignal import pipeline

STAGES: dict[str, Callable[[], object]] = {
    "data": pipeline.run_data,
    "features": pipeline.run_features,
    "train": pipeline.run_train,
    "evaluate": pipeline.run_evaluate,
}


def main(argv: list[str] | None = None) -> int:
    """Parse the stage name and run it."""
    parser = argparse.ArgumentParser(prog="fieldsignal", description="Run a pipeline stage.")
    parser.add_argument("stage", choices=list(STAGES))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    STAGES[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
