"""Append-only record of every research run."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Trial:
    """One run, successful or not. Counts stay empty when the run failed."""

    run_at: str
    method: str
    status: str
    data: str
    spec: str
    holdout_start: str = ""
    windows: int | None = None
    candidates: int | None = None
    survivors: int | None = None


def append_trial(path: Path, trial: Trial) -> None:
    """Add one row to the ledger, writing the header when the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[column.name for column in fields(Trial)])
        if is_new:
            writer.writeheader()
        writer.writerow(asdict(trial))
