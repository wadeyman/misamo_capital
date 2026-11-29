"""Where results live and how they are named: ``yyyy-mm-dd-<name>.<suffix>``."""

import re
from datetime import date
from pathlib import Path

RESULTS_DIR = Path("backtest/results")
NAME_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)?")
DATE_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"


def dated_path(directory: Path, name: str, suffix: str, day: date | None = None) -> Path:
    """Return the path for one output, creating the directory if needed.

    Args:
        directory: Results folder.
        name: One or two lower-case words joined by a hyphen.
        suffix: File extension without the dot.
        day: Date in the file name; today when omitted.

    Raises:
        ValueError: If the name is not one or two words.
    """
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"output name {name!r} must be one or two lower-case words")
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{(day or date.today()).isoformat()}-{name}.{suffix}"


def latest_path(directory: Path, name: str, suffix: str) -> Path:
    """Return the most recently dated output with this name.

    Raises:
        FileNotFoundError: If no such output exists.
    """
    matches = sorted(directory.glob(f"{DATE_GLOB}-{name}.{suffix}"))
    if not matches:
        raise FileNotFoundError(f"no dated {name}.{suffix} file in {directory}")
    return matches[-1]
