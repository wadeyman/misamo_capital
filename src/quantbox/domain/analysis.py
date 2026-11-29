"""Turn saved screening results into the figures worth looking at."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantbox.domain.distance import normalise
from quantbox.domain.spreads import FloatArray

DISTANCE = "distance"
JOHANSEN = "johansen"


@dataclass(frozen=True, slots=True)
class NullRange:
    """One real value beside the mean and 5th to 95th percentile of the null runs."""

    method: str
    group: str
    real: float
    mean: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class SpreadPath:
    """The z-score of one spread through its formation and test windows."""

    method: str
    instruments: tuple[str, ...]
    test_start: pd.Timestamp
    z: pd.Series
    entry_z: float
    exit_z: float


def measure_label(method: str, group: str, subset: str, measure: str) -> str:
    """Return the name of one group measure in the null-control table."""
    return f"{method}: {group}, {subset}: {measure}"


def gap_label(method: str) -> str:
    """Return the name of the selected-minus-baseline measure in the null-control table."""
    return f"{method}: selected minus baseline reversion rate"


def null_range(table: pd.DataFrame, label: str, method: str, group: str) -> NullRange:
    """Read one measure from the null-control table.

    Raises:
        ValueError: If the table does not hold exactly one row with that name.
    """
    rows = table[table["measure"] == label]
    if len(rows) != 1:
        raise ValueError(f"null-control table needs exactly one row named {label!r}")
    row = rows.iloc[0]
    return NullRange(
        method,
        group,
        float(row["real"]),
        float(row["null_mean"]),
        float(row["null_p05"]),
        float(row["null_p95"]),
    )


def window_reversion(candidates: pd.DataFrame) -> pd.DataFrame:
    """Count candidates and returning excursions for each window and group.

    Returns:
        Frame indexed by (window, group) with ``candidates``, ``excursions``,
        ``reverted`` and ``reversion_rate`` (NaN without excursions).
    """
    table = candidates.groupby(["window", "group"]).agg(
        candidates=("instruments", "size"),
        excursions=("excursions", "sum"),
        reverted=("reverted", "sum"),
    )
    table["reversion_rate"] = table["reverted"] / table["excursions"].where(table["excursions"] > 0)
    return table


def spread_values(prices: pd.DataFrame, method: str, weights: Sequence[float]) -> FloatArray:
    """Rebuild a candidate's spread from prices that start at its formation window.

    Args:
        prices: Close prices of the candidate's instruments, columns in saved order.
        method: ``"distance"`` or ``"johansen"``.
        weights: Saved portfolio weights, used by the Johansen spread.

    Raises:
        ValueError: On an unknown method.
    """
    if method == DISTANCE:
        rescaled = normalise(prices, prices.iloc[0])
        return (rescaled.iloc[:, 0] - rescaled.iloc[:, 1]).to_numpy(dtype=float)
    if method == JOHANSEN:
        logs = np.log(prices.to_numpy(dtype=float))
        return np.asarray(logs @ np.asarray(weights, dtype=float), dtype=float)
    raise ValueError(f"unknown method {method!r}")
