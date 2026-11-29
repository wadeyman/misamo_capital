"""Strategies turn a price panel into target portfolio weights.

A weight on row ``t`` may use prices up to and including bar ``t``. The backtest
engine applies it to the following bar.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


class Strategy(Protocol):
    """Anything that can propose target weights from prices."""

    @property
    def name(self) -> str:
        """Return a short label for reports."""
        ...

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return weights (fraction of equity) shaped like ``prices``, with no NaN."""
        ...


def _listed_count(prices: pd.DataFrame) -> pd.Series:
    """Return how many instruments have traded by each bar (at least 1)."""
    return prices.ffill().notna().sum(axis=1).clip(lower=1)


@dataclass(frozen=True, slots=True)
class EqualWeight:
    """Hold every listed instrument in equal weight; buy-and-hold for a single one."""

    @property
    def name(self) -> str:
        """Return the report label."""
        return "Equal weight"

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return 1/N weights across instruments listed so far."""
        listed = prices.ffill().notna().astype(float)
        return listed.div(_listed_count(prices), axis=0)


@dataclass(frozen=True, slots=True)
class MovingAverageCrossover:
    """Long when the fast average is above the slow one; windows are bar counts."""

    fast: int
    slow: int
    allow_short: bool = False

    def __post_init__(self) -> None:
        """Validate window lengths.

        Raises:
            ValueError: Unless ``1 <= fast < slow``.
        """
        if not 1 <= self.fast < self.slow:
            raise ValueError("windows must satisfy 1 <= fast < slow")

    @property
    def name(self) -> str:
        """Return the report label."""
        side = "long/short" if self.allow_short else "long only"
        return f"MA {self.fast}/{self.slow} {side}"

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return signals scaled by 1/N; flat until the slow window is full."""
        filled = prices.ffill()
        fast = filled.rolling(self.fast).mean()
        slow = filled.rolling(self.slow).mean()
        below = -1.0 if self.allow_short else 0.0
        signal = pd.DataFrame(
            np.where(fast > slow, 1.0, below), index=prices.index, columns=prices.columns
        ).where(slow.notna(), 0.0)
        return signal.div(_listed_count(prices), axis=0)
