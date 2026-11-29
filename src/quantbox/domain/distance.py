"""Distance method: pair instruments whose rescaled prices travel together."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class PairDistance:
    """Two instruments and the sum of squared gaps between their rescaled prices."""

    first: str
    second: str
    distance: float


def normalise(prices: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
    """Divide each instrument's prices by its base price.

    Args:
        prices: Close prices, shape (timestamps, instruments).
        base: One positive price per instrument, normally the formation start.
    """
    return prices.div(base[prices.columns], axis=1)


def rank_pairs(normalised: pd.DataFrame) -> list[PairDistance]:
    """Return every pair ordered from the smallest distance to the largest.

    Args:
        normalised: Rescaled formation prices without gaps.

    Raises:
        ValueError: If fewer than two instruments or any value is missing.
    """
    if normalised.shape[1] < 2:
        raise ValueError("at least two instruments are needed to form a pair")
    values = normalised.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("normalised prices must not contain gaps")
    names = [str(name) for name in normalised.columns]
    pairs: list[PairDistance] = []
    for position, name in enumerate(names[:-1]):
        gaps = values[:, position + 1 :] - values[:, [position]]
        totals = np.square(gaps).sum(axis=0)
        pairs.extend(
            PairDistance(name, other, float(total))
            for other, total in zip(names[position + 1 :], totals, strict=True)
        )
    return sorted(pairs, key=lambda pair: (pair.distance, pair.first, pair.second))
