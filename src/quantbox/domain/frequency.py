"""Timeframe detection, so every calculation works on any bar size."""

import pandas as pd

SECONDS_PER_DAY = 86_400.0
DAYS_PER_YEAR = 365.25
SECONDS_PER_YEAR = DAYS_PER_YEAR * SECONDS_PER_DAY
MIN_WINDOW_BARS = 2


def validate_time_index(index: pd.Index) -> pd.DatetimeIndex:
    """Return the index if it is a strictly increasing DatetimeIndex of length >= 2.

    Raises:
        ValueError: If the index has the wrong type, order or length.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    if len(index) < 2:
        raise ValueError("at least two timestamps are required")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("timestamps must be sorted and unique")
    return index


def bar_spacing(index: pd.Index) -> pd.Timedelta:
    """Return the median gap between consecutive timestamps."""
    times = validate_time_index(index)
    return pd.Timedelta(times.to_series().diff().dropna().median())


def periods_per_year(index: pd.Index) -> float:
    """Return the observed number of bars per calendar year.

    Counting observed bars gives about 105,000 for 24/7 five-minute data and
    about 252 for exchange-traded daily data. Very short samples of markets with
    closed days are unreliable; pass an explicit value in that case.
    """
    times = validate_time_index(index)
    span_seconds = (times[-1] - times[0]).total_seconds()
    return (len(times) - 1) * SECONDS_PER_YEAR / span_seconds


def window_to_bars(window: int | str, bars_per_year: float) -> int:
    """Convert a rolling window to a number of bars.

    Args:
        window: A bar count, or a duration such as ``"1D"`` or ``"4h"``.
        bars_per_year: Observed bar density of the data.

    Raises:
        ValueError: If the window is shorter than two bars.
    """
    if isinstance(window, str):
        seconds = pd.Timedelta(window).total_seconds()
        bars = round(seconds * bars_per_year / SECONDS_PER_YEAR)
    else:
        bars = window
    if bars < MIN_WINDOW_BARS:
        raise ValueError(f"window {window!r} covers fewer than {MIN_WINDOW_BARS} bars")
    return bars
