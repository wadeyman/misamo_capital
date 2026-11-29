"""Return, equity, drawdown and rolling-window series utilities.

All returns are simple per-bar returns expressed as fractions (0.01 = 1%).
"""

import numpy as np
import pandas as pd

from quantbox.domain.frequency import bar_spacing, validate_time_index

SPACING_TOLERANCE = 0.01


def validate_returns(returns: pd.Series) -> pd.Series:
    """Return the series if it is a clean, time-indexed return series.

    Raises:
        ValueError: On a bad index, missing or infinite values, or losses beyond -100%.
    """
    validate_time_index(returns.index)
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("returns must not contain NaN or infinite values")
    if (values < -1.0).any():
        raise ValueError("a simple return cannot be below -1")
    return returns


def simple_returns(prices: pd.Series) -> pd.Series:
    """Return bar-to-bar returns of a price series, skipping bars next to a gap.

    Raises:
        ValueError: If any available price is not positive.
    """
    if (prices.dropna() <= 0).any():
        raise ValueError("prices must be positive")
    return prices.pct_change(fill_method=None).dropna()


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Return account value after each bar, compounding from ``initial``."""
    return initial * (1.0 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Return the fractional fall from the running peak (<= 0), including the start value."""
    growth = equity_curve(returns)
    peak = growth.cummax().clip(lower=1.0)
    return growth / peak - 1.0


def rolling_return(returns: pd.Series, window_bars: int) -> pd.Series:
    """Return the compounded return over each trailing window (NaN until full)."""
    log_growth = np.log1p(returns.clip(lower=-1.0 + np.finfo(float).eps))
    return pd.Series(
        np.expm1(log_growth.rolling(window_bars).sum()), index=returns.index, name=returns.name
    )


def rolling_volatility(returns: pd.Series, window_bars: int, bars_per_year: float) -> pd.Series:
    """Return annualised standard deviation over each trailing window (NaN until full)."""
    return returns.rolling(window_bars).std() * float(np.sqrt(bars_per_year))


def align_benchmark(returns: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return strategy and market returns on their shared timestamps.

    Both series must use the same bar size: matching a daily market series to
    intraday strategy returns would silently compare different holding periods.

    Raises:
        ValueError: If bar sizes differ or fewer than two timestamps are shared.
    """
    clean = benchmark.dropna()
    ours, theirs = bar_spacing(returns.index), bar_spacing(clean.index)
    if abs(ours - theirs) > ours * SPACING_TOLERANCE:
        raise ValueError(f"benchmark bar size {theirs} differs from strategy bar size {ours}")
    shared = returns.index.intersection(clean.index)
    if len(shared) < 2:
        raise ValueError("benchmark and strategy share fewer than two timestamps")
    return returns.loc[shared], clean.loc[shared]
