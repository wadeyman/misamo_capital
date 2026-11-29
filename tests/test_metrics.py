"""Metrics checked against hand-calculated values."""

import math

import numpy as np
import pandas as pd
import pytest

from quantbox.domain.frequency import periods_per_year, window_to_bars
from quantbox.domain.metrics import (
    cagr,
    compute_metrics,
    longest_drawdown_bars,
    max_drawdown,
    sharpe_ratio,
    treynor_ratio,
)
from quantbox.domain.returns import rolling_return, rolling_volatility


def _series(values: list[float], freq: str = "D") -> pd.Series:
    """Return returns on a regular UTC time index."""
    index = pd.date_range("2026-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(("freq", "expected"), [("5min", 105_192.0), ("h", 8_766.0), ("D", 365.25)])
def test_periods_per_year_follows_timeframe(freq: str, expected: float) -> None:
    """The annualisation factor adapts to the bar size."""
    assert periods_per_year(_series([0.0] * 50, freq).index) == pytest.approx(expected)


def test_business_day_data_annualises_near_trading_days() -> None:
    """Exchange-traded daily data does not use 365 bars a year."""
    index = pd.bdate_range("2020-01-01", "2025-12-31")
    assert periods_per_year(index) == pytest.approx(261, abs=1)


def test_window_accepts_bars_or_duration() -> None:
    """A duration converts to the matching number of bars."""
    assert window_to_bars("1D", 105_192.0) == 288
    assert window_to_bars(10, 105_192.0) == 10
    with pytest.raises(ValueError, match="fewer than"):
        window_to_bars("1D", 365.25)


def test_drawdown_counts_loss_from_the_start() -> None:
    """A first-bar loss is a drawdown from the initial value."""
    returns = _series([-0.10, 0.05, -0.10, 0.50, -0.01])
    assert max_drawdown(returns) == pytest.approx(0.9 * 1.05 * 0.9 - 1.0)
    assert longest_drawdown_bars(returns) == 3


def test_sharpe_and_cagr() -> None:
    """Sharpe and CAGR match their definitions."""
    returns = _series([0.01, -0.005, 0.02, 0.0])
    values = returns.to_numpy()
    expected = values.mean() / values.std(ddof=1) * math.sqrt(4)
    assert sharpe_ratio(returns, 4) == pytest.approx(expected)
    assert cagr(returns, 4) == pytest.approx(np.prod(1 + values) - 1)


def test_treynor_and_beta_against_market() -> None:
    """A twice-levered market series has beta two."""
    market = _series([0.01, -0.02, 0.03, 0.005, -0.01])
    returns = market * 2.0
    metrics = compute_metrics(returns, 365.0, market)
    assert metrics.benchmark is not None
    assert metrics.benchmark.beta == pytest.approx(2.0)
    assert metrics.benchmark.alpha == pytest.approx(0.0, abs=1e-9)
    expected = float(returns.mean()) * 365.0 / 2.0
    assert treynor_ratio(returns, market, 365.0) == pytest.approx(expected)


def test_benchmark_with_other_bar_size_is_rejected() -> None:
    """Hourly market data cannot be matched to daily returns."""
    with pytest.raises(ValueError, match="bar size"):
        compute_metrics(_series([0.01] * 5), market_returns=_series([0.01] * 100, "h"))


def test_flat_returns_give_undefined_ratios() -> None:
    """Zero risk yields NaN rather than an error or infinity."""
    metrics = compute_metrics(_series([0.0] * 5))
    assert math.isnan(metrics.sharpe)
    assert math.isnan(metrics.calmar)
    assert metrics.max_drawdown == 0.0


def test_missing_returns_are_rejected() -> None:
    """NaN returns fail loudly."""
    with pytest.raises(ValueError, match="NaN"):
        compute_metrics(_series([0.01, float("nan"), 0.02]))


def test_rolling_windows() -> None:
    """Rolling return compounds and rolling volatility annualises."""
    returns = _series([0.10, 0.10, -0.50])
    assert rolling_return(returns, 2).iloc[1] == pytest.approx(0.21)
    assert rolling_return(returns, 2).iloc[2] == pytest.approx(-0.45)
    expected = float(returns.iloc[:2].std()) * 2.0
    assert rolling_volatility(returns, 2, 4.0).iloc[1] == pytest.approx(expected)
