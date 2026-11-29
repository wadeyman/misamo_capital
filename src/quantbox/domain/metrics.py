"""Performance and risk metrics from per-bar simple returns.

Annualised figures use the observed bars per year, so any timeframe works.
Risk-free rates are annual fractions. Undefined ratios are returned as NaN.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantbox.domain.frequency import DAYS_PER_YEAR, periods_per_year
from quantbox.domain.returns import align_benchmark, drawdown, validate_returns

EPSILON = 1e-12
TAIL_QUANTILE = 0.05


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    """Statistics of a strategy relative to a market return series."""

    periods: int
    benchmark_total_return: float
    beta: float
    alpha: float
    treynor: float
    correlation: float
    tracking_error: float
    information_ratio: float


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Standard performance statistics.

    ``value_at_risk_95`` and ``expected_shortfall_95`` are per-bar returns, so
    a negative number is a loss. ``max_drawdown`` is zero or negative.
    """

    periods: int
    years: float
    periods_per_year: float
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_bars: int
    max_drawdown_days: float
    calmar: float
    hit_rate: float
    profit_factor: float
    skew: float
    excess_kurtosis: float
    value_at_risk_95: float
    expected_shortfall_95: float
    benchmark: BenchmarkMetrics | None


def _ratio(numerator: float, denominator: float) -> float:
    """Return the quotient, or NaN when the denominator is effectively zero."""
    return numerator / denominator if abs(denominator) > EPSILON else math.nan


def _excess(returns: pd.Series, risk_free_rate: float, bars_per_year: float) -> pd.Series:
    """Return per-bar returns above the compounded per-bar risk-free rate."""
    per_bar = float((1.0 + risk_free_rate) ** (1.0 / bars_per_year) - 1.0)
    return returns - per_bar


def total_return(returns: pd.Series) -> float:
    """Return the compounded return over the whole sample."""
    return float(np.prod(1.0 + returns.to_numpy(dtype=float)) - 1.0)


def cagr(returns: pd.Series, bars_per_year: float) -> float:
    """Return the compound annual growth rate (infinite if it overflows)."""
    growth = 1.0 + total_return(returns)
    if growth <= 0:
        return -1.0
    with np.errstate(over="ignore"):
        return float(np.expm1(np.log(growth) * bars_per_year / len(returns)))


def annualised_volatility(returns: pd.Series, bars_per_year: float) -> float:
    """Return the annualised sample standard deviation."""
    return float(returns.std()) * math.sqrt(bars_per_year)


def sharpe_ratio(returns: pd.Series, bars_per_year: float, risk_free_rate: float = 0.0) -> float:
    """Return annualised mean excess return per unit of total volatility."""
    excess = _excess(returns, risk_free_rate, bars_per_year)
    return _ratio(float(excess.mean()), float(excess.std())) * math.sqrt(bars_per_year)


def sortino_ratio(returns: pd.Series, bars_per_year: float, risk_free_rate: float = 0.0) -> float:
    """Return annualised mean excess return per unit of downside deviation."""
    excess = _excess(returns, risk_free_rate, bars_per_year).to_numpy(dtype=float)
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    return _ratio(float(excess.mean()), downside) * math.sqrt(bars_per_year)


def max_drawdown(returns: pd.Series) -> float:
    """Return the largest peak-to-trough fall as a negative fraction."""
    return float(drawdown(returns).min())


def longest_drawdown_bars(returns: pd.Series) -> int:
    """Return the longest run of consecutive bars spent below the previous peak."""
    underwater = drawdown(returns) < -EPSILON
    runs = underwater.astype(int).groupby((~underwater).cumsum()).sum()
    return int(runs.max())


def calmar_ratio(returns: pd.Series, bars_per_year: float) -> float:
    """Return CAGR divided by the size of the maximum drawdown."""
    return _ratio(cagr(returns, bars_per_year), abs(max_drawdown(returns)))


def beta(returns: pd.Series, market_returns: pd.Series) -> float:
    """Return the slope of strategy returns on market returns over shared bars."""
    ours, market = align_benchmark(returns, market_returns)
    return _ratio(float(ours.cov(market)), float(market.var()))


def treynor_ratio(
    returns: pd.Series,
    market_returns: pd.Series,
    bars_per_year: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Return annualised mean excess return per unit of market beta.

    A negative beta flips the sign, so read the ratio together with beta.
    """
    ours, _ = align_benchmark(returns, market_returns)
    annual_excess = float(_excess(ours, risk_free_rate, bars_per_year).mean()) * bars_per_year
    return _ratio(annual_excess, beta(returns, market_returns))


def benchmark_metrics(
    returns: pd.Series,
    market_returns: pd.Series,
    bars_per_year: float,
    risk_free_rate: float = 0.0,
) -> BenchmarkMetrics:
    """Return market-relative statistics over the shared timestamps."""
    ours, market = align_benchmark(returns, market_returns)
    slope = beta(ours, market)
    excess_ours = float(_excess(ours, risk_free_rate, bars_per_year).mean())
    excess_market = float(_excess(market, risk_free_rate, bars_per_year).mean())
    active = ours - market
    tracking_error = annualised_volatility(active, bars_per_year)
    spread = float(ours.std()) * float(market.std())
    return BenchmarkMetrics(
        periods=len(ours),
        benchmark_total_return=total_return(market),
        beta=slope,
        alpha=(excess_ours - slope * excess_market) * bars_per_year,
        treynor=treynor_ratio(ours, market, bars_per_year, risk_free_rate),
        correlation=_ratio(float(ours.cov(market)), spread),
        tracking_error=tracking_error,
        information_ratio=_ratio(float(active.mean()) * bars_per_year, tracking_error),
    )


def compute_metrics(
    returns: pd.Series,
    bars_per_year: float | None = None,
    market_returns: pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """Return all standard statistics for a return series.

    Args:
        returns: Per-bar simple returns indexed by time.
        bars_per_year: Annualisation factor; inferred from the index when omitted.
        market_returns: Market series of the same bar size, needed for beta and Treynor.
        risk_free_rate: Annual risk-free rate as a fraction.
    """
    validate_returns(returns)
    density = periods_per_year(returns.index) if bars_per_year is None else bars_per_year
    active = returns[returns != 0]
    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())
    tail = float(returns.quantile(TAIL_QUANTILE))
    longest = longest_drawdown_bars(returns)
    relative = (
        None
        if market_returns is None
        else benchmark_metrics(returns, market_returns, density, risk_free_rate)
    )
    return PerformanceMetrics(
        periods=len(returns),
        years=len(returns) / density,
        periods_per_year=density,
        total_return=total_return(returns),
        cagr=cagr(returns, density),
        annual_volatility=annualised_volatility(returns, density),
        sharpe=sharpe_ratio(returns, density, risk_free_rate),
        sortino=sortino_ratio(returns, density, risk_free_rate),
        max_drawdown=max_drawdown(returns),
        max_drawdown_bars=longest,
        max_drawdown_days=longest * DAYS_PER_YEAR / density,
        calmar=calmar_ratio(returns, density),
        hit_rate=_ratio(float((active > 0).sum()), float(len(active))),
        profit_factor=_ratio(gains, losses),
        skew=float(returns.to_frame().skew().iloc[0]),
        excess_kurtosis=float(returns.to_frame().kurt().iloc[0]),
        value_at_risk_95=tail,
        expected_shortfall_95=float(returns[returns <= tail].mean()),
        benchmark=relative,
    )
