"""Combine a backtest with metrics and rolling series."""

import logging
from dataclasses import dataclass

import pandas as pd

from quantbox.domain.backtest import BacktestResult
from quantbox.domain.frequency import MIN_WINDOW_BARS, window_to_bars
from quantbox.domain.metrics import PerformanceMetrics, compute_metrics
from quantbox.domain.returns import drawdown, equity_curve, rolling_return, rolling_volatility

AUTO_WINDOW_DIVISOR = 20

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """Everything needed to present one backtest.

    ``series`` is indexed by every price bar and holds equity, return, drawdown,
    rolling return and volatility, turnover and cost, plus ``benchmark_*``
    columns when a market series was given.
    """

    result: BacktestResult
    metrics: PerformanceMetrics
    series: pd.DataFrame
    window_bars: int
    annual_turnover: float
    total_cost: float
    average_gross_exposure: float


def _rolling_columns(
    returns: pd.Series, window: int, bars_per_year: float, prefix: str = ""
) -> dict[str, pd.Series]:
    """Return the drawdown and rolling series of one return stream, named with a prefix."""
    return {
        f"{prefix}drawdown": drawdown(returns),
        f"{prefix}rolling_return": rolling_return(returns, window),
        f"{prefix}rolling_volatility": rolling_volatility(returns, window, bars_per_year),
    }


def build_report(
    result: BacktestResult,
    market_returns: pd.Series | None = None,
    window: int | str | None = None,
    risk_free_rate: float = 0.0,
) -> BacktestReport:
    """Return metrics and report series for a backtest.

    Args:
        result: Simulation output.
        market_returns: Market series of the same bar size for relative metrics.
        window: Rolling window in bars or as a duration; 1/20 of the sample if omitted.
        risk_free_rate: Annual risk-free rate as a fraction.

    Raises:
        ValueError: If the window does not fit the sample.
    """
    density = result.periods_per_year
    count = len(result.returns)
    if window is None:
        bars = max(MIN_WINDOW_BARS, count // AUTO_WINDOW_DIVISOR)
    else:
        bars = window_to_bars(window, density)
    if bars > count:
        raise ValueError(f"rolling window of {bars} bars exceeds the {count}-bar sample")
    metrics = compute_metrics(result.returns, density, market_returns, risk_free_rate)
    if metrics.years < 1:
        logger.warning(
            "only %.2f years of data: annualised figures are extrapolations", metrics.years
        )
    columns: dict[str, pd.Series] = {
        "equity": result.equity,
        "return": result.returns,
        "turnover": result.turnover,
        "cost": result.costs,
        **_rolling_columns(result.returns, bars, density),
    }
    if market_returns is not None:
        # Bars without a market observation are flat in the plotted benchmark only.
        market = market_returns.reindex(result.returns.index).fillna(0.0)
        start = result.equity.iloc[:1]
        capital = float(start.iloc[0])
        columns["benchmark_equity"] = pd.concat([start, equity_curve(market, capital)])
        columns.update(_rolling_columns(market, bars, density, "benchmark_"))
    series = pd.DataFrame(
        {name: data.reindex(result.equity.index) for name, data in columns.items()}
    )
    for name in ("drawdown", "benchmark_drawdown"):
        if name in series:
            series.loc[series.index[0], name] = 0.0
    return BacktestReport(
        result=result,
        metrics=metrics,
        series=series,
        window_bars=bars,
        annual_turnover=float(result.turnover.mean()) * density,
        total_cost=float(result.costs.sum()),
        average_gross_exposure=float(result.positions.abs().sum(axis=1).mean()),
    )
