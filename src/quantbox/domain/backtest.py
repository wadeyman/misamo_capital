"""Vectorised weight-based backtest that works on any bar size.

Timing: a weight decided at the close of bar ``t`` is traded at that close and
earns the return from ``t`` to ``t + 1``. The portfolio is rebalanced to target
every bar, and costs are charged on the traded fraction of equity. Funding,
market impact, margin and the final liquidation trade are not modelled.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantbox.domain.frequency import periods_per_year, validate_time_index
from quantbox.domain.strategies import Strategy

BASIS_POINT = 1e-4
DEFAULT_FEE_BPS = 5.0
DEFAULT_SLIPPAGE_BPS = 1.0
DEFAULT_CAPITAL = 10_000.0


@dataclass(frozen=True, slots=True)
class CostModel:
    """Proportional trading costs in basis points of traded value."""

    fee_bps: float = DEFAULT_FEE_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS

    def __post_init__(self) -> None:
        """Reject negative costs.

        Raises:
            ValueError: If either cost is negative.
        """
        if self.fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("costs cannot be negative")

    @property
    def rate(self) -> float:
        """Return the total cost as a fraction of traded value."""
        return (self.fee_bps + self.slippage_bps) * BASIS_POINT


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Outputs of one simulation.

    ``equity`` covers every price bar. All other series start at the second bar,
    when the first return can be earned. ``positions`` are the weights held
    during each bar; ``turnover`` and ``costs`` are fractions of equity.
    """

    strategy_name: str
    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    positions: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    periods_per_year: float


def _validate_prices(prices: pd.DataFrame) -> None:
    """Check the price panel.

    Raises:
        ValueError: On a bad index, no instruments or non-positive prices.
    """
    validate_time_index(prices.index)
    if prices.shape[1] == 0:
        raise ValueError("prices need at least one instrument column")
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")


def _target_weights(prices: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """Return validated strategy weights, zeroed before an instrument first trades.

    Raises:
        ValueError: If the weights are misshapen or not finite.
    """
    weights = strategy.target_weights(prices)
    if not (weights.index.equals(prices.index) and weights.columns.equals(prices.columns)):
        raise ValueError("weights must have the same index and columns as prices")
    if not np.isfinite(weights.to_numpy(dtype=float)).all():
        raise ValueError("weights must be finite")
    return weights.where(prices.ffill().notna(), 0.0)


def _traded_fraction(held: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Return per-bar turnover against weights that drifted during the previous bar."""
    growth = 1.0 + (held * asset_returns).sum(axis=1)
    drifted = (held * (1.0 + asset_returns)).div(growth.where(growth > 0), axis=0).fillna(0.0)
    return (held - drifted.shift(1, fill_value=0.0)).abs().sum(axis=1)


def run_backtest(
    prices: pd.DataFrame,
    strategy: Strategy,
    costs: CostModel | None = None,
    initial_capital: float = DEFAULT_CAPITAL,
    bars_per_year: float | None = None,
) -> BacktestResult:
    """Simulate a strategy on a price panel.

    Args:
        prices: Close prices, shape (timestamps, instruments). Gaps are NaN; a
            held instrument earns the whole move when its price reappears.
        strategy: Source of target weights.
        costs: Trading costs; defaults to ``CostModel()``.
        initial_capital: Starting account value.
        bars_per_year: Annualisation factor; inferred from timestamps when omitted.

    Raises:
        ValueError: On invalid prices, weights or capital.
    """
    _validate_prices(prices)
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")
    model = CostModel() if costs is None else costs
    weights = _target_weights(prices, strategy)
    asset_returns = prices.ffill().pct_change(fill_method=None).iloc[1:].fillna(0.0)
    held = weights.shift(1).iloc[1:].astype(float)
    gross = (held * asset_returns).sum(axis=1)
    turnover = _traded_fraction(held, asset_returns)
    charged = turnover * model.rate
    net = (gross - charged).clip(lower=-1.0)
    # Once equity is wiped out nothing further can be won or lost.
    ruined = (net <= -1.0).astype(int).cummax().shift(1, fill_value=0).astype(bool)
    net = net.mask(ruined, 0.0)
    start = pd.Series([initial_capital], index=prices.index[:1])
    equity = pd.concat([start, initial_capital * (1.0 + net).cumprod()]).rename("equity")
    density = periods_per_year(prices.index) if bars_per_year is None else bars_per_year
    return BacktestResult(
        strategy_name=strategy.name,
        equity=equity,
        returns=net.rename("return"),
        gross_returns=gross.rename("gross_return"),
        positions=held,
        turnover=turnover.rename("turnover"),
        costs=charged.rename("cost"),
        periods_per_year=density,
    )
