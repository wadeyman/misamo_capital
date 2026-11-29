"""Engine timing, costs and edge cases."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from quantbox.domain.backtest import CostModel, run_backtest
from quantbox.domain.strategies import EqualWeight, MovingAverageCrossover

FREE = CostModel(0.0, 0.0)


def _prices(values: list[float]) -> pd.DataFrame:
    """Return a single-instrument daily price panel."""
    index = pd.date_range("2026-01-01", periods=len(values), freq="D", tz="UTC")
    return pd.DataFrame({"AAA": values}, index=index, dtype=float)


@dataclass(frozen=True)
class FixedWeights:
    """A test strategy that returns predetermined weights."""

    values: tuple[float, ...]

    @property
    def name(self) -> str:
        """Return the label."""
        return "fixed"

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return the stored weights."""
        return pd.DataFrame({"AAA": self.values}, index=prices.index)


def test_signal_earns_only_the_following_bar() -> None:
    """A weight set on bar 1 earns the move from bar 1 to bar 2, never bar 0 to 1."""
    prices = _prices([100.0, 200.0, 220.0, 110.0])
    result = run_backtest(prices, FixedWeights((0.0, 1.0, 0.0, 0.0)), FREE, 100.0)
    assert result.equity.tolist() == pytest.approx([100.0, 100.0, 110.0, 110.0])


def test_buy_and_hold_pays_entry_cost_once() -> None:
    """A constant single position trades only when opened."""
    prices = _prices([100.0, 110.0, 99.0, 120.0])
    result = run_backtest(prices, EqualWeight(), CostModel(10.0, 0.0), 1000.0)
    assert result.turnover.tolist() == pytest.approx([1.0, 0.0, 0.0])
    expected = 1000.0 * (1.1 - 0.001) * 0.9 * (120.0 / 99.0)
    assert result.equity.iloc[-1] == pytest.approx(expected)


def test_short_position_rebalances_after_drift() -> None:
    """Keeping a constant short weight needs trading after the price moves."""
    result = run_backtest(_prices([100.0, 110.0, 110.0]), FixedWeights((-1.0,) * 3), FREE)
    assert result.returns.iloc[0] == pytest.approx(-0.1)
    assert result.turnover.iloc[1] == pytest.approx(abs(-1.0 - (-1.1 / 0.9)))


def test_ruin_stops_further_profit_and_loss() -> None:
    """Equity cannot recover or turn negative after being wiped out."""
    result = run_backtest(_prices([100.0, 300.0, 100.0]), FixedWeights((-1.0,) * 3), FREE)
    assert result.equity.tolist()[1:] == [0.0, 0.0]
    assert result.returns.tolist() == [-1.0, 0.0]


def test_moving_average_has_no_look_ahead() -> None:
    """Changing future prices leaves earlier weights unchanged."""
    generator = np.random.default_rng(1)
    prices = _prices(list(100.0 * np.cumprod(1 + generator.normal(0, 0.01, 60))))
    altered = prices.copy()
    altered.iloc[40:] *= 3.0
    strategy = MovingAverageCrossover(3, 10, allow_short=True)
    pd.testing.assert_frame_equal(
        strategy.target_weights(prices).iloc[:40], strategy.target_weights(altered).iloc[:40]
    )
    assert (strategy.target_weights(prices).iloc[:9] == 0).all().all()


def test_unlisted_instrument_gets_no_weight() -> None:
    """Nothing is held before an instrument's first price."""
    prices = _prices([1.0, 1.0, 1.0, 1.0])
    prices["BBB"] = [np.nan, np.nan, 2.0, 3.0]
    result = run_backtest(prices, EqualWeight(), FREE)
    assert result.positions["BBB"].tolist() == pytest.approx([0.0, 0.0, 0.5])


@pytest.mark.parametrize(("fast", "slow"), [(0, 5), (5, 5), (6, 5)])
def test_bad_windows_are_rejected(fast: int, slow: int) -> None:
    """Windows must be ordered."""
    with pytest.raises(ValueError, match="windows"):
        MovingAverageCrossover(fast, slow)


@dataclass(frozen=True)
class RandomSigns:
    """A strategy that goes long or short at random, ignoring prices."""

    seed: int

    @property
    def name(self) -> str:
        """Return the label."""
        return "random"

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return equally likely weights of +1 or -1."""
        signs = np.random.default_rng(self.seed).choice((-1.0, 1.0), size=prices.shape)
        return pd.DataFrame(signs, index=prices.index, columns=prices.columns)


def _random_walk(bars: int, seed: int) -> pd.DataFrame:
    """Return a single-instrument price path with independent 1% daily moves."""
    moves = np.random.default_rng(seed).normal(0.0, 0.01, bars)
    return _prices(list(100.0 * np.cumprod(1.0 + moves)))


def test_zero_position_has_zero_profit_and_cost() -> None:
    """Holding nothing earns and pays nothing."""
    result = run_backtest(_random_walk(100, 2), FixedWeights((0.0,) * 100))
    assert (result.returns == 0).all()
    assert (result.costs == 0).all()
    assert (result.equity == result.equity.iloc[0]).all()


def test_random_signals_lose_only_their_costs() -> None:
    """Across seeds, random trading averages no gross edge and a net loss."""
    prices = _random_walk(1000, 3)
    results = [run_backtest(prices, RandomSigns(seed)) for seed in range(200)]
    gross = np.array([result.gross_returns.mean() for result in results])
    net = np.array([result.returns.mean() for result in results])
    standard_error = gross.std(ddof=1) / np.sqrt(len(gross))
    assert abs(gross.mean()) < 3 * standard_error
    assert net.mean() < -3 * standard_error


def test_future_prices_do_not_change_past_results() -> None:
    """Altering later bars leaves earlier returns, costs and positions unchanged."""
    prices = _random_walk(60, 4)
    altered = prices.copy()
    altered.iloc[40:] *= 3.0
    strategy = MovingAverageCrossover(3, 10, allow_short=True)
    before, after = run_backtest(prices, strategy), run_backtest(altered, strategy)
    pd.testing.assert_series_equal(before.returns.iloc[:39], after.returns.iloc[:39])
    pd.testing.assert_series_equal(before.costs.iloc[:39], after.costs.iloc[:39])
    pd.testing.assert_frame_equal(before.positions.iloc[:39], after.positions.iloc[:39])


def test_higher_costs_reduce_net_profit_for_the_same_trades() -> None:
    """Raising costs leaves trades and gross returns alone and lowers equity."""
    prices = _random_walk(200, 5)
    cheap = run_backtest(prices, RandomSigns(1), CostModel(1.0, 0.0))
    dear = run_backtest(prices, RandomSigns(1), CostModel(10.0, 0.0))
    pd.testing.assert_series_equal(cheap.gross_returns, dear.gross_returns)
    pd.testing.assert_series_equal(cheap.turnover, dear.turnover)
    assert dear.equity.iloc[-1] < cheap.equity.iloc[-1]
