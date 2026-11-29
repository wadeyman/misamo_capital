"""Load bars, run a backtest and build its report."""

from dataclasses import dataclass, field

import pandas as pd

from quantbox.domain.backtest import DEFAULT_CAPITAL, CostModel, run_backtest
from quantbox.domain.bars import BarFilter, resample_bars, to_panel
from quantbox.domain.ports import BarReader
from quantbox.domain.report import BacktestReport, build_report
from quantbox.domain.returns import simple_returns
from quantbox.domain.strategies import Strategy

PRICE_COLUMNS = ("instrument_code", "close")


@dataclass(frozen=True, slots=True)
class BacktestRequest:
    """What to backtest and how.

    ``instruments`` of ``None`` means every instrument in the data. ``timeframe``
    of ``None`` keeps the source bars.
    """

    instruments: tuple[str, ...] | None = None
    benchmark: str | None = None
    timeframe: str | None = None
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    costs: CostModel = field(default_factory=CostModel)
    initial_capital: float = DEFAULT_CAPITAL
    window: int | str | None = None
    risk_free_rate: float = 0.0


def _load_prices(reader: BarReader, request: BacktestRequest) -> pd.DataFrame:
    """Return a close panel holding the requested instruments and benchmark.

    Raises:
        ValueError: If nothing matches or a requested instrument is absent.
    """
    wanted = request.instruments
    if wanted is not None and request.benchmark is not None:
        wanted = tuple(dict.fromkeys((*wanted, request.benchmark)))
    bars = reader.read(BarFilter(wanted, request.start, request.end), columns=PRICE_COLUMNS)
    if bars.empty:
        raise ValueError("no bars match the request")
    if request.timeframe is not None:
        bars = resample_bars(bars, request.timeframe)
    panel = to_panel(bars, "close")
    required = set(request.instruments or ())
    if request.benchmark is not None:
        required.add(request.benchmark)
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"instruments not found in data: {', '.join(missing)}")
    return panel


def run_research_backtest(
    reader: BarReader, strategy: Strategy, request: BacktestRequest
) -> BacktestReport:
    """Run one strategy on stored bars and return its report."""
    panel = _load_prices(reader, request)
    traded = list(request.instruments) if request.instruments else list(panel.columns)
    prices = panel[traded].dropna(how="all")
    result = run_backtest(prices, strategy, request.costs, request.initial_capital)
    market = None if request.benchmark is None else simple_returns(panel[request.benchmark])
    return build_report(result, market, request.window, request.risk_free_rate)
