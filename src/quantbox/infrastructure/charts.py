"""Static backtest charts: equity, drawdown, rolling return and rolling volatility."""

from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from quantbox.domain.report import BacktestReport

# Categorical slots 1 and 2 of a colour-blind-safe palette, with neutral text inks.
STRATEGY_COLOR = "#257de0"
BENCHMARK_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
SURFACE = "#ffffff"
FIGURE_SIZE_INCHES = (12.0, 11.0)
PANEL_HEIGHTS = (2.4, 1.0, 1.0, 1.0)
DPI = 140
LINE_WIDTH = 1.5
FILL_ALPHA = 0.15


def style_axis(axis: Axes, title: str) -> None:
    """Apply the shared recessive axis styling."""
    axis.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID_COLOR)


def _lines(axis: Axes, series: pd.DataFrame, column: str, labels: tuple[str, str]) -> None:
    """Draw the strategy column and, when present, its benchmark counterpart."""
    pairs = (
        (column, STRATEGY_COLOR, labels[0]),
        (f"benchmark_{column}", BENCHMARK_COLOR, labels[1]),
    )
    for name, color, label in pairs:
        if name in series:
            axis.plot(series.index, series[name], color=color, linewidth=LINE_WIDTH, label=label)


def plot_report(report: BacktestReport, destination: Path, benchmark_name: str | None) -> None:
    """Save a four-panel chart of the backtest as an image.

    Args:
        report: Backtest report to draw.
        destination: Output image path.
        benchmark_name: Legend label of the market series, if one was used.
    """
    series = report.series
    figure = Figure(figsize=FIGURE_SIZE_INCHES, facecolor=SURFACE, layout="constrained")
    axes = figure.subplots(4, 1, sharex=True, height_ratios=PANEL_HEIGHTS)
    equity_axis, drawdown_axis, return_axis, volatility_axis = axes
    market = benchmark_name or "Benchmark"
    final = f"{report.result.strategy_name}: {series['equity'].iloc[-1]:,.0f}"
    market_final = (
        f"{market} buy and hold: {series['benchmark_equity'].iloc[-1]:,.0f}"
        if "benchmark_equity" in series
        else market
    )
    _lines(equity_axis, series, "equity", (final, market_final))
    style_axis(equity_axis, "Equity curve (account value, net of costs)")
    equity_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    equity_axis.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="best")

    drawdown_axis.fill_between(
        series.index, series["drawdown"], 0.0, color=STRATEGY_COLOR, alpha=FILL_ALPHA
    )
    _lines(drawdown_axis, series, "drawdown", ("Strategy", market))
    style_axis(drawdown_axis, "Drawdown from peak")

    _lines(return_axis, series, "rolling_return", ("Strategy", market))
    return_axis.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    style_axis(return_axis, f"Rolling return ({report.window_bars} bars)")

    _lines(volatility_axis, series, "rolling_volatility", ("Strategy", market))
    style_axis(volatility_axis, f"Rolling volatility, annualised ({report.window_bars} bars)")

    for axis in (drawdown_axis, return_axis, volatility_axis):
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    # Matplotlib ships these two date helpers without annotations.
    locator = AutoDateLocator()  # type: ignore[no-untyped-call]
    volatility_axis.xaxis.set_major_locator(locator)
    formatter = ConciseDateFormatter(locator)  # type: ignore[no-untyped-call]
    volatility_axis.xaxis.set_major_formatter(formatter)
    figure.savefig(destination, dpi=DPI)
