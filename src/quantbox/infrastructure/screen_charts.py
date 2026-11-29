"""Static charts of screening results.

Blue always means selected candidates and orange the baseline; grey is chance.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter, DayLocator
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter

from quantbox.domain.analysis import NullRange, SpreadPath
from quantbox.infrastructure.charts import (
    BENCHMARK_COLOR,
    DPI,
    GRID_COLOR,
    LINE_WIDTH,
    STRATEGY_COLOR,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    style_axis,
)
from quantbox.services.screening import BASELINE, SELECTED

GROUP_COLORS = {SELECTED: STRATEGY_COLOR, BASELINE: BENCHMARK_COLOR}
NULL_COLOR = "#cfcfcf"
TEST_SHADE = "#f0f0f0"
BAR_WIDTH = 0.38
SURFACE_GAP = 0.02
LABEL_SIZE = 8
NOTE_SIZE = 9
TITLE_SIZE = 13
HISTOGRAM_BINS = 24
MIN_HALF_LIFE_HOURS = 0.5


def _figure(width: float, height: float, title: str) -> Figure:
    """Return a titled figure on the shared surface."""
    figure = Figure(figsize=(width, height), facecolor=SURFACE, layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", fontsize=TITLE_SIZE, color=TEXT_PRIMARY)
    return figure


def _legend(figure: Figure, entries: Mapping[str, str]) -> None:
    """Add one shared legend of coloured keys below the panels."""
    handles = [Patch(color=color, label=label) for label, color in entries.items()]
    figure.legend(
        handles=handles,
        loc="outside lower left",
        ncols=len(handles),
        frameon=False,
        fontsize=NOTE_SIZE,
        labelcolor=TEXT_PRIMARY,
    )


def _range_rows(axis: Axes, ranges: Sequence[NullRange], labels: Sequence[str], unit: str) -> None:
    """Draw each real value as a dot over its null range, one row per entry."""
    for row, item in enumerate(ranges):
        axis.hlines(row, item.low, item.high, color=NULL_COLOR, linewidth=9)
        axis.vlines(item.mean, row - 0.15, row + 0.15, color=TEXT_SECONDARY, linewidth=1.5)
        axis.plot(
            item.real,
            row,
            "o",
            markersize=10,
            color=GROUP_COLORS[item.group],
            markeredgecolor=SURFACE,
            markeredgewidth=2,
        )
        value = f"{item.real:.0%}" if unit == "%" else f"{item.real * 100:+.0f} {unit}"
        axis.annotate(
            value,
            (item.real, row),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=NOTE_SIZE,
            color=TEXT_PRIMARY,
        )
    axis.set_yticks(range(len(ranges)), labels)
    axis.set_ylim(len(ranges) - 0.4, -0.7)
    symbol = "%" if unit == "%" else ""
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0, symbol=symbol))


def plot_reversion(
    rates: Sequence[NullRange], gaps: Sequence[NullRange], destination: Path
) -> None:
    """Compare real reversion rates, and the selected-baseline gap, with the null runs."""
    figure = _figure(10.0, 6.2, "Did test-window reversion beat chance?")
    rate_axis, gap_axis = figure.subplots(2, 1, height_ratios=(len(rates), len(gaps)))
    _range_rows(rate_axis, rates, [f"{r.method}: {r.group}" for r in rates], "%")
    style_axis(rate_axis, "Share of moves beyond 2 std that returned within the test window")
    _range_rows(gap_axis, gaps, [item.method for item in gaps], "pts")
    gap_axis.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    style_axis(gap_axis, "Selected minus baseline (percentage points)")
    for axis in (rate_axis, gap_axis):
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    _legend(
        figure,
        {
            "Real, selected": GROUP_COLORS[SELECTED],
            "Real, baseline": GROUP_COLORS[BASELINE],
            "Chance: 5th-95th percentile (tick = mean)": NULL_COLOR,
        },
    )
    figure.savefig(destination, dpi=DPI)


def _window_rates(axis: Axes, table: pd.DataFrame, method: str) -> None:
    """Draw paired reversion bars per window, labelled with the excursion counts."""
    windows = sorted(table.index.get_level_values("window").unique())
    offsets = {SELECTED: -(BAR_WIDTH + SURFACE_GAP) / 2, BASELINE: (BAR_WIDTH + SURFACE_GAP) / 2}
    for group, offset in offsets.items():
        for position, window in enumerate(windows):
            if (window, group) not in table.index:
                continue
            rate = float(table.loc[(window, group), "reversion_rate"])
            moves = int(table.loc[(window, group), "excursions"])
            height = 0.0 if pd.isna(rate) else rate
            axis.bar(position + offset, height, BAR_WIDTH, color=GROUP_COLORS[group])
            axis.annotate(
                f"n={moves}",
                (position + offset, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=LABEL_SIZE,
                color=TEXT_SECONDARY,
            )
    axis.set_xticks(range(len(windows)), [f"Window {window}" for window in windows])
    axis.set_ylim(0.0, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    style_axis(axis, f"{method}: reversion rate by test window (n = moves beyond 2 std)")


def plot_windows(tables: Mapping[str, pd.DataFrame], destination: Path) -> None:
    """Show per-window reversion for each method and how many candidates were selected.

    Args:
        tables: Per method, the output of ``window_reversion``.
        destination: Output image path.
    """
    figure = _figure(10.0, 3.0 * (len(tables) + 1), "Is the result stable across windows?")
    axes = figure.subplots(len(tables) + 1, 1, squeeze=False)[:, 0]
    for axis, (method, table) in zip(axes, tables.items(), strict=False):
        _window_rates(axis, table, method)
    count_axis = axes[-1]
    names = list(tables)
    for slot, method in enumerate(names):
        chosen = tables[method].xs(SELECTED, level="group")["candidates"]
        width = 0.8 / len(names)
        positions = [index + (slot - (len(names) - 1) / 2) * width for index in range(len(chosen))]
        fill = STRATEGY_COLOR if slot else SURFACE
        bars = count_axis.bar(
            positions, chosen, width - SURFACE_GAP, color=fill, edgecolor=STRATEGY_COLOR
        )
        count_axis.bar_label(
            bars,
            labels=[f"{method[0].upper()} {value}" for value in chosen],
            fontsize=LABEL_SIZE,
            color=TEXT_SECONDARY,
        )
    windows = tables[names[0]].xs(SELECTED, level="group").index
    count_axis.set_xticks(range(len(windows)), [f"Window {window}" for window in windows])
    count_axis.margins(y=0.15)
    initials = ", ".join(f"{name[0].upper()} = {name}" for name in names)
    style_axis(count_axis, f"Candidates selected per window ({initials})")
    _legend(figure, {"Selected": GROUP_COLORS[SELECTED], "Baseline": GROUP_COLORS[BASELINE]})
    figure.savefig(destination, dpi=DPI)


def plot_drift(candidates: Mapping[str, pd.DataFrame], destination: Path) -> None:
    """Show whether selected spreads keep their speed and mean on unseen bars.

    Args:
        candidates: Per method, the saved candidate rows.
        destination: Output image path.
    """
    figure = _figure(10.0, 3.8 * len(candidates), "Do selected spreads hold their shape?")
    grid = figure.subplots(len(candidates), 2, squeeze=False)
    for (speed_axis, mean_axis), (method, table) in zip(grid, candidates.items(), strict=True):
        selected = table[table["group"] == SELECTED]
        pairs = selected[["half_life_hours", "test_half_life_hours"]].dropna()
        speed_axis.scatter(
            pairs["half_life_hours"],
            pairs["test_half_life_hours"],
            s=36,
            color=STRATEGY_COLOR,
            alpha=0.7,
            edgecolors=SURFACE,
        )
        top = max(float(pairs.to_numpy().max()) if len(pairs) else 1.0, 1.0) * 1.2
        low = min(float(pairs.to_numpy().min()) if len(pairs) else 1.0, MIN_HALF_LIFE_HOURS)
        speed_axis.plot((low, top), (low, top), color=TEXT_SECONDARY, linewidth=0.8)
        speed_axis.set(xscale="log", yscale="log", xlim=(low, top), ylim=(low, top))
        for ticks in (speed_axis.xaxis, speed_axis.yaxis):
            ticks.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
        speed_axis.set_xlabel("Formation half-life (hours)", color=TEXT_SECONDARY)
        speed_axis.set_ylabel("Test half-life (hours)", color=TEXT_SECONDARY)
        style_axis(speed_axis, f"{method}: above the line = slower in test")
        mean_axis.hist(
            selected["mean_shift"].dropna(),
            bins=HISTOGRAM_BINS,
            color=STRATEGY_COLOR,
            edgecolor=SURFACE,
            linewidth=1.5,
        )
        mean_axis.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        mean_axis.set_xlabel("Test mean minus formation mean (std)", color=TEXT_SECONDARY)
        mean_axis.set_ylabel("Spreads", color=TEXT_SECONDARY)
        style_axis(mean_axis, f"{method}: how far the mean moved")
    figure.savefig(destination, dpi=DPI)


def plot_spreads(paths: Sequence[SpreadPath], destination: Path) -> None:
    """Draw example z-score paths, one row per method, with the test window shaded."""
    methods = list(dict.fromkeys(path.method for path in paths))
    columns = max(sum(path.method == method for path in paths) for method in methods)
    figure = _figure(
        4.6 * columns,
        3.2 * len(methods),
        "Strongest formation-window candidates, latest window (shaded = unseen test)",
    )
    grid = figure.subplots(len(methods), columns, squeeze=False)
    for row, method in enumerate(methods):
        members = [path for path in paths if path.method == method]
        for column, axis in enumerate(grid[row]):
            if column >= len(members):
                axis.set_visible(False)
                continue
            path = members[column]
            axis.axvspan(path.test_start, path.z.index[-1], color=TEST_SHADE, zorder=0)
            axis.plot(path.z.index, path.z, color=STRATEGY_COLOR, linewidth=LINE_WIDTH * 0.6)
            axis.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
            for level, style in ((path.entry_z, "--"), (path.exit_z, ":")):
                for signed in (level, -level):
                    axis.axhline(signed, color=TEXT_SECONDARY, linewidth=0.8, linestyle=style)
            names = " / ".join(name.removesuffix("USDT") for name in path.instruments)
            style_axis(axis, f"{method}: {names}")
            axis.grid(visible=False)
            # Matplotlib ships these two date helpers without annotations.
            locator = DayLocator(interval=2)  # type: ignore[no-untyped-call]
            formatter = DateFormatter("%d %b")  # type: ignore[no-untyped-call]
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(formatter)
        grid[row][0].set_ylabel("z-score", color=TEXT_SECONDARY)
    figure.supxlabel(
        "Dashed = entry (2 std), dotted = exit band (0.5 std)",
        x=0.01,
        ha="left",
        fontsize=NOTE_SIZE,
        color=TEXT_SECONDARY,
    )
    figure.savefig(destination, dpi=DPI)
