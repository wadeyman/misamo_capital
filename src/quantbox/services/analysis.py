"""Rebuild example spreads from saved candidates without touching the holdout."""

from collections.abc import Sequence

import pandas as pd

from quantbox.domain.analysis import DISTANCE, SpreadPath, spread_values
from quantbox.domain.bars import INSTRUMENT_COLUMN, BarFilter, to_panel
from quantbox.domain.ports import BarReader
from quantbox.domain.spreads import fit_ou, z_scores
from quantbox.services.screening import NAME_SEPARATOR, SELECTED, ScreenSpec, holdout_start

DEFAULT_EXAMPLES = 3
DEFAULT_PAGES = 7


def _strongest_selected(candidates: pd.DataFrame, method: str, count: int) -> pd.DataFrame:
    """Return the latest window's best selected rows, ranked on formation data only.

    A smaller score is better for distance; a larger one for the Johansen test.
    """
    selected = candidates[candidates["group"] == SELECTED]
    latest = selected[selected["window"] == selected["window"].max()]
    ranked: pd.DataFrame = latest.sort_values("score", ascending=method == DISTANCE)
    return ranked.head(count)


def spread_pages(
    ranked: Sequence[Sequence[SpreadPath]], per_page: int = DEFAULT_EXAMPLES
) -> list[list[SpreadPath]]:
    """Split each method's ranked paths into pages that keep the methods together.

    Args:
        ranked: One list of paths per method, strongest first.
        per_page: Paths of each method on one page.

    Returns:
        Pages in rank order; a method that runs out is short or absent on later pages.
    """
    longest = max((len(paths) for paths in ranked), default=0)
    return [
        [path for paths in ranked for path in paths[start : start + per_page]]
        for start in range(0, longest, per_page)
    ]


def example_spreads(
    reader: BarReader,
    candidates: pd.DataFrame,
    method: str,
    last_bar: pd.Timestamp,
    spec: ScreenSpec,
    count: int = DEFAULT_EXAMPLES,
) -> list[SpreadPath]:
    """Return z-score paths for the strongest candidates of the latest window.

    Args:
        reader: Source of the bars that were screened.
        candidates: Saved candidate rows of one method.
        method: ``"distance"`` or ``"johansen"``.
        last_bar: Opening time of the newest bar, from dataset metadata.
        spec: The specification the candidates were screened with.
        count: Number of examples.

    Raises:
        ValueError: If a window reaches the holdout or its bars are missing, which
            means the data or specification differs from the screening run.
    """
    limit = holdout_start(last_bar, spec)
    paths: list[SpreadPath] = []
    for row in _strongest_selected(candidates, method, count).to_dict("records"):
        names = tuple(str(row["instruments"]).split(NAME_SEPARATOR))
        weights = [float(text) for text in str(row["weights"]).split(NAME_SEPARATOR)]
        formation_start = pd.Timestamp(str(row["formation_start"]))
        test_start = pd.Timestamp(str(row["test_start"]))
        end = test_start + pd.Timedelta(spec.test)
        if end > limit:
            raise ValueError("candidate window reaches the holdout; use the screened data file")
        bars = reader.read(
            BarFilter(names, formation_start, end), columns=(INSTRUMENT_COLUMN, "close")
        )
        if bars.empty or set(bars[INSTRUMENT_COLUMN]) != set(names):
            raise ValueError(f"data holds no complete window for {', '.join(names)}")
        prices = to_panel(bars)[list(names)]
        values = spread_values(prices, method, weights)
        fit = fit_ou(values[prices.index < test_start])
        if fit is None:
            raise ValueError(f"cannot refit the spread of {', '.join(names)}")
        z = pd.Series(z_scores(values, fit), index=prices.index)
        paths.append(SpreadPath(method, names, test_start, z, spec.entry_z, spec.exit_z))
    return paths
