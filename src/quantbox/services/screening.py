"""Walk-forward discovery screen: form spreads, then measure them on unseen bars.

The specification is written out in ``research/STRATEGIES.md``. Nothing here
simulates trades or profit.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from quantbox.domain.backtest import CostModel
from quantbox.domain.bars import INSTRUMENT_COLUMN, BarFilter, to_panel
from quantbox.domain.distance import PairDistance, normalise, rank_pairs
from quantbox.domain.frequency import bar_spacing
from quantbox.domain.johansen import johansen_fit
from quantbox.domain.ports import BarReader
from quantbox.domain.spreads import ScreenRules, SpreadScreen, screen_spread

SELECTED = "selected"
BASELINE = "baseline"
FILTERED = "passes both filters"
EVERY = "all"
NAME_SEPARATOR = "|"
PAIR_WEIGHT = 0.5
LOG_SPREAD_RETURN = 1.0
TRADES_PER_ROUND_TRIP = 2
ONE_HOUR = pd.Timedelta("1h")

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BasketGroup:
    """Base assets that plausibly share an economic driver."""

    name: str
    bases: tuple[str, ...]


DEFAULT_GROUPS = (
    BasketGroup("majors", ("BTC", "ETH", "BNB", "SOL")),
    BasketGroup("layer1", ("SOL", "AVAX", "SUI", "NEAR", "APT", "ADA", "DOT")),
    BasketGroup("layer2", ("ARB", "OP", "STRK")),
    BasketGroup("meme", ("DOGE", "1000SHIB", "1000PEPE", "PENGU", "TRUMP")),
    BasketGroup("defi", ("UNI", "AAVE", "ENA", "ETHFI")),
    BasketGroup("payments", ("XRP", "XLM", "LTC", "BCH", "HBAR")),
)


@dataclass(frozen=True, slots=True)
class ScreenSpec:
    """Every choice that defines a screening trial; durations are pandas strings."""

    quote_suffix: str = "USDT"
    holdout: str = "6D"
    formation: str = "7D"
    test: str = "3D"
    min_half_life: str = "1h"
    max_half_life: str = "24h"
    entry_z: float = 2.0
    exit_z: float = 0.5
    cost_multiple: float = 2.0
    costs: CostModel = field(default_factory=CostModel)
    universe_size: int = 50
    top_pairs: int = 20
    seed: int = 7
    groups: tuple[BasketGroup, ...] = DEFAULT_GROUPS
    basket_size: int = 3
    det_order: int = 0
    k_ar_diff: int = 1
    confidence: float = 0.95

    def rules(self, bar: pd.Timedelta) -> ScreenRules:
        """Return the filters expressed in bars of the given length."""
        return ScreenRules(
            min_half_life=pd.Timedelta(self.min_half_life) / bar,
            max_half_life=pd.Timedelta(self.max_half_life) / bar,
            entry_z=self.entry_z,
            exit_z=self.exit_z,
            cost_hurdle=self.cost_multiple * TRADES_PER_ROUND_TRIP * self.costs.rate,
        )


@dataclass(frozen=True, slots=True)
class Window:
    """One formation period followed by its test period; ends are exclusive."""

    number: int
    formation_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True, slots=True)
class WindowData:
    """Close and quote-volume panels cut to one window."""

    formation: pd.DataFrame
    test: pd.DataFrame
    formation_quote_volume: pd.DataFrame


@dataclass(frozen=True, slots=True)
class Candidate:
    """One spread examined in one window."""

    group: str
    instruments: tuple[str, ...]
    weights: tuple[float, ...]
    score: float
    screen: SpreadScreen


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """Candidate rows, their summary and the data boundaries used."""

    candidates: pd.DataFrame
    summary: pd.DataFrame
    windows: tuple[Window, ...]
    holdout_start: pd.Timestamp


WindowScreener = Callable[[WindowData, ScreenSpec, ScreenRules], list[Candidate]]


def walk_forward_windows(
    start: pd.Timestamp, end: pd.Timestamp, formation: pd.Timedelta, test: pd.Timedelta
) -> tuple[Window, ...]:
    """Return rolling windows that step by the test length and finish by ``end``.

    Raises:
        ValueError: If not even one window fits.
    """
    windows: list[Window] = []
    formation_start = start
    while formation_start + formation + test <= end:
        test_start = formation_start + formation
        windows.append(Window(len(windows) + 1, formation_start, test_start, test_start + test))
        formation_start += test
    if not windows:
        raise ValueError("data before the holdout is shorter than one formation and test window")
    return tuple(windows)


def _complete_columns(prices: pd.DataFrame) -> list[str]:
    """Return instruments with a price on every bar."""
    return [str(name) for name in prices.columns[prices.notna().all()]]


def _pair_candidate(
    group: str,
    pair: PairDistance,
    formation: pd.DataFrame,
    test: pd.DataFrame,
    rules: ScreenRules,
) -> Candidate:
    """Screen the difference of two rescaled price series."""
    screen = screen_spread(
        (formation[pair.first] - formation[pair.second]).to_numpy(dtype=float),
        (test[pair.first] - test[pair.second]).to_numpy(dtype=float),
        PAIR_WEIGHT,
        rules,
    )
    return Candidate(
        group, (pair.first, pair.second), (PAIR_WEIGHT, -PAIR_WEIGHT), pair.distance, screen
    )


def distance_candidates(data: WindowData, spec: ScreenSpec, rules: ScreenRules) -> list[Candidate]:
    """Screen the closest pairs of the most traded instruments, plus random pairs.

    Liquidity and distance use the formation window only. Test prices keep the
    formation-start base, so the spread is continuous across the boundary.
    """
    complete = _complete_columns(data.formation)
    volume = data.formation_quote_volume[complete].sum()
    liquid = list(volume.sort_values(ascending=False, kind="stable").index[: spec.universe_size])
    base = data.formation[liquid].iloc[0]
    formation = normalise(data.formation[liquid], base)
    test = normalise(data.test[liquid], base)
    ranked = rank_pairs(formation)
    # Seeded by window start so each window draws its own repeatable baseline.
    generator = np.random.default_rng((spec.seed, int(data.formation.index[0].timestamp())))
    count = min(spec.top_pairs, len(ranked))
    drawn = generator.choice(len(ranked), size=count, replace=False)
    chosen = [(SELECTED, pair) for pair in ranked[:count]]
    chosen += [(BASELINE, ranked[position]) for position in sorted(drawn)]
    return [_pair_candidate(group, pair, formation, test, rules) for group, pair in chosen]


def _basket_candidate(
    basket: tuple[str, ...], data: WindowData, spec: ScreenSpec, rules: ScreenRules
) -> Candidate:
    """Fit one basket on formation log prices and screen the resulting spread."""
    formation = np.log(data.formation[list(basket)].to_numpy(dtype=float))
    fit = johansen_fit(formation, spec.det_order, spec.k_ar_diff, spec.confidence)
    weights = np.array(fit.weights)
    test = np.log(data.test[list(basket)].to_numpy(dtype=float))
    screen = screen_spread(formation @ weights, test @ weights, LOG_SPREAD_RETURN, rules)
    group = SELECTED if fit.cointegrated else BASELINE
    return Candidate(group, basket, fit.weights, fit.trace_statistic / fit.critical_value, screen)


def johansen_candidates(data: WindowData, spec: ScreenSpec, rules: ScreenRules) -> list[Candidate]:
    """Screen every basket within each group; those failing the test are the baseline.

    The score is the trace statistic divided by its critical value. Baskets with
    an instrument that is absent or incomplete in formation are skipped.
    """
    complete = set(_complete_columns(data.formation))
    found: list[Candidate] = []
    for group in spec.groups:
        codes = [base + spec.quote_suffix for base in group.bases]
        absent = [code for code in codes if code not in complete]
        if absent:
            logger.warning("%s: no complete formation data for %s", group.name, absent)
        usable = [code for code in codes if code in complete]
        for basket in combinations(usable, spec.basket_size):
            found.append(_basket_candidate(basket, data, spec, rules))
    return found


def _candidate_rows(
    window: Window, candidates: Sequence[Candidate], bar: pd.Timedelta
) -> list[dict[str, object]]:
    """Flatten candidates into table rows, converting half-lives from bars to hours."""
    rows: list[dict[str, object]] = []
    hours_per_bar = bar / ONE_HOUR
    for item in candidates:
        measured = asdict(item.screen)
        rows.append(
            {
                "window": window.number,
                "formation_start": window.formation_start,
                "test_start": window.test_start,
                "group": item.group,
                "instruments": NAME_SEPARATOR.join(item.instruments),
                "weights": NAME_SEPARATOR.join(f"{weight:.4f}" for weight in item.weights),
                "score": item.score,
                "half_life_hours": measured.pop("half_life") * hours_per_bar,
                "test_half_life_hours": measured.pop("test_half_life") * hours_per_bar,
                **measured,
            }
        )
    return rows


def _summary_row(group: str, subset: str, rows: pd.DataFrame) -> dict[str, object]:
    """Aggregate one group of candidate rows."""
    excursions = int(rows["excursions"].sum())
    reverted = int(rows["reverted"].sum())
    return {
        "group": group,
        "subset": subset,
        "candidates": len(rows),
        "pass_half_life": int(rows["passes_half_life"].sum()),
        "pass_cost": int(rows["passes_cost"].sum()),
        "excursions": excursions,
        "reverted": reverted,
        "reversion_rate": reverted / excursions if excursions else float("nan"),
        "median_half_life_hours": rows["half_life_hours"].median(),
        "median_test_half_life_hours": rows["test_half_life_hours"].median(),
        "median_abs_mean_shift": rows["mean_shift"].abs().median(),
        "median_std_ratio": rows["std_ratio"].median(),
    }


def summarise(candidates: pd.DataFrame) -> pd.DataFrame:
    """Compare groups, both for all candidates and for those passing both filters."""
    rows: list[dict[str, object]] = []
    for group in (SELECTED, BASELINE):
        members = candidates[candidates["group"] == group]
        filtered = members[members["passes_half_life"] & members["passes_cost"]]
        rows.append(_summary_row(group, EVERY, members))
        rows.append(_summary_row(group, FILTERED, filtered))
    return pd.DataFrame(rows)


def holdout_start(last_bar: pd.Timestamp, spec: ScreenSpec) -> pd.Timestamp:
    """Return the first time that belongs to the untouched holdout."""
    return last_bar - pd.Timedelta(spec.holdout)


def run_screen(
    reader: BarReader,
    screener: WindowScreener,
    first_bar: pd.Timestamp,
    last_bar: pd.Timestamp,
    spec: ScreenSpec,
) -> ScreenResult:
    """Apply one method to every walk-forward window before the holdout.

    Args:
        reader: Bar source; it is never asked for holdout rows.
        screener: Method that proposes and measures candidates for one window.
        first_bar: Opening time of the oldest bar, from dataset metadata.
        last_bar: Opening time of the newest bar, from dataset metadata.
        spec: Trial specification.

    Raises:
        ValueError: If no matching bars or complete window exists.
    """
    limit = holdout_start(last_bar, spec)
    columns = (INSTRUMENT_COLUMN, "close", "quote_volume")
    bars = reader.read(BarFilter(start=first_bar, end=limit), columns=columns)
    bars = bars[bars[INSTRUMENT_COLUMN].str.endswith(spec.quote_suffix)]
    if bars.empty:
        raise ValueError("no bars match the screening universe")
    close = to_panel(bars, "close")
    volume = to_panel(bars, "quote_volume")
    bar = bar_spacing(close.index)
    windows = walk_forward_windows(
        close.index[0], limit, pd.Timedelta(spec.formation), pd.Timedelta(spec.test)
    )
    rows: list[dict[str, object]] = []
    for window in windows:
        in_formation = (close.index >= window.formation_start) & (close.index < window.test_start)
        in_test = (close.index >= window.test_start) & (close.index < window.test_end)
        data = WindowData(close[in_formation], close[in_test], volume[in_formation])
        found = screener(data, spec, spec.rules(bar))
        logger.info("window %d/%d: %d candidates", window.number, len(windows), len(found))
        rows.extend(_candidate_rows(window, found, bar))
    candidates = pd.DataFrame(rows)
    return ScreenResult(candidates, summarise(candidates), windows, limit)
