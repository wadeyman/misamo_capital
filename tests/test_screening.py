"""Spread fitting, pair selection and walk-forward discipline."""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.cli import main
from quantbox.domain.bars import BarFilter
from quantbox.domain.distance import normalise, rank_pairs
from quantbox.domain.johansen import johansen_fit
from quantbox.domain.spreads import Excursions, count_excursions, fit_ou
from quantbox.infrastructure.results import latest_path
from quantbox.services.screening import (
    BasketGroup,
    ScreenResult,
    ScreenSpec,
    WindowScreener,
    distance_candidates,
    holdout_start,
    johansen_candidates,
    run_screen,
    walk_forward_windows,
)

SEED = 11
BARS = 4 * 288
SPEC = ScreenSpec(
    holdout="1D",
    formation="1D",
    test="12h",
    universe_size=5,
    top_pairs=3,
    groups=(BasketGroup("synthetic", ("A", "B", "C", "D")),),
)
SCREENERS = [distance_candidates, johansen_candidates]
FORMATION_COLUMNS = [
    "window",
    "group",
    "instruments",
    "weights",
    "score",
    "half_life_hours",
    "capturable_return",
]


class RecordingReader:
    """An in-memory bar source that remembers what it was asked for."""

    def __init__(self, bars: pd.DataFrame) -> None:
        """Store long-format bars indexed by ``open_time``."""
        self.bars = bars
        self.requests: list[BarFilter] = []

    def read(
        self, filters: BarFilter | None = None, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Return the rows inside the requested time range."""
        selected = filters or BarFilter()
        self.requests.append(selected)
        keep = np.ones(len(self.bars), dtype=bool)
        if selected.start is not None:
            keep &= self.bars.index >= selected.start
        if selected.end is not None:
            keep &= self.bars.index < selected.end
        rows = self.bars[keep]
        return rows if columns is None else rows[list(columns)]


def _market() -> pd.DataFrame:
    """Return four days of long bars for six instruments sharing one common factor."""
    times = pd.date_range("2026-01-01", periods=BARS, freq="5min", tz="UTC", name="open_time")
    generator = np.random.default_rng(SEED)
    common = np.cumsum(generator.normal(0.0, 0.002, BARS))
    frames = []
    for number, code in enumerate(("AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT", "FUSDC")):
        own = np.cumsum(generator.normal(0.0, 0.001 * (number + 1), BARS))
        frames.append(
            pd.DataFrame(
                {
                    "instrument_code": code,
                    "close": 100.0 * np.exp(common + own),
                    "quote_volume": 1000.0 - number,
                },
                index=times,
            )
        )
    return pd.concat(frames).sort_values(["open_time", "instrument_code"])


def _screen(
    bars: pd.DataFrame,
    screener: WindowScreener = distance_candidates,
    reader: RecordingReader | None = None,
) -> ScreenResult:
    """Run one screening method over the synthetic market."""
    source = reader or RecordingReader(bars)
    return run_screen(source, screener, bars.index.min(), bars.index.max(), SPEC)


def _ou_series(kappa: float, theta: float, std: float, bars: int, seed: int = SEED) -> np.ndarray:
    """Simulate an exact discretisation of an Ornstein-Uhlenbeck process."""
    generator = np.random.default_rng(seed)
    slope = np.exp(-kappa)
    noise = generator.normal(0.0, std * np.sqrt(1.0 - slope**2), bars)
    values = np.full(bars, theta)
    for step in range(1, bars):
        values[step] = theta + slope * (values[step - 1] - theta) + noise[step]
    return values


def test_fit_recovers_known_reversion_parameters() -> None:
    """A long simulated series returns the speed, mean and spread that built it."""
    fit = fit_ou(_ou_series(kappa=0.05, theta=2.0, std=0.3, bars=100_000))
    assert fit is not None
    assert fit.kappa == pytest.approx(0.05, rel=0.08)
    assert fit.half_life == pytest.approx(np.log(2.0) / 0.05, rel=0.08)
    assert fit.theta == pytest.approx(2.0, abs=0.03)
    assert fit.stationary_std == pytest.approx(0.3, rel=0.05)


@pytest.mark.parametrize(
    "series",
    [np.arange(50.0) ** 2, np.ones(50), np.resize([1.0, -1.0], 50), np.array([1.0, 2.0])],
    ids=["explosive", "constant", "alternating", "short"],
)
def test_fit_rejects_series_without_a_reversion_speed(series: np.ndarray) -> None:
    """Slopes outside (0, 1) and unusable inputs give no fit."""
    assert fit_ou(series) is None


@pytest.mark.parametrize(
    ("z", "expected"),
    [
        ([0.0, 2.5, 1.0, 0.4], Excursions(1, 1)),
        ([0.0, -2.5, -1.0], Excursions(1, 0)),
        ([2.1, 3.0, 2.2, 0.5, -2.0, 0.0], Excursions(2, 2)),
        ([2.5, -2.5, 0.0], Excursions(2, 2)),
        ([0.0, 1.9, -1.9], Excursions(0, 0)),
    ],
)
def test_excursions_are_counted_and_closed(z: list[float], expected: Excursions) -> None:
    """Entries are counted once and closed only on a return towards the mean."""
    assert count_excursions(np.array(z), 2.0, 0.5) == expected


def test_closest_pair_ranks_first() -> None:
    """Two series that differ only in scale have zero distance."""
    prices = pd.DataFrame({"A": [1.0, 1.1, 1.2], "B": [3.0, 2.7, 2.4], "C": [10.0, 11.0, 12.0]})
    ranked = rank_pairs(normalise(prices, prices.iloc[0]))
    assert (ranked[0].first, ranked[0].second) == ("A", "C")
    assert ranked[0].distance == pytest.approx(0.0)
    assert len(ranked) == 3


def test_windows_roll_by_the_test_length_and_stop_at_the_limit() -> None:
    """Test periods are back to back and none crosses the limit."""
    start = pd.Timestamp("2026-01-01", tz="UTC")
    limit = start + pd.Timedelta("24D")
    windows = walk_forward_windows(start, limit, pd.Timedelta("7D"), pd.Timedelta("3D"))
    assert len(windows) == 5
    assert all(a.test_end == b.test_start for a, b in zip(windows, windows[1:], strict=False))
    assert windows[-1].test_end <= limit


@pytest.mark.parametrize("screener", SCREENERS)
def test_holdout_is_never_loaded_or_used(screener: WindowScreener) -> None:
    """The reader is asked only for earlier bars, and holdout changes have no effect."""
    bars = _market()
    limit = holdout_start(bars.index.max(), SPEC)
    reader = RecordingReader(bars)
    original = _screen(bars, screener, reader)
    altered = bars.copy()
    altered.loc[altered.index >= limit, "close"] *= 7.0
    assert [request.end for request in reader.requests] == [limit]
    assert all(window.test_end <= limit for window in original.windows)
    repeated = _screen(altered, screener)
    pd.testing.assert_frame_equal(original.candidates, repeated.candidates)


@pytest.mark.parametrize("screener", SCREENERS)
def test_later_prices_do_not_change_formation_results(screener: WindowScreener) -> None:
    """Selection and fitted values of the first window ignore everything after formation."""
    bars = _market()
    original = _screen(bars, screener)
    altered = bars.copy()
    later = (altered.index >= original.windows[0].test_start) & (
        altered["instrument_code"] == "AUSDT"
    )
    altered.loc[later, "close"] *= 3.0
    altered.loc[later, "quote_volume"] = 0.0
    changed = _screen(altered, screener)
    first = original.candidates["window"] == 1
    pd.testing.assert_frame_equal(
        original.candidates.loc[first, FORMATION_COLUMNS],
        changed.candidates.loc[changed.candidates["window"] == 1, FORMATION_COLUMNS],
    )


def test_only_the_chosen_quote_currency_is_screened() -> None:
    """Instruments quoted in another currency never appear."""
    assert not _screen(_market()).candidates["instruments"].str.contains("FUSDC").any()


def test_johansen_finds_a_built_in_cointegrating_basket() -> None:
    """Two shared random walks plus stationary noise are detected with the right weights."""
    generator = np.random.default_rng(SEED)
    first, second = np.cumsum(generator.normal(0.0, 0.01, (2, 3000)), axis=1)
    noise = _ou_series(kappa=0.05, theta=0.0, std=0.02, bars=3000, seed=SEED + 1)
    third = first + second + noise
    fit = johansen_fit(np.column_stack([first, second, third]), 0, 1, 0.95)
    assert fit.cointegrated
    assert fit.weights == pytest.approx((-1 / 3, -1 / 3, 1 / 3), abs=0.02) or (
        fit.weights == pytest.approx((1 / 3, 1 / 3, -1 / 3), abs=0.02)
    )


def test_johansen_rejects_a_degenerate_basket() -> None:
    """Instruments that are exact copies raise instead of returning a statistic."""
    walk = np.cumsum(np.random.default_rng(SEED).normal(0.0, 0.01, 500))
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        johansen_fit(np.column_stack([walk, walk, walk]), 0, 1, 0.95)


def test_johansen_passes_random_walks_at_about_the_error_rate() -> None:
    """Independent random walks pass a 95% test roughly 5% of the time."""
    generator = np.random.default_rng(SEED)
    trials = 1000
    passed = sum(
        johansen_fit(
            np.cumsum(generator.normal(0.0, 0.01, (500, 3)), axis=0), 0, 1, 0.95
        ).cointegrated
        for _ in range(trials)
    )
    assert 0.025 <= passed / trials <= 0.09


def test_failed_run_is_still_logged(tmp_path: Path) -> None:
    """A run that cannot read its data leaves a failed row in the ledger."""
    ledger = tmp_path / "trials.csv"
    arguments = ["screen", "distance", "--data", str(tmp_path / "absent.parquet")]
    assert main([*arguments, "--ledger", str(ledger), "--out", str(tmp_path)]) == 1
    with ledger.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["status"] for row in rows] == ["failed"]


def test_cli_screen_writes_candidates_and_logs(tmp_path: Path) -> None:
    """The command saves candidate rows and records a successful trial."""
    times = pd.date_range("2026-01-01", periods=17 * 288, freq="5min", tz="UTC", name="open_time")
    generator = np.random.default_rng(SEED)
    frames = [
        pd.DataFrame(
            {
                "instrument_code": code,
                "close": 10.0 * np.exp(np.cumsum(generator.normal(0.0, 0.002, len(times)))),
                "quote_volume": 1.0,
            },
            index=times,
        )
        for code in ("AUSDT", "BUSDT", "CUSDT")
    ]
    data = tmp_path / "bars.parquet"
    pd.concat(frames).to_parquet(data)
    ledger = tmp_path / "trials.csv"
    arguments = ["screen", "distance", "--data", str(data), "--out", str(tmp_path)]
    assert main([*arguments, "--ledger", str(ledger)]) == 0
    selected_and_baseline_pairs = 6
    candidates = pd.read_csv(latest_path(tmp_path, "distance", "csv"))
    assert len(candidates) == selected_and_baseline_pairs
    assert pd.read_csv(ledger)["status"].tolist() == ["ok"]
