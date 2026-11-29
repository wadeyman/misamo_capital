"""Dated result files, result summaries and the analyse command."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.cli import main
from quantbox.domain.analysis import (
    DISTANCE,
    SpreadPath,
    gap_label,
    measure_label,
    window_reversion,
)
from quantbox.infrastructure.parquet_store import ParquetStore
from quantbox.infrastructure.results import dated_path, latest_path
from quantbox.services.analysis import DEFAULT_EXAMPLES, example_spreads, spread_pages
from quantbox.services.screening import BASELINE, EVERY, SELECTED, ScreenSpec

SEED = 5
DAYS = 20
METHODS = ("distance", "johansen")


@pytest.fixture
def screened(tmp_path: Path) -> tuple[Path, Path]:
    """Screen a synthetic market with the default spec; return data and results paths."""
    times = pd.date_range("2026-01-01", periods=DAYS * 288, freq="5min", tz="UTC", name="open_time")
    generator = np.random.default_rng(SEED)
    common = np.cumsum(generator.normal(0.0, 0.002, len(times)))
    frames = [
        pd.DataFrame(
            {
                "instrument_code": f"{base}USDT",
                "close": 10.0 * np.exp(common + np.cumsum(generator.normal(0, 0.001, len(times)))),
                "quote_volume": 1.0,
            },
            index=times,
        )
        for base in ("BTC", "ETH", "BNB", "SOL", "XRP", "XLM", "LTC")
    ]
    data, results = tmp_path / "bars.parquet", tmp_path / "results"
    pd.concat(frames).to_parquet(data)
    for method in METHODS:
        arguments = ["screen", method, "--data", str(data), "--out", str(results)]
        assert main([*arguments, "--ledger", str(tmp_path / "trials.csv")]) == 0
    return data, results


def _null_table() -> pd.DataFrame:
    """Return a null-control table holding every measure the charts read."""
    labels = [
        measure_label(method, group, EVERY, "reversion rate")
        for method in METHODS
        for group in (SELECTED, BASELINE)
    ] + [gap_label(method) for method in METHODS]
    return pd.DataFrame(
        {"measure": labels, "real": 0.4, "null_mean": 0.5, "null_p05": 0.3, "null_p95": 0.6}
    )


def test_outputs_are_named_by_date_and_the_newest_is_found(tmp_path: Path) -> None:
    """Names start with the date, and lookup ignores other outputs."""
    older = dated_path(tmp_path, "drift", "png", date(2026, 1, 2))
    newer = dated_path(tmp_path, "drift", "png", date(2026, 11, 29))
    for path in (older, newer, dated_path(tmp_path, "mean-drift", "png", date(2027, 1, 1))):
        path.touch()
    assert newer.name == "2026-11-29-drift.png"
    assert latest_path(tmp_path, "drift", "png") == newer


@pytest.mark.parametrize("name", ["three-word-name", "Upper", "has space", "../escape", ""])
def test_long_or_unsafe_output_names_are_rejected(tmp_path: Path, name: str) -> None:
    """Only one or two lower-case words are accepted."""
    with pytest.raises(ValueError, match="one or two"):
        dated_path(tmp_path, name, "csv")


def test_missing_results_are_reported(tmp_path: Path) -> None:
    """Analysing an empty folder fails with a clear error."""
    with pytest.raises(FileNotFoundError, match="null"):
        latest_path(tmp_path, "null", "csv")


def test_window_reversion_adds_up_excursions() -> None:
    """Rates pool excursions within a window and are undefined without any."""
    candidates = pd.DataFrame(
        {
            "window": [1, 1, 2],
            "group": ["selected"] * 3,
            "instruments": ["A|B", "C|D", "A|B"],
            "excursions": [3, 1, 0],
            "reverted": [1, 1, 0],
        }
    )
    table = window_reversion(candidates)
    assert table.loc[(1, "selected"), "reversion_rate"] == pytest.approx(0.5)
    assert table["reversion_rate"].isna().tolist() == [False, True]


def _path(method: str, rank: int) -> SpreadPath:
    """Return a placeholder spread identified by its method and rank."""
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return SpreadPath(method, (str(rank),), start, pd.Series([0.0], index=[start]), 2.0, 0.5)


def test_spread_pages_keep_rank_order_and_allow_an_uneven_end() -> None:
    """Each page takes the next ranks of every method until all are used."""
    ranked = [[_path("distance", n) for n in range(5)], [_path("johansen", n) for n in range(7)]]
    pages = spread_pages(ranked, per_page=3)
    ranks = [[(path.method[0], int(path.instruments[0])) for path in page] for page in pages]
    assert ranks == [
        [("d", 0), ("d", 1), ("d", 2), ("j", 0), ("j", 1), ("j", 2)],
        [("d", 3), ("d", 4), ("j", 3), ("j", 4), ("j", 5)],
        [("j", 6)],
    ]
    assert spread_pages([[], []]) == []


def test_rebuilt_examples_match_the_screen_and_stay_out_of_holdout(
    screened: tuple[Path, Path],
) -> None:
    """Rebuilt formation z-scores are centred and nothing reaches the holdout."""
    data, results = screened
    store = ParquetStore(data)
    last_bar = store.summary().time_max
    assert last_bar is not None
    candidates = pd.read_csv(latest_path(results, DISTANCE, "csv"))
    paths = example_spreads(store, candidates, DISTANCE, last_bar, ScreenSpec())
    assert paths
    for path in paths:
        assert path.z.index.max() < last_bar - pd.Timedelta(ScreenSpec().holdout)
        formation = path.z[path.z.index < path.test_start]
        assert formation.mean() == pytest.approx(0.0, abs=0.25)
        assert formation.std() == pytest.approx(1.0, abs=0.25)


def test_analyse_writes_dated_charts(screened: tuple[Path, Path]) -> None:
    """The command saves its non-empty charts, numbering the extra spread pages."""
    data, results = screened
    _null_table().to_csv(dated_path(results, "null", "csv"), index=False)
    assert main(["analyse", "--data", str(data), "--results", str(results)]) == 0
    for name in ("reversion", "windows", "drift", "spreads"):
        assert latest_path(results, name, "png").stat().st_size > 0
    latest = [
        table[(table["group"] == SELECTED) & (table["window"] == table["window"].max())]
        for table in (pd.read_csv(latest_path(results, method, "csv")) for method in METHODS)
    ]
    second_page_expected = max(len(rows) for rows in latest) > DEFAULT_EXAMPLES
    assert bool(list(results.glob("*-spreads-2.png"))) == second_page_expected
