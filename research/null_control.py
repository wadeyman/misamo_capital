"""Null control: rerun both screens on prices that cannot truly mean-revert.

Every timestamp's log returns are multiplied by one random sign shared by all
instruments. This keeps each bar's volatility and the cross-instrument
correlation but removes predictability and cointegration. Real results that sit
inside the null range are what these screens produce from chance alone.

Run from the project root: ``python research/null_control.py``.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quantbox.domain.analysis import DISTANCE, JOHANSEN, gap_label, measure_label
from quantbox.domain.bars import INSTRUMENT_COLUMN, BarFilter, to_panel
from quantbox.infrastructure.parquet_store import ParquetStore
from quantbox.infrastructure.results import RESULTS_DIR, dated_path
from quantbox.infrastructure.trial_ledger import Trial, append_trial
from quantbox.services.screening import (
    BASELINE,
    EVERY,
    SELECTED,
    ScreenSpec,
    WindowScreener,
    distance_candidates,
    holdout_start,
    johansen_candidates,
    run_screen,
)

DATA = Path("private_data/top100_5m_30d.parquet")
LEDGER = Path("research/trials.csv")
REPEATS = 200
LOW_QUANTILE = 0.05
HIGH_QUANTILE = 0.95
SCREENERS: dict[str, WindowScreener] = {
    DISTANCE: distance_candidates,
    JOHANSEN: johansen_candidates,
}


class FrameReader:
    """Serve bars already held in memory."""

    def __init__(self, bars: pd.DataFrame) -> None:
        """Store long-format bars indexed by ``open_time``."""
        self.bars = bars

    def read(
        self, filters: BarFilter | None = None, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Return the rows inside the requested time range."""
        end = None if filters is None else filters.end
        rows = self.bars if end is None else self.bars[self.bars.index < end]
        return rows if columns is None else rows[list(columns)]


def flip_returns(close: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Rebuild a price panel after giving each timestamp's returns a random sign."""
    returns = close.apply(np.log).diff().fillna(0.0)
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=len(close))
    growth = returns.mul(signs, axis=0).cumsum().apply(np.exp)
    return growth.mul(close.iloc[0], axis=1)


def measure(reader: FrameReader, last_bar: pd.Timestamp, spec: ScreenSpec) -> dict[str, float]:
    """Run both screens and return the headline numbers keyed ``method: measure``."""
    first_bar = reader.bars.index.min()
    values: dict[str, float] = {}
    for method, screener in SCREENERS.items():
        summary = run_screen(reader, screener, first_bar, last_bar, spec).summary
        rates: dict[tuple[str, str], float] = {}
        for row in summary.to_dict("records"):
            group, subset = str(row["group"]), str(row["subset"])
            count = measure_label(method, group, subset, "candidates")
            values[count] = float(row["candidates"])
            rate = measure_label(method, group, subset, "reversion rate")
            values[rate] = float(row["reversion_rate"])
            rates[group, subset] = float(row["reversion_rate"])
        values[gap_label(method)] = rates[SELECTED, EVERY] - rates[BASELINE, EVERY]
    return values


def compare(real: dict[str, float], null: pd.DataFrame) -> pd.DataFrame:
    """Place each real value within its null distribution."""
    rows = [
        {
            "measure": name,
            "real": value,
            "null_mean": null[name].mean(),
            "null_p05": null[name].quantile(LOW_QUANTILE),
            "null_p95": null[name].quantile(HIGH_QUANTILE),
            "share_of_null_at_or_above_real": (null[name] >= value).mean(),
        }
        for name, value in real.items()
    ]
    return pd.DataFrame(rows)


def main() -> None:
    """Compare the real screens with repeated sign-flipped markets and save the table."""
    spec = ScreenSpec()
    store = ParquetStore(DATA)
    last_bar = store.summary().time_max
    if last_bar is None:
        raise ValueError(f"{DATA} has no time statistics")
    limit = holdout_start(last_bar, spec)
    columns = (INSTRUMENT_COLUMN, "close", "quote_volume")
    bars = store.read(BarFilter(end=limit), columns=columns)
    bars = bars[bars[INSTRUMENT_COLUMN].str.endswith(spec.quote_suffix)]
    close = to_panel(bars, "close")
    if close.isna().any().any():
        raise ValueError("the control needs a price for every instrument on every bar")
    real = measure(FrameReader(bars), last_bar, spec)
    draws: list[dict[str, float]] = []
    for seed in range(REPEATS):
        # Rows of ``bars`` are ordered by time then instrument, matching the panel.
        synthetic = bars.assign(close=flip_returns(close, seed).to_numpy().ravel())
        draws.append(measure(FrameReader(synthetic), last_bar, spec))
    table = compare(real, pd.DataFrame(draws))
    table.to_csv(dated_path(RESULTS_DIR, "null", "csv"), index=False)
    append_trial(
        LEDGER,
        Trial(
            run_at=datetime.now(UTC).isoformat(timespec="seconds"),
            method=f"null control ({REPEATS} sign-flipped markets)",
            status="ok",
            data=str(DATA),
            spec=json.dumps(asdict(spec)),
            holdout_start=limit.isoformat(),
        ),
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
