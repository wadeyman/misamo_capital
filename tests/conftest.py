"""Shared synthetic market data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BARS = 600
SEED = 7


@pytest.fixture
def bars() -> pd.DataFrame:
    """Return 600 five-minute bars for two instruments in long format."""
    times = pd.date_range("2026-01-01", periods=BARS, freq="5min", tz="UTC", name="open_time")
    generator = np.random.default_rng(SEED)
    frames = []
    for code, level in (("AAA", 100.0), ("BBB", 5.0)):
        close = level * np.cumprod(1.0 + generator.normal(0.0, 0.002, BARS))
        frames.append(
            pd.DataFrame(
                {
                    "instrument_code": code,
                    "interval": "5m",
                    "open": close,
                    "high": close * 1.001,
                    "low": close * 0.999,
                    "close": close,
                    "volume": 10.0,
                    "quote_volume": close * 10.0,
                },
                index=times,
            )
        )
    return pd.concat(frames).sort_values(["open_time", "instrument_code"])


@pytest.fixture
def parquet_path(tmp_path: Path, bars: pd.DataFrame) -> Path:
    """Return a parquet file holding the synthetic bars."""
    path = tmp_path / "bars.parquet"
    bars.to_parquet(path)
    return path
