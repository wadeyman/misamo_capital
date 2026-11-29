"""Bar utilities and the parquet store."""

from pathlib import Path

import pandas as pd
import pytest

from quantbox.domain.bars import BarFilter, quality_report, resample_bars, to_panel
from quantbox.infrastructure.parquet_store import ParquetStore, write_indexed_parquet


def test_resample_aggregates_ohlcv_and_drops_partial(bars: pd.DataFrame) -> None:
    """Twelve five-minute bars make one hour; short buckets are removed."""
    trimmed = bars.iloc[:-2]
    hourly = resample_bars(trimmed, "1h")
    first = trimmed[trimmed["instrument_code"] == "AAA"].iloc[:12]
    row = hourly[hourly["instrument_code"] == "AAA"].iloc[0]
    assert row["open"] == first["open"].iloc[0]
    assert row["high"] == first["high"].max()
    assert row["close"] == first["close"].iloc[-1]
    assert row["volume"] == pytest.approx(120.0)
    assert len(hourly) == 2 * 49
    assert len(resample_bars(trimmed, "1h", keep_partial=True)) == 2 * 50


def test_resample_rejects_non_multiple(bars: pd.DataFrame) -> None:
    """A seven-minute bar cannot be built from five-minute bars."""
    with pytest.raises(ValueError, match="multiple"):
        resample_bars(bars, "7min")


def test_duplicates_block_the_panel(bars: pd.DataFrame) -> None:
    """Repeated rows are never silently combined."""
    with pytest.raises(ValueError, match="duplicate"):
        to_panel(pd.concat([bars, bars.iloc[:1]]))


def test_quality_report_finds_gaps_and_stale_series(bars: pd.DataFrame) -> None:
    """Missing and early-ending data are reported per instrument."""
    keep = ~(
        (bars["instrument_code"] == "BBB")
        & ((bars.index == bars.index.unique()[5]) | (bars.index >= bars.index.unique()[500]))
    )
    report = quality_report(bars[keep])
    assert report.loc["BBB", "missing"] == 1
    assert report.loc["BBB", "stale_by"] == pd.Timedelta(minutes=500)
    assert report.loc["AAA", "missing"] == 0


def test_store_filters_and_projects(parquet_path: Path) -> None:
    """Only the requested rows and columns are loaded."""
    store = ParquetStore(parquet_path)
    wanted = BarFilter(("BBB",), pd.Timestamp("2026-01-01 01:00"), pd.Timestamp("2026-01-01 02:00"))
    frame = store.read(wanted, columns=("instrument_code", "close"))
    assert list(frame.columns) == ["instrument_code", "close"]
    assert len(frame) == 12
    assert set(frame["instrument_code"]) == {"BBB"}
    assert store.instruments() == ["AAA", "BBB"]
    assert store.read_panel().shape == (600, 2)


def test_store_summary_batches_and_sql(parquet_path: Path) -> None:
    """Metadata, chunked reads and SQL agree on the row count."""
    store = ParquetStore(parquet_path)
    summary = store.summary()
    assert summary.rows == 1200
    assert summary.time_min == pd.Timestamp("2026-01-01", tz="UTC")
    assert sum(len(chunk) for chunk in store.iter_batches(batch_rows=100)) == 1200
    counted = store.sql("SELECT count(*) AS n, max(open_time) AS latest FROM bars")
    assert counted["n"].iloc[0] == 1200
    assert counted["latest"].iloc[0] == summary.time_max


def test_repartition_preserves_data(parquet_path: Path, tmp_path: Path) -> None:
    """A partitioned copy reads back the same bars and refuses to overwrite."""
    target = tmp_path / "partitioned"
    ParquetStore(parquet_path).repartition(target)
    copy = ParquetStore(target)
    assert copy.summary().files == 2
    pd.testing.assert_series_equal(
        copy.read_panel()["AAA"], ParquetStore(parquet_path).read_panel()["AAA"]
    )
    with pytest.raises(FileExistsError):
        ParquetStore(parquet_path).repartition(target)


def test_indexed_write_restores_time_index(bars: pd.DataFrame, tmp_path: Path) -> None:
    """A raw download gains the pandas time index."""
    raw, final = tmp_path / "raw.parquet", tmp_path / "final.parquet"
    bars.reset_index().to_parquet(raw, index=False)
    assert write_indexed_parquet(raw, final) == len(bars)
    assert pd.read_parquet(final).index.name == "open_time"


def test_empty_download_keeps_existing_file(bars: pd.DataFrame, tmp_path: Path) -> None:
    """An empty result never replaces good data."""
    raw, final = tmp_path / "raw.parquet", tmp_path / "final.parquet"
    bars.iloc[:0].reset_index().to_parquet(raw, index=False)
    final.write_bytes(b"previous")
    with pytest.raises(ValueError, match="no rows"):
        write_indexed_parquet(raw, final)
    assert final.read_bytes() == b"previous"
