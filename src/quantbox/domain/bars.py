"""Operations on long-format OHLCV bars indexed by ``open_time``."""

import logging
from dataclasses import dataclass

import pandas as pd

from quantbox.domain.frequency import bar_spacing

TIME_COLUMN = "open_time"
INSTRUMENT_COLUMN = "instrument_code"
INTERVAL_COLUMN = "interval"
AGGREGATIONS = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "quote_volume": "sum",
    "num_trades": "sum",
    "taker_buy_base_volume": "sum",
    "taker_buy_quote_volume": "sum",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BarFilter:
    """Selection of bars. ``start`` is inclusive, ``end`` exclusive, naive times are UTC."""

    instruments: tuple[str, ...] | None = None
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        """Normalise times to UTC and reject empty selections.

        Raises:
            ValueError: If no instrument is listed or the time range is empty.
        """
        if self.instruments is not None and not self.instruments:
            raise ValueError("instruments must be None or non-empty")
        for name in ("start", "end"):
            value: pd.Timestamp | None = getattr(self, name)
            if value is not None:
                utc = value.tz_localize("UTC") if value.tz is None else value.tz_convert("UTC")
                object.__setattr__(self, name, utc)
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must be before end")


def _unique_times(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the sorted distinct timestamps of a long bar frame."""
    return pd.DatetimeIndex(bars.index.unique()).sort_values()


def _require_unique_bars(bars: pd.DataFrame) -> None:
    """Raise if any instrument has two rows for one timestamp.

    Raises:
        ValueError: On duplicates, which usually mean mixed venues or intervals.
    """
    keys = pd.MultiIndex.from_arrays([bars.index, bars[INSTRUMENT_COLUMN]])
    if keys.has_duplicates:
        raise ValueError(
            "duplicate (open_time, instrument_code) rows; filter to one venue and interval"
        )


def to_panel(bars: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """Pivot long bars to a time x instrument table of one field.

    Args:
        bars: Long frame indexed by ``open_time`` with an ``instrument_code`` column.
        field: Column to spread across instruments.

    Returns:
        Frame of shape (timestamps, instruments); missing bars are NaN.
    """
    _require_unique_bars(bars)
    table = bars[[INSTRUMENT_COLUMN, field]].rename_axis(TIME_COLUMN).reset_index()
    return table.pivot(index=TIME_COLUMN, columns=INSTRUMENT_COLUMN, values=field).sort_index()


def resample_bars(bars: pd.DataFrame, timeframe: str, keep_partial: bool = False) -> pd.DataFrame:
    """Aggregate bars to a coarser timeframe aligned to the Unix epoch.

    Args:
        bars: Long frame indexed by ``open_time`` with an ``instrument_code`` column.
        timeframe: Target duration such as ``"15m"``, ``"1h"`` or ``"1D"``.
        keep_partial: Keep buckets that are missing source bars.

    Returns:
        Long frame of OHLCV columns, indexed by the bucket's opening time.

    Raises:
        ValueError: If the target is not a whole multiple of the source spacing.
    """
    target = pd.Timedelta(timeframe)
    source = bar_spacing(_unique_times(bars))
    if target < source or target % source != pd.Timedelta(0):
        raise ValueError(f"{timeframe} is not a whole multiple of the source spacing {source}")
    _require_unique_bars(bars)
    if target == source:
        return bars
    ordered = bars.sort_index(kind="stable")
    times = pd.DatetimeIndex(ordered.index)
    epoch = pd.Timestamp(0, tz=times.tz)
    buckets = epoch + ((times - epoch) // target) * target
    keyed = ordered.rename_axis(None).assign(**{TIME_COLUMN: buckets})
    grouped = keyed.groupby([INSTRUMENT_COLUMN, TIME_COLUMN])
    rules = {column: how for column, how in AGGREGATIONS.items() if column in ordered.columns}
    result = grouped.agg(rules)
    if not keep_partial:
        complete = grouped.size() == target // source
        logger.info("dropping %d incomplete %s buckets", int((~complete).sum()), timeframe)
        result = result[complete]
    result = result.reset_index(level=INSTRUMENT_COLUMN)
    if INTERVAL_COLUMN in ordered.columns:
        result[INTERVAL_COLUMN] = timeframe
    return result.sort_values([TIME_COLUMN, INSTRUMENT_COLUMN])


def quality_report(bars: pd.DataFrame) -> pd.DataFrame:
    """Summarise data problems per instrument.

    Returns:
        Frame indexed by instrument with row counts, first and last timestamp,
        missing and duplicate bars, zero-volume bars, non-positive closes and
        ``stale_by``, the lag behind the newest bar in the whole dataset.
    """
    times = _unique_times(bars)
    spacing = bar_spacing(times)
    flat = bars.rename_axis(TIME_COLUMN).reset_index()
    flat["zero_volume"] = flat["volume"] == 0
    flat["bad_price"] = flat["close"] <= 0
    report = flat.groupby(INSTRUMENT_COLUMN).agg(
        rows=(TIME_COLUMN, "size"),
        distinct=(TIME_COLUMN, "nunique"),
        start=(TIME_COLUMN, "min"),
        end=(TIME_COLUMN, "max"),
        zero_volume=("zero_volume", "sum"),
        non_positive_close=("bad_price", "sum"),
    )
    span_seconds = (report["end"] - report["start"]).dt.total_seconds()
    expected = (span_seconds // spacing.total_seconds()).astype(int) + 1
    report["missing"] = (expected - report["distinct"]).clip(lower=0)
    report["duplicates"] = report["rows"] - report["distinct"]
    report["stale_by"] = times[-1] - report["end"]
    return report.drop(columns="distinct")
