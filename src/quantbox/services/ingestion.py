"""Pull a liquidity-ranked universe of bars from the market database."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from quantbox.domain.ports import MarketDatabase, QueryParam

TABLE = "marketdata.klines"
DEFAULT_TOP_N = 100
DEFAULT_DAYS = 30
DEFAULT_INTERVAL = "5m"
DOWNLOAD_SUFFIX = ".download"
FLOAT_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
)

# Rewrites a raw download into the final indexed file and returns its row count.
ParquetFinaliser = Callable[[Path, Path], int]


@dataclass(frozen=True, slots=True)
class UniverseSpec:
    """Which instruments and bars to pull."""

    top_n: int = DEFAULT_TOP_N
    days: int = DEFAULT_DAYS
    interval: str = DEFAULT_INTERVAL
    exchange: str | None = None

    def __post_init__(self) -> None:
        """Validate the selection.

        Raises:
            ValueError: If a count is not positive or the interval is empty.
        """
        if self.top_n < 1 or self.days < 1:
            raise ValueError("top_n and days must be positive")
        if not self.interval:
            raise ValueError("interval must not be empty")


@dataclass(frozen=True, slots=True)
class RankedInstrument:
    """An instrument with its traded quote volume over the selection window."""

    code: str
    quote_volume: float


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Outcome of one pull."""

    path: Path
    rows: int
    universe: tuple[RankedInstrument, ...]


def list_instruments(database: MarketDatabase) -> list[str]:
    """Return every distinct instrument code in the bar table."""
    rows = database.rows(f"SELECT DISTINCT instrument_code FROM {TABLE} ORDER BY instrument_code")
    return [str(row["instrument_code"]) for row in rows]


def _selection(spec: UniverseSpec, now: datetime) -> tuple[str, dict[str, QueryParam]]:
    """Return the WHERE clause and parameters shared by ranking and download."""
    since = int((now - timedelta(days=spec.days)).timestamp())
    clauses = [
        "open_time >= toDateTime({since:UInt32}, 'UTC')",
        "`interval` = {interval:String}",
        "is_closed",
    ]
    params: dict[str, QueryParam] = {"since": since, "interval": spec.interval}
    if spec.exchange is not None:
        clauses.append("exchange = {exchange:String}")
        params["exchange"] = spec.exchange
    return " AND ".join(clauses), params


def rank_by_liquidity(
    database: MarketDatabase, spec: UniverseSpec, now: datetime
) -> tuple[RankedInstrument, ...]:
    """Return the most traded instruments by quote volume, largest first."""
    where, params = _selection(spec, now)
    sql = (
        "SELECT instrument_code, toFloat64(sum(quote_volume)) AS total_quote_volume "
        f"FROM {TABLE} WHERE {where} GROUP BY instrument_code "
        "ORDER BY total_quote_volume DESC, instrument_code LIMIT {top:UInt32}"
    )
    rows = database.rows(sql, {**params, "top": spec.top_n})
    return tuple(
        RankedInstrument(str(row["instrument_code"]), float(str(row["total_quote_volume"])))
        for row in rows
    )


def ingest_top_liquid(
    database: MarketDatabase,
    finalise: ParquetFinaliser,
    destination: Path,
    spec: UniverseSpec | None = None,
    now: datetime | None = None,
) -> IngestionResult:
    """Save the recent bars of the most liquid instruments to one parquet file.

    The universe is ranked over the same window that is saved. Backtests on it
    therefore carry selection (survivorship) bias.

    Args:
        database: Source database.
        finalise: Converts the raw download into the destination file.
        destination: Parquet file to create or replace.
        spec: Universe definition; defaults to ``UniverseSpec()``.
        now: End of the window; defaults to the current UTC time.

    Raises:
        ValueError: If no instrument matches.
    """
    chosen = UniverseSpec() if spec is None else spec
    moment = datetime.now(UTC) if now is None else now
    universe = rank_by_liquidity(database, chosen, moment)
    if not universe:
        raise ValueError(f"no instruments match {chosen}")
    where, params = _selection(chosen, moment)
    casts = ", ".join(f"toFloat64({name}) AS {name}" for name in FLOAT_COLUMNS)
    sql = (
        f"SELECT * REPLACE ({casts}) FROM {TABLE} "
        f"WHERE {where} AND instrument_code IN {{codes:Array(String)}} "
        "ORDER BY open_time, instrument_code"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = destination.with_name(destination.name + DOWNLOAD_SUFFIX)
    try:
        database.download_parquet(sql, raw, {**params, "codes": [item.code for item in universe]})
        rows = finalise(raw, destination)
    finally:
        raw.unlink(missing_ok=True)
    return IngestionResult(path=destination, rows=rows, universe=universe)
