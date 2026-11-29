"""Read large parquet bar datasets with filtering pushed down to the files."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from quantbox.domain.bars import INSTRUMENT_COLUMN, TIME_COLUMN, BarFilter, to_panel

DEFAULT_BATCH_ROWS = 100_000
ROW_GROUP_ROWS = 100_000
SQL_VIEW = "bars"
PARTIAL_SUFFIX = ".part"


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    """Name and storage type of one column."""

    name: str
    dtype: str


@dataclass(frozen=True, slots=True)
class ParquetSummary:
    """Facts about a dataset taken from file metadata only."""

    path: Path
    files: int
    rows: int
    row_groups: int
    size_bytes: int
    columns: tuple[ColumnInfo, ...]
    time_min: pd.Timestamp | None
    time_max: pd.Timestamp | None


def write_indexed_parquet(source: Path, destination: Path) -> int:
    """Rewrite a parquet file so pandas restores ``open_time`` as its index.

    Works batch by batch and replaces the destination only after success.

    Returns:
        Number of rows written.

    Raises:
        ValueError: If the source holds no rows.
    """
    reader = pq.ParquetFile(source)
    if reader.metadata.num_rows == 0:
        raise ValueError("download holds no rows; existing file left unchanged")
    template = reader.schema_arrow.empty_table().to_pandas().set_index(TIME_COLUMN)
    metadata = pa.Schema.from_pandas(template).metadata
    schema = reader.schema_arrow.with_metadata(metadata)
    partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
    try:
        with pq.ParquetWriter(partial, schema) as writer:
            for batch in reader.iter_batches(batch_size=ROW_GROUP_ROWS):
                table = pa.Table.from_batches([batch]).replace_schema_metadata(metadata)
                writer.write_table(table)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return int(reader.metadata.num_rows)


class ParquetStore:
    """A parquet file, or a hive-partitioned directory, of long-format bars."""

    def __init__(self, path: Path) -> None:
        """Open the dataset without reading its rows.

        Raises:
            FileNotFoundError: If the path does not exist.
            ValueError: If required columns are missing.
        """
        if not path.exists():
            raise FileNotFoundError(f"no parquet data at {path}")
        self.path = path
        self._dataset = ds.dataset(path, format="parquet", partitioning="hive")
        absent = {TIME_COLUMN, INSTRUMENT_COLUMN} - set(self._dataset.schema.names)
        if absent:
            raise ValueError(f"{path} lacks columns: {', '.join(sorted(absent))}")

    def summary(self) -> ParquetSummary:
        """Return size, schema and time range using only file footers."""
        rows, row_groups, size, files = 0, 0, 0, 0
        lows: list[pd.Timestamp] = []
        highs: list[pd.Timestamp] = []
        for fragment in self._dataset.get_fragments():
            metadata = fragment.metadata
            files += 1
            rows += metadata.num_rows
            row_groups += metadata.num_row_groups
            size += Path(fragment.path).stat().st_size
            time_position = metadata.schema.names.index(TIME_COLUMN)
            for group in range(metadata.num_row_groups):
                statistics = metadata.row_group(group).column(time_position).statistics
                if statistics is not None and statistics.has_min_max:
                    lows.append(pd.Timestamp(statistics.min))
                    highs.append(pd.Timestamp(statistics.max))
        return ParquetSummary(
            path=self.path,
            files=files,
            rows=rows,
            row_groups=row_groups,
            size_bytes=size,
            columns=tuple(ColumnInfo(f.name, str(f.type)) for f in self._dataset.schema),
            time_min=min(lows, default=None),
            time_max=max(highs, default=None),
        )

    def instruments(self) -> list[str]:
        """Return the distinct instrument codes, scanning one column in batches."""
        found: set[str] = set()
        for batch in self._dataset.to_batches(columns=[INSTRUMENT_COLUMN]):
            found.update(pc.unique(batch.column(0)).to_pylist())
        return sorted(found)

    def _expression(self, filters: BarFilter) -> ds.Expression | None:
        """Translate a filter into a pushdown expression."""
        time_type = self._dataset.schema.field(TIME_COLUMN).type
        parts: list[ds.Expression] = []
        if filters.instruments is not None:
            parts.append(ds.field(INSTRUMENT_COLUMN).isin(list(filters.instruments)))
        if filters.start is not None:
            parts.append(ds.field(TIME_COLUMN) >= pa.scalar(filters.start, type=time_type))
        if filters.end is not None:
            parts.append(ds.field(TIME_COLUMN) < pa.scalar(filters.end, type=time_type))
        if not parts:
            return None
        combined = parts[0]
        for part in parts[1:]:
            combined = combined & part
        return combined

    def _projection(self, columns: Sequence[str] | None) -> list[str] | None:
        """Return the columns to load, always including the time column."""
        if columns is None:
            return None
        return list(dict.fromkeys((TIME_COLUMN, *columns)))

    def read(
        self, filters: BarFilter | None = None, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Load matching rows into memory, indexed and sorted by ``open_time``.

        Args:
            filters: Instrument and time selection; everything when omitted.
            columns: Columns to load besides ``open_time``; all when omitted.
        """
        table = self._dataset.to_table(
            columns=self._projection(columns),
            filter=self._expression(filters or BarFilter()),
        )
        frame: pd.DataFrame = table.replace_schema_metadata(None).to_pandas()
        keys = [name for name in (TIME_COLUMN, INSTRUMENT_COLUMN) if name in frame.columns]
        return frame.sort_values(keys).set_index(TIME_COLUMN)

    def iter_batches(
        self,
        filters: BarFilter | None = None,
        columns: Sequence[str] | None = None,
        batch_rows: int = DEFAULT_BATCH_ROWS,
    ) -> Iterator[pd.DataFrame]:
        """Yield matching rows in chunks for data too large to load at once.

        Chunks follow file order and are not sorted across chunks.
        """
        batches = self._dataset.to_batches(
            columns=self._projection(columns),
            filter=self._expression(filters or BarFilter()),
            batch_size=batch_rows,
        )
        for batch in batches:
            if batch.num_rows:
                table = pa.Table.from_batches([batch]).replace_schema_metadata(None)
                yield table.to_pandas().set_index(TIME_COLUMN)

    def read_panel(self, field: str = "close", filters: BarFilter | None = None) -> pd.DataFrame:
        """Return a time x instrument table of one field."""
        return to_panel(self.read(filters, columns=(INSTRUMENT_COLUMN, field)), field)

    def sql(self, query: str) -> pd.DataFrame:
        """Run DuckDB SQL over the dataset, exposed as the table ``bars``.

        The query text is executed as given: use it only with SQL you wrote.
        """
        with duckdb.connect() as connection:
            connection.execute("SET TimeZone = 'UTC'")
            connection.register(SQL_VIEW, self._dataset)
            return connection.execute(query).df()

    def repartition(self, destination: Path) -> None:
        """Write a copy partitioned by instrument, so symbol filters skip other files.

        Raises:
            FileExistsError: If the destination already holds files.
        """
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"{destination} is not empty")
        ds.write_dataset(
            self._dataset,
            destination,
            format="parquet",
            partitioning=[INSTRUMENT_COLUMN],
            partitioning_flavor="hive",
            max_rows_per_group=ROW_GROUP_ROWS,
        )
