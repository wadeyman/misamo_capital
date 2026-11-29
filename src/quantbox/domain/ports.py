"""Interfaces that infrastructure implements for the services."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import pandas as pd

from quantbox.domain.bars import BarFilter

QueryParam = str | int | float | Sequence[str]


class MarketDatabase(Protocol):
    """A queryable market-data database using named, typed query parameters."""

    def rows(
        self, sql: str, params: Mapping[str, QueryParam] | None = None
    ) -> list[dict[str, object]]:
        """Return query results as one mapping per row."""
        ...

    def download_parquet(
        self, sql: str, destination: Path, params: Mapping[str, QueryParam] | None = None
    ) -> None:
        """Stream query results to a parquet file without holding them in memory."""
        ...


class BarReader(Protocol):
    """A source of long-format bars indexed by ``open_time``."""

    def read(
        self, filters: BarFilter | None = None, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Return matching bars."""
        ...
