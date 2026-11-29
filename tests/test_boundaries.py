"""Configuration, database client, ingestion and command line."""

import io
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from typing import IO

import pandas as pd
import pytest

from quantbox.cli import main
from quantbox.config import DatabaseSettings, load_database_settings
from quantbox.domain.ports import QueryParam
from quantbox.infrastructure.clickhouse import ClickHouseClient, ClickHouseError, format_param
from quantbox.infrastructure.parquet_store import write_indexed_parquet
from quantbox.infrastructure.results import latest_path
from quantbox.services.ingestion import UniverseSpec, ingest_top_liquid

SETTINGS = DatabaseSettings("http://db.test:8123", "reader", "secret")


def test_settings_load_and_fail_fast(tmp_path: Path) -> None:
    """Missing keys are named, and the password stays out of repr."""
    env = tmp_path / "env"
    env.write_text("# comment\nDBUSER=reader\nDBPASSWORD='secret'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="DBHOST"):
        load_database_settings(env, {})
    loaded = load_database_settings(env, {"DBHOST": "http://db.test:8123"})
    assert loaded == SETTINGS
    assert "secret" not in repr(loaded)


def test_parameters_are_escaped() -> None:
    """Quotes and backslashes cannot break out of an array value."""
    assert format_param(["a'b", "c\\d"]) == "['a\\'b','c\\\\d']"
    assert format_param(5) == "5"


def test_client_sends_parameters_and_parses_rows() -> None:
    """Values travel as URL parameters, not inside the SQL."""
    seen: list[urllib.request.Request] = []

    def opener(request: urllib.request.Request, timeout: float) -> IO[bytes]:
        """Record the request and return one row."""
        seen.append(request)
        return io.BytesIO(json.dumps({"data": [{"x": 1}]}).encode())

    client = ClickHouseClient(SETTINGS, opener=opener)
    assert client.rows("SELECT {v:String} AS x;", {"v": "abc"}) == [{"x": 1}]
    query = urllib.parse.urlparse(seen[0].full_url).query
    assert urllib.parse.parse_qs(query) == {"param_v": ["abc"]}
    assert seen[0].data == b"SELECT {v:String} AS x FORMAT JSON"


def test_client_wraps_errors_and_removes_partial_download(tmp_path: Path) -> None:
    """Server errors keep their message and leave no file."""

    def opener(request: urllib.request.Request, timeout: float) -> IO[bytes]:
        """Fail like a missing table."""
        raise urllib.error.HTTPError(
            request.full_url, 404, "Not Found", Message(), io.BytesIO(b"UNKNOWN_TABLE")
        )

    target = tmp_path / "out.parquet"
    with pytest.raises(ClickHouseError, match="UNKNOWN_TABLE"):
        ClickHouseClient(SETTINGS, opener=opener).download_parquet("SELECT 1", target)
    assert not target.exists()


class FakeDatabase:
    """An in-memory stand-in for the market database."""

    def __init__(self, bars: pd.DataFrame) -> None:
        """Keep the bars to serve and a log of parameters."""
        self.bars = bars
        self.calls: list[Mapping[str, QueryParam]] = []

    def rows(
        self, sql: str, params: Mapping[str, QueryParam] | None = None
    ) -> list[dict[str, object]]:
        """Return a two-instrument ranking."""
        self.calls.append(params or {})
        return [
            {"instrument_code": "AAA", "total_quote_volume": 2.0},
            {"instrument_code": "BBB", "total_quote_volume": 1.0},
        ]

    def download_parquet(
        self, sql: str, destination: Path, params: Mapping[str, QueryParam] | None = None
    ) -> None:
        """Write the stored bars."""
        self.calls.append(params or {})
        self.bars.reset_index().to_parquet(destination, index=False)


def test_ingestion_uses_one_window_and_cleans_up(bars: pd.DataFrame, tmp_path: Path) -> None:
    """Ranking and download share a cutoff and no temporary file remains."""
    database = FakeDatabase(bars)
    target = tmp_path / "universe.parquet"
    now = datetime(2026, 2, 1, tzinfo=UTC)
    result = ingest_top_liquid(database, write_indexed_parquet, target, UniverseSpec(top_n=2), now)
    assert result.rows == len(bars)
    assert database.calls[0]["since"] == database.calls[1]["since"]
    assert database.calls[1]["codes"] == ["AAA", "BBB"]
    assert list(tmp_path.iterdir()) == [target]


def test_cli_backtest_writes_report(parquet_path: Path, tmp_path: Path) -> None:
    """The full path from parquet to equity curve works on a resampled timeframe."""
    out = tmp_path / "report"
    code = main(
        [
            "backtest",
            "--data", str(parquet_path),
            "--instruments", "AAA,BBB",
            "--benchmark", "AAA",
            "--timeframe", "15m",
            "--fast", "3",
            "--slow", "12",
            "--out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    assert latest_path(out, "equity", "png").stat().st_size > 0
    series = pd.read_parquet(latest_path(out, "series", "parquet"))
    assert {"equity", "drawdown", "rolling_return", "benchmark_equity"} <= set(series.columns)
    saved = latest_path(out, "metrics", "json").read_text(encoding="utf-8")
    metrics = json.loads(saved)["metrics"]
    assert {"sharpe", "calmar", "max_drawdown"} <= set(metrics)
    assert "treynor" in metrics["benchmark"]


def test_cli_reports_unknown_instrument(parquet_path: Path, tmp_path: Path) -> None:
    """A bad symbol exits with an error code."""
    arguments = ["backtest", "--data", str(parquet_path), "--instruments", "ZZZ"]
    assert main([*arguments, "--benchmark", "", "--out", str(tmp_path / "r")]) == 1
