"""Command-line interface: ``quantbox <command>``."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from quantbox.config import DEFAULT_ENV_FILE, load_database_settings
from quantbox.domain.analysis import (
    DISTANCE,
    JOHANSEN,
    SpreadPath,
    gap_label,
    measure_label,
    null_range,
    window_reversion,
)
from quantbox.domain.backtest import (
    DEFAULT_CAPITAL,
    DEFAULT_FEE_BPS,
    DEFAULT_SLIPPAGE_BPS,
    CostModel,
)
from quantbox.domain.bars import quality_report
from quantbox.domain.report import BacktestReport
from quantbox.domain.strategies import EqualWeight, MovingAverageCrossover, Strategy
from quantbox.infrastructure.clickhouse import ClickHouseClient, ClickHouseError
from quantbox.infrastructure.parquet_store import ParquetStore, write_indexed_parquet
from quantbox.infrastructure.report_writer import write_report
from quantbox.infrastructure.results import RESULTS_DIR, dated_path, latest_path
from quantbox.infrastructure.screen_charts import (
    plot_drift,
    plot_reversion,
    plot_spreads,
    plot_windows,
)
from quantbox.infrastructure.trial_ledger import Trial, append_trial
from quantbox.services.analysis import (
    DEFAULT_EXAMPLES,
    DEFAULT_PAGES,
    example_spreads,
    spread_pages,
)
from quantbox.services.ingestion import (
    DEFAULT_DAYS,
    DEFAULT_INTERVAL,
    DEFAULT_TOP_N,
    UniverseSpec,
    ingest_top_liquid,
    list_instruments,
)
from quantbox.services.research import BacktestRequest, run_research_backtest
from quantbox.services.screening import (
    BASELINE,
    EVERY,
    FILTERED,
    SELECTED,
    ScreenSpec,
    WindowScreener,
    distance_candidates,
    johansen_candidates,
    run_screen,
)

DEFAULT_DATA = Path("private_data/top100_5m_30d.parquet")
DEFAULT_FAST = 20
DEFAULT_SLOW = 100
ALL_INSTRUMENTS = "all"
DEFAULT_LEDGER = Path("research/trials.csv")
SCREENERS: dict[str, WindowScreener] = {
    DISTANCE: distance_candidates,
    JOHANSEN: johansen_candidates,
}
PERCENT_METRICS = frozenset(
    {
        "total_return",
        "cagr",
        "annual_volatility",
        "max_drawdown",
        "hit_rate",
        "value_at_risk_95",
        "expected_shortfall_95",
        "benchmark_total_return",
        "alpha",
        "tracking_error",
    }
)

logger = logging.getLogger("quantbox")


def _window(text: str) -> int | str:
    """Parse a rolling window given as a bar count or a duration."""
    return int(text) if text.isdigit() else text


def _format_value(name: str, value: object) -> str:
    """Format one metric for the terminal."""
    if isinstance(value, float):
        return f"{value:.2%}" if name in PERCENT_METRICS else f"{value:,.4f}"
    return str(value)


def format_report(report: BacktestReport) -> str:
    """Return the metrics of a report as an aligned text table."""
    values = asdict(report.metrics)
    relative = values.pop("benchmark")
    lines = [f"Strategy: {report.result.strategy_name}"]
    lines += [f"  {name:<24}{_format_value(name, value):>16}" for name, value in values.items()]
    if relative is not None:
        lines.append("Versus benchmark")
        lines += [f"  {n:<24}{_format_value(n, v):>16}" for n, v in relative.items()]
    lines.append("Trading")
    lines.append(f"  {'annual_turnover':<24}{report.annual_turnover:>16,.1f}")
    lines.append(f"  {'total_cost':<24}{report.total_cost:>16.2%}")
    lines.append(f"  {'average_gross_exposure':<24}{report.average_gross_exposure:>16.2%}")
    return "\n".join(lines)


def _database(args: argparse.Namespace) -> ClickHouseClient:
    """Return a client configured from the env file."""
    return ClickHouseClient(load_database_settings(args.env_file))


def _run_instruments(args: argparse.Namespace) -> None:
    """Print every instrument code in the database."""
    codes = list_instruments(_database(args))
    print(f"{len(codes)} unique instruments")
    print("\n".join(codes))


def _run_ingest(args: argparse.Namespace) -> None:
    """Pull the most liquid instruments into a parquet file."""
    spec = UniverseSpec(args.top, args.days, args.interval, args.exchange)
    result = ingest_top_liquid(_database(args), write_indexed_parquet, args.out, spec)
    for rank, item in enumerate(result.universe, 1):
        print(f"{rank:>3}. {item.code:<20} {item.quote_volume:,.0f}")
    print(f"\nSaved {result.rows:,} rows, {len(result.universe)} instruments -> {result.path}")


def _run_inspect(args: argparse.Namespace) -> None:
    """Print dataset metadata."""
    summary = ParquetStore(args.data).summary()
    print(f"{summary.path}: {summary.rows:,} rows, {summary.files} file(s), ", end="")
    print(f"{summary.row_groups} row group(s), {summary.size_bytes / 1e6:.1f} MB")
    print(f"time range: {summary.time_min} -> {summary.time_max}")
    for column in summary.columns:
        print(f"  {column.name:<24}{column.dtype}")


def _run_quality(args: argparse.Namespace) -> None:
    """Print data-quality totals and the instruments with the most problems."""
    columns = ("instrument_code", "close", "volume")
    report = quality_report(ParquetStore(args.data).read(columns=columns))
    print(f"{len(report)} instruments, {int(report['rows'].sum()):,} rows")
    for name in ("missing", "duplicates", "zero_volume", "non_positive_close"):
        print(f"  {name:<22}{int(report[name].sum()):>10,}")
    print(f"  {'stale instruments':<22}{int((report['stale_by'] > pd.Timedelta(0)).sum()):>10,}")
    order = ["stale_by", "missing", "duplicates", "zero_volume"]
    print(report.sort_values(order, ascending=False).head(args.limit).to_string())


def _run_sql(args: argparse.Namespace) -> None:
    """Print the result of a DuckDB query over the table ``bars``."""
    print(ParquetStore(args.data).sql(args.query).to_string(index=False))


def _run_repartition(args: argparse.Namespace) -> None:
    """Write an instrument-partitioned copy of a dataset."""
    ParquetStore(args.data).repartition(args.destination)
    print(f"Partitioned dataset written to {args.destination}")


def _build_strategy(args: argparse.Namespace) -> Strategy:
    """Return the strategy chosen on the command line."""
    if args.strategy == "equal":
        return EqualWeight()
    return MovingAverageCrossover(args.fast, args.slow, args.short)


def _run_backtest(args: argparse.Namespace) -> None:
    """Run a backtest, print its metrics and write its report files."""
    everything = args.instruments == ALL_INSTRUMENTS
    request = BacktestRequest(
        instruments=None if everything else tuple(args.instruments.split(",")),
        benchmark=args.benchmark or None,
        timeframe=args.timeframe,
        start=None if args.start is None else pd.Timestamp(args.start),
        end=None if args.end is None else pd.Timestamp(args.end),
        costs=CostModel(args.fee_bps, args.slippage_bps),
        initial_capital=args.capital,
        window=args.window,
        risk_free_rate=args.risk_free,
    )
    strategy = _build_strategy(args)
    report = run_research_backtest(ParquetStore(args.data), strategy, request)
    settings = {
        key: value for key, value in vars(args).items() if key not in {"handler", "env_file"}
    }
    files = write_report(report, args.out, settings)
    print(format_report(report))
    print(f"\nEquity curve: {files.chart}\nSeries:       {files.series}")
    print(f"Metrics:      {files.metrics}")


def _run_screen(args: argparse.Namespace) -> None:
    """Screen one method, save its candidates and log the trial even if it fails."""
    spec = ScreenSpec()
    trial = Trial(
        run_at=datetime.now(UTC).isoformat(timespec="seconds"),
        method=args.method,
        status="failed",
        data=str(args.data),
        spec=json.dumps(asdict(spec)),
    )
    try:
        store = ParquetStore(args.data)
        summary = store.summary()
        if summary.time_min is None or summary.time_max is None:
            raise ValueError(f"{args.data} has no time statistics")
        result = run_screen(store, SCREENERS[args.method], summary.time_min, summary.time_max, spec)
        destination = dated_path(args.out, args.method, "csv")
        result.candidates.to_csv(destination, index=False)
        table = result.summary
        survivors = table[(table["group"] == SELECTED) & (table["subset"] == FILTERED)]
        trial = replace(
            trial,
            status="ok",
            holdout_start=result.holdout_start.isoformat(),
            windows=len(result.windows),
            candidates=len(result.candidates),
            survivors=int(survivors["candidates"].sum()),
        )
    finally:
        append_trial(args.ledger, trial)
    print(f"{args.method}: {len(result.windows)} windows, holdout from {result.holdout_start}")
    print(result.summary.set_index(["group", "subset"]).T.to_string())
    print(f"\nCandidates: {destination}\nTrial log:  {args.ledger}")


def _add_screen_command(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Register the discovery screen command."""
    screen = commands.add_parser("screen", help="walk-forward screen of spread candidates")
    screen.add_argument("method", choices=tuple(SCREENERS))
    screen.add_argument("--data", type=Path, default=DEFAULT_DATA)
    screen.add_argument("--out", type=Path, default=RESULTS_DIR)
    screen.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    screen.set_defaults(handler=_run_screen)


def _plot_spread_pages(ranked: Sequence[Sequence[SpreadPath]], results: Path) -> list[Path]:
    """Save the strongest spreads as ``spreads``, then ``spreads-2`` and onwards."""
    charts: list[Path] = []
    for number, page in enumerate(spread_pages(ranked), 1):
        name = "spreads" if number == 1 else f"spreads-{number}"
        charts.append(dated_path(results, name, "png"))
        plot_spreads(page, charts[-1])
    return charts


def _run_analyse(args: argparse.Namespace) -> None:
    """Chart the newest screen and null-control results."""
    store = ParquetStore(args.data)
    last_bar = store.summary().time_max
    if last_bar is None:
        raise ValueError(f"{args.data} has no time statistics")
    spec = ScreenSpec()
    null = pd.read_csv(latest_path(args.results, "null", "csv"))
    candidates = {
        method: pd.read_csv(latest_path(args.results, method, "csv")) for method in SCREENERS
    }
    rates = [
        null_range(null, measure_label(method, group, EVERY, "reversion rate"), method, group)
        for method in SCREENERS
        for group in (SELECTED, BASELINE)
    ]
    gaps = [null_range(null, gap_label(method), method, SELECTED) for method in SCREENERS]
    count = DEFAULT_EXAMPLES * DEFAULT_PAGES
    ranked = [
        example_spreads(store, table, method, last_bar, spec, count)
        for method, table in candidates.items()
    ]
    windows = {method: window_reversion(table) for method, table in candidates.items()}
    names = ("reversion", "windows", "drift")
    charts = {name: dated_path(args.results, name, "png") for name in names}
    plot_reversion(rates, gaps, charts["reversion"])
    plot_windows(windows, charts["windows"])
    plot_drift(candidates, charts["drift"])
    spread_charts = _plot_spread_pages(ranked, args.results)
    for method, table in windows.items():
        print(f"\n{method}\n{table.to_string()}")
    print("\n" + "\n".join(str(path) for path in (*charts.values(), *spread_charts)))


def _add_analyse_command(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Register the results visualisation command."""
    analyse = commands.add_parser("analyse", help="chart the newest screening results")
    analyse.add_argument("--data", type=Path, default=DEFAULT_DATA, help="the screened bars")
    analyse.add_argument("--results", type=Path, default=RESULTS_DIR)
    analyse.set_defaults(handler=_run_analyse)


def _add_data_commands(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Register the database and parquet commands."""
    probe = commands.add_parser("instruments", help="list instrument codes in the database")
    probe.set_defaults(handler=_run_instruments)

    ingest = commands.add_parser("ingest", help="pull the most liquid instruments to parquet")
    ingest.add_argument("--top", type=int, default=DEFAULT_TOP_N)
    ingest.add_argument("--days", type=int, default=DEFAULT_DAYS)
    ingest.add_argument("--interval", default=DEFAULT_INTERVAL)
    ingest.add_argument("--exchange")
    ingest.add_argument("--out", type=Path, default=DEFAULT_DATA)
    ingest.set_defaults(handler=_run_ingest)

    inspect = commands.add_parser("inspect", help="show parquet metadata")
    inspect.add_argument("data", type=Path, nargs="?", default=DEFAULT_DATA)
    inspect.set_defaults(handler=_run_inspect)

    quality = commands.add_parser("quality", help="check bars for gaps and bad values")
    quality.add_argument("data", type=Path, nargs="?", default=DEFAULT_DATA)
    quality.add_argument("--limit", type=int, default=10)
    quality.set_defaults(handler=_run_quality)

    sql = commands.add_parser("sql", help="run DuckDB SQL over the table 'bars'")
    sql.add_argument("query")
    sql.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sql.set_defaults(handler=_run_sql)

    repartition = commands.add_parser("repartition", help="partition a dataset by instrument")
    repartition.add_argument("data", type=Path)
    repartition.add_argument("destination", type=Path)
    repartition.set_defaults(handler=_run_repartition)


def _add_backtest_command(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Register the backtest command."""
    run = commands.add_parser("backtest", help="backtest a strategy on parquet bars")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run.add_argument("--instruments", default="BTCUSDT", help="comma-separated codes or 'all'")
    run.add_argument("--benchmark", default="BTCUSDT", help="market series; '' to disable")
    run.add_argument("--timeframe", help="resample to e.g. 15m, 1h, 1D")
    run.add_argument("--start", help="inclusive UTC start time")
    run.add_argument("--end", help="exclusive UTC end time")
    run.add_argument("--strategy", choices=("ma", "equal"), default="ma")
    run.add_argument("--fast", type=int, default=DEFAULT_FAST, help="fast window in bars")
    run.add_argument("--slow", type=int, default=DEFAULT_SLOW, help="slow window in bars")
    run.add_argument("--short", action="store_true", help="allow short positions")
    run.add_argument("--fee-bps", type=float, default=DEFAULT_FEE_BPS)
    run.add_argument("--slippage-bps", type=float, default=DEFAULT_SLIPPAGE_BPS)
    run.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    run.add_argument("--window", type=_window, help="rolling window: bars or e.g. 1D")
    run.add_argument("--risk-free", type=float, default=0.0, help="annual rate as a fraction")
    run.add_argument("--out", type=Path, default=RESULTS_DIR)
    run.set_defaults(handler=_run_backtest)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for all commands."""
    parser = argparse.ArgumentParser(prog="quantbox", description="Quant research toolbox")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    commands = parser.add_subparsers(required=True)
    _add_data_commands(commands)
    _add_backtest_command(commands)
    _add_screen_command(commands)
    _add_analyse_command(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, OSError, ClickHouseError, duckdb.Error) as err:
        logger.error("%s", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
