"""Persist a backtest report to a directory."""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from quantbox.domain.report import BacktestReport
from quantbox.infrastructure.charts import plot_report
from quantbox.infrastructure.results import dated_path


@dataclass(frozen=True, slots=True)
class ReportFiles:
    """Paths written for one report."""

    chart: Path
    series: Path
    metrics: Path


def _json_safe(value: object) -> object:
    """Replace NaN and infinity, which JSON cannot represent, with ``None``."""
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_report(
    report: BacktestReport, directory: Path, settings: Mapping[str, object]
) -> ReportFiles:
    """Write the chart, the series table and a metrics file.

    Args:
        report: Backtest report.
        directory: Results folder; same-day files are replaced.
        settings: Run configuration recorded with the metrics for reproducibility.
            A ``benchmark`` entry labels the chart.
    """
    files = ReportFiles(
        chart=dated_path(directory, "equity", "png"),
        series=dated_path(directory, "series", "parquet"),
        metrics=dated_path(directory, "metrics", "json"),
    )
    benchmark = settings.get("benchmark")
    plot_report(report, files.chart, None if benchmark is None else str(benchmark))
    report.series.to_parquet(files.series)
    payload = {
        "strategy": report.result.strategy_name,
        "settings": dict(settings),
        "metrics": _json_safe(asdict(report.metrics)),
        "trading": {
            "window_bars": report.window_bars,
            "annual_turnover": report.annual_turnover,
            "total_cost": report.total_cost,
            "average_gross_exposure": report.average_gross_exposure,
        },
    }
    files.metrics.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return files
