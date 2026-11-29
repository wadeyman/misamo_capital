"""Refresh the top-100, 30-day, 5-minute parquet file.

A thin wrapper over ``quantbox ingest`` so ``python private_data/data.py`` keeps working.
"""

from pathlib import Path

from quantbox.cli import main

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "private_data" / "top100_5m_30d.parquet"

if __name__ == "__main__":
    raise SystemExit(main(["--env-file", str(ROOT / ".env.local"), "ingest", "--out", str(OUTPUT)]))
