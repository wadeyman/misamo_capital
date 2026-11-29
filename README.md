# quantbox

First slice of the research factory described in [PIPELINE.md](PIPELINE.md): market data
(layer 1) and backtesting (part of layer 4). Earlier work, including the xU3O8 research notebook and
the pricing service scaffold, is in [archive/](archive/).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env.local    # then fill in DBHOST, DBUSER, DBPASSWORD
```

Run commands from the project root. Process environment variables override `.env.local`.

## Data commands

```bash
quantbox instruments                       # list instrument codes in the database
quantbox ingest                            # top 100 by quote volume, 30 days of 5m bars
quantbox ingest --top 20 --days 90 --out private_data/top20_90d.parquet
python private_data/data.py                # same as the default `quantbox ingest`

quantbox inspect                           # schema, rows and time range (reads footers only)
quantbox quality                           # gaps, duplicates, zero volume, stale instruments
quantbox sql "SELECT instrument_code, sum(quote_volume) v FROM bars GROUP BY 1 ORDER BY v DESC LIMIT 5"
quantbox repartition private_data/top100_5m_30d.parquet private_data/by_instrument
```

`ParquetStore` for use in research code:

```python
from pathlib import Path

import pandas as pd

from quantbox.domain.bars import BarFilter, resample_bars
from quantbox.infrastructure.parquet_store import ParquetStore

store = ParquetStore(Path("private_data/top100_5m_30d.parquet"))
btc = store.read(BarFilter(("BTCUSDT",), start=pd.Timestamp("2026-11-01")))
hourly = resample_bars(btc, "1h")
closes = store.read_panel("close")                     # time x instrument
for chunk in store.iter_batches(batch_rows=100_000):   # data larger than memory
    ...
```

`ParquetStore` accepts a single file or a directory written by `repartition`.

## Backtesting

```bash
quantbox backtest --instruments BTCUSDT --benchmark BTCUSDT --timeframe 1h
quantbox backtest --instruments BTCUSDT,ETHUSDT,SOLUSDT --strategy equal --window 1D
quantbox backtest --instruments ETHUSDT --fast 12 --slow 48 --short --out reports/eth_ma
```

Each run writes `equity_curve.png` (equity, drawdown, rolling return, rolling volatility),
`series.parquet` (the same values as a table) and `metrics.json` (metrics and run settings) to
`--out`, default `reports/latest`, replacing earlier files there.

### Any timeframe

Bar density is measured from the timestamps (about 105,000 a year for 24/7 5m data, about
252-261 for exchange-traded daily data) and drives all annualisation. `--timeframe` resamples
upward and drops incomplete buckets. `--window` takes bars (`96`) or a duration (`1D`);
`--fast` and `--slow` are bar counts.

### Engine assumptions

- A weight decided at the close of bar `t` earns the return from `t` to `t+1`.
- The portfolio rebalances to target every bar. Costs apply to the traded fraction of equity:
  5 bps fee plus 1 bp slippage by default. Check these against your actual fee tier.
- Funding, market impact, margin, liquidation and the final closing trade are not modelled.
- A gap in prices earns the whole move when the price reappears.

### Metrics

| Metric | Definition |
|---|---|
| CAGR | Compounded growth annualised by observed bars per year |
| Sharpe | Mean excess return / standard deviation, annualised |
| Sortino | Mean excess return / downside deviation, annualised |
| Calmar | CAGR / absolute maximum drawdown, over the whole sample |
| Treynor | Annualised mean excess return / beta to the market series |
| Alpha | Annualised Jensen's alpha |
| VaR, expected shortfall | 5% historical quantile and tail mean of per-bar returns |

The market series must use the same bar size as the strategy. Ratios that are undefined
(for example zero volatility) are `nan` on screen and `null` in `metrics.json`.

### Writing a strategy

Any object with a `name` and `target_weights(prices) -> weights` works:

```python
class Reversal:
    name = "1-bar reversal"

    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        return -np.sign(prices.pct_change(fill_method=None)).fillna(0) / prices.shape[1]

report = build_report(run_backtest(closes, Reversal()))
```

Use only data up to each row; the engine adds the one-bar delay but cannot detect look-ahead
inside a strategy.

## Layout

```
src/quantbox/
  domain/          pure logic: frequency, bars, returns, metrics, strategies, backtest, report
  services/        ingestion and research use cases
  infrastructure/  ClickHouse, parquet, charts, report files
  cli.py           command line
tests/
```

Dependencies point inward: `cli -> services -> domain`; infrastructure implements the
interfaces in `domain/ports.py`.

## Checks

```bash
ruff format src tests private_data
ruff check src tests private_data
mypy
pytest
```

## Known limits

- The ingested universe is ranked on the same window that is saved, so backtests across it
  carry **selection and survivorship bias**. Point-in-time universes are not built yet.
- With less than a year of data, annualised return, Sharpe and Calmar are extrapolations and
  can be extreme.
- An `http://` database URL sends the password across the network unencrypted. Use `https://`
  if the server offers it.
