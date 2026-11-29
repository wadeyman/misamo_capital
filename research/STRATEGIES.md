# Strategy specs: discovery screen

Approved 2026-11-29. Scope: screen only, **no P&L backtest**. Methods: distance (3A) and Johansen (3C).
Engle-Granger (3B) is deferred. The values below mirror `ScreenSpec` in
`src/quantbox/services/screening.py`; change both together and treat each change as a new trial.

## Rules

- Do not load the holdout.
- Log every run in `research/trials.csv`, including failures. Budget: 60 trials.
- Do not edit the backtest engine or existing tests without approval.
- Save results and charts in `backtest/results/` and findings pages in `backtest/reports/`, named
  `yyyy-mm-dd-<name>` (one or two words).

## Shared

```yaml
data: private_data/top100_5m_30d.parquet   # Binance perpetuals, 5m
universe: instruments quoted in USDT
holdout: last 6 days
formation_window: 7d
test_window: 3d
step: 3d
spread_model: Ornstein-Uhlenbeck, fitted as AR(1) on formation only
z_score: (spread - theta) / stationary_std
entry: abs(z) >= 2.0
exit: z returns to within 0.5 of zero
half_life_filter: 1h to 24h
cost_hurdle: 1.5 stationary std, as a return at gross exposure 1, exceeds 24 bps
             # 2 x the 12 bps round trip (5 bps fee + 1 bp slippage per side)
not_modelled: funding, market impact
```

## Distance

```yaml
idea: distance_pairs
reason: "assets that share a driver move together; temporary flows push them apart"
universe_per_window: top 50 by formation-window quote volume (1,225 pairs)
spread: price_i / price_i0 - price_j / price_j0   # base is formation start, kept in the test window
selection: 20 smallest sums of squared differences
weights: +0.5 / -0.5
baseline: 20 random pairs per window, seed 7
reject_if: selected pairs revert no more often than random pairs, or none clears both filters
```

## Johansen

```yaml
idea: johansen_baskets
reason: "assets in one economic group share a common driver"
baskets: every 3-asset combination within a group
groups:
  majors: [BTC, ETH, BNB, SOL]
  layer1: [SOL, AVAX, SUI, NEAR, APT, ADA, DOT]
  layer2: [ARB, OP, STRK]
  meme: [DOGE, 1000SHIB, 1000PEPE, PENGU, TRUMP]
  defi: [UNI, AAVE, ENA, ETHFI]
  payments: [XRP, XLM, LTC, BCH, HBAR]
assumption: each log price is I(1)
test: trace test of rank 0 at 95%, det_order 0, k_ar_diff 1
spread: sum of weight x log price
weights: first eigenvector, scaled so absolute weights sum to 1
baseline: baskets that fail the test
multiple_testing: about 5% of baskets pass by chance (about 3 of 64 per window)
reject_if: passing baskets revert no more often than failing ones, or none clears both filters
```
