# System updates

What changed, newest first. Keep entries short. Results belong in
[backtest/results](backtest/results/), findings in [backtest/reports](backtest/reports/).

## 2026-11-29

- `quantbox analyse` now also charts the next strongest spreads (`spreads-2.png` onwards, up to 21 per
  method).
- Copied the markdown of the two skills used so far (`python-code-standards`, `dataviz`) into
  `skills/`. Scripts were not copied.
- Added the other personal skills: `app-building-standards`, `docker-image-builder`.
- Results and charts now go to `backtest/results/` and findings pages to `backtest/reports/`, named
  `yyyy-mm-dd-<name>`.
- Added `quantbox analyse` to chart screen results (reversion, windows, drift, spreads).
- `quantbox backtest` and `quantbox screen` write there by default; `reports/latest` is no longer used.
- Moved earlier screen outputs from `research/reports/`; the old report became a dated findings page.
- Updated the README, specs and findings links, and added this log.
- Added walk-forward screens for distance pairs and Johansen baskets (`quantbox screen`), with specs in
  `research/STRATEGIES.md` and a trial log in `research/trials.csv`.
- Added a null control (`research/null_control.py`) and four backtest engine checks.
- Added the `statsmodels` dependency.
- Tested both methods on the 30-day file. Conclusion: no evidence yet of better-than-chance reversion
  ([findings](backtest/reports/2026-11-29-findings.md)).
