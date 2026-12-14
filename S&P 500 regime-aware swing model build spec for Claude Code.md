# S&P 500 regime-aware swing model: build spec for Claude Code

Dec 13, 2026 · @Cheng zhen

## Overview and constraints

Build a two-stage ML system that issues one daily long/flat signal on SPY for holds of days to weeks. Stage 1 classifies the market regime. Stage 2 predicts forward returns conditioned on that regime. Nothing goes live until it passes the research gates in this spec, and the final product is a dashboard showing regime, feature drivers and signal.

**Hard constraints**

- **Free data only.** FRED/ALFRED, Treasury, Cboe, CFTC, NAAIM, plus free broker APIs (Alpaca Basic or Interactive Brokers) for live ETF prices.
- **Instrument:** SPY. ETF data is free in real time; ES futures data is not. Futures (MES) can be a later extension.
- **Decision frequency:** once per trading day, about 30 minutes before the US close. Macro data keeps its native weekly or monthly frequency.
- **Positions:** long or flat in v1. Shorting is a later experiment, not a default.
- **Research before live:** prototype, validate, then paper trade. Real money only after the paper-trading gate passes.
- **Language and tools:** Python 3.11+, local Parquet/DuckDB storage, pytest for all leakage checks.

**Out of scope for v1:** intraday trading, options, paid data (CDS, dealer gamma, earnings revisions, BofA Fund Manager Survey), and automated real-money order routing.

## Architecture and repo structure

&#91;embedded content: System architecture · research and live share one path\]

The backtester and the live job call the same feature builder and models. Only models that pass the gates are promoted to the live signal.

```
sp500-regime/
  config/            sources.yaml, availability.yaml, model.yaml, holdout.yaml
  data/              raw/ and store.duckdb (gitignored)
  src/regime/
    ingest/          one module per source; writes available_at
    features/        feature library: pure functions of (store, t)
    models/          hmm.py, signal.py, baselines.py
    backtest/        walk_forward.py, engine.py, metrics.py, overfitting.py
    live/            daily_job.py, broker.py, health.py, parity.py
    dashboard/       app.py (Streamlit)
  research/          notebooks and the research report
  tests/             leakage tests first, then unit tests
```

## Data sources and point-in-time ingestion

Every observation is stored with the timestamp it became available, and every feature reads only rows available before the decision time. This one rule prevents most leakage.

**Storage schema** (one long table per source, Parquet + DuckDB):

```
series_id | obs_date | value | available_at (UTC) | vintage_date | source
```

| Source | What | Series / tickers | Availability rule (assumed lag) |
| --- | --- | --- | --- |
| FRED (daily) | Treasury yields, real yields, breakevens | DGS3MO, DGS2, DGS10, DGS30, DFII10, T10YIE | Next business day, 18:00 ET |
| FRED (daily) | Credit spreads | BAMLH0A0HYM2, BAMLC0A0CM | Next business day. Check how much history FRED exposes; fall back to HYG/LQD vs IEF. |
| FRED (daily/weekly) | Liquidity: Fed assets, TGA, reverse repo | WALCL (weekly, Thu 16:30 ET), WTREGEN, RRPONTSYD | Per release calendar |
| FRED / ALFRED (monthly) | Macro: CPI, core PCE, payrolls, unemployment, M2, claims | CPIAUCSL, PCEPILFE, PAYEMS, UNRATE, M2SL, ICSA | Actual release date from ALFRED vintages; use first-release values in backtests |
| Yahoo Finance (history) + Alpaca/IBKR (live) | ETF prices | SPY, RSP, QQQ, IWM, HYG, LQD, IEF, TLT, SHY, UUP, GLD, USO, CPER, XLY, XLP, SMH | Live snapshot at 15:30 ET |
| Cboe / Yahoo | Volatility indices | ^VIX, ^VIX3M, ^VVIX, ^SKEW | Same-day close for history; live snapshot at 15:30 ET |
| CFTC | Commitments of Traders, E-mini S&P 500 | Leveraged funds and asset managers net positions | Friday 15:30 ET for Tuesday data |
| NAAIM | Active manager equity exposure | Weekly index | Wednesday publication |

**Rules**

- Backtests use ALFRED first-release values for revised macro series, never today's revised history.
- The availability lags above are config values in `config/availability.yaml`, not hard-coded.
- History starts around 2007 because VIX3M and HYG begin then. Shorter-history features are allowed but must be marked missing, not backfilled.
- Historical data comes from Yahoo Finance, but the live pipeline must not depend on it: it breaks without warning. Every live source needs a fallback, and all pulls are cached locally.

## Features

About 40 to 60 features in six families. Slow features feed the regime model; all features feed the signal model. Each feature is a pure function of data with `available_at` at or before the decision time `t`.

| Family | Features | Used by |
| --- | --- | --- |
| Trend and momentum | SPY distance from 50/200-day MA, 20/60/120/252-day returns, drawdown from 252-day high | Both |
| Volatility | 20-day realized vol, VIX level, VIX/VIX3M ratio, VVIX, VIX minus realized vol, SKEW | Both |
| Rates and Fed | 2Y, 10Y, 30Y levels and 5/20-day changes, 2s10s and 3m10y slopes, 10Y real yield, breakevens, SHY 20-day return as a Fed-path proxy | Both |
| Credit and liquidity | HY and IG OAS and their 20-day changes, HYG/IEF and LQD/IEF ratios, net liquidity (WALCL − WTREGEN − RRPONTSYD) 4-week change | Both |
| Breadth and cross-asset | RSP/SPY, IWM/SPY, XLY/XLP, SMH/SPY, UUP, GLD, USO, CPER/GLD ratio trends | Signal |
| Positioning and calendar | CFTC net positioning z-score, NAAIM exposure, days to next FOMC/CPI/payrolls, opex week, month-end, macro surprises as release-to-release changes | Signal |

**Transform rules**

- Normalise with rolling or expanding windows only, e.g. 252-day rolling z-scores or percentile ranks. Never use full-sample mean, standard deviation or min/max.
- Forward-fill low-frequency data from its `available_at`, never from its `obs_date`. Never interpolate.
- Missing values stay missing (LightGBM handles NaN). Any imputer is fit inside the training fold only.
- Feature selection and pruning happen inside walk-forward training folds only.

## Stage 1: regime model

A Gaussian Hidden Markov Model with 2 to 4 states, fit on 5 to 8 slow features, outputs today's regime probabilities using only data up to today.

- **Inputs:** SPY distance from its 200-day MA, 20-day realized vol, VIX/VIX3M, 20-day change in HY OAS, 20-day change in 2s10s, and 4-week change in net liquidity. Use z-scored, weekly-smoothed versions.
- **Model:** `hmmlearn` GaussianHMM, full or diagonal covariance. Choose the number of states by BIC *and* interpretability; expected states are calm bull, volatile bull, stress and recovery.
- **Filtered probabilities only.** Use the forward algorithm, P(state at t | data up to t). Never use Viterbi paths or smoothed probabilities from `predict` or `predict_proba` on a full series: they use future observations and leak.
- **Refits:** refit on an expanding window at each walk-forward step. Align state labels across refits deterministically, e.g. sort states by mean realized vol, so "state 2" always means the same thing.
- **Baseline regime:** a rule-based 2×2 of above/below the 200-day MA × VIX/VIX3M above/below 1. The HMM must add value over this baseline in Stage 2, or the baseline is used instead.
- **Diagnostics:** average regime duration (target: weeks, not days), switches per year, forward-return and vol distributions per regime, and how stable the regime assignments stay when the model is refit.

## Stage 2: signal model

A LightGBM classifier takes all features plus the Stage 1 regime probabilities and predicts whether SPY's vol-scaled 10-day forward return is positive. Its probability is mapped to a long/flat position.

- **Primary label:** sign of the SPY return from t+1 to t+10, divided by 20-day realized vol at t. Secondary labels to test: 5- and 20-day horizons, and triple-barrier labels (take-profit and stop at k × daily vol, time-out at 10 days).
- **Model variants to compare:** (a) one model with regime probabilities as features, (b) one model per regime, (c) the same model with no regime input. Variant (c) is the test of whether the regime layer helps.
- **Position rule:** long when P(up) exceeds a threshold tuned in validation folds only, otherwise flat. Optional volatility targeting: scale exposure to about 12% annualised vol, capped at 1×.
- **Hysteresis:** require the probability to clear separate entry and exit thresholds, to cut turnover from flip-flopping.
- **Explainability:** compute SHAP values for every prediction and store them. These feed the dashboard's "what the model thinks matters today" panel.
- **Calibration:** check reliability curves out of sample and apply isotonic calibration fit on validation folds if needed.

**Baselines every variant must beat, after costs:**

1. Buy and hold SPY
2. Buy and hold SPY volatility-targeted to the same vol
3. 200-day moving-average trend rule
4. Rule-based 2×2 regime filter alone

## Leakage prevention checklist

Each item below must be an automated pytest test or an enforced code path, not a convention. The research phase cannot close until every box is ticked.

- [ ] **Truncation test:** for 200 random dates t, compute features on data cut at t and on the full dataset. They must be identical. This is the master test for look-ahead in features.
- [ ] **Availability timestamps:** every feature row is built from source rows with `available_at` ≤ decision time. A test injects a fake value with a future `available_at` and asserts it never appears.
- [ ] **Release lags:** weekly and monthly macro series switch values only on their release date, checked against ALFRED vintage dates.
- [ ] **First-release values:** revised macro series use ALFRED vintages in backtests.
- [ ] **No full-sample statistics:** scalers, imputers, PCA, feature selection and threshold tuning are fit inside each training fold. Enforce this with sklearn Pipelines fit per fold.
- [ ] **Filtered HMM only:** a test asserts the regime probability at t does not change when data after t is appended.
- [ ] **Label overlap:** purge training samples whose label window (t+1 to t+h) overlaps the test window, and embargo at least h trading days after each test block.
- [ ] **Execution timing:** features use the 15:30 ET snapshot and the trade fills at the close of the same day, or features use the close and the trade fills at the next open. The backtest picks one convention and tests it explicitly.
- [ ] **Survivorship:** any constituent-based breadth feature uses historical index membership, not today's members.
- [ ] **Holdout lock:** the final holdout period is excluded by a config flag that raises an error if read before Phase 4.
- [ ] **Trial log:** every backtest run is logged with its config, so the number of trials is known for the Deflated Sharpe Ratio.
- [ ] **Canary features:** pure-noise features must rank near the bottom of importance. If a noise feature ranks high, the model is fitting noise.
- [ ] **Timezones and calendars:** all timestamps stored in UTC, the NYSE trading calendar from `pandas_market_calendars`, and half days handled.

## Validation, backtesting and out-of-sample protocol

The data is split into three periods: research with walk-forward validation (2007 to end-2021), a locked holdout tested once (2022 to latest), then at least 3 months of live paper trading. The holdout includes the 2022 bear market on purpose.

**Walk-forward design**

- Expanding training window, at least 5 years before the first test block.
- Retrain every quarter. Each test block is the next quarter.
- Purge and embargo as in the leakage checklist. Also report purged k-fold cross-validation (López de Prado) as a second view.
- Hyperparameters are tuned with nested validation inside each training window only.

**Backtest engine**

- Vectorised daily engine, one position decision per day.
- Costs: 1 bp commission + 2 bp slippage per side on SPY as the default, plus a stress test at 5 bp per side.
- Cash earns the 3-month T-bill rate (DGS3MO) when flat.

**Metrics, reported per period and per regime:** CAGR, annualised vol, Sharpe, Sortino, max drawdown, Calmar, hit rate, average trade length, turnover, % time invested, and performance by regime.

**Overfitting and significance checks**

- Deflated Sharpe Ratio, using the logged number of trials.
- Probability of Backtest Overfitting via combinatorially symmetric cross-validation (CSCV).
- Block-bootstrap confidence intervals on Sharpe and max drawdown.
- Label-permutation test: the model retrained on shuffled labels must perform at the baseline.
- Sensitivity: results should hold for small changes to threshold, horizon (5/10/20 days), cost level and retrain frequency.

**Go/no-go gates** (proposed thresholds; adjust before running the holdout, never after)

| Gate | When | Pass condition |
| --- | --- | --- |
| G1 Research | End of walk-forward | Best variant beats all four baselines on Sharpe after costs; Deflated Sharpe > 0.95; PBO < 0.3; all leakage tests pass |
| G2 Regime value | End of walk-forward | The regime-aware variant beats the no-regime variant, or the regime layer is dropped |
| G3 Holdout | One run on 2022 to latest | Sharpe at least vol-targeted buy-and-hold; max drawdown no worse than buy-and-hold; no change to the model after seeing the result |
| G4 Paper trading | After 3+ months | Live signals match the backtest code rerun on the same stored data 100% of days; live performance inside the backtest's bootstrap interval |

## Live pipeline

A scheduled job runs every NYSE trading day and uses the *same* feature and model code as the backtest. There is no separate "live" reimplementation.

| Time (ET) | Step |
| --- | --- |
| 06:00 | Pull overnight FRED, Treasury, CFTC and NAAIM updates; write rows with `available_at` |
| 15:30 | Snapshot ETF and VIX-family prices from Alpaca or IBKR (fallback: the other broker, then delayed Yahoo with a warning flag) |
| 15:35 | Data health checks: freshness, missing series, outliers vs the last 20 days. If any check fails, hold the current position and alert. |
| 15:38 | Build features, compute regime probabilities, predict, compute SHAP values, apply the position rule |
| 15:40 | Write the signal record (date, regime probabilities, P(up), position, top SHAP drivers, model version) to the store |
| 15:45 | Paper phase: submit the order to the Alpaca or IBKR paper account. Real-money phase: notify only, manual execution in v1. |
| 17:00 | Reconcile: store official closes and fills, update the paper P&L, and rerun the backtest code on stored data to confirm it gives the same signal |

**Operations**

- 15:30 ET is about 04:30 in Singapore during US winter time, so run on a small cloud VM or a free-tier scheduler, not a laptop.
- Retrain on the walk-forward schedule (quarterly). Every model is versioned with its training window and metrics, and promoted manually.
- Monitor feature drift with the Population Stability Index (PSI) per feature, and regime probabilities that sit outside anything seen in training.
- Send alerts (email or Telegram bot) on data failures, a position change, or a parity mismatch.

## Dashboard

A Streamlit app (Plotly charts) reads only from the signal store and the backtest results. It never computes signals itself, so what it shows is exactly what the pipeline decided.

| Panel | Shows |
| --- | --- |
| Today's signal | Position (long/flat), P(up) with entry and exit thresholds, days in the current trade, model version, data-health status |
| Current regime | Probability of each regime today, the regime's name and its typical forward-return and vol profile |
| Regime history | SPY price over 2 to 5 years with background bands coloured by the most likely regime, plus the probability ribbon underneath |
| What drives today's signal | SHAP waterfall for today's prediction: top 10 features pushing P(up) up or down, with each feature's current value and percentile |
| What matters overall | Mean absolute SHAP over the last 60 days vs the full training window, to show which drivers have become more or less important |
| Macro panel | Small charts of yields and curve slope, HY OAS, net liquidity, VIX term structure, and dates of the next FOMC, CPI and payrolls releases |
| Performance | Paper or live equity curve vs the backtest expectation band and vs SPY; drawdown; hit rate; trade log |
| Research view | Walk-forward results, per-regime metrics, gate status G1 to G4 |

The first version runs locally. Hosting (e.g. Streamlit Community Cloud, private) comes after the paper-trading phase starts.

## Build phases and instructions for Claude Code

Work through the phases in order. Stop at the end of each phase, report results against its exit criteria, and wait for approval before starting the next.

1. **Phase 0: Scaffold.** Repo structure, `uv` environment, config files, NYSE calendar, pytest and CI. *Exit:* tests run; the holdout lock raises an error.
2. **Phase 1: Data layer.** Point-in-time ingestion for every source in the data table, with ALFRED vintages and local caching. *Exit:* availability and release-lag tests pass; a data-coverage report per series.
3. **Phase 2: Features.** The full feature library. *Exit:* the truncation test passes on 200 dates; feature distribution plots per regime era.
4. **Phase 3: Models and walk-forward research.** HMM regime model, LightGBM variants, baselines, backtest engine, overfitting checks, trial log. *Exit:* gates G1 and G2 evaluated, with a written research report (notebook + markdown).
5. **Phase 4: Holdout.** One run on the locked holdout with the frozen model. *Exit:* gate G3 result recorded as is, pass or fail.
6. **Phase 5: Live pipeline and paper trading.** Scheduler, broker paper account, health checks, parity check, alerts. *Exit:* 10 consecutive clean runs; then 3+ months for G4.
7. **Phase 6: Dashboard.** All panels in the dashboard table. (It can be built in parallel with Phase 5 once the signal store exists.)

**Working rules**

- Never read the holdout period before Phase 4, and never change the model after seeing holdout results. A failed G3 means a new research cycle with a new holdout plan, not tuning.
- Every claim of performance comes with costs included, the baseline comparison and the trial count.
- One code path for features and predictions, shared by backtest and live.
- No paid data or paid APIs. Ask before adding any new data source or major dependency.
- Prefer simple, well-tested code to clever code; type hints and docstrings throughout.
- Suggested stack: pandas or polars, DuckDB, `fredapi`, `yfinance` (history only), `alpaca-py` or `ib_insync`, `hmmlearn`, `lightgbm`, `shap`, `scikit-learn`, `pandas_market_calendars`, `streamlit`, `plotly`, `pytest`.
