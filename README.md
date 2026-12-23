# SPY regime-aware risk monitor

A research pipeline and daily dashboard for the US stock market (the S&P 500 ETF, SPY). It combines
free macro and market data, a hidden Markov model (HMM) that labels the market's current regime,
and a volatility forecast. The research behind it is strict about what was knowable on each day.

![The dashboard's Today tab](docs/images/dashboard.png)

> **Not investment advice.** This is a personal research project. Its own tests found no model
> that beat buy-and-hold SPY, and the dashboard says so.

## What it does
- **Collects free data, point in time.** Treasury yields, Fed balance sheet, inflation and jobs
  data (first releases from ALFRED), ETF and volatility index prices, futures positioning (CFTC),
  manager sentiment (NAAIM) and FOMC dates. Every value is stored with the time it became
  available, and models can only read what was known at each decision.
- **Labels the market regime.** A 4-state Gaussian HMM (calm bull, quiet bull, choppy, stress)
  uses six inputs: trend, realised volatility, VIX term structure, credit, the yield curve and
  net liquidity. Probabilities are filtered forward only, never smoothed with future data.
- **Forecasts volatility and suggests a position.** A HAR model forecasts the next 20 days of SPY
  volatility. The suggested exposure is a fixed rule, not a prediction:
  `min(100%, 12% ÷ 20-day realised volatility)`.
- **Updates itself daily.** A macOS `launchd` job runs after the US close and appends to a signal
  store; published values are never rewritten.
- **Shows it all in a Streamlit dashboard:** today's regime and exposure, regime history,
  volatility, a yield-curve comparison and macro charts, performance, research results and data
  health.

## What the research found
All results are after 3 bp trading costs per side (plus a 0.30% a year borrow fee where shorting),
compared with buy-and-hold SPY. They are judged against pre-registered gates, with every
configuration counted in a trial log.

| Study | Period | Result |
|---|---|---|
| Cycle 1: HMM plus LightGBM, long or flat | 2012–2021 walk-forward | **Failed.** Out-of-sample AUC 0.51; no variant beat buy-and-hold |
| Cycle 2: regime-based long/short and exposure scaling | 2012–2021 walk-forward | **Failed.** Shorts lost money; de-risking cost more return than it saved |
| Holdout, used once on 2026-12-14 | 2022-01-03 to 2026-12-11 | Volatility forecast held up (R² 0.42). Vol targeting: Sharpe 0.40 vs 0.38 and max drawdown −14.8% vs −24.5% for buy-and-hold, missing its pre-set −14.7% limit |
| Cycle 3: policy-path (SOFR stand-in) slope in the HMM | 2012–2021 walk-forward | **Failed.** No better than a noise input. On the `sofr-curve-regime` branch |

31 trials were budgeted across cycles 1–2, and 4 more in cycle 3. Volatility is forecastable from
this data; direction is not. So the dashboard is a **risk monitor**, not a trading signal. The full
reports are in [`research/`](research/).

## Design rules
- **Point in time:** availability lags live in `config/availability.yaml`, never in code, and all
  reads go through `regime.store.Store`.
- **One code path** builds features for research and live use; the dashboard only reads stored
  results.
- **Free data only**, with a FRED API key as the one credential.
- **A holdout set aside** from 2022-01-01. It was read once, after the research closed, and its
  results may not be used to change a model.

The original build spec is in `S&P 500 regime-aware swing model build spec for Claude Code.md`.

## Setup

```bash
brew install libomp     # macOS only: OpenMP runtime needed by LightGBM
uv sync                 # creates .venv with Python 3.12 and all dependencies
cp .env.example .env    # then add your FRED_API_KEY
uv run pytest           # leakage + unit tests
```

## Data

```bash
uv run python -m regime.ingest.run              # pull all sources into data/store.duckdb
uv run python -m regime.ingest.run --no-refresh # rebuild the store from cached raw pulls
uv run python -m regime.ingest.coverage         # research/data_coverage.md
uv run python -m regime.features.build          # data/features/research.parquet
uv run python -m regime.features.report         # research/feature_distributions.html
uv run python -m regime.backtest.research       # walk-forward research (~6 min)
uv run python -m regime.backtest.report
uv run python -m regime.backtest.cycle2          # research cycle 2 (research/cycle2_plan.md)
uv run python -m regime.backtest.cycle2_report
uv run python -m regime.backtest.regime_history  # regime chart + per-regime behaviour
```

Every row has `available_at` (UTC); read data only through `regime.store.Store`
(`read_asof`, `asof_values`), which enforces point-in-time access and the holdout lock.

## Layout

```
config/       sources.yaml, availability.yaml, model.yaml, holdout.yaml
data/         raw/ and store.duckdb (gitignored)
src/regime/   ingest/ features/ models/ backtest/ live/ dashboard/
research/     notebooks and the research report
tests/        leakage tests first, then unit tests
```

## Phase status

| Phase | Status |
| --- | --- |
| 0 Scaffold | done |
| 1 Data layer | done: see research/data_coverage.md, research/phase1_data_notes.md |
| 2 Features | done: see research/phase2_feature_notes.md, research/feature_distributions.html |
| 3 Models + walk-forward | evaluated: G1 FAIL, G2 FAIL (research/phase3_findings.md); cycle 2 (regime long/short): G1 FAIL, G2 FAIL (research/cycle2_findings.md) |
| 4 Holdout | run once 2026-12-14 (risk-monitor claims): C1 FAIL (narrowly), C2 PASS, C3 FAIL, C4 FAIL; G3 (cycle 2 final) FAIL (research/holdout_report.md) |
| 5 Live pipeline (risk monitor) | running: hourly launchd job, append-only signal store, health + parity checks; no paper trading (user choice). Exit: 10 consecutive clean runs |
| 6 Dashboard | built: Streamlit risk monitor; panels follow holdout claims C1-C4 |

## Holdout lock

Reads on or after `config/holdout.yaml:start` (2022-01-01) raise `HoldoutLockedError` until the
holdout has been used. It was used once on 2026-12-14: `research/holdout_run.lock` now marks it as
consumed and allows live reads. Never delete that file or rerun the holdout check.

## Risk monitor (Phases 5-6)

```bash
uv run python -m regime.live.run            # daily job (idempotent; --force, --no-ingest)
uv run streamlit run src/regime/dashboard/app.py
./scripts/install_launchd.sh                 # hourly job on this Mac (log: data/logs/live.log)
./scripts/uninstall_launchd.sh
./scripts/install_dashboard.sh              # dashboard at login, http://localhost:8599; re-run to restart
./scripts/uninstall_dashboard.sh
```

- Runs after the NYSE close (+45 min), so live values use the same read times as research.
- Each quarter's HMM and vol model is fit once and saved under `data/signals/models/<version>/`.
- Published daily values are append-only (`data/signals/daily.parquet`). Parity measures how far a
  recomputation drifts from them.
- The suggested position is the fixed rv20 vol-target rule (12%), not a model prediction.
- Panel visibility follows `research/holdout_results.json`:
  - C1 fail: position warning.
  - C3 fail: regime warning.
  - C4 fail: downside panel hidden.
- The holdout was consumed on 2026-12-14. `research/holdout_run.lock` unlocks live reads; never
  delete it.
