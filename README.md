# sp500-regime

Regime-aware daily long/flat swing model on SPY, plus a Streamlit dashboard.
The full spec is in `S&P 500 regime-aware swing model build spec for Claude Code.md`.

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
uv run python -m regime.backtest.regime_history  # regime chart + per-regime behaviour         # research/phase3_report.md, phase3_equity.html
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

Any read touching dates on or after `config/holdout.yaml:start` (2022-01-01) raises
`HoldoutLockedError` unless `REGIME_PHASE=4`. Do not set it before Phase 4.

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
