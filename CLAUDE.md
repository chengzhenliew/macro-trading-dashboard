# Project rules (SPY regime-aware swing model)

Source of truth: `S&P 500 regime-aware swing model build spec for Claude Code.md`.

- Work phase by phase; at the end of each phase report against its exit criteria and wait for approval.
- Never read holdout data (>= config/holdout.yaml `start`) before Phase 4. Never set `REGIME_PHASE=4` yourself.
  Never change the model after seeing holdout results.
  Phase 4 ran once on 2026-12-14: `research/holdout_run.lock` marks the holdout consumed and unlocks
  live reads. Never delete it, never rerun the holdout check, never use 2022+ results to change a model.
- Point-in-time: every stored row has `available_at` (UTC); features read only rows with `available_at` <= decision time.
  Lags live in `config/availability.yaml`, never in code.
- One code path for features/predictions, shared by backtest and live. The dashboard only reads stored results.
- Free data only. Ask before adding any data source or major dependency.
- Performance claims always include costs, baseline comparison and trial count.
- Read data only via `regime.store.Store` (`read_asof`, `asof_values`); never read Parquet caches in data/raw directly.
- Ingest: `uv run python -m regime.ingest.run`; coverage: `uv run python -m regime.ingest.coverage`.
- Run: `uv run pytest`, `uv run ruff check src tests`. Python 3.12 via uv. LightGBM on macOS needs `brew install libomp`.
