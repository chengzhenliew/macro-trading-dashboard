# Phase 2 feature notes

Feature library: `src/regime/features/` (`library.py` defines every feature; `feature_specs.csv`
lists them). Panel: `uv run python -m regime.features.build` -> `data/features/research.parquet`.
Plots: `uv run python -m regime.features.report` -> `feature_distributions.html`.

## Exit criteria
- Truncation test on 200 random research dates (2007-2021): features at t built from data cut
  at t equal the full build exactly (`tests/test_data_features.py`). A CI version runs the same
  check on synthetic data covering every input series (`tests/test_features.py`).
- Distribution plots per era: GFC (2007-07 to 2009-06), Recovery (2009-07 to 2012), QE bull
  (2013-2019), COVID (2020), 2021.

## Design choices
- One builder (`build_features`) for research, backtests and live. `price_read="close_proxy"`
  in history (the close stands in for the 15:30 ET snapshot, approved), `"decision"` live.
- FRED H.15 yields reach the store the next business day at 18:00 ET, so at a 15:30 decision
  the newest yield is two business days old. SHY/IEF/TLT/HYG/LQD prices carry same-day rates
  and credit information.
- Carried-forward values become missing past 10 / 21 / 120 calendar days (daily / weekly /
  monthly). FRED's late H.4.1 posting weeks (Dec 2008, Jun 2011) therefore show as missing.
- RRP counts as 0 before 2013-09-23 (approved). RRP is in billions; WALCL and TGA in millions.
- Rolling z-scores need 80% of the window present; missing values are skipped, never filled.
- Macro features use first-release values only; changes are release to release.
- CPI and payrolls calendars are the ALFRED first-release dates (scheduled in advance). A
  release moved by a shutdown shows its actual date, a tiny leak of the delay length.
- No constituent-based breadth features (ETF ratios only), so survivorship does not apply.

## Open
- `days_to_fomc` is not built until a source for scheduled FOMC dates is approved.
- Canary (pure-noise) features are added in Phase 3, inside model training.
