# Phase 1 data notes

Decisions and findings from building the point-in-time data layer (2026-12-13).
The generated per-series table is `data_coverage.md`.

## Approved deviations
- **Credit spreads.** FRED serves ICE BofA HY/IG OAS only from 2023-12, so neither has
  research-window data. Model credit features use HYG/IEF and LQD/IEF; the HMM input
  `hy_oas_chg20` is replaced by `hyg_ief_chg20`. The OAS series are still ingested for the
  dashboard macro panel.
- **Execution.** `snapshot_close`: the official close stands in for the 15:30 ET snapshot
  in history, and every backtest is repeated with features lagged one day.

## Fixes made during ingestion (all conservative: data only ever becomes later or missing)
- **H.4.1 (WALCL, WTREGEN).** The Thursday-16:30 rule was earlier than FRED's actual posting
  for 8 and 11 weeks (Christmas weeks, a June 2011 backlog, Nov-Dec 2008). Stored
  availability is the later of the rule and the ALFRED first-vintage date; the check
  (`stored_EARLIER_leak`) is 0.
- **Yahoo bad ticks.** CPER closes on 2014-12-04 and 2015-02-02 were -40%/-34% one-day
  spikes that fully reversed; those bars are set missing. ETFs only (volatility indices
  really do spike and revert).
- **FRED API.** It stalls requests that send a custom User-Agent; the client uses the default.

## Known limits (left as missing, per the spec)
- **ICSA** has genuine ALFRED vintages only from 2009-05; earlier first-release values do not
  exist, so claims features are missing before then.
- **Revised macro series**: 45-100% of observations differ between first release and the
  end-2021 vintage (CPI 90%, payrolls 99.6%), so using ALFRED first releases matters.
- **Shorter histories**: HYG (2007-04), UUP (2007-03), VVIX (2007-01), CPER (2011-11).
- **RRPONTSYD** is sparse before the ON RRP facility started in 2013 (42% of trading days
  missing). How net liquidity treats this is a Phase 2 decision.
- **SKEW / VVIX** miss 28 and 9 trading days respectively; left missing.
- **CFTC shutdown overrides** (`config/availability.yaml`): delayed reports count as available
  only once each backlog was cleared, per CFTC announcements: 2013-11-08, 2019-03-08,
  2025-12-29 (approved 2026-12-14). The 2018 window starts 2018-12-19 to cover the
  Christmas-week report dated Monday 2018-12-24, which an earlier version missed.

## For Phase 5 (live)
- The newest NAAIM spreadsheet found via the site's media search is dated 2026-08-19, so the
  live pipeline needs another way to get the weekly number.
