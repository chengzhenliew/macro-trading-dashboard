# Phase 3 research report: walk-forward results (research window only)

Out-of-sample period 2012-01-04 to 2021-12-31 (40 quarterly test
blocks, expanding training window from 2007-07, retrained every quarter). All figures are
net of 3 bp per side and include cash at the 3-month T-bill
rate when flat. Trial count for the Deflated Sharpe Ratio: **11**
selection configurations. The holdout (2022 onward) was not read.

## Gates

| Gate | Check | Result |
|---|---|---|
| G1 | Best variant beats all four baselines on Sharpe after costs | FAIL |
| G1 | Deflated Sharpe > 0.95 (got 0.990) | PASS |
| G1 | PBO < 0.3 (got 0.729) | FAIL |
| G1 | All leakage tests pass | see "Leakage checklist" |
| **G1** | **Overall** | **FAIL** |
| G2 | Regime-aware (HMM) beats no-regime: 0.816 vs 0.900 | FAIL |
| G2 | (also) HMM beats the rule-based 2x2 regime as input: vs 0.837 | FAIL |
| **G2** | **Overall** | **FAIL** |

## Variants and baselines

Best variant by out-of-sample Sharpe: **no_regime** (Sharpe 0.90). Choosing the
best of four is itself a selection, which the Deflated Sharpe accounts for.

| | Sharpe | CAGR | Vol | Max DD | Calmar | Sortino | % invested | Trades/yr | Avg trade (d) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Variant: regime_as_features | 0.70 | 10.4% | 14.8% | -33.7% | 0.31 | 0.70 | 68% | 8.8 | 19 |
| Variant: per_regime | 0.82 | 12.4% | 15.0% | -33.7% | 0.37 | 0.84 | 77% | 5.8 | 34 |
| Variant: no_regime | 0.90 | 13.5% | 14.6% | -34.3% | 0.39 | 0.91 | 71% | 10.3 | 17 |
| Variant: rule_regime | 0.84 | 12.3% | 14.4% | -33.7% | 0.36 | 0.81 | 65% | 8.1 | 20 |
| Baseline: buy_hold | 0.98 | 16.3% | 16.1% | -33.7% | 0.48 | 1.15 | 100% | 0.1 | 2516 |
| Baseline: vol_target_buy_hold | 1.08 | 12.6% | 11.0% | -13.3% | 0.95 | 1.37 | 87% | 0.1 | 2516 |
| Baseline: ma200_trend | 1.05 | 13.3% | 12.0% | -17.5% | 0.76 | 1.24 | 91% | 1.9 | 120 |
| Baseline: rule_regime_filter | 1.14 | 15.4% | 12.8% | -17.9% | 0.86 | 1.41 | 96% | 2.5 | 97 |

Variants: `regime_as_features` = all features + HMM probabilities; `per_regime` = one model
per most-likely HMM state (pooled fallback for small states); `no_regime` = no regime input;
`rule_regime` = the 2x2 rule regime one-hot instead of the HMM. Baselines: buy and hold;
buy and hold vol-targeted to 12%; long above the 200-day MA; flat only in the 2x2 stress
cell (below the 200-day MA with VIX/VIX3M at or above 1).

## Sensitivity (best variant)

| | Sharpe | CAGR | Vol | Max DD | Calmar | Sortino | % invested | Trades/yr | Avg trade (d) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sens_h5 | 0.73 | 10.8% | 14.7% | -30.6% | 0.35 | 0.69 | 62% | 9.8 | 16 |
| sens_h20 | 0.97 | 15.3% | 15.3% | -33.7% | 0.45 | 1.01 | 77% | 7.2 | 27 |
| sens_triple_barrier | 0.88 | 13.3% | 14.8% | -31.7% | 0.42 | 0.85 | 67% | 6.6 | 26 |
| sens_thr_up | 0.82 | 12.0% | 14.4% | -33.9% | 0.35 | 0.79 | 65% | 10.4 | 16 |
| sens_thr_down | 0.90 | 13.7% | 14.8% | -34.4% | 0.40 | 0.92 | 75% | 9.0 | 21 |
| sens_semiannual | 0.83 | 12.2% | 14.5% | -34.3% | 0.36 | 0.81 | 67% | 10.2 | 17 |
| sens_vol_target | 1.00 | 10.0% | 9.4% | -18.4% | 0.54 | 1.09 | 60% | 10.3 | 17 |
| sens_cost5 | 0.87 | 13.1% | 14.6% | -34.3% | 0.38 | 0.88 | 71% | 10.2 | 18 |
| sens_delay1 | 0.82 | 12.2% | 14.6% | -35.6% | 0.34 | 0.82 | 71% | 10.3 | 17 |

`sens_cost5` (5 bp per side) and `sens_delay1` (every position one day late, bounding the
close-for-15:30 proxy) evaluate the same model; the other rows change the model and count
as trials.

## Overfitting and significance

- **Deflated Sharpe Ratio**: 0.990 (daily SR 0.0567 vs
  expected best-of-11 under the null 0.0091).
- **PBO (CSCV, 12870 splits over 11 trials)**:
  0.729.
- **Block bootstrap (90% CI, 20-day blocks)**: Sharpe
  0.36 to 1.52; max
  drawdown -45.2% to -13.1%.
- **Label permutation** (best config retrained on shuffled labels, 3 seeds): Sharpe
  0.70, 0.94, 0.97; buy and hold
  0.98. Shuffled labels should do no better than
  the baselines.
- **Canary features**: ranks [58, 63, 67] of 68
  by mean gain importance (1 = most important).
- **Purged k-fold view** (6 folds, purge and embargo 10 days, no regime input, fixed
  parameters): mean AUC 0.542; log-loss 0.6940 vs
  0.6583 for the base rate.
- **Calibration** (best variant, out of sample): AUC 0.512, Brier
  0.2362 vs 0.2201 for the base rate
  (67.3% of 10-day windows up). Positions use tuned thresholds on the raw
  probability, so a monotone (isotonic) calibration would not change any decision.

| bin | mean_pred | observed | n |
|---|---|---|---|
| (0.0, 0.4] | 0.333 | 0.615 | 130 |
| (0.4, 0.5] | 0.462 | 0.730 | 270 |
| (0.5, 0.55] | 0.525 | 0.659 | 220 |
| (0.55, 0.6] | 0.575 | 0.664 | 324 |
| (0.6, 0.65] | 0.623 | 0.625 | 365 |
| (0.65, 0.7] | 0.673 | 0.672 | 338 |
| (0.7, 1.0] | 0.775 | 0.692 | 860 |


Top features (mean gain, best variant): `smh_spy_60`, `net_liq_chg4w`, `m2_yoy`, `cpi_mom_chg`, `claims_chg4w`, `breakeven10`, `cpi_mom`, `dgs10`, `payrolls_chg_diff`, `naaim`, `cftc_am_net_z`, `rsp_spy_60`, `core_pce_mom`, `dgs10_chg20`, `dgs2`.

## Regime model (Stage 1)

State count chosen from training windows only: lowest median BIC among counts whose mean
shortest expected regime lasts at least 10 trading days.
Chosen: **4 states**.

| n_states | median_bic | mean_min_duration |
|---|---|---|
| 2 | 34624.610 | 38.540 |
| 3 | 32143.060 | 26.260 |
| 4 | 31111.760 | 21.590 |


Out-of-sample regime behaviour: average regime spell 19.7 trading
days (median 16), 12.7 switches a
year. Consecutive refits agree on the most likely state 77.1%
of days on average (worst 36.6%).

| state | share_of_days | fwd10_mean | fwd10_hit | rv20_median |
|---|---|---|---|---|
| 0 | 0.336 | 0.003 | 0.619 | 0.095 |
| 1 | 0.369 | 0.006 | 0.680 | 0.104 |
| 2 | 0.240 | 0.010 | 0.709 | 0.144 |
| 3 | 0.055 | 0.010 | 0.746 | 0.252 |


State means at the last refit (z-scored inputs; state 0 = lowest volatility):

| regime_spy_dist_ma200 | regime_rv20 | regime_vix_vix3m | regime_hyg_ief_chg20 | regime_slope_2s10s_chg20 | regime_net_liq_chg4w |
|---|---|---|---|---|---|
| 0.836 | -0.689 | -0.746 | 0.621 | 0.576 | -0.084 |
| 0.360 | -0.645 | -0.042 | -0.550 | -0.449 | 0.178 |
| -1.158 | 0.614 | 0.184 | -0.238 | -0.332 | -0.203 |
| -2.500 | 3.301 | 2.361 | -1.734 | 0.072 | 1.277 |


## Performance by regime (regime at the start of each day)

### best_by_rule_regime

| | Sharpe | CAGR | Vol | Max DD | Calmar | Sortino |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.03 | 11.0% | 10.1% | -18.6% | 0.59 | 1.12 |
| 1 | 1.31 | 33.9% | 23.8% | -15.6% | 2.17 | 1.46 |
| 2 | 2.38 | 48.2% | 16.8% | -5.6% | 8.59 | 3.43 |
| 3 | 0.38 | 7.9% | 48.7% | -25.9% | 0.31 | 0.45 |

### buy_hold_by_rule_regime

| | Sharpe | CAGR | Vol | Max DD | Calmar | Sortino |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.10 | 13.8% | 11.8% | -14.4% | 0.96 | 1.40 |
| 1 | 1.51 | 41.6% | 24.5% | -15.6% | 2.66 | 1.81 |
| 2 | 1.92 | 42.2% | 18.9% | -9.0% | 4.67 | 3.15 |
| 3 | 0.56 | 17.8% | 50.8% | -25.9% | 0.69 | 0.74 |

## Leakage checklist

| Item | Where it is enforced or tested |
|---|---|
| Truncation test (200 dates) | `tests/test_data_features.py` (real data), `tests/test_features.py` (CI) |
| Availability timestamps / injected future value | `tests/test_store.py`, `tests/test_data_features.py` |
| Release lags vs ALFRED | `tests/test_data_store.py` |
| First-release values | `tests/test_store.py`, `tests/test_data_store.py`, `tests/test_features.py` |
| No full-sample statistics | rolling transforms only (`tests/test_features.py`); tuning inside each training window (`regime.models.signal.tune`) |
| Filtered HMM only | `tests/test_models.py::test_filtered_probabilities_do_not_change_when_future_is_appended` |
| Label overlap (purge, embargo) | `tests/test_models.py::test_purge_removes_overlapping_labels`, `tests/test_overfitting.py` |
| Execution timing | `tests/test_models.py::test_execution_timing_exposure_at_t_earns_t_to_t_plus_1` |
| Survivorship | not applicable: no constituent-based features (ETF ratios only) |
| Holdout lock | `tests/test_holdout_lock.py`; store reads guard every date |
| Trial log | `research/trials/trials.jsonl`, `tests/test_overfitting.py` |
| Canary features | 3 noise features in every model; ranks above |
| Timezones and calendars | `tests/test_calendar.py`, `tests/test_availability.py` |

Run `uv run pytest -m leakage` to check them all.
