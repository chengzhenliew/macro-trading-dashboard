# Holdout check (Phase 4): risk monitor

Plan: `holdout_plan.md` (frozen before this run). Period 2022-01-03 to 2026-12-11
(1241 trading days). Costs 3 bp per side, short borrow
0.30%/yr. Trials: 26 logged
selection trials, 31 counted. Run once; nothing was changed afterwards.

## Claims

- **C1 vol targeting controls risk: FAIL.** Realised vol 12.1%
  (band 9-15%), max drawdown -14.8% (limit -14.7%).
- **C2 vol forecast: PASS.** R² on log forward 20-day vol 0.42
  (needs ≥ 0.20; research 0.33).
- **C3 regime labels: FAIL.** Mean forward 20-day vol by regime
  {0: 0.1298, 1: 0.122, 2: 0.1802, 3: 0.2677}; days by regime {0: 339, 1: 367, 2: 384, 3: 131}.
- **C4 downside probability: FAIL.** AUC 0.534 (needs ≥ 0.55; base
  rate 22.8%).

Spec G3 for the cycle 2 final configuration (recorded only): **FAIL**. Sharpe
0.17 vs vol target 0.40; max DD -8.4% vs
buy-and-hold -24.5%.

## Strategies on the holdout (after costs)

| | Sharpe | CAGR | Vol | Max DD | Avg exp. |
|---|---|---|---|---|---|
| buy_hold | 0.38 | 9.6% | 17.6% | -24.5% | 1.00 |
| vol_target_buy_hold | 0.40 | 8.5% | 12.1% | -14.8% | 0.81 |
| ma200_trend | 0.30 | 7.2% | 11.5% | -18.6% | 0.77 |
| rule_regime_filter | 0.27 | 7.3% | 15.6% | -29.3% | 0.96 |
| har_vol_target_t01 | 0.28 | 7.0% | 11.7% | -17.1% | 0.79 |
| cycle2_final_t06 | 0.17 | 5.2% | 7.4% | -8.4% | 0.47 |

## Calendar-year returns

| | buy_hold | cycle2_final_t06 | har_vol_target_t01 | ma200_trend | rule_regime_filter | vol_target_buy_hold |
|---|---|---|---|---|---|---|
| 2022 | -18.7% | -7.6% | -14.1% | -14.2% | -24.0% | -11.7% |
| 2023 | 26.2% | 11.6% | 21.5% | 15.5% | 26.2% | 20.6% |
| 2024 | 24.9% | 14.4% | 19.6% | 24.9% | 24.9% | 21.8% |
| 2025 | 17.7% | 7.0% | 11.1% | 12.4% | 20.1% | 12.3% |
| 2026 | 4.2% | 1.7% | 0.6% | 1.1% | -1.4% | 2.7% |
