# Research cycle 2 report

Out of sample 2012-01-03 to 2021-12-31, quarterly walk-forward. Costs: 3 bp per side, short borrow 0.30%/yr. Trials counted for the Deflated Sharpe: 31 (logged selection trials: 26). The holdout (2022+) was not read.

**Final configuration:** `t06_full_no_short` (H4 failed: pre-agreed fallback to trial 6 (no shorts)).

**G1 (forecast skill): FAIL.** **G2 (vs benchmarks): FAIL.**

## Trials and baselines

| | Sharpe | CAGR | Vol | Max DD | Avg exp. | % days short | Short P&L (sum) | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| t01_vol_har | 1.00 | 11.2% | 10.5% | -16.2% | 0.85 | 0.0% | +0.0% | 4.0 |
| t02_vol_lgbm | 1.06 | 12.2% | 10.9% | -17.6% | 0.86 | 0.0% | +0.0% | 4.8 |
| t03_regime_mult | 0.88 | 8.4% | 9.0% | -13.6% | 0.75 | 0.0% | +0.0% | 4.5 |
| t04_regime_mult_alt | 0.77 | 6.7% | 8.0% | -12.0% | 0.66 | 0.0% | +0.0% | 5.0 |
| t05_full | 0.96 | 7.8% | 7.5% | -10.8% | 0.54 | 4.1% | -2.8% | 16.3 |
| t06_full_no_short | 1.01 | 8.1% | 7.4% | -10.6% | 0.55 | 0.0% | +0.0% | 15.6 |
| t07_short_regime_only | 0.90 | 7.5% | 7.6% | -11.1% | 0.53 | 5.4% | -7.3% | 16.4 |
| t08_short_forecast_only | 0.93 | 7.6% | 7.6% | -10.8% | 0.50 | 13.7% | -4.8% | 19.9 |
| t09_pooled_no_priors | 0.76 | 6.4% | 7.8% | -13.3% | 0.56 | 2.3% | -1.5% | 15.1 |
| t10_no_rates_fed | 0.77 | 6.2% | 7.5% | -12.3% | 0.55 | 3.2% | -6.1% | 18.0 |
| t11_no_credit | 0.95 | 7.8% | 7.6% | -13.3% | 0.54 | 4.3% | -5.9% | 16.3 |
| t12_no_liquidity | 1.01 | 8.0% | 7.3% | -9.8% | 0.52 | 4.7% | -2.9% | 16.8 |
| t13_no_positioning | 0.85 | 7.1% | 7.8% | -11.6% | 0.55 | 3.8% | -2.9% | 16.6 |
| t14_label_drawdown | 0.78 | 6.7% | 7.9% | -15.3% | 0.60 | 5.2% | -5.0% | 14.7 |
| t15_label_vol_scaled | 0.97 | 7.7% | 7.4% | -10.0% | 0.49 | 2.2% | +0.2% | 15.9 |
| baseline: buy_hold | 0.98 | 16.3% | 16.1% | -33.7% | 1.00 | 0.0% | +0.0% | 0.0 |
| baseline: vol_target_buy_hold | 1.08 | 12.6% | 11.0% | -13.3% | 0.87 | 0.0% | +0.0% | 2.8 |
| baseline: ma200_trend | 1.05 | 13.3% | 12.0% | -17.5% | 0.91 | 0.0% | +0.0% | 3.6 |
| baseline: rule_regime_filter | 1.14 | 15.4% | 12.8% | -17.9% | 0.96 | 0.0% | +0.0% | 4.8 |

## Hypotheses

- **H1 risk is forecastable: FAIL.** Vol R² (log, OOS) HAR 0.33 (needs > 0.30), LightGBM 0.24. Drawdown-event AUC 0.563 (needs ≥ 0.60). Primary P(20d return < −2%) AUC 0.555.
- **H2 regimes add to vol targeting: FAIL.** Sharpe 0.88 vs 1.00; max DD -13.6% vs -16.2%.
- **H3 the forecast adds to regimes: FAIL.** Sharpe difference trial 5 − trial 3 = +0.08, bootstrap p = 0.275 (needs < 0.10), 90% CI -0.15 to +0.31.
- **H4 shorts pay: FAIL.** Days short 4.1%, summed short excess return -2.79%, 9 short spells, worst spell -1.80%.
- **H5 Fed/rates matters: supported.** Sharpe without it 0.77 vs full 0.96 (bootstrap p 0.07).
- **H6 credit matters: supported.** Sharpe without it 0.95 vs full 0.96 (bootstrap p 0.39).
- **H7 liquidity matters: not supported.** Sharpe without it 1.01 vs full 0.96 (bootstrap p 0.76).
- **H8 positioning matters: supported.** Sharpe without it 0.85 vs full 0.96 (bootstrap p 0.06).

AUC by forecast: primary 0.555, pooled 0.543, no_rates_fed 0.555, no_credit 0.559, no_liquidity 0.576, no_positioning 0.525, drawdown 0.563, vol_scaled 0.576. Base rates: down 13.9%, drawdown 10.1%, vol_scaled 16.9%.

## Gate G2 detail (final configuration)

- Sharpe 1.01; beats buy-and-hold: True; beats vol target: True
- Max DD -10.6% vs limit -20.2%: True
- Deflated Sharpe of active returns vs vol target: 0.000 (needs ≥ 0.90)
- PBO across the 15 trials: 0.47 (needs < 0.5)
- Bootstrap 90% CI of the final Sharpe: 0.48 to 1.53

Trials passing G2: none.

## Sensitivity (final configuration, not selection trials)

| | Sharpe | CAGR | Vol | Max DD | Avg exp. | % days short | Short P&L (sum) | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| cost5 | 0.97 | 7.8% | 7.4% | -10.6% | 0.55 | 0.0% | +0.0% | 15.6 |
| delay1 | 0.96 | 7.9% | 7.6% | -12.1% | 0.55 | 0.0% | +0.0% | 15.7 |
| borrow1pct | 1.01 | 8.1% | 7.4% | -10.6% | 0.55 | 0.0% | +0.0% | 15.6 |
| semiannual | 0.96 | 7.7% | 7.4% | -11.8% | 0.54 | 0.0% | +0.0% | 15.9 |

## Behaviour by HMM regime (final configuration)

| Regime | Avg exposure | Share of days short |
|---|---|---|
| 0 | 0.56 | 0.0% |
| 1 | 0.66 | 0.0% |
| 2 | 0.48 | 0.0% |
| 3 | 0.10 | 0.0% |

## Downside-model drivers by regime (share of gain importance, primary)

- Regime 0: `cftc_am_net_z` 10%, `vix` 8%, `cftc_lev_net_z` 8%, `spy_ret_252` 8%, `smh_spy_60` 7%, `spy_ret_60` 6%, `iwm_spy_60` 5%, `vrp` 5%
- Regime 1: `spy_ret_252` 9%, `net_liq_chg4w` 9%, `dgs2` 8%, `breakeven10` 7%, `dgs10` 7%, `real10` 6%, `m2_yoy` 5%, `claims_chg4w` 4%
- Regime 2: `real10` 14%, `smh_spy_60` 12%, `uso_ret_20` 9%, `dgs2` 6%, `dgs30` 5%, `rsp_spy_20` 4%, `net_liq_chg4w` 3%, `rsp_spy_60` 3%
- Regime 3: `m2_yoy` 22%, `rv20` 18%, `net_liq_chg13w` 12%, `vrp` 8%, `hyg_ief_chg5` 6%, `naaim_chg4w` 5%, `cftc_lev_net_z` 5%, `lqd_ief_chg20` 5%
