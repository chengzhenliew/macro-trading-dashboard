# HMM regimes and model behaviour per regime (OOS 2012-2021)

Variant: `per_regime` (one LightGBM per regime). Descriptive only: the model had no measurable skill (OOS AUC 0.51; see phase3_findings.md), so these describe what it did, not rules that worked.

## State 0: Calm bull

- 34% of days, 39 spells, avg 22 days
- Medians: SPY vs 200d MA +7.4%, 20d vol 9.5%, VIX 14.7, VIX/VIX3M 0.86, HYG/IEF 20d +0.9%, drawdown -0.6%
- SPY next-day return 4% ann., vol 12%
- Model invested 78% of days, mean P(up) 0.62

Top drivers (mean |SHAP|; direction = higher value pushes P(up) up (+) or down (−)):

- `breakeven10` 0.111 (−, ρ=-0.24)
- `cftc_am_net_z` 0.093 (−, ρ=-0.49)
- `naaim_chg4w` 0.072 (+, ρ=+0.46)
- `smh_spy_60` 0.056 (+, ρ=+0.43)
- `core_pce_mom` 0.050 (−, ρ=-0.24)
- `cpi_mom_chg` 0.045 (+, ρ=+0.41)

Surrogate depth-2 tree (fidelity 85% vs 78% for always predicting the majority):

```
|--- cftc_am_net_z <= 0.203
|   |--- breakeven10 <= 2.085
|   |   |--- weights: [147.000, 88.000] class: 0
|   |--- breakeven10 >  2.085
|   |   |--- weights: [16.000, 194.000] class: 1
|--- cftc_am_net_z >  0.203
|   |--- cpi_mom <= 0.005
|   |   |--- weights: [13.000, 345.000] class: 1
|   |--- cpi_mom >  0.005
|   |   |--- weights: [14.000, 29.000] class: 1
```

## State 1: Quiet bull, credit softening

- 37% of days, 47 spells, avg 20 days
- Medians: SPY vs 200d MA +7.2%, 20d vol 10.4%, VIX 14.5, VIX/VIX3M 0.86, HYG/IEF 20d +0.5%, drawdown -0.6%
- SPY next-day return 13% ann., vol 12%
- Model invested 72% of days, mean P(up) 0.60

Top drivers (mean |SHAP|; direction = higher value pushes P(up) up (+) or down (−)):

- `net_liq_chg4w` 0.100 (+, ρ=+0.61)
- `cftc_am_net_z` 0.067 (−, ρ=-0.42)
- `breakeven10` 0.064 (−, ρ=-0.18)
- `dgs2_chg20` 0.061 (−, ρ=-0.55)
- `claims_chg4w` 0.047 (+, ρ=+0.21)
- `cpi_mom` 0.046 (−, ρ=-0.54)

Surrogate depth-2 tree (fidelity 81% vs 72% for always predicting the majority):

```
|--- breakeven10 <= 1.605
|   |--- cftc_am_net_z <= -1.211
|   |   |--- weights: [85.000, 0.000] class: 0
|   |--- cftc_am_net_z >  -1.211
|   |   |--- weights: [17.000, 23.000] class: 1
|--- breakeven10 >  1.605
|   |--- m2_yoy <= 0.061
|   |   |--- weights: [114.000, 164.000] class: 1
|   |--- m2_yoy >  0.061
|   |   |--- weights: [48.000, 477.000] class: 1
```

## State 2: Choppy / correction

- 24% of days, 33 spells, avg 18 days
- Medians: SPY vs 200d MA +4.1%, 20d vol 14.4%, VIX 16.5, VIX/VIX3M 0.91, HYG/IEF 20d -0.1%, drawdown -3.0%
- SPY next-day return 27% ann., vol 16%
- Model invested 81% of days, mean P(up) 0.64

Top drivers (mean |SHAP|; direction = higher value pushes P(up) up (+) or down (−)):

- `net_liq_chg4w` 0.112 (+, ρ=+0.58)
- `cpi_mom_chg` 0.064 (+, ρ=+0.60)
- `gld_ret_20` 0.052 (−, ρ=-0.52)
- `smh_spy_60` 0.050 (+, ρ=+0.55)
- `spy_ret_252` 0.048 (−, ρ=-0.43)
- `breakeven10` 0.047 (−, ρ=-0.22)

Surrogate depth-2 tree (fidelity 88% vs 81% for always predicting the majority):

```
|--- breakeven10 <= 1.775
|   |--- m2_yoy <= 0.058
|   |   |--- weights: [74.000, 30.000] class: 0
|   |--- m2_yoy >  0.058
|   |   |--- weights: [0.000, 69.000] class: 1
|--- breakeven10 >  1.775
|   |--- claims_chg4w <= 0.062
|   |   |--- weights: [13.000, 346.000] class: 1
|   |--- claims_chg4w >  0.062
|   |   |--- weights: [28.000, 45.000] class: 1
```

## State 3: Stress / sell-off

- 5% of days, 9 spells, avg 15 days
- Medians: SPY vs 200d MA +0.3%, 20d vol 25.2%, VIX 22.2, VIX/VIX3M 1.02, HYG/IEF 20d -1.9%, drawdown -8.7%
- SPY next-day return 39% ann., vol 42%
- Model invested 99% of days, mean P(up) 0.70

Top drivers (mean |SHAP|; direction = higher value pushes P(up) up (+) or down (−)):

- `smh_spy_60` 0.170 (+, ρ=+0.89)
- `rsp_spy_60` 0.163 (+, ρ=+0.88)
- `net_liq_chg4w` 0.145 (+, ρ=+0.89)
- `dgs10_chg20` 0.096 (−, ρ=-0.77)
- `cpi_mom_chg` 0.092 (+, ρ=+0.82)
- `m2_yoy` 0.090 (+, ρ=+0.45)

Surrogate depth-2 tree (fidelity 99% vs 99% for always predicting the majority):

```
|--- rsp_spy_60 <= -0.002
|   |--- weights: [0.000, 98.000] class: 1
|--- rsp_spy_60 >  -0.002
|   |--- weights: [2.000, 38.000] class: 1
```
