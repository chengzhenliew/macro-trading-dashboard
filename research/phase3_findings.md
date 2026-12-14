# Phase 3 findings (read with `phase3_report.md`)

Written 2026-12-14 after the first complete walk-forward run (11 selection trials,
2012-2021 out of sample, 3 bp per side). The holdout was not read.

## Verdict: G1 FAIL, G2 FAIL. Do not proceed to the holdout with this model.

1. **No variant beats any baseline.** Model Sharpe 0.70 to 0.90; baselines 0.98 (buy and
   hold) to 1.14 (2x2 regime filter). Every variant also has a lower CAGR than buy and hold
   and the same 34% COVID drawdown: it was long going into March 2020.
2. **No measurable predictive skill.** Out-of-sample AUC 0.51, Brier score worse than
   always predicting the base rate (67% of 10-day windows were up). The purged k-fold view
   agrees (mean AUC 0.54, log-loss no better than the base rate in 4 of 6 folds).
3. **Label-permutation test fails.** The best configuration retrained on shuffled labels
   scored Sharpe 0.70, 0.94 and 0.97, as good as or better than with the real labels. The
   differences between configurations come from how much of the time each one happens to be
   invested in a rising market, not from forecasting.
4. **The Deflated Sharpe of 0.99 is not evidence of skill.** As specified it tests the
   Sharpe of returns over cash, which any mostly-long SPY strategy passes in 2012-2021. On
   returns relative to buy and hold, every trial has a negative Sharpe (-0.20 to -0.84) and
   the deflated Sharpe of the best is 0.02. PBO is 0.73: picking the best in-sample trial
   usually picks a below-median one out of sample.
5. **The HMM adds nothing (G2).** HMM probabilities as features (0.70) or as separate
   models (0.82) are worse than no regime input (0.90) and than the rule-based 2x2 regime
   as input (0.84). The regime model itself behaves as designed: 4 states, spells of
   about 20 trading days, state 0 the calmest. But refits disagree with each other on up to
   63% of days at the worst refit, and the higher-volatility states have the *highest*
   10-day forward returns (mean reversion after sell-offs), which a long/flat rule that
   exits in stress cannot use.
6. **Leakage controls held.** Canary features rank near the bottom (58, 63, 67 of 68), and
   all 100 leakage tests pass. A model this close to random is not a sign of leakage.

## What the evidence does support
- Simple risk rules beat the ML model here: the 2x2 regime filter (Sharpe 1.14, max
  drawdown 18%), the 200-day MA rule (1.05, 18%) and vol targeting (1.08, 13%) all cut the
  drawdown roughly in half versus buy and hold at a modest cost in return.
- Within the model's own sensitivity runs, vol targeting (0.998, max drawdown 18%) and the
  20-day horizon (0.97) did best; both are trials and carry selection bias.

## Caution for a second cycle
Every new configuration run on 2007-2021 adds to the trial count and to the risk of
fitting this one decade. A second cycle should state its hypotheses and fix its trial
budget before running anything.
