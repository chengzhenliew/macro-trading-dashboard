# Research cycle 3: findings

Verdict: **FAIL.** The policy-path slope does not make the HMM's regimes better at forecasting
SPY volatility. The live HMM stays as it is.

- Plan: `cycle3_plan.md`, frozen before the run (its SHA-256 is in `cycle3_results.json`).
- Run 2026-12-16: 2012-01-03 to 2021-12-02 out of sample, 2,497 days. 2022+ was not used.
- Input: 2Y−3M Treasury slope, a stand-in for SOFR futures. SOFR futures were **not** tested.
- This is a volatility-forecast test. No strategy was simulated, so there are no costs or returns.

## Result

Out-of-sample R² for log next-20-day SPY volatility:

| Model | R² | Change vs S0 | Bootstrap p |
|---|---|---|---|
| HAR, no regimes | **0.326** | +0.013 | 0.27 |
| S2: slope added | 0.315 | +0.003 | 0.39 |
| S0: current HMM (reference) | 0.313 | – | – |
| S3: slope swapped in, plus curvature | 0.301 | −0.012 | 0.88 |
| **S1: slope swapped in (primary)** | 0.299 | **−0.013** | 0.88 |
| S4: noise swapped in, average of 20 | 0.298 | −0.015 | – |

| Pass rule for S1 | Result | |
|---|---|---|
| R² gain at least 0.01 | −0.013 | Fail |
| p < 0.05 | 0.88 | Fail |
| Beats the noise average | 0.299 vs 0.298 | Pass, barely |
| Shortest average stay at least 10 days | 20.5 | Pass |
| Gain positive in both halves | −0.050 (2012–16), +0.0004 (2017–21) | Fail |

## What it means

1. **The slope did about as well as noise.** 7 of the 20 noise series scored at least as high as S1.
2. **It is not bad luck in fitting.** S1 scored below S0 with all five HMM seeds.
3. **Stress became less distinct.** Next-20-day volatility in the stress state fell from 27% to 21%,
   while the state covered 11% of days instead of 6%.
4. **The HMM adds nothing to the volatility forecast at all.** HAR alone scored above every
   regime-based version. The gap to S0 is not statistically significant, so this shows no benefit
   rather than proven harm. It agrees with cycles 1 and 2.

## Points in the slope's favour (do not change the verdict)
- Refits agreed more often on past regimes: 88% of days for S1 vs 77% for S0.
- With inputs delayed one day, S1 scored above S0 (0.310 vs 0.305). An ordering that flips with a
  one-day delay suggests that differences this small are mostly noise.

## Limits
- One hiking cycle in the sample, so a real but rare policy effect could be missed.
- The stand-in tracks SOFR futures well in level, less well over 20 days (`docs/` memo, section 3).
- Only volatility was tested, not returns or the HMM's value as a description of the market.

## Trial count
4 new trials. 30 unique configurations are logged; the planning count is 35, because it keeps the
5 unused cycle 2 reserve trials.
