# Research cycle 2: findings

Verdict: **G1 FAIL, G2 FAIL.** As in cycle 1, nothing qualifies for the holdout.

- Run: walk-forward on 2012–2021 (out of sample), costs 3 bp per side, short borrow 0.30%/yr.
- Trials: 15 of the 20-trial budget used, and 31 counted toward the Deflated Sharpe.
- The 2022+ holdout was not read.
- Full numbers: `cycle2_report.md`. Equity chart: `cycle2_equity.html`.

## What the evidence says

1. **Volatility is forecastable; direction is not.**
   - The HAR volatility forecast explains 33% of next-month volatility out of sample.
   - Downside-event forecasts reach an AUC of only 0.55–0.58, below the pre-set 0.60.
   - This is the same picture as cycle 1, now for downside events instead of up/down direction.
2. **Shorting lost money in every version.**
   - Regime-plus-forecast shorts lost 2.8% in total over 4% of days.
   - Regime-only shorts lost 7.3%; forecast-only shorts lost 4.8%.
   - Only the vol-scaled-label variant broke even (+0.2%).
   - Sell-offs in 2012–2021 were bought quickly, so short signals arrived late.
3. **Regime de-risking cuts drawdowns but costs more return than it saves.**
   - The regime multiplier lowered max drawdown from −16% to −14%, but Sharpe fell from 1.00 to
     0.88 (H2 fail).
   - The stress regime had the best forward returns (rebounds).
4. **The full stack is a much smoother but slower version of SPY.**
   - The final strategy (trial 6, no shorts, per the pre-agreed fallback) had a Sharpe of 1.01
     vs 0.98 for buy-and-hold, and a max drawdown of −10.6% vs −33.7%.
   - It averaged only 55% invested: CAGR 8.1% vs 16.3%.
   - Its active return against the plain volatility target was negative, so its Deflated Sharpe
     is about 0.
   - The simple rv20 volatility-target baseline (Sharpe 1.08, max drawdown −13.3%, CAGR 12.6%) and
     the 2×2 regime filter (Sharpe 1.14) both did better.
5. **Your macro views, tested by removing each feature group:**

   | Group | Sharpe without it (full: 0.96) | Bootstrap p | Verdict |
   |---|---|---|---|
   | Fed/rates | 0.77 | 0.07 | Helped |
   | Positioning | 0.85 | 0.06 | Helped |
   | Credit | 0.95 | 0.39 | No effect |
   | Liquidity | 1.01 | 0.76 | Not supported |

   With four tests, p ≈ 0.06–0.07 does not survive a multiple-testing correction. These are
   leads, not findings.
6. **The pre-set feature groups per regime did help relative to a pooled model.** Sharpe was 0.96
   vs 0.76, and AUC 0.555 vs 0.543. Even so, the overall level of skill is low.
7. **Robustness.** The results barely move with 5 bp costs, a one-day delay, a 1% borrow fee or
   semiannual refits. The PBO across the 15 trials is 0.47.

## Observation on the G2 design (no change made)

The Deflated Sharpe gate compares *active returns*, measured as strategy minus vol target. A
lower-exposure strategy with a better Sharpe can still have negative active returns. A
volatility-matched comparison would be fairer to de-risking strategies. Changing the gate now,
after seeing the results, would be a post-hoc change, so the pre-registered verdict stands. Even
on Sharpe alone, the final strategy only ties the simple vol-target baseline.

## Combined conclusion of cycles 1 and 2

Across 26 logged configurations, no daily macro or market feature set from free data predicts
SPY's 10–20-day direction or downside well enough to trade after costs. What works and is robust:

- Volatility forecasting and volatility targeting
- Simple trend and regime filters
- The HMM as a description of the market state

These are useful for sizing risk and as a dashboard, not as a source of excess return.
