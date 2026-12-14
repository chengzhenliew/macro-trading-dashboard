# Research cycle 2 plan: regime-scaled long/short exposure on SPY

Status: **APPROVED 2026-12-14, frozen.** Changes are appended below as dated amendments.


## Why a second cycle

Cycle 1 (Phase 3) asked "will SPY be up in 10 days?" and failed both gates. The model had no
skill (OOS AUC 0.51) and lost to buy-and-hold on active returns. What did work was risk control:

- Vol targeting: Sharpe 1.08, max drawdown −13%.
- The 2×2 regime filter: Sharpe 1.14, max drawdown −18%.
- Buy-and-hold for comparison: Sharpe 0.98, max drawdown −34%.

The HMM regimes are distinct and persistent (spells average about 20 days). Cycle 2 uses them to
size exposure, including limited shorts, rather than to call direction day by day.

## Decisions from the interview (2026-12-14)

| Topic | Decision |
|---|---|
| Exposure range | −50% to +100% of equity in SPY. No leverage. |
| Objective | A higher Sharpe and a smaller max drawdown than buy-and-hold. Lower total return is acceptable. |
| Horizon | 2–4 weeks. Forecast horizon is 20 trading days; regime spells average about 20 days. |
| Short instrument | Short SPY directly, with a borrow fee of 0.30%/yr plus 3 bp per side trading cost. |
| Regime-specific rules | Feature groups per regime are written down in advance from priors (yours and mine); data only fits within those groups. |
| Short trigger | Net short only when the regime is bearish **and** the forecast predicts a meaningful decline. |
| Trial budget | 20 new configurations, on top of the 11 already used, so 31 count toward the Deflated Sharpe. |
| Macro views to test | Fed/rates, credit leads equities, liquidity, positioning/sentiment. |

## Hypotheses (written before any cycle 2 run)

- **H1 (risk is forecastable):** 20-day realised volatility and the chance of a −5% drawdown
  within 20 days can be predicted out of sample. Pass mark: OOS R² > 0.3 for vol, and AUC ≥ 0.60
  for the drawdown event.
- **H2 (regimes add to vol targeting):** scaling a vol-targeted position by a regime multiplier
  raises Sharpe and cuts max drawdown compared with vol targeting alone.
- **H3 (the forecast adds to regimes):** a forecast tilt on top of H2 raises Sharpe further
  (block-bootstrap p < 0.10 on the Sharpe difference).
- **H4 (shorts pay):** short positions, opened only when regime and forecast agree, earn a positive
  P&L net of costs and borrow. If they don't, the floor goes back to 0 (pre-agreed fallback, counted
  as a trial).
- **H5–H8 (your macro views):** removing a feature group from the regimes where it is supposed to
  matter makes the result worse:
  - H5: Fed/rates
  - H6: credit
  - H7: liquidity
  - H8: positioning

## Strategy design: exposure as a stack

```
exposure = clip( base_vol × regime_multiplier × forecast_tilt , −0.5, +1.0 )
```

1. **Base: volatility target.** `min(1, 12% / forecast 20-day vol)`. The vol forecast is a simple
   HAR model (realised vol over 1, 5 and 22 days) plus VIX, with LightGBM as one alternative trial.
2. **Regime multiplier.** A probability-weighted average of fixed per-regime multipliers, set in
   advance and not tuned:

   | Regime | Multiplier |
   |---|---|
   | 0 Calm bull | 1.00 |
   | 1 Quiet bull, credit softening | 0.90 |
   | 2 Choppy / correction | 0.70 |
   | 3 Stress / sell-off | 0.50 |

   One alternative table is allowed as a trial.
3. **Forecast tilt.** One downside model per regime, predicting P(20-day return < −2%).
   - **Size cut:** when P(down) is high, the tilt reduces the position.
   - **Short trigger:** the tilt turns the position short only if P(regime 2 or 3) ≥ 0.6 **and**
     P(down) is above an entry threshold. Short size is −0.5 × (strength scaled 0–1).
   - **Hysteresis:** as in cycle 1, so positions don't flip on small moves.

### Regime-specific models without data starvation

Cycle 1's separate per-regime models had only a few hundred stress days to learn from. In cycle 2:

- Each regime's model is trained on **all** days, weighted by that day's probability of being in
  the regime.
- Each regime's model may only use that regime's **pre-assigned feature groups**.
- The prediction is the probability-weighted blend: P(down) = Σ_k p_k · f_k(x).

Draft feature-group priors (**please review**):

| Regime | Feature groups allowed | Rationale |
|---|---|---|
| 0 Calm bull | Positioning/sentiment (CFTC, NAAIM, VIX term), trend, breadth | Calm markets break when crowded |
| 1 Quiet bull, credit softening | Credit, rates/Fed, liquidity, trend | Early-warning stage: credit and rates lead |
| 2 Choppy / correction | Credit, liquidity, rates/Fed (2y, FOMC proximity), breadth | Whether a correction deepens depends on funding conditions |
| 3 Stress / sell-off | Credit, liquidity, VIX term structure, positioning (capitulation) | Capitulation and policy response mark bottoms; shorts most at risk here |

All existing Phase 2 features are reused. **No new data sources are needed.**

## Trial budget (20)

| # | Trial | Purpose |
|---|---|---|
| 1 | Vol target, HAR forecast | Base layer |
| 2 | Vol target, LightGBM vol forecast | Base alternative |
| 3 | + regime multiplier (table above) | H2 |
| 4 | + alternative multiplier table | H2 robustness |
| 5 | **Full stack (primary)** | H3 + H4 |
| 6 | Full stack, no shorts (floor 0) | H4 ablation / fallback |
| 7 | Shorts on regime alone | Tests "short when bearish" |
| 8 | Shorts on forecast alone | Tests the regime gate |
| 9 | Pooled model, all features (no regime priors) | Do the priors help? |
| 10–13 | Full stack minus Fed/rates, credit, liquidity, positioning (one group each) | H5–H8 |
| 14–15 | Drawdown label −5% vs vol-scaled threshold | Label choice |
| 16–20 | Reserve | Bug fixes / one pre-declared revision |

Sensitivity runs reuse the final configuration and are not counted as selection trials:

- 5 bp costs
- One-day execution delay
- 1% borrow fee
- Quarterly vs semiannual refit

**Selection rule (fixed in advance):** trial 5 is the primary configuration. Another trial can
replace it only if trial 5 fails G2 and the alternative passes, and that switch is reported.

## Gates for cycle 2

These replace the cycle 1 gates, which compared against cash.

- **G1 (forecast skill):** H1 passes, and H3's bootstrap p < 0.10.
- **G2 (strategy vs benchmarks, all after costs and borrow):**
  - Sharpe above both buy-and-hold and the vol-target base.
  - Max drawdown ≤ 60% of buy-and-hold's.
  - Deflated Sharpe on active returns vs the vol-target base ≥ 0.90, using 31 trials.
  - PBO < 0.5.
- **Short-side report:** short P&L, hit rate and worst short episode, shown separately.

Holdout rules are unchanged:

- One final configuration is frozen before Phase 4.
- The holdout (2022+) is read exactly once.
- Nothing changes after seeing it.

## Spec deviations needing approval

1. Long/short exposure in [−0.5, +1.0] instead of long/flat.
2. Continuous position sizing (the vol target and regime multiplier) as the main strategy.
3. 20-day downside and volatility labels instead of 10-day direction.
4. New gates measured against buy-and-hold and vol-target benchmarks.
5. Short-borrow costs in the backtest. Alpaca paper shorting in Phase 5.

## Amendment 1 (2026-12-14, before any cycle 2 run): implementation details

These fill in details the plan left open. All are fixed in `config/model.yaml` → `cycle2`.

- **Feature groups.**
  - "Fed/rates" also includes the macro releases the Fed reacts to: CPI, core PCE, payrolls,
    unemployment, claims, and days to FOMC/CPI/payrolls.
  - "Positioning/sentiment" = CFTC and NAAIM (`positioning`) plus the VIX family (`vol_sentiment`:
    rv20, VIX, VIX/VIX3M, VVIX, VRP, SKEW).
  - "Breadth" includes the cross-asset ETF ratios.
  - Calendar effects (opex week, month end) are in no group.
- **Labels (20 trading days).**
  - Primary: forward return below −2%.
  - Trial 14: worst close in the next 20 days below −5% (also the H1 drawdown event; H1's AUC
    uses that model).
  - Trial 15: forward log return below −0.5 × rv20 × √(20/252).
- **Downside model.** LightGBM with fixed conservative parameters and no grid search: 7 leaves,
  min 200 rows per leaf, 400 trees, learning rate 0.02. Each regime model is trained on all days,
  weighted by the regime probability.
- **Tilt scale.** The tilt uses s, the percentile of today's P(down) among the fold's validation
  predictions. Those come from a model fit before the last 504 training days and scored on them.
  - Long size is full up to s = 0.5 and falls linearly to 0 at s = 0.9.
  - A short needs s ≥ 0.9 and P(regime 2 or 3) ≥ 0.6. It is held while s ≥ 0.8 and P ≥ 0.5.
  - Short size = −0.5 × vol-target base × clip((s − 0.8)/0.15, 0, 1).
  - The multiplier and the long tilt do not shrink shorts.
- **Regime-only short (trial 7):** short while P(stress) ≥ 0.6 (exit below 0.5), at full short size.
  **Forecast-only short (trial 8):** the same s rule, with no regime gate.
- **Rebalancing:** exposure changes only when the target moves by ≥ 0.10, or crosses into or out of
  a short or flat position.
- **Costs.**
  - 3 bp per side on |Δexposure|.
  - Borrow fee 0.30%/yr on short exposure.
  - Short sale proceeds earn no interest (conservative); the long cash share earns T-bills.
- **Vol forecast.** HAR: log forward 20-day vol on log rv1/rv5/rv22 and log VIX, OLS refit each
  fold. Trial 2: LightGBM on the same inputs plus the vol_sentiment, credit and trend groups.
- **Reuse.** Trials 3, 4 and 6–8 reuse the trial 5 forecasts. They differ only in the exposure rule.
