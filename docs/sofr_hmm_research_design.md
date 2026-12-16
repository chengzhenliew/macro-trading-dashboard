# SOFR curve slope as a regime input: research design

Status: **approved and tested 2026-12-16; the test failed** (`research/cycle3_findings.md`). The design below is
as approved, written on branch `sofr-curve-regime` before any run.
No HMM was fitted and no strategy was simulated. No data source, config or model was changed.

## 1. Conclusions

1. **The idea can be tested, but not with SOFR futures themselves.** We found no free daily history
   of individual SR3 contracts. Even paid data would give only 922 trading days before 2022, the
   end of our research window, and those days contain no hiking cycle from low rates.
2. **Use the short Treasury curve as a stand-in.** 2-year minus 3-month (2Y−3M) measures the same
   thing, the expected path of policy rates. It has full 2007–2021 history and is already in our store.
3. **The signal would be mostly new to the HMM.** Its 20-day change has a rank correlation of 0.26
   with the existing 2s10s input and at most 0.36 with any of the six. That shows it is different,
   not that it is useful.
4. **Expect a modest result at best.** Cycles 1 and 2 found no tradable directional skill, and
   2012–2021 contains only one hiking cycle. The realistic goal is better *risk* description.
5. **Recommendation:** a small pre-registered test (4 trials, section 6) of the Treasury stand-in
   inside the current HMM. Do not buy SR3 history for this.

## 2. How the brief was adapted to this project

| Brief | Here | Why |
|---|---|---|
| SOFR futures history | Treasury stand-in for research | Free data only; SR3 began trading 2018-05-07 |
| Any sample period | Design evidence stops at 2021-12-31 | The holdout is consumed; 2022+ results may not change a model |
| New HMM | One change to the existing 4-state HMM | Isolates the effect of the slope |
| Predictive power, undefined | Forecasting 20-day volatility out of sample | Volatility is the only target with proven skill here |
| Filtering vs Viterbi | Already settled: forward filter only | `src/regime/models/hmm.py`, with a leakage test |

For 2022+, sources were checked for coverage only. The one exception is the 15 Dec 2026 futures
strip in section 4, used to check the arithmetic and not to choose features.

## 3. Data feasibility (checked 2026-12-16)

### SOFR futures and SOFR rates

| Source | What we found | Usable for research? |
|---|---|---|
| Yahoo, live SR3 contracts (`SR3Z27.CME`) | Today's bar for `U26` to `Z31`, plus, in the three contracts checked, 74 zero-volume rows from 2020-01-24 to 2020-05-08. Nothing in between | No |
| Yahoo, expired SR3 (`Z18`, `H19`, `H20`, `Z21`, `M24`, `H26`, `M26`) | Nothing returned | No |
| Yahoo `SR3=F`, `SR1=F`, `GE=F` | One row; none; none | No |
| Yahoo `ZQ=F` (fed funds futures) | Daily from 2000-09, but front month only, so no slope | No |
| CME website | Refuses automated access (403). Not pursued further | No |
| Barchart, Stooq, Nasdaq Data Link | No data returned to a plain request | No |
| Databento (paid) | CME data from about May 2017. SR3 coverage and price not confirmed | Needs an exception to free-only |
| FRED `SOFR`; 30/90/180-day averages | From 2018-04-03; averages from 2018-05, 2018-07 and 2018-10 | Spot only. Averages look *backward* |
| NY Fed API | SOFR from 2018-04-02; averages and index from 2020-03-02 | Spot only |
| Fed Board note, forward-looking SOFR term rates | 1M, 3M, 6M from SR3/SR1 prices, 2018-06-11 to 2021-05-12 (736 days); discontinued | **Cross-check only** |
| Atlanta Fed Market Probability Tracker | 3-month SOFR distributions from options, from 2023-03-29 | No: starts after the research window |

### Stand-ins with full history

| Source | History | Point-in-time quality |
|---|---|---|
| **FRED `DGS3MO`, `DGS2`** | In our store from 2000 | Good: existing `fred_daily` lag rule |
| FRED `DGS1`, `DGS6MO` | From 1962 and 1981 | Good, same rule. New series, so **needs approval** |
| Fed Board fitted curve (GSW) | From 1961 | Weak: the Fed says it may be revised without notice |
| FRED `THREEFF1` (Kim–Wright) | From 1990 | Weak: model output, archived vintages only from 2016 |

### Does the stand-in track SOFR futures?

On 730 common days (2018-06 to 2021-05), against the SOFR-futures 6M−3M slope:

| Treasury slope | Correlation, level | Correlation, 20-day change |
|---|---|---|
| 1Y−3M | 0.93 | 0.77 |
| 2Y−3M | 0.94 | 0.71 |
| 6M−3M | 0.88 | 0.66 |

This is adequate for slow regimes and weak for daily shocks. The tenors differ because the Fed file
stops at six months, so a 1Y or 2Y SOFR slope has **not** been validated directly.

**What the stand-in gets wrong**
- Bills carry a safety and supply premium, which distorts 3M in stress, debt-ceiling episodes and
  heavy bill issuance.
- Treasury yields include a term premium, so 2Y−3M is not a pure rate expectation.
- FRED yields reach a 15:30 ET decision about two business days late. Futures would be more timely.

### Why continuous tickers are unsafe

- **Unadjusted (`SR31!`, `SR3=F`)** jumps at each roll because it switches to a different quarter.
  On 15 Dec 2026, moving from `Z26` to `H27` raised the implied rate 27 bp with no market move.
- **Back-adjusted (`B-ADJ`)** removes the jumps by shifting all past prices. `100 − price` is then
  wrong by the sum of every later roll gap. Past values also change at each new roll, which
  breaks point-in-time storage.
- Implied rates need individual, unadjusted contract settlements.

## 4. Curve construction

An SR3 contract is named for the month its reference quarter *starts*. `SR3Z26` covers compounded
SOFR from 16 Dec 2026 to 17 Mar 2027. During that quarter its price is partly known, so it is no
longer a clean expectation.

| Method | Strength | Weakness |
|---|---|---|
| Fixed contract spread (5th − 1st) | Simple and tradable | Jumps at each roll |
| **Constant-maturity forwards**, interpolated by start date | No roll jump; comparable over time | Needs the whole strip |
| Compounded term rates | Comparable to Treasury yields | Smoother, so slower to show pivots |

**Roll example, 15 Dec 2026 prices held fixed:** the 5th-minus-1st spread went from +23 bp to −16 bp
purely from rolling. The constant-maturity slope moved from −4.3 to −4.9 bp.

**Define `R` before using it.** The same strip gives opposite signs:

| 1Y − 3M slope | Value |
|---|---|
| Forwards: 3-month rate starting in 1 year, minus starting in 3 months | −4 bp |
| Term rates: average over 1 year, minus average over 3 months | +33 bp |

The forward version already shows the expected peak; the term version still shows rises to come.
Treasury stand-ins are term rates, so they must never be mixed with forward-based SOFR features.

**If SR3 strips become available**
- Rate per contract = `100 − settlement`.
- Use only contracts whose quarter has not started. The first one always starts within about 14 weeks.
- Interpolate rates linearly on time to quarter start, at 0.25, 1 and 2 years.
- Never extrapolate past the last contract with volume.

## 5. Candidate features

Formulas use Treasury yields now and the matching SOFR tenors later. Statistics: 2007–2021.

| Feature | Formula | Meaning | Assessment |
|---|---|---|---|
| **Slope change** | 20-day change in (2Y−3M) | Is policy being repriced up or down? | **Main candidate.** Matches existing inputs |
| Slope level | 2Y−3M | Hikes (+) or cuts (−) expected | Slow: half-life about 52 trading days |
| **Curvature** | 2×1Y − 3M − 2Y | A hump: hikes, then cuts | Second candidate. Needs `DGS1` |
| Slope volatility | 20-day std of daily slope change | Policy uncertainty | Correlation with `rv20` only 0.24; persistent |
| Slope velocity | 5-day change | Shocks | Noisy, and the stand-in is weakest here |
| Policy level | 3M yield | Separates zero rates from restrictive | Trends across decades; context only |
| 1Y − spot SOFR | 1Y − SOFR | Distance from today's rate | Reject: starts 2018, spot spikes at quarter-end |

**Redundancy:** 1Y−3M and 2Y−3M changes correlate 0.86, so use one. Curvature adds information to
2Y−3M (0.22 for 20-day changes) but much less to 1Y−3M (0.69).

**Literature:** Engstrom and Sharpe find that a near-term forward spread (the 3-month bill rate six
quarters ahead minus today's) beats the long-term spread for predicting recessions. That supports the
concept. It does not show the slope predicts 20-day SPY volatility or returns.

## 6. HMM design

### What the states should look like

The brief's labels need one correction: slope alone cannot identify the policy cycle. The slope is
steep *early* in hiking and flattens as hikes are delivered. It usually inverts *before* cuts.
A flat curve also occurs both at zero rates and at a restrictive peak.

| Hypothesised state | Policy level | Slope | Slope change | Slope volatility | Possible equity risk |
|---|---|---|---|---|---|
| Anchored / on hold | Any, stable | Near flat | About 0 | Low | Low |
| Hikes being priced | Low or rising | Positive | Up (bear steepening) | Medium | Medium |
| Late cycle / cuts expected | High | Flat or negative | Down | Medium | Mixed |
| Easing or repricing shock | Falling fast | Any, then steepening | Large, either sign | High | High |

These are hypotheses for interpretation. They are not targets, and state names must not be chosen
to fit results.

### Architecture

| Option | Verdict |
|---|---|
| **A. Change one input in the current HMM** | **Recommended.** Clean comparison, few new parameters |
| B. Separate policy HMM beside the equity HMM | Descriptive only: too few policy cycles to validate |
| C. Slope drives the transition probabilities | Defer: no support in `hmmlearn`, and hard to estimate |

### Statistical choices

| Topic | Choice | Reason |
|---|---|---|
| Scaling | 5-day mean, then trailing 252-day z-score | Same as the six existing inputs |
| Covariance | `diag` | Seven inputs, 4 states: 71 parameters, vs 155 for `full` |
| Distribution | Gaussian, on smoothed 20-day changes | Excess kurtosis 6.8, vs 23.5 for daily slope changes |
| State count | Keep 4 | Changing inputs and state count together hides the cause |
| Persistence | Shortest average stay ≥ 10 trading days | Existing rule |
| Decoding | Forward-filtered probabilities only | Existing rule and test |

- **Fat tails:** Student-t emissions would suit FOMC days, but `hmmlearn` lacks them. A Gaussian
  mixture adds parameters that shock days are too rare to support. Smoothing is the cheaper fix.
- **Scaling has a cost:** a one-year z-score hides the level. Near zero rates it can also turn small
  moves into large scores: the standard deviation of daily slope changes was 12 bp in 2007–2008 but 3 bp in 2009–2015.
- **`diag` double-counts** correlated inputs. So test *replacing* 2s10s as well as adding to it.
- **BIC cannot compare models with different inputs**, because the data being explained differ. Use
  it only for state count within one input set. Compare input sets on forecasts.

### Proposed test (to be frozen before any run)

Walk-forward as in cycles 1–2: quarterly refits, 2012–2021 out of sample.

| Trial | Change to the current HMM |
|---|---|
| S1 (**primary**) | Replace `slope_2s10s_chg20` with the 20-day change in 2Y−3M |
| S2 | Add the 20-day change in 2Y−3M as a seventh input |
| S3 | S1 plus curvature (needs `DGS1`) |
| S4 (control) | Replace `slope_2s10s_chg20` with random noise of equal persistence |

- **Question:** do the regime probabilities improve the existing HAR forecast of next-20-day SPY
  volatility?
- **Primary measure:** out-of-sample R² of log volatility for HAR plus S1 probabilities, minus HAR
  plus current-HMM probabilities.
- **Pass, all required:**
  1. S1 gains at least 0.01 in R².
  2. Block-bootstrap p < 0.05 (blocks of at least 20 days).
  3. S1 beats the noise control S4.
  4. Average stays remain ≥ 10 days.
  5. The gain is positive in both 2012–2016 and 2017–2021.
- **Secondary, cannot rescue a fail:** whether forward volatility rises from state 0 to 3, agreement
  between refits, and a one-day feature delay.
- **S2 and S3** are exploratory, and count as trials. The running total goes from 31 to 35.
- **No trading claim.** Any strategy use would need its own plan, costs and gates.

## 7. Key risks

| Risk | Effect | Handling |
|---|---|---|
| **Few policy cycles** | 2012–2021 has one hiking cycle and two short easing phases. Thousands of days, few independent events | State it with every result; require both half-periods to agree |
| **No clean final test** | The 2022–23 hikes, the best test case, are in the consumed holdout | A pass earns live shadow tracking, not promotion |
| **Repeated research on one decade** | A chance pass becomes more likely | 4 trials, one primary, all logged |
| Stand-in differs from SOFR | A Treasury result may not transfer to futures | Call it a *policy-path slope*, not a SOFR slope |
| Pre-2021 SOFR futures were young | Thin early contracts give noisy rates | Volume filter if ever used |
| LIBOR-to-SOFR splice | Eurodollars embed bank credit risk, which jumps in crises | Do not splice |
| Quarter-end SOFR spikes | False shocks in spot-based features | Do not use spot SOFR as an anchor |
| Scheduled FOMC jumps | Volatility features may only detect meeting dates | Compare FOMC and other weeks |
| **Live job shares this folder** | The daily job runs whatever branch is checked out here, so a model edit would reach the live monitor | Build model code in a separate git worktree |

## 8. Decisions needed

1. **Run the 4-trial test** as specified in section 6?
2. **Add FRED `DGS1`** to the store? Only S3 needs it; without it, drop S3.
3. **Start saving today's SR3 strip daily?** Yahoo has no history, so a SOFR record can only start
   now. It would be useful in a few years, not for this test.

Databento is not recommended: it would break the free-data rule and still add only 922 pre-2022 days.

## Appendix: method and sources

Correlations in section 3 and the curvature figures used FRED and Fed files read in memory, not
stored. Other statistics came from `regime.store.Store`, cut at 2021-12-31. Correlations with HMM
inputs are Spearman on z-scored inputs; the rest are Pearson. Half-life is from an AR(1) fit.
20-day changes overlap, so there are far fewer independent observations than days.

- CME: [SOFR futures launch](https://www.cmegroup.com/media-room/press-releases/2018/3/01/cme_group_announcesnewsofrfutureslaunchdateandcontractspecificat.html), [SR3 practitioner's guide](https://www.cmegroup.com/articles/whitepapers/a-practitioners-guide-to-three-month-sofr-futures-contract-notional.html)
- Federal Reserve Board: [Indicative forward-looking SOFR term rates](https://www.federalreserve.gov/econres/notes/feds-notes/indicative-forward-looking-sofr-term-rates-20190419.htm), [Inferring term rates from SOFR futures prices](https://www.federalreserve.gov/econres/feds/inferring-term-rates-from-sofr-futures-prices.htm), [GSW yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
- Engstrom and Sharpe: [The near-term forward yield spread as a leading indicator](https://www.federalreserve.gov/econres/feds/the-near-term-forward-yield-spread-as-a-leading-indicator-a-less-distorted-mirror.htm)
- Atlanta Fed: [Market Probability Tracker](https://www.atlantafed.org/research-and-data/data/market-probability-tracker)
- Databento: [CME Globex dataset](https://databento.com/docs/venues-and-datasets/glbx-mdp3)
- This project: `research/phase3_findings.md`, `research/cycle2_findings.md`, `research/holdout_plan.md`
