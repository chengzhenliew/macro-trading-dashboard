# Research cycle 3: policy-path slope in the HMM (frozen plan)

Status: **approved 2026-12-16, frozen before any run.** Design and evidence:
`docs/sofr_hmm_research_design.md`. The input is a Treasury stand-in for the SOFR curve slope.

## Question
Do regime probabilities from an HMM that uses the policy-path slope improve the HAR forecast of
next-20-day SPY volatility, compared with probabilities from the current HMM?

## Setup
- Window: 2007–2021 only. Out of sample 2012–2021, quarterly refits, expanding window, 4 states,
  `diag`, seed 7, forward-filtered probabilities: all as in cycles 1–2. 2022+ is not used.
- Forecast: linear regression of log forward 20-day realised volatility on the four HAR inputs plus
  P(state 1), P(state 2), P(state 3). Training labels are purged by 20 days. All models use the same
  training and test rows.
- Inputs: 5-day mean, then trailing 252-day z-score, like the current HMM inputs.

| Trial | HMM inputs |
|---|---|
| S0 (reference, not a new trial) | The six current inputs |
| S1 (**primary**) | S0 with `slope_2s10s_chg20` replaced by the 20-day change in 2Y−3M |
| S2 | S0 plus the 20-day change in 2Y−3M |
| S3 | S1 plus the 20-day change in 2×1Y − 3M − 2Y |
| S4 (control) | S0 with `slope_2s10s_chg20` replaced by noise |

S4 is 20 independent Gaussian AR(1) series, with the lag-1 autocorrelation of the replaced input
measured before 2012. Its score is the average R² of the 20 draws. It counts as one trial. With S1–S3
that is 4 trials, 35 in total.

## Pass rule for S1 (all required)
1. Out-of-sample R² of log volatility at least 0.01 above S0.
2. Moving-block bootstrap of the daily squared-error difference: one-sided p < 0.05 (60-day blocks,
   5,000 draws, seed 0). Blocks exceed 20 days because the 20-day targets overlap.
3. R² above the S4 average.
4. Average across refits of the shortest expected regime stay at least 10 trading days.
5. R² gain over S0 positive in both 2012–2016 and 2017–2021.

## Reported, cannot change the verdict
- S2 and S3 on the same measures; HAR with no regime input.
- S1's rank among the 20 noise draws; 20-day bootstrap blocks.
- S0 and S1 with four other HMM seeds (is the gain larger than refit luck?).
- S0 and S1 with HMM inputs delayed one day.
- Forward volatility by state; agreement between consecutive refits.

## What follows
- **Pass:** propose shadow tracking beside the live model. Not a promotion.
- **Fail:** the live HMM is unchanged, and no variants are tuned.
- Neither outcome supports a trading claim.
