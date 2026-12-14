# Holdout check plan (Phase 4): risk monitor

Status: **frozen 2026-12-14, before any holdout data was read.** It may not be edited after the
run.

**Approval.** On 2026-12-14 the user chose a risk-monitor dashboard plus a one-time holdout check.
This deviates from the spec, which takes only a model that passed G1 to the holdout. Neither
research cycle passed G1. The holdout therefore tests the risk monitor's claims, not an ML
trading signal.

**Holdout window.** 2022-01-01 to the latest SPY close in the store at run time. The run happens
**once**. A lock file (`research/holdout_run.lock`) blocks a second run.

**Frozen components.** Nothing is refit on the holdout except the scheduled quarterly walk-forward
refits, with the same code and config as research:

- The HMM: 4 states, refit quarterly on an expanding window, filtered probabilities.
- The HAR volatility forecast.
- The cycle 2 primary downside model and the cycle 2 final configuration (trial 6).
- The rv20 volatility-target rule: 12% target, no leverage, 3 bp per side costs.

## Claims tested, and what the dashboard does with each result

| # | Claim the dashboard makes | Test on holdout (pre-set) | If it fails |
|---|---|---|---|
| C1 | Vol targeting controls risk | Realised vol of the vol-target strategy between 9% and 15%, **and** its max drawdown ≤ 0.6 × buy-and-hold's | The dashboard shows the vol-target position with a "risk control did not hold in 2022+" warning |
| C2 | Next-month volatility is forecastable | HAR R² on log forward 20-day vol ≥ 0.20 | The vol-forecast panel is hidden; realised vol only |
| C3 | Regime labels mean what they say | Mean forward 20-day realised vol rises from regime 0 to regime 3 (among regimes with ≥ 20 holdout days) | Regime panels carry a "labels unstable out of sample" warning |
| C4 | Downside probability has some information | AUC of P(20-day return < −2%) ≥ 0.55 | The downside-probability panel is hidden |

Even when C4 passes, the downside panel is labelled "weak signal (AUC x.xx)". No result changes
any model, parameter or threshold.

## Recorded for completeness (no decision depends on these)

- **Spec gate G3 for the cycle 2 final configuration (trial 6):** Sharpe ≥ vol-targeted
  buy-and-hold, and max drawdown no worse than buy-and-hold.
- **Holdout metrics, after costs, for:**
  - Buy-and-hold
  - rv20 vol target
  - HAR vol target (cycle 2, trial 1)
  - 200-day MA trend
  - The 2×2 regime filter
  - Cycle 2 trial 6
- **Trial count:** 26 logged selection trials, 31 counted.
