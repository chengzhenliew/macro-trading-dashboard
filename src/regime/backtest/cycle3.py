"""Research cycle 3: ``uv run python -m regime.backtest.cycle3``.

Implements ``research/cycle3_plan.md`` (frozen 2026-12-16): does the policy-path slope
(2Y - 3M Treasury, a stand-in for the SOFR curve) make the HMM's regime probabilities more
useful for forecasting next-20-day SPY volatility? Research window only; no trading simulation.

Outputs: ``research/cycle3_results.json``, trial log entries, and out-of-sample forecasts in
``data/research/cycle3/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression

from regime.backtest.research import MIN_DURATION
from regime.backtest.trials import log_trial, n_selection_trials
from regime.backtest.walk_forward import (
    FIRST_TEST,
    HMM_START,
    folds,
    purged_train_mask,
    regime_columns,
    research_data,
)
from regime.config import DATA_DIR, PROJECT_ROOT, load_config
from regime.features.build import research_dates, research_inputs
from regime.holdout import holdout_start
from regime.models.hmm import RegimeHMM
from regime.models.labels import forward_realized_vol
from regime.models.volatility import FLOOR, har_inputs
from regime.store import Store

log = logging.getLogger(__name__)
PLAN = PROJECT_ROOT / "research" / "cycle3_plan.md"
RESULTS = PROJECT_ROOT / "research" / "cycle3_results.json"
OUT = DATA_DIR / "research" / "cycle3"
HORIZON, N_STATES, SEED = 20, 4, 7


# ------------------------------------------------------------------ inputs
def ar1_noise(like: pd.Series, seed: int, calibrate_before: pd.Timestamp = FIRST_TEST
              ) -> pd.Series:
    """Standard-normal AR(1) noise with ``like``'s early lag-1 autocorrelation and its gaps."""
    rho = float(like[like.index < calibrate_before].autocorr(1))
    rng = np.random.default_rng(seed)
    e = rng.normal(size=len(like))
    x = np.empty(len(like))
    x[0] = e[0]
    for t in range(1, len(x)):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * e[t]
    return pd.Series(x, index=like.index).where(like.notna())


def input_sets(features: pd.DataFrame, n_noise: int) -> dict[str, pd.DataFrame]:
    """HMM inputs for S0-S3 and the noise draws (``S4_00`` ...)."""
    c = load_config("model")["cycle3"]
    old = f"regime_{c['replaces']}"
    slope, fly = (f"regime_{b}" for b in c["candidates"])
    base = regime_columns()
    swapped = [slope if x == old else x for x in base]
    out = {"S0": features[base], "S1": features[swapped], "S2": features[base + [slope]],
           "S3": features[swapped + [fly]]}
    for i in range(n_noise):
        out[f"S4_{i:02d}"] = features[base].assign(**{old: ar1_noise(features[old], 1000 + i)})
    return out


# ------------------------------------------------------------------ walk-forward
def walk_forward(X_hmm: pd.DataFrame | None, har: pd.DataFrame, log_target: pd.Series,
                 seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample log-vol forecasts (and filtered probabilities), plus per-refit facts.

    ``X_hmm`` None gives the plain HAR forecast.
    """
    dates = pd.DatetimeIndex(har.index)
    parts, info = [], []
    prev: pd.DataFrame | None = None
    for start, end in folds(dates, 3):
        X = har
        probs = None
        if X_hmm is not None:
            hist = X_hmm[X_hmm.index >= HMM_START]
            m = RegimeHMM(N_STATES, load_config("model")["regime"]["covariance_type"],
                          seed=seed).fit(hist[hist.index < start])
            probs = m.filter(hist[hist.index <= end])
            X = har.join(probs.iloc[:, 1:])
            row = {"test_start": start, "min_stay": float(m.expected_durations().min())}
            if prev is not None:
                common = prev.index.intersection(probs.index)
                row["refit_agreement"] = float((prev.loc[common].to_numpy().argmax(1)
                                                == probs.loc[common].to_numpy().argmax(1)).mean())
            info.append(row)
            prev = probs
        ok = X.notna().all(axis=1).to_numpy()
        train = purged_train_mask(dates, start, HORIZON) & ok & log_target.notna().to_numpy()
        test = ((dates >= start) & (dates <= end)) & ok
        reg = LinearRegression().fit(X[train], log_target[train])
        part = pd.DataFrame({"log_hat": reg.predict(X[test])}, index=dates[test])
        parts.append(part if probs is None else part.join(probs))
    return pd.concat(parts), pd.DataFrame(info)


# ------------------------------------------------------------------ scoring
def r2(y: pd.Series, hat: pd.Series) -> float:
    return float(1 - ((y - hat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def error_bootstrap(d: pd.Series, block: int, n_boot: int, seed: int) -> float:
    """One-sided p-value that the mean of ``d`` (reference minus candidate squared error) is
    not positive, from a moving-block bootstrap."""
    x = d.to_numpy()
    rng = np.random.default_rng(seed)
    n = len(x)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return float((x[idx].mean(axis=1) <= 0).mean())


def compare(y: pd.Series, ref: pd.Series, cand: pd.Series, boot: dict[str, int]
            ) -> dict[str, Any]:
    gain = {"all": r2(y, cand) - r2(y, ref)}
    for name, (a, b) in {"2012-2016": ("2012", "2016"), "2017-2021": ("2017", "2021")}.items():
        gain[name] = r2(y.loc[a:b], cand.loc[a:b]) - r2(y.loc[a:b], ref.loc[a:b])
    d = (y - ref) ** 2 - (y - cand) ** 2
    return {"r2": r2(y, cand), "gain": gain, "p_value": error_bootstrap(d, **boot),
            "p_value_block20": error_bootstrap(d, **{**boot, "block": 20})}


def verdict(s1: dict[str, Any], noise_mean: float, min_stay: float, min_gain: float
            ) -> dict[str, bool]:
    """The five pass rules of the frozen plan."""
    return {"gain_at_least_min": s1["gain"]["all"] >= min_gain,
            "p_below_0.05": s1["p_value"] < 0.05,
            "beats_noise_average": s1["r2"] > noise_mean,
            "min_stay_ok": min_stay >= MIN_DURATION,
            "both_halves_positive": min(s1["gain"]["2012-2016"], s1["gain"]["2017-2021"]) > 0}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    c = load_config("model")["cycle3"]
    with Store(read_only=True) as store:
        data = research_data(research_inputs(store), research_dates())
    if data.dates.max() >= holdout_start():
        raise RuntimeError("cycle 3 must not read the holdout")
    fwd = forward_realized_vol(data.close, HORIZON)
    y_all = np.log(fwd.clip(lower=FLOOR))
    har = har_inputs(data.close, data.features["vix"])
    sets = input_sets(data.features, int(c["noise_draws"]))

    jobs: dict[str, tuple[pd.DataFrame | None, int]] = {"HAR": (None, SEED)}
    jobs |= {k: (v, SEED) for k, v in sets.items()}
    for s in c["alt_seeds"]:
        jobs |= {f"{k}_seed{s}": (sets[k], int(s)) for k in ("S0", "S1")}
    jobs |= {f"{k}_delay1": (sets[k].shift(1), SEED) for k in ("S0", "S1")}
    log.info("%d walk-forward runs", len(jobs))
    res = dict(zip(jobs, Parallel(n_jobs=-2)(
        delayed(walk_forward)(x, har, y_all, s) for x, s in jobs.values()), strict=True))

    idx = y_all[(y_all.index >= FIRST_TEST) & y_all.notna()].index
    for o, _ in res.values():
        idx = idx.intersection(o.index)
    y = y_all[idx]
    hat = {k: o.loc[idx, "log_hat"] for k, (o, _) in res.items()}
    boot = {k: int(v) for k, v in c["bootstrap"].items()}
    cmp = {k: compare(y, hat["S0"], hat[k], boot) for k in ("HAR", "S1", "S2", "S3")}
    noise = {k: r2(y, hat[k]) for k in hat if k.startswith("S4_")}
    noise_mean = float(np.mean(list(noise.values())))
    diag = {}
    for k in ("S0", "S1", "S2", "S3"):
        o, info = res[k]
        p = o.loc[idx, [f"regime_p{j}" for j in range(N_STATES)]]
        state = p.to_numpy().argmax(1)
        diag[k] = {"mean_min_stay": float(info["min_stay"].mean()),
                   "mean_refit_agreement": float(info["refit_agreement"].mean()),
                   "worst_refit_agreement": float(info["refit_agreement"].min()),
                   "fwd_vol_by_state": fwd[idx].groupby(state).mean().to_dict(),
                   "share_by_state": pd.Series(state).value_counts(normalize=True)
                   .sort_index().to_dict()}
    rules = verdict(cmp["S1"], noise_mean, diag["S1"]["mean_min_stay"], float(c["min_r2_gain"]))

    for k in ("S1", "S2", "S3", "S4"):
        m = cmp[k] if k in cmp else {"r2_mean": noise_mean, "draws": len(noise)}
        log_trial(f"c3_{k}", {"cycle": 3, "hmm_inputs": k, "horizon": HORIZON,
                              "n_states": N_STATES, "seed": SEED}, m, "selection")
    out = {
        "window": [str(idx.min().date()), str(idx.max().date())], "n_days": len(idx),
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "r2_S0": r2(y, hat["S0"]), "comparisons_vs_S0": cmp,
        "noise_S4": {"mean": noise_mean, "draws": noise,
                     "draws_at_or_above_S1": sum(v >= cmp["S1"]["r2"] for v in noise.values())},
        "seeds": {s: {k: r2(y, hat[k if s == SEED else f"{k}_seed{s}"]) for k in ("S0", "S1")}
                  for s in [SEED, *c["alt_seeds"]]},
        "delay1": {k: r2(y, hat[f"{k}_delay1"]) for k in ("S0", "S1")},
        "diagnostics": diag, "rules": rules, "pass": all(rules.values()),
        "n_trials_total": n_selection_trials(),
    }
    RESULTS.write_text(json.dumps(out, indent=2, default=float) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hat).assign(y=y).to_parquet(OUT / "forecasts.parquet")
    log.info("S1 %s in %.0fs", "PASS" if out["pass"] else "FAIL", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
