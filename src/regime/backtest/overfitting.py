"""Overfitting and significance checks.

- Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).
- Probability of Backtest Overfitting via CSCV (Bailey et al., 2017).
- Block-bootstrap confidence intervals for Sharpe and max drawdown.
- Purged k-fold splits with embargo (Lopez de Prado, 2018).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from regime.backtest.metrics import max_drawdown

EULER = 0.5772156649


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """Expected maximum of ``n_trials`` per-period Sharpe ratios under the null."""
    if n_trials <= 1:
        return 0.0
    return float(np.sqrt(var_sr) * ((1 - EULER) * norm.ppf(1 - 1 / n_trials)
                                    + EULER * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(excess: pd.Series, trial_sharpes: np.ndarray, n_trials: int) -> dict:
    """Probability that the true Sharpe exceeds the best of ``n_trials`` lucky draws.

    Args:
        excess: Daily excess returns of the selected strategy.
        trial_sharpes: Per-period (daily) Sharpe ratios of all trials, for their variance.
        n_trials: Number of independent configurations tried.
    """
    x = excess.dropna()
    sr = x.mean() / x.std()
    t = len(x)
    var_sr = float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0
    sr0 = expected_max_sharpe(var_sr, n_trials)
    g3, g4 = skew(x), kurtosis(x, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    dsr = float(norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom))
    return {"dsr": dsr, "sr_daily": float(sr), "sr0_daily": sr0, "n_trials": n_trials,
            "var_trial_sr": var_sr, "n_obs": t}


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation.

    Args:
        returns: Daily excess returns, one column per trial (aligned dates).
        n_blocks: Even number of contiguous blocks; all C(S, S/2) splits are used.
    """
    m = returns.dropna().to_numpy()
    n_trials = m.shape[1]
    blocks = np.array_split(np.arange(len(m)), n_blocks)
    mu = np.array([m[b].mean(axis=0) for b in blocks])
    sq = np.array([(m[b] ** 2).sum(axis=0) for b in blocks])
    cnt = np.array([len(b) for b in blocks])
    logits = []
    for is_idx in combinations(range(n_blocks), n_blocks // 2):
        is_mask = np.zeros(n_blocks, bool)
        is_mask[list(is_idx)] = True

        def sr(mask: np.ndarray) -> np.ndarray:
            n = cnt[mask].sum()
            mean = (mu[mask] * cnt[mask, None]).sum(axis=0) / n
            var = sq[mask].sum(axis=0) / n - mean ** 2
            return mean / np.sqrt(np.maximum(var, 1e-18))

        best = int(np.argmax(sr(is_mask)))
        oos = sr(~is_mask)
        rank = (oos <= oos[best]).sum() / (n_trials + 1)  # relative rank in (0, 1)
        logits.append(np.log(rank / (1 - rank)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_splits": len(logits),
            "n_trials": n_trials, "median_logit": float(np.median(logits))}


def block_bootstrap(excess: pd.Series, net: pd.Series, block: int = 20, n_boot: int = 2000,
                    seed: int = 0, ci: float = 0.9) -> dict:
    """Moving-block bootstrap CIs for annualised Sharpe and max drawdown."""
    rng = np.random.default_rng(seed)
    ex, nt = excess.to_numpy(), net.to_numpy()
    n = len(ex)
    n_blocks = int(np.ceil(n / block))
    srs, dds = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        e = ex[idx]
        srs[i] = e.mean() / e.std() * np.sqrt(252)
        dds[i] = max_drawdown(pd.Series(nt[idx]))
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    return {"sharpe_ci": [float(np.quantile(srs, lo)), float(np.quantile(srs, hi))],
            "max_dd_ci": [float(np.quantile(dds, lo)), float(np.quantile(dds, hi))],
            "ci": ci, "block": block, "n_boot": n_boot}


def purged_kfold(n: int, k: int, horizon: int, embargo: int) -> list[tuple[np.ndarray,
                                                                          np.ndarray]]:
    """Contiguous k-fold splits of ``n`` ordered samples, purging training samples whose
    label window (``i+1 .. i+horizon``) overlaps the test block and embargoing
    ``embargo`` samples after it."""
    folds = np.array_split(np.arange(n), k)
    out = []
    for test in folds:
        a, b = test[0], test[-1]
        idx = np.arange(n)
        keep = (idx + horizon < a) | (idx > b + embargo)
        out.append((idx[keep], test))
    return out


def paired_sharpe_bootstrap(a: pd.Series, b: pd.Series, block: int = 20, n_boot: int = 2000,
                            seed: int = 0) -> dict:
    """Moving-block bootstrap of the annualised Sharpe difference ``a - b`` (same days
    resampled for both). ``p_value`` = share of resamples where ``a`` does not beat ``b``."""
    df = pd.concat([a, b], axis=1).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    n = len(df)
    n_blocks = int(np.ceil(n / block))

    def sr(x: np.ndarray) -> float:
        return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else 0.0

    obs = sr(df[:, 0]) - sr(df[:, 1])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        diffs[i] = sr(df[idx, 0]) - sr(df[idx, 1])
    return {"sharpe_diff": obs, "p_value": float((diffs <= 0).mean()),
            "ci90": [float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95))],
            "block": block, "n_boot": n_boot}
