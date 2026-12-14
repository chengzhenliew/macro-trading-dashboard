"""Stage 2: LightGBM classifier of the vol-scaled forward-return sign, and the position rule.

Everything that is tuned (hyperparameters, entry/exit thresholds) is tuned inside the
training window, on its last ``val_days`` rows, with the inner training rows purged so
their labels end before validation starts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from regime.availability import business_days

ScoreFn = Callable[[pd.Series], float]


def position_path(proba: pd.Series, entry: float, exit_: float, start: float = 0.0
                  ) -> pd.Series:
    """Long/flat with hysteresis: enter when P(up) > ``entry``, exit when P(up) < ``exit_``.

    Missing probabilities keep the current position.
    """
    pos, out = start, np.empty(len(proba))
    for i, p in enumerate(proba.to_numpy()):
        if not np.isnan(p):
            if pos == 0.0 and p > entry:
                pos = 1.0
            elif pos == 1.0 and p < exit_:
                pos = 0.0
        out[i] = pos
    return pd.Series(out, index=proba.index)


def add_canaries(X: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Append ``n`` pure-noise columns: fixed N(0, 1) draws per NYSE date, so a date gets
    the same noise in every fold and the columns carry no information."""
    if n <= 0:
        return X
    days = business_days("nyse")
    out = X.copy()
    for k in range(n):
        noise = pd.Series(np.random.default_rng([seed, k]).standard_normal(len(days)),
                          index=days)
        out[f"canary_{k}"] = noise.reindex(X.index).to_numpy()
    return out


def _model(params: dict[str, Any], fixed: dict[str, Any], seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**params, **fixed, random_state=seed, verbose=-1, n_jobs=4,
                              deterministic=True, force_col_wise=True)


@dataclass
class GroupModel:
    """A pooled LightGBM model, optionally with one model per group (regime)."""

    params: dict[str, Any]
    fixed: dict[str, Any]
    seed: int
    min_rows: int = 400
    pooled: lgb.LGBMClassifier | None = None
    by_group: dict[Any, lgb.LGBMClassifier] = field(default_factory=dict)

    def fit(self, X: pd.DataFrame, y: pd.Series, groups: pd.Series | None = None
            ) -> GroupModel:
        self.pooled = _model(self.params, self.fixed, self.seed).fit(X, y)
        self.by_group = {}
        if groups is not None:
            for g in groups.dropna().unique():
                m = (groups == g).to_numpy()
                if m.sum() >= self.min_rows and y[m].nunique() == 2:
                    self.by_group[g] = _model(self.params, self.fixed, self.seed).fit(X[m], y[m])
        return self

    def _route(self, groups: pd.Series | None, n: int) -> list[Any]:
        return [None] * n if groups is None else list(groups.to_numpy())

    def predict_proba(self, X: pd.DataFrame, groups: pd.Series | None = None) -> np.ndarray:
        assert self.pooled is not None
        out = self.pooled.predict_proba(X)[:, 1]
        for g, m in self.by_group.items():
            mask = (groups == g).to_numpy() if groups is not None else np.zeros(len(X), bool)
            if mask.any():
                out[mask] = m.predict_proba(X[mask])[:, 1]
        return out

    def shap(self, X: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame:
        """TreeSHAP contributions (log-odds) per feature plus ``bias``, per row."""
        assert self.pooled is not None
        cols = [*X.columns, "bias"]
        out = pd.DataFrame(self.pooled.predict(X, pred_contrib=True), index=X.index,
                           columns=cols)
        for g, m in self.by_group.items():
            mask = (groups == g).to_numpy() if groups is not None else np.zeros(len(X), bool)
            if mask.any():
                out.loc[mask] = m.predict(X[mask], pred_contrib=True)
        return out

    def importance(self) -> pd.Series:
        assert self.pooled is not None
        b = self.pooled.booster_
        return pd.Series(b.feature_importance("gain"), index=b.feature_name())


@dataclass
class TuneResult:
    params: dict[str, Any]
    entry: float
    exit: float
    val_logloss: float
    val_score: float


def tune(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series | None, horizon: int, cfg: dict[str, Any],
    score: ScoreFn,
) -> TuneResult:
    """Nested validation inside one training window.

    Hyperparameters by validation log-loss; then entry/exit thresholds by ``score`` (net
    Sharpe of the position path over the validation days).
    """
    n = len(X)
    val_start = n - int(cfg["val_days"])
    inner = np.arange(n) + horizon < val_start  # purge: labels end before validation
    val = np.arange(n) >= val_start
    best: tuple[float, dict[str, Any], np.ndarray] | None = None
    for params in cfg["param_grid"]:
        m = GroupModel(params, cfg["fixed_params"], int(cfg["seed"]),
                       int(cfg["per_regime_min_rows"])).fit(
            X[inner], y[inner], None if groups is None else groups[inner])
        p = m.predict_proba(X[val], None if groups is None else groups[val])
        ll = log_loss(y[val], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
        if best is None or ll < best[0]:
            best = (ll, params, p)
    assert best is not None
    ll, params, p = best
    proba = pd.Series(p, index=X.index[val])
    best_t: tuple[float, float, float] | None = None
    for entry in cfg["position"]["entry_grid"]:
        for gap in cfg["position"]["exit_gap_grid"]:
            s = score(position_path(proba, entry, entry - gap))
            if best_t is None or s > best_t[0] + 1e-12:
                best_t = (s, entry, entry - gap)
    assert best_t is not None
    return TuneResult(params, best_t[1], best_t[2], float(ll), float(best_t[0]))
