"""Cycle 2 downside model: regime experts with pre-assigned feature groups.

Each regime ``k`` has its own LightGBM classifier that may only use that regime's feature
groups (fixed in ``config/model.yaml`` before any run). It is trained on *all* rows, each
weighted by the filtered probability of regime ``k`` on that day, so small regimes still
learn from neighbouring days. The forecast is the probability-weighted blend
``P(down) = sum_k p_k * f_k(x)``. With ``groups=None`` it is one pooled, unweighted model
on every feature (the "no priors" ablation).
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

MIN_WEIGHT = 1e-3   # rows with less regime weight than this are skipped (speed only)


def _clf(params: dict[str, Any], seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**params, random_state=seed, verbose=-1, n_jobs=4,
                              deterministic=True, force_col_wise=True)


class RegimeExperts:
    """Probability-weighted mixture of per-regime classifiers."""

    def __init__(self, groups: dict[int, list[str]] | None, params: dict[str, Any],
                 seed: int = 7) -> None:
        self.groups = groups
        self.params = params
        self.seed = seed
        self.models_: dict[int, lgb.LGBMClassifier | float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series, probs: pd.DataFrame | None) -> RegimeExperts:
        y = y.astype(int)
        if self.groups is None:
            self.columns_ = {-1: list(X.columns)}
            self.models_ = {-1: _clf(self.params, self.seed).fit(X, y)}
            return self
        self.columns_ = {k: cols for k, cols in self.groups.items()}
        for k, cols in self.columns_.items():
            w = probs[f"regime_p{k}"].to_numpy()
            keep = w >= MIN_WEIGHT
            yk = y[keep]
            if keep.sum() < 50 or yk.nunique() < 2:
                # not enough data for this regime: its weighted base rate
                self.models_[k] = float(np.average(y, weights=np.maximum(w, 0)))
                continue
            self.models_[k] = _clf(self.params, self.seed).fit(X.loc[keep, cols], yk,
                                                               sample_weight=w[keep])
        return self

    def predict_by_regime(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for k, m in self.models_.items():
            if isinstance(m, float):
                out[k] = np.full(len(X), m)
            else:
                out[k] = m.predict_proba(X[self.columns_[k]])[:, 1]
        return pd.DataFrame(out, index=X.index)

    def predict(self, X: pd.DataFrame, probs: pd.DataFrame | None) -> pd.Series:
        by = self.predict_by_regime(X)
        if self.groups is None:
            return by[-1].rename("p_down")
        w = probs[[f"regime_p{k}" for k in by.columns]].to_numpy()
        return pd.Series((by.to_numpy() * w).sum(axis=1) / w.sum(axis=1), index=X.index,
                         name="p_down")

    def importance(self) -> pd.DataFrame:
        """Gain importance per regime model (rows = regime, columns = features)."""
        rows = {}
        for k, m in self.models_.items():
            if not isinstance(m, float):
                rows[k] = pd.Series(m.booster_.feature_importance("gain"),
                                    index=self.columns_[k])
        return pd.DataFrame(rows).T
