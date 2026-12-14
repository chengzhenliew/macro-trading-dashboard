"""Volatility forecast for the vol-target base layer (cycle 2).

HAR (Corsi 2009): log future 20-day realised vol regressed on log realised vol over 1, 5 and
22 days and log VIX. All inputs are known at the decision time; the target looks forward and
is only used for fitting inside the training window.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FLOOR = 0.02  # annualised vol floor so logs stay finite


def har_inputs(close: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """log rv1 (|r| annualised), rv5, rv22 and log VIX, all ending at ``t``."""
    r = np.log(close / close.shift(1))
    out = pd.DataFrame({
        "rv1": r.abs() * np.sqrt(252),
        "rv5": r.rolling(5, min_periods=5).std() * np.sqrt(252),
        "rv22": r.rolling(22, min_periods=22).std() * np.sqrt(252),
        "vix": vix / 100,
    })
    return np.log(out.clip(lower=FLOOR))


class VolForecaster:
    """Fit on (X, log target vol); predict annualised vol."""

    def __init__(self, kind: str = "har", params: dict | None = None, seed: int = 7) -> None:
        self.kind = kind
        self.params = params or {}
        self.seed = seed
        self.resid_var_ = 0.0

    def fit(self, X: pd.DataFrame, y_vol: pd.Series) -> VolForecaster:
        y = np.log(y_vol.clip(lower=FLOOR))
        ok = X.notna().all(axis=1) & y.notna() if self.kind == "har" else y.notna()
        Xf, yf = X[ok], y[ok]
        if self.kind == "har":
            self.model_ = LinearRegression().fit(Xf, yf)
        elif self.kind == "lgbm":
            p = {k: v for k, v in self.params.items() if k != "min_child_weight"}
            self.model_ = lgb.LGBMRegressor(**p, random_state=self.seed, verbose=-1, n_jobs=4,
                                            deterministic=True, force_col_wise=True).fit(Xf, yf)
        else:
            raise ValueError(f"Unknown vol model {self.kind!r}")
        self.columns_ = list(X.columns)
        self.resid_var_ = float(np.var(yf - self.model_.predict(Xf)))
        return self

    def predict_log(self, X: pd.DataFrame) -> pd.Series:
        X = X[self.columns_]
        out = pd.Series(np.nan, index=X.index)
        ok = X.notna().all(axis=1) if self.kind == "har" else pd.Series(True, index=X.index)
        if ok.any():
            out[ok] = self.model_.predict(X[ok])
        return out

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Annualised vol forecast (log-normal mean correction)."""
        return np.exp(self.predict_log(X) + self.resid_var_ / 2)
