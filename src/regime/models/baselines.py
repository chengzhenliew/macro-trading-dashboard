"""Rule-based regime and the four baseline strategies (positions decided at close t)."""

from __future__ import annotations

import numpy as np
import pandas as pd

RULE_STATES = ("above_ma_contango", "above_ma_inverted", "below_ma_contango",
               "below_ma_inverted")


def rule_regime(features: pd.DataFrame) -> pd.Series:
    """2x2 regime: SPY above/below its 200-day MA x VIX/VIX3M below/at-or-above 1.

    0 = above MA & contango (calm bull) ... 3 = below MA & inverted (stress). NaN if unknown.
    """
    below = features["spy_dist_ma200"] < 0
    inverted = features["vix_vix3m"] >= 1
    code = 2 * below.astype(float) + inverted.astype(float)
    known = features["spy_dist_ma200"].notna() & features["vix_vix3m"].notna()
    return code.where(known)


def rule_regime_onehot(features: pd.DataFrame) -> pd.DataFrame:
    code = rule_regime(features)
    out = pd.DataFrame({f"rule_{name}": (code == i).astype(float).where(code.notna())
                        for i, name in enumerate(RULE_STATES)}, index=features.index)
    return out


def buy_and_hold(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index, name="buy_hold")


def vol_targeted(rv: pd.Series, target: float, cap: float = 1.0) -> pd.Series:
    """Exposure ``min(cap, target / rv_t)``; fully invested while ``rv`` is unknown."""
    return (target / rv).clip(upper=cap).fillna(1.0).rename("vol_target")


def ma200_trend(features: pd.DataFrame) -> pd.Series:
    """Long when SPY is above its 200-day MA."""
    d = features["spy_dist_ma200"]
    return (d > 0).astype(float).where(d.notna(), 1.0).rename("ma200")


def regime_filter(features: pd.DataFrame) -> pd.Series:
    """2x2 regime filter alone: flat only in the stress cell (below MA and inverted)."""
    code = rule_regime(features)
    return pd.Series(np.where(code == 3, 0.0, 1.0), index=features.index, name="regime_filter")
