"""Causal transforms. Every function at row ``t`` uses rows ``<= t`` only.

No centred windows, no full-sample statistics, no backward fills, no interpolation.
Rolling windows use ``min_periods == window`` unless stated, so a value exists only
once a full window of history does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_ret(x: pd.Series, n: int) -> pd.Series:
    """``log(x_t / x_{t-n})``."""
    return np.log(x / x.shift(n))


def dist_ma(x: pd.Series, n: int) -> pd.Series:
    """Distance from the trailing ``n``-row mean: ``x / MA_n - 1``."""
    return x / x.rolling(n, min_periods=n).mean() - 1


def drawdown(x: pd.Series, n: int) -> pd.Series:
    """Drawdown from the trailing ``n``-row high: ``x / max_n - 1``."""
    return x / x.rolling(n, min_periods=n).max() - 1


def realized_vol(x: pd.Series, n: int, periods_per_year: int = 252) -> pd.Series:
    """Annualised standard deviation of daily log returns over ``n`` rows."""
    r = np.log(x / x.shift(1))
    return r.rolling(n, min_periods=n).std() * np.sqrt(periods_per_year)


def zscore(x: pd.Series, n: int, min_periods: int | None = None) -> pd.Series:
    """Rolling z-score over the trailing ``n`` rows (including ``t``).

    By default 80% of the window must be present, so a few stale (missing) days do not
    blank out a whole window. Missing values are skipped, never filled.
    """
    mp = int(np.ceil(0.8 * n)) if min_periods is None else min_periods
    roll = x.rolling(n, min_periods=mp)
    sd = roll.std()
    return (x - roll.mean()) / sd.where(sd > 0)


def smooth(x: pd.Series, n: int) -> pd.Series:
    """Trailing ``n``-row mean."""
    return x.rolling(n, min_periods=n).mean()


def ratio_trend(a: pd.Series, b: pd.Series, n: int) -> pd.Series:
    """Change over ``n`` rows of ``log(a / b)``: relative performance of a vs b."""
    return log_ret(a / b, n)
