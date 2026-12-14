"""Training labels. These look forward and must never be used as features.

Convention (``snapshot_close``): the decision at ``t`` trades at the close of ``t``, so the
forward return for ``t`` runs from the close of ``t`` to the close of ``t + h``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_log_return(close: pd.Series, h: int) -> pd.Series:
    """``log(close_{t+h} / close_t)``; NaN where ``t + h`` is beyond the data."""
    return np.log(close.shift(-h) / close)


def vol_scaled_sign(close: pd.Series, rv: pd.Series, h: int) -> tuple[pd.Series, pd.Series]:
    """Primary label: 1 if the ``h``-day forward return scaled by vol at ``t`` is positive.

    The vol scaling does not change the sign; the scaled return is returned too, as the
    natural regression target and to weight samples.

    Returns:
        ``(label in {0, 1} or NaN, scaled forward return)``.
    """
    fwd = forward_log_return(close, h)
    scaled = fwd / (rv * np.sqrt(h / 252))
    label = (scaled > 0).astype(float).where(scaled.notna())
    return label, scaled


def triple_barrier(close: pd.Series, rv: pd.Series, k: float, timeout: int) -> pd.Series:
    """1 if the upper barrier (``+k`` daily vols) is hit before the lower (``-k``), 0 if the
    lower is hit first; at the time-out, the sign of the return. NaN without full data."""
    daily_vol = rv / np.sqrt(252)
    logp = np.log(close.to_numpy())
    vol = daily_vol.to_numpy()
    n = len(close)
    out = np.full(n, np.nan)
    for i in range(n - timeout):
        if np.isnan(vol[i]) or np.isnan(logp[i]):
            continue
        path = logp[i + 1:i + timeout + 1] - logp[i]
        if np.isnan(path).any():
            continue
        up = np.flatnonzero(path >= k * vol[i])
        dn = np.flatnonzero(path <= -k * vol[i])
        if len(up) and (not len(dn) or up[0] < dn[0]):
            out[i] = 1.0
        elif len(dn):
            out[i] = 0.0
        else:
            out[i] = float(path[-1] > 0)
    return pd.Series(out, index=close.index)


def forward_simple_return(close: pd.Series, h: int) -> pd.Series:
    """``close_{t+h} / close_t - 1``; NaN where ``t + h`` is beyond the data."""
    return close.shift(-h) / close - 1


def forward_min_return(close: pd.Series, h: int) -> pd.Series:
    """Worst close over ``t+1 .. t+h`` relative to ``close_t``; NaN without the full window."""
    fwd = pd.concat([close.shift(-k) for k in range(1, h + 1)], axis=1)
    worst = fwd.min(axis=1, skipna=False)
    return worst / close - 1


def forward_realized_vol(close: pd.Series, h: int) -> pd.Series:
    """Annualised std of the daily log returns over ``t+1 .. t+h``; NaN without full data."""
    r = np.log(close / close.shift(1))
    vol = r.rolling(h, min_periods=h).std() * np.sqrt(252)
    return vol.shift(-h)


def event_label(close: pd.Series, rv: pd.Series, kind: str, h: int, threshold: float = 0.0,
                k: float = 0.0) -> pd.Series:
    """Binary downside labels for cycle 2 (1 = the bad event happened, NaN = unknown).

    - ``fwd_return_below``: ``h``-day simple return below ``threshold``.
    - ``fwd_drawdown_below``: worst close within ``h`` days below ``threshold``.
    - ``fwd_return_below_vol``: ``h``-day log return below ``-k * rv * sqrt(h / 252)``.
    """
    if kind == "fwd_return_below":
        x = forward_simple_return(close, h)
        return (x < threshold).astype(float).where(x.notna())
    if kind == "fwd_drawdown_below":
        x = forward_min_return(close, h)
        return (x < threshold).astype(float).where(x.notna())
    if kind == "fwd_return_below_vol":
        x = forward_log_return(close, h)
        bar = -k * rv * np.sqrt(h / 252)
        return (x < bar).astype(float).where(x.notna() & bar.notna())
    raise ValueError(f"Unknown label {kind!r}")
