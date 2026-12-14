"""Cycle 2 exposure rule: vol-target base x regime multiplier x forecast tilt, with gated
shorts, clipped to [min, max] and traded only when the target moves by the rebalance band.

Inputs per decision date (all known at that date):

- ``base``: ``min(1, vol_target / forecast vol)``.
- ``mult``: probability-weighted regime multiplier (1 where unknown).
- ``s``: percentile of today's P(down) within the fold's validation predictions (NaN = no
  forecast layer).
- ``p_bear``: probability of the bearish regimes; ``p_stress``: of the stress regime.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SHORT_MODES = ("gate", "none", "regime", "forecast")


def regime_multiplier(probs: pd.DataFrame, table: list[float]) -> pd.Series:
    m = probs.to_numpy() @ np.asarray(table, float)
    return pd.Series(m, index=probs.index).fillna(1.0)


def long_tilt(s: pd.Series, full_below: float, zero_at: float) -> pd.Series:
    """1 up to ``full_below``, linear to 0 at ``zero_at``; 1 where ``s`` is unknown."""
    t = ((zero_at - s) / (zero_at - full_below)).clip(0.0, 1.0)
    return t.fillna(1.0)


def exposure_path(base: pd.Series, mult: pd.Series, s: pd.Series, p_bear: pd.Series,
                  p_stress: pd.Series, cfg: dict[str, Any], use_tilt: bool = True,
                  short_mode: str = "gate") -> pd.DataFrame:
    """Sequential exposure path. Returns ``target`` and ``exposure`` (after the band)."""
    if short_mode not in SHORT_MODES:
        raise ValueError(f"Unknown short mode {short_mode!r}")
    t = cfg["tilt"]
    lo, hi = float(cfg["exposure"]["min"]), float(cfg["exposure"]["max"])
    band = float(cfg["exposure"]["rebalance_band"])
    tilt = long_tilt(s, t["long_full_below"], t["long_zero_at"]) if use_tilt else 1.0
    long_t = (base * mult * tilt).to_numpy() if use_tilt else (base * mult).to_numpy()
    b, sv = base.to_numpy(), s.to_numpy()
    pb, ps = p_bear.to_numpy(), p_stress.to_numpy()
    strength = np.clip((sv - t["short_strength_from"]) / t["short_strength_span"], 0, 1)

    n = len(base)
    target, held = np.empty(n), np.empty(n)
    cur, short_on = 0.0, False
    for i in range(n):
        if np.isnan(b[i]):
            target[i] = held[i] = cur
            continue
        if short_mode == "gate":
            enter = sv[i] >= t["short_entry"] and pb[i] >= t["gate_entry_prob"]
            stay = sv[i] >= t["short_exit"] and pb[i] >= t["gate_exit_prob"]
        elif short_mode == "forecast":
            enter, stay = sv[i] >= t["short_entry"], sv[i] >= t["short_exit"]
        elif short_mode == "regime":
            enter = ps[i] >= t["gate_entry_prob"]
            stay = ps[i] >= t["gate_exit_prob"]
        else:
            enter = stay = False
        short_on = bool(stay) if short_on else bool(enter)
        if short_on:
            k = 1.0 if short_mode == "regime" else strength[i]
            tgt = -float(t["short_size"]) * min(1.0, b[i]) * k
        else:
            tgt = long_t[i]
        tgt = float(np.clip(tgt, lo, hi))
        if (np.sign(tgt) != np.sign(cur)) or tgt == 0.0 or abs(tgt - cur) >= band:
            cur = tgt
        target[i], held[i] = tgt, cur
    return pd.DataFrame({"target": target, "exposure": held}, index=base.index)
