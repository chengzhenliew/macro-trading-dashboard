"""Synthetic point-in-time inputs covering every series the feature library needs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from regime.calendar import trading_days
from regime.features.inputs import FeatureInputs
from regime.features.library import ETFS
from regime.ingest.base import build_observations

START, END = "2009-01-01", "2012-12-31"


def _walk(rng: np.random.Generator, n: int, start: float, vol: float) -> np.ndarray:
    return start * np.exp(np.cumsum(rng.normal(0, vol, n)))


def synthetic_inputs(seed: int = 0, start: str = START, end: str = END) -> FeatureInputs:
    rng = np.random.default_rng(seed)
    days = trading_days(start, end)
    n = len(days)
    frames = []

    def add(sid: str, dates: pd.DatetimeIndex, vals: np.ndarray, rule: str, source: str,
            vint: pd.DatetimeIndex | None = None) -> None:
        frames.append(build_observations(sid, dates, vals, rule, source, vint))

    for t in ETFS:
        add(f"{t}:adj_close", days, _walk(rng, n, 100, 0.01), "etf_close", "prices")
    for t, lvl in (("^VIX", 20), ("^VIX3M", 22), ("^VVIX", 90), ("^SKEW", 120)):
        add(f"{t}:close", days, _walk(rng, n, lvl, 0.04), "cboe_close", "prices")
    for sid, lvl in (("DGS3MO", 0.5), ("DGS1", 0.8), ("DGS2", 1.0), ("DGS10", 3.0), ("DGS30", 4.0),
                     ("DFII10", 1.0), ("T10YIE", 2.0), ("RRPONTSYD", 100.0)):
        vals = lvl + np.cumsum(rng.normal(0, 0.03, n))
        keep = rng.random(n) > 0.02  # a few missing days
        add(sid, days[keep], vals[keep], "fred_daily", "fred")
    wed = pd.date_range(start, end, freq="W-WED")
    add("WALCL", wed, _walk(rng, len(wed), 2e6, 0.01), "fed_h41", "fred")
    add("WTREGEN", wed, _walk(rng, len(wed), 1e5, 0.05), "fed_h41", "fred")
    months = pd.date_range("2008-01-01", end, freq="MS")
    for sid, lvl, vol in (("CPIAUCSL", 220, 0.003), ("PCEPILFE", 105, 0.002),
                          ("PAYEMS", 130000, 0.001), ("UNRATE", 6.0, 0.02),
                          ("M2SL", 8000, 0.005)):
        vals = _walk(rng, len(months), lvl, vol)
        first = months + pd.DateOffset(months=1) + pd.Timedelta(days=12)
        first = first + pd.to_timedelta((7 - first.day_of_week) % 7 * (first.day_of_week >= 5),
                                        unit="D")
        add(sid, months, vals, "alfred_release", "alfred", first)
        add(sid, months, vals * 1.001, "alfred_release", "alfred",
            first + pd.Timedelta(days=30))  # a later revision that must be ignored
    sat = pd.date_range(start, end, freq="W-SAT")
    add("ICSA", sat, _walk(rng, len(sat), 4e5, 0.03), "alfred_release", "alfred",
        sat + pd.Timedelta(days=5))
    tue = pd.date_range(start, end, freq="W-TUE")
    for f, lvl in (("lev_long", 4e5), ("lev_short", 6e5), ("am_long", 1e6),
                   ("am_short", 3e5), ("oi", 3e6)):
        add(f"CFTC_ES:{f}", tue, _walk(rng, len(tue), lvl, 0.03), "cftc_cot", "cftc")
    add("NAAIM:number", wed, 60 + np.cumsum(rng.normal(0, 3, len(wed))), "naaim_weekly",
        "naaim")
    obs = pd.concat(frames, ignore_index=True)
    first_rel = obs.sort_values("available_at").drop_duplicates(["series_id", "obs_date"])

    def rel(sid: str) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(first_rel[first_rel["series_id"] == sid]["vintage_date"]))

    events = {"cpi": rel("CPIAUCSL"), "payrolls": rel("PAYEMS"),
              "fomc": pd.DatetimeIndex(["2010-01-27", "2010-03-16", "2010-04-28",
                                        "2011-01-26", "2011-03-15", "2012-01-25"])}
    return FeatureInputs(first_rel.reset_index(drop=True), events)
