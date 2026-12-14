"""FRED (current values, rule-based availability) and ALFRED (all vintages).

Uses the FRED REST API directly so paging is explicit and the API key never
appears in logs or error messages.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from regime.config import get_secret, load_config
from regime.ingest.base import build_observations, cached_fetch, http_get
from regime.store import Store

log = logging.getLogger(__name__)

API = "https://api.stlouisfed.org/fred/series/observations"
PAGE = 100_000
OBS_START = "2000-01-01"  # history needed for 2007+ features with long windows


def fred_series_config() -> dict[str, dict[str, Any]]:
    """Flatten ``sources.yaml`` FRED groups into ``{series_id: cfg}``."""
    out: dict[str, dict[str, Any]] = {}
    for group in load_config("sources")["fred"].values():
        out.update(group)
    return out


def fetch_observations(series_id: str, *, vintages: bool, api_key: str) -> pd.DataFrame:
    """Raw FRED observations. With ``vintages`` every ALFRED value period is returned.

    Returns:
        Columns ``date``, ``value`` (string as served), ``realtime_start``.
    """
    params: dict[str, Any] = {"series_id": series_id, "api_key": api_key, "file_type": "json",
                              "limit": PAGE, "offset": 0, "observation_start": OBS_START}
    if vintages:
        params.update(realtime_start="1776-07-04", realtime_end="9999-12-31")
    rows: list[dict[str, Any]] = []
    while True:
        js = http_get(API, params, redact=(api_key,), timeout=120).json()
        rows.extend(js.get("observations", []))
        params["offset"] += PAGE
        if params["offset"] >= int(js.get("count", 0)):
            break
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df[["date", "value", "realtime_start"]]


def to_observations(raw: pd.DataFrame, series_id: str, rule: str, *, vintages: bool
                    ) -> pd.DataFrame:
    """Convert a raw FRED frame to observation rows. FRED marks missing values '.'."""
    if vintages:
        return build_observations(series_id, raw["date"], raw["value"], rule, "alfred",
                                  vintage_dates=raw["realtime_start"])
    return build_observations(series_id, raw["date"], raw["value"], rule, "fred")


def alfred_first_release_dates(raw_vintages: pd.DataFrame, max_lag_days: int) -> pd.Series:
    """First ALFRED vintage date per observation date, where it is a genuine release date.

    First vintages more than ``max_lag_days`` after the observation date are bulk loads
    and are dropped.
    """
    df = raw_vintages.assign(date=pd.to_datetime(raw_vintages["date"]),
                             realtime_start=pd.to_datetime(raw_vintages["realtime_start"]))
    first = df.groupby("date")["realtime_start"].min()
    return first[(first - first.index) <= pd.Timedelta(days=max_lag_days)]


def floor_with_alfred(obs: pd.DataFrame, first_release: pd.Series, rule: str) -> pd.DataFrame:
    """Raise ``available_at`` to the ALFRED release date (at the rule's local time) if later."""
    from regime.availability import _local_to_utc, rule_config

    hhmm = rule_config(rule)["time_local"]
    alfred_at = pd.Series(_local_to_utc(pd.DatetimeIndex(first_release.to_numpy()), hhmm),
                          index=first_release.index)
    floor = obs["obs_date"].map(alfred_at)
    out = obs.copy()
    later = floor.notna() & (floor > out["available_at"])
    out.loc[later, "available_at"] = floor[later]
    out.loc[later, "vintage_date"] = pd.DatetimeIndex(first_release.reindex(
        out.loc[later, "obs_date"]).to_numpy())
    return out


def ingest(store: Store, refresh: bool = True) -> dict[str, int]:
    """Ingest every configured FRED/ALFRED series. Returns rows written per series."""
    api_key = get_secret("FRED_API_KEY")
    src = load_config("sources")
    floored = set(src.get("alfred_floor_series", []))
    written: dict[str, int] = {}
    for sid, cfg in fred_series_config().items():
        vint = cfg["rule"] == "alfred_release"
        raw, cached = cached_fetch("alfred" if vint else "fred", sid,
                                   lambda s=sid, v=vint: fetch_observations(
                                       s, vintages=v, api_key=api_key), refresh)
        obs = to_observations(raw, sid, cfg["rule"], vintages=vint)
        if sid in floored:
            vraw, _ = cached_fetch("alfred_check", sid, lambda s=sid: fetch_observations(
                s, vintages=True, api_key=api_key), refresh)
            first = alfred_first_release_dates(vraw, int(src["alfred_floor_max_lag_days"]))
            before = obs["available_at"].copy()
            obs = floor_with_alfred(obs, first, cfg["rule"])
            log.info("%s: %d rows moved later to the ALFRED release date", sid,
                     int((obs["available_at"] != before).sum()))
        written[sid] = store.write("alfred" if vint else "fred", obs)
        log.info("%s: %d rows%s", sid, written[sid], " (cache)" if cached else "")
    return written
