"""Compute ``available_at`` (UTC) for observations from rules in ``config/availability.yaml``.

Every assumption errs late: a value may look stale, never early. Rule types:

- ``business_day_offset``: the n-th business day after ``obs_date`` at a local time.
- ``session_time``: the NYSE open or close of the observation day, plus an offset
  (handles half days, whose close is 13:00 ET).
- ``weekday_after``: the first given weekday at least ``min_days_after`` days after
  ``obs_date``, rolled to the next business day if that is a holiday. With
  ``holiday_delay``, any holiday between ``obs_date`` and that weekday pushes it one
  business day later (CFTC practice).
- ``vintage``: the ALFRED vintage date (``realtime_start``) at a local time.

``overrides`` then push known delayed periods (e.g. government shutdowns) later.
"""

from __future__ import annotations

from datetime import time
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from regime.calendar import NY_TZ, session_schedule
from regime.config import load_config

_CAL_START = "1990-01-01"
_CAL_END = "2035-12-31"
_WEEKDAYS = {d: i for i, d in enumerate(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])}


@cache
def _schedule() -> pd.DataFrame:
    sched = session_schedule(_CAL_START, _CAL_END).copy()
    sched.index = pd.DatetimeIndex(sched.index).normalize()
    return sched


@cache
def business_days(calendar: str = "nyse") -> pd.DatetimeIndex:
    """Business days for a named calendar (``nyse`` or ``nyse_federal``)."""
    days = _schedule().index
    if calendar == "nyse":
        return days
    if calendar == "nyse_federal":
        fed = USFederalHolidayCalendar().holidays(_CAL_START, _CAL_END)
        return days.difference(fed)
    raise ValueError(f"Unknown calendar {calendar!r}")


def rule_config(rule: str) -> dict[str, Any]:
    """Return the config block for ``rule``."""
    rules = load_config("availability")["rules"]
    if rule not in rules:
        raise KeyError(f"No availability rule {rule!r} in config/availability.yaml")
    return rules[rule]


def _to_dates(values: Any) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    return idx.normalize()


def _local_to_utc(dates: pd.DatetimeIndex, hhmm: str) -> pd.DatetimeIndex:
    t = time.fromisoformat(hhmm)
    local = dates + pd.Timedelta(hours=t.hour, minutes=t.minute)
    return local.tz_localize(NY_TZ, nonexistent="raise", ambiguous="raise").tz_convert("UTC")


def _on_or_after(dates: pd.DatetimeIndex, days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return days[days.searchsorted(dates, side="left")]


def _business_day_offset(dates: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DatetimeIndex:
    days = business_days(cfg.get("calendar", "nyse"))
    n = int(cfg["business_days_after_obs"])
    if n == 0:
        target = _on_or_after(dates, days)
    else:
        target = days[days.searchsorted(dates, side="right") + (n - 1)]
    return _local_to_utc(target, cfg["time_local"])


def _session_time(dates: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DatetimeIndex:
    sched = _schedule()
    col = {"open": "market_open", "close": "market_close"}[cfg["at"]]
    session = _on_or_after(dates, sched.index)
    ts = pd.DatetimeIndex(sched.loc[session, col].to_numpy())
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC") + pd.Timedelta(minutes=int(cfg.get("offset_minutes", 0)))


def _weekday_after(dates: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DatetimeIndex:
    days = business_days(cfg.get("calendar", "nyse"))
    wd = _WEEKDAYS[cfg["weekday"]]
    earliest = dates + pd.Timedelta(days=int(cfg.get("min_days_after", 1)))
    shift = (wd - earliest.day_of_week) % 7
    nominal = earliest + pd.to_timedelta(shift, unit="D")
    target = _on_or_after(nominal, days)
    if cfg.get("holiday_delay", False):
        # Count weekday holidays in (obs_date, nominal]; each pushes one business day.
        out = []
        for obs, nom, tgt in zip(dates, nominal, target, strict=True):
            window = pd.bdate_range(obs + pd.Timedelta(days=1), nom)
            n_hol = int((~window.isin(days)).sum())
            if n_hol:
                tgt = days[days.searchsorted(nom, side="right") + (n_hol - 1)]
            out.append(tgt)
        target = pd.DatetimeIndex(out)
    return _local_to_utc(target, cfg["time_local"])


def _vintage(vintage_dates: pd.DatetimeIndex, cfg: dict[str, Any]) -> pd.DatetimeIndex:
    return _local_to_utc(vintage_dates, cfg["time_local"])


def _apply_overrides(
    rule: str, dates: pd.DatetimeIndex, avail: pd.DatetimeIndex
) -> pd.DatetimeIndex:
    out = pd.Series(avail)
    for ov in load_config("availability").get("overrides", []) or []:
        if ov["rule"] != rule:
            continue
        mask = np.asarray(
            (dates >= pd.Timestamp(ov["obs_start"])) & (dates <= pd.Timestamp(ov["obs_end"])))
        if mask.any():
            floor = _local_to_utc(pd.DatetimeIndex([pd.Timestamp(ov["not_before"])]),
                                  ov["time_local"])[0]
            out[mask] = out[mask].clip(lower=floor)
    return pd.DatetimeIndex(out)


def compute_available_at(
    rule: str, obs_dates: Any, vintage_dates: Any | None = None
) -> pd.DatetimeIndex:
    """Return the UTC availability timestamp for each observation date under ``rule``.

    Args:
        rule: Rule name from ``config/availability.yaml``.
        obs_dates: Observation dates (anything ``pd.to_datetime`` accepts).
        vintage_dates: Required for ``vintage`` rules: the ALFRED ``realtime_start`` dates.

    Returns:
        A tz-aware (UTC) ``DatetimeIndex`` aligned with ``obs_dates``.
    """
    cfg = rule_config(rule)
    dates = _to_dates(obs_dates)
    kind = cfg["type"]
    if kind == "business_day_offset":
        avail = _business_day_offset(dates, cfg)
    elif kind == "session_time":
        avail = _session_time(dates, cfg)
    elif kind == "weekday_after":
        avail = _weekday_after(dates, cfg)
    elif kind == "vintage":
        if vintage_dates is None:
            raise ValueError(f"Rule {rule!r} needs vintage_dates")
        vint = _to_dates(vintage_dates)
        if len(vint) != len(dates):
            raise ValueError("vintage_dates must align with obs_dates")
        avail = _vintage(vint, cfg)
    else:
        raise ValueError(f"Unknown rule type {kind!r} for rule {rule!r}")
    return _apply_overrides(rule, dates, pd.DatetimeIndex(avail))
