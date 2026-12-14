"""NYSE trading calendar and decision-time helpers.

All timestamps are stored in UTC. Local (America/New_York) times are converted
here, so daylight saving and half days are handled in one place.
"""

from __future__ import annotations

from datetime import time
from functools import cache

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

NY_TZ = "America/New_York"


@cache
def _nyse() -> mcal.MarketCalendar:
    return mcal.get_calendar("NYSE")


def trading_days(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Return NYSE trading sessions between ``start`` and ``end`` inclusive (tz-naive dates)."""
    sched = _nyse().schedule(start_date=start, end_date=end)
    return pd.DatetimeIndex(sched.index.normalize(), name="date")


def session_schedule(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
    """Return the NYSE schedule with ``market_open``/``market_close`` in UTC.

    Half days (e.g. day after Thanksgiving) have an early ``market_close``.
    """
    return _nyse().schedule(start_date=start, end_date=end)


def is_trading_day(day: str | pd.Timestamp) -> bool:
    """True if ``day`` is an NYSE session."""
    day = pd.Timestamp(day).normalize()
    return len(trading_days(day, day)) == 1


def next_trading_day(day: str | pd.Timestamp, n: int = 1) -> pd.Timestamp:
    """Return the ``n``-th NYSE session strictly after ``day``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    day = pd.Timestamp(day).normalize()
    days = trading_days(day + pd.Timedelta(days=1), day + pd.Timedelta(days=10 + 3 * n))
    return days[n - 1]


def local_to_utc(day: str | pd.Timestamp, local_time: str | time) -> pd.Timestamp:
    """Combine a calendar date and an America/New_York wall-clock time into a UTC timestamp."""
    if isinstance(local_time, str):
        local_time = time.fromisoformat(local_time)
    d = pd.Timestamp(day).normalize()
    ts = pd.Timestamp.combine(d.date(), local_time).tz_localize(NY_TZ)
    return ts.tz_convert("UTC")


def decision_time_utc(day: str | pd.Timestamp, local_time: str = "15:30") -> pd.Timestamp:
    """Decision timestamp (UTC) for an NYSE session.

    On half days the close is 13:00 ET, so the decision moves to 30 minutes
    before the actual close if ``local_time`` would fall after it.

    Raises:
        ValueError: If ``day`` is not an NYSE session.
    """
    d = pd.Timestamp(day).normalize()
    sched = session_schedule(d, d)
    if sched.empty:
        raise ValueError(f"{d.date()} is not an NYSE trading day")
    close_utc: pd.Timestamp = sched["market_close"].iloc[0]
    decision = local_to_utc(d, local_time)
    latest = close_utc - pd.Timedelta(minutes=30)
    return min(decision, latest)


def decision_times(days: pd.DatetimeIndex, local_time: str = "15:30") -> pd.DatetimeIndex:
    """Vectorised :func:`decision_time_utc` for many NYSE sessions."""
    days = pd.DatetimeIndex(days).normalize()
    if len(days) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    sched = session_schedule(days.min(), days.max())
    sched.index = pd.DatetimeIndex(sched.index).normalize()
    missing = days.difference(sched.index)
    if len(missing):
        raise ValueError(f"Not NYSE trading days: {list(missing[:3].date)}")
    close = pd.DatetimeIndex(sched.loc[days, "market_close"]).tz_convert("UTC").as_unit("ns")
    t = time.fromisoformat(local_time)
    local = (days + pd.Timedelta(hours=t.hour, minutes=t.minute)).tz_localize(NY_TZ)
    decision = local.tz_convert("UTC").as_unit("ns")
    latest = close - pd.Timedelta(minutes=30)
    return pd.DatetimeIndex(np.minimum(decision.asi8, latest.asi8)).tz_localize("UTC")


def session_closes(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """NYSE session close (UTC) for each trading day; early on half days."""
    days = pd.DatetimeIndex(days).normalize()
    sched = session_schedule(days.min(), days.max())
    sched.index = pd.DatetimeIndex(sched.index).normalize()
    return pd.DatetimeIndex(sched.loc[days, "market_close"]).tz_convert("UTC").as_unit("ns")
