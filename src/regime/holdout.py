"""Holdout lock.

The final holdout period (``config/holdout.yaml``) must not be read before
Phase 4. Every data read path calls :func:`guard` (or :func:`clip_to_research`)
with the latest date it will touch. Unlocking requires the environment variable
``REGIME_PHASE`` to be at least ``unlock_phase``. It is never a default.

After the one-time Phase 4 run, the marker file ``consumed_marker`` exists: the holdout has
been used, so live code may read current data. The holdout check refuses to run twice.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from regime.config import PROJECT_ROOT, load_config


class HoldoutLockedError(RuntimeError):
    """Raised when code tries to read holdout data before Phase 4."""


def holdout_start() -> pd.Timestamp:
    """First date of the locked holdout period."""
    return pd.Timestamp(load_config("holdout")["start"])


def current_phase() -> int:
    """Build phase from ``REGIME_PHASE`` (default 0)."""
    raw = os.environ.get("REGIME_PHASE", "0")
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"REGIME_PHASE must be an integer, got {raw!r}") from exc


def consumed_marker() -> Path:
    """File whose existence records that the one-time holdout run has happened."""
    return PROJECT_ROOT / load_config("holdout")["consumed_marker"]


def holdout_consumed() -> bool:
    return consumed_marker().exists()


def is_unlocked() -> bool:
    """True when the phase is at or past the unlock phase, or the holdout was consumed."""
    return (current_phase() >= int(load_config("holdout")["unlock_phase"])
            or holdout_consumed())


def guard(latest_date: str | pd.Timestamp | None) -> None:
    """Raise if ``latest_date`` falls in the holdout and the holdout is locked.

    Args:
        latest_date: The latest observation or decision date a read will touch.
            Tz-aware timestamps are compared on their UTC date.

    Raises:
        HoldoutLockedError: If the read would touch the holdout before Phase 4.
    """
    if latest_date is None:
        return
    ts = pd.Timestamp(latest_date)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    if ts.normalize() >= holdout_start() and not is_unlocked():
        raise HoldoutLockedError(
            f"Attempted to read {ts.date()} which is inside the locked holdout "
            f"(starts {holdout_start().date()}). The holdout is read once, in Phase 4."
        )


def clip_to_research(df: pd.DataFrame, date_col: str | None = None) -> pd.DataFrame:
    """Drop holdout rows from ``df`` unless unlocked.

    Use this where a source naturally returns data up to today (e.g. a FRED
    pull) so that the stored research view never contains holdout rows.

    Args:
        df: Frame indexed by date, or with a date column ``date_col``.
        date_col: Column to filter on; uses the index if ``None``.
    """
    if is_unlocked():
        return df
    dates = pd.to_datetime(df.index if date_col is None else df[date_col])
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_convert("UTC").tz_localize(None)
    mask = dates < holdout_start()
    return df.loc[mask]
