"""NYSE calendar, UTC conversion and half-day handling."""

from __future__ import annotations

import pandas as pd
import pytest

from regime.calendar import (
    decision_time_utc,
    is_trading_day,
    local_to_utc,
    next_trading_day,
    trading_days,
)


def test_holidays_and_weekends_are_not_trading_days() -> None:
    assert not is_trading_day("2024-12-25")  # Christmas
    assert not is_trading_day("2024-07-04")  # Independence Day
    assert not is_trading_day("2024-06-15")  # Saturday
    assert is_trading_day("2024-06-14")


def test_next_trading_day_skips_weekend_and_holiday() -> None:
    assert next_trading_day("2024-06-14") == pd.Timestamp("2024-06-17")
    assert next_trading_day("2024-12-24") == pd.Timestamp("2024-12-26")
    assert next_trading_day("2024-06-14", n=2) == pd.Timestamp("2024-06-18")


def test_trading_days_count_in_a_year() -> None:
    assert len(trading_days("2023-01-01", "2023-12-31")) == 250


def test_local_to_utc_handles_dst() -> None:
    # EST (UTC-5) in winter, EDT (UTC-4) in summer
    assert local_to_utc("2024-01-10", "15:30") == pd.Timestamp("2024-01-10 20:30", tz="UTC")
    assert local_to_utc("2024-07-10", "15:30") == pd.Timestamp("2024-07-10 19:30", tz="UTC")


def test_decision_time_on_normal_day() -> None:
    assert decision_time_utc("2024-07-10") == pd.Timestamp("2024-07-10 19:30", tz="UTC")


def test_decision_time_moves_earlier_on_half_day() -> None:
    # Day after Thanksgiving 2024: close 13:00 ET (18:00 UTC), decision 12:30 ET.
    assert decision_time_utc("2024-11-29") == pd.Timestamp("2024-11-29 17:30", tz="UTC")


def test_decision_time_rejects_holiday() -> None:
    with pytest.raises(ValueError):
        decision_time_utc("2024-12-25")
