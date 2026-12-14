"""Availability rules: every observation's available_at, checked against hand-computed times."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.availability import compute_available_at
from regime.config import load_config

pytestmark = pytest.mark.leakage


def utc(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def one(rule: str, obs: str, vintage: str | None = None) -> pd.Timestamp:
    v = [vintage] if vintage else None
    return compute_available_at(rule, [obs], v)[0]


class TestFredDaily:
    def test_friday_obs_available_monday_evening(self) -> None:
        # 18:00 EDT = 22:00 UTC
        assert one("fred_daily", "2024-06-14") == utc("2024-06-17 22:00")

    def test_skips_holiday(self) -> None:
        # 2024-07-04 is a holiday: 07-03 obs -> 07-05
        assert one("fred_daily", "2024-07-03") == utc("2024-07-05 22:00")

    def test_winter_time(self) -> None:
        # 18:00 EST = 23:00 UTC
        assert one("fred_daily", "2024-01-10") == utc("2024-01-11 23:00")


class TestFedH41:
    def test_wednesday_to_thursday(self) -> None:
        assert one("fed_h41", "2024-06-12") == utc("2024-06-13 20:30")

    def test_thanksgiving_rolls_to_friday(self) -> None:
        assert one("fed_h41", "2024-11-27") == utc("2024-11-29 21:30")

    def test_federal_holiday_with_nyse_open_rolls(self) -> None:
        # Veterans Day 2021-11-11 (Thu): NYSE open, Fed closed.
        assert one("fed_h41", "2021-11-10") == utc("2021-11-12 21:30")


class TestCftc:
    def test_tuesday_to_friday(self) -> None:
        assert one("cftc_cot", "2024-06-11") == utc("2024-06-14 19:30")

    def test_holiday_in_week_delays_to_monday(self) -> None:
        # Juneteenth (Wed 2024-06-19) -> release Monday 2024-06-24
        assert one("cftc_cot", "2024-06-18") == utc("2024-06-24 19:30")

    def test_shutdown_override(self) -> None:
        assert one("cftc_cot", "2019-01-08") >= utc("2019-03-08 20:30")

    def test_override_does_not_touch_other_dates(self) -> None:
        assert one("cftc_cot", "2019-04-02") == utc("2019-04-05 19:30")


class TestSessionTimes:
    def test_close_normal_day(self) -> None:
        assert one("etf_close", "2024-07-10") == utc("2024-07-10 20:00")

    def test_close_half_day(self) -> None:
        # Day after Thanksgiving closes 13:00 ET
        assert one("etf_close", "2024-11-29") == utc("2024-11-29 18:00")

    def test_cboe_settles_15_minutes_later(self) -> None:
        assert one("cboe_close", "2024-07-10") == utc("2024-07-10 20:15")

    def test_open(self) -> None:
        assert one("etf_open", "2024-07-10") == utc("2024-07-10 13:30")


class TestNaaim:
    def test_wednesday_survey_thursday_noon(self) -> None:
        assert one("naaim_weekly", "2024-06-12") == utc("2024-06-13 16:00")


class TestVintage:
    def test_uses_vintage_date(self) -> None:
        # Dec 2019 CPI released 2020-01-14; 13:00 EST = 18:00 UTC
        assert one("alfred_release", "2019-12-01", "2020-01-14") == utc("2020-01-14 18:00")

    def test_requires_vintage_dates(self) -> None:
        with pytest.raises(ValueError):
            compute_available_at("alfred_release", ["2019-12-01"])


@pytest.mark.parametrize("rule", [r for r, c in load_config("availability")["rules"].items()
                                  if c["type"] != "vintage"])
def test_never_available_before_observation(rule: str) -> None:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2007-01-01", "2026-06-30")
    obs = pd.DatetimeIndex(rng.choice(days, 300, replace=False)).sort_values()
    avail = compute_available_at(rule, obs)
    lag = avail - obs.tz_localize("UTC")
    assert (lag >= pd.Timedelta(0)).all()
    # never more than 45 days later, outside the configured publication-delay overrides
    in_override = np.zeros(len(obs), dtype=bool)
    for ov in load_config("availability").get("overrides", []):
        if ov["rule"] == rule:
            in_override |= (obs >= pd.Timestamp(ov["obs_start"])) & (
                obs <= pd.Timestamp(ov["obs_end"]))
    assert (lag[~in_override] < pd.Timedelta(days=45)).all()


def test_unknown_rule_raises() -> None:
    with pytest.raises(KeyError):
        compute_available_at("nope", ["2024-01-02"])


def test_christmas_week_2018_cftc_report_is_inside_shutdown_window() -> None:
    # As-of Monday 2018-12-24 (Christmas week); not published until the 2019 catch-up
    assert one("cftc_cot", "2018-12-24") >= utc("2019-03-08 20:30")


def test_2013_shutdown_reports_available_when_backlog_cleared() -> None:
    assert one("cftc_cot", "2013-10-29") == utc("2013-11-08 20:30")
    # the next normal report is not earlier than the delayed ones
    assert one("cftc_cot", "2013-11-05") >= one("cftc_cot", "2013-10-29")
