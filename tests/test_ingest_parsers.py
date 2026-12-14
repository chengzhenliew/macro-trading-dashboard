"""Ingestion converters, run on small canned raw frames (no network)."""

from __future__ import annotations

import pandas as pd
import pytest

from regime.ingest import cftc, fred, naaim, prices


def test_fred_rule_based_drops_missing_and_applies_rule() -> None:
    raw = pd.DataFrame({"date": ["2024-06-13", "2024-06-14", "2024-06-17"],
                        "value": ["4.2", ".", "4.3"], "realtime_start": "2026-12-13"})
    obs = fred.to_observations(raw, "DGS10", "fred_daily", vintages=False)
    assert obs["value"].to_list() == [4.2, 4.3]
    assert obs["available_at"].iloc[0] == pd.Timestamp("2024-06-14 22:00", tz="UTC")
    assert (obs["source"] == "fred").all()


def test_fred_vintages_keep_every_vintage() -> None:
    raw = pd.DataFrame({"date": ["2019-12-01", "2019-12-01"], "value": ["258.5", "258.6"],
                        "realtime_start": ["2020-01-14", "2020-02-13"]})
    obs = fred.to_observations(raw, "CPIAUCSL", "alfred_release", vintages=True)
    assert len(obs) == 2
    assert obs["vintage_date"].to_list() == [pd.Timestamp("2020-01-14"),
                                             pd.Timestamp("2020-02-13")]
    assert (obs["source"] == "alfred").all()


def test_prices_drop_partial_bar_and_split_fields() -> None:
    idx = pd.DatetimeIndex(["2024-07-09", "2024-07-10"], name="date")
    raw = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0],
                        "Close": [1.0, 2.0], "Adj Close": [0.9, 1.9], "Volume": [10, 20]},
                       index=idx)
    now = pd.Timestamp("2024-07-10 19:30", tz="UTC")  # 15:30 ET, session still open
    obs = prices.to_observations(raw, "SPY", "etf_close", "etf_open", now=now)
    assert obs["obs_date"].max() == pd.Timestamp("2024-07-09")
    assert set(obs["series_id"]) == {"SPY:open", "SPY:high", "SPY:low", "SPY:close",
                                     "SPY:adj_close", "SPY:volume"}
    op = obs[obs["series_id"] == "SPY:open"]["available_at"].iloc[0]
    assert op == pd.Timestamp("2024-07-09 13:30", tz="UTC")


def test_prices_index_has_no_volume_or_adj() -> None:
    idx = pd.DatetimeIndex(["2024-07-09"], name="date")
    raw = pd.DataFrame({"Open": [12.0], "High": [13.0], "Low": [11.0], "Close": [12.5],
                        "Adj Close": [12.5], "Volume": [0]}, index=idx)
    obs = prices.to_observations(raw, "^VIX", "cboe_close", "etf_open",
                                 now=pd.Timestamp("2025-01-01", tz="UTC"))
    assert set(obs["series_id"]) == {"^VIX:open", "^VIX:high", "^VIX:low", "^VIX:close"}
    close = obs[obs["series_id"] == "^VIX:close"]["available_at"].iloc[0]
    assert close == pd.Timestamp("2024-07-09 20:15", tz="UTC")


def test_cftc_fields_and_release_day() -> None:
    raw = pd.DataFrame({"report_date_as_yyyy_mm_dd": ["2024-06-11T00:00:00.000"],
                        "lev_money_positions_long": ["100"], "lev_money_positions_short": ["50"],
                        "asset_mgr_positions_long": ["300"], "asset_mgr_positions_short": ["20"],
                        "open_interest_all": ["2000"]})
    obs = cftc.to_observations(raw, "cftc_cot")
    assert len(obs) == 5
    assert (obs["available_at"] == pd.Timestamp("2024-06-14 19:30", tz="UTC")).all()
    assert obs.set_index("series_id").loc["CFTC_ES:lev_long", "value"] == 100.0


def test_naaim_columns() -> None:
    raw = pd.DataFrame({"Date": pd.to_datetime(["2024-06-12", "2024-06-05"]),
                        "Mean/Average": [80.0, 70.0], "Most Bearish Response": [-100, -50],
                        "Quart1 (25% at/below)": [50, 40], "Quart2 (median)": [90, 80],
                        "Quart3 (25% at/above)": [100, 100], "Most Bullish Response": [200, 150],
                        "Standard Deviation": [40, 35], "NAAIM Number": [80.0, 70.0],
                        "S&P 500": [5400, 5350]})
    obs = naaim.to_observations(raw, "naaim_weekly")
    assert set(obs["series_id"]) == {f"NAAIM:{s}" for s in naaim.COLUMNS.values()}
    num = obs[obs["series_id"] == "NAAIM:number"].sort_values("obs_date")
    assert num["value"].to_list() == [70.0, 80.0]
    assert "S&P 500" not in " ".join(obs["series_id"])


@pytest.mark.parametrize("module", [fred, prices, cftc, naaim])
def test_every_module_has_ingest(module: object) -> None:
    assert callable(module.ingest)


def test_bad_tick_spike_and_reversal_is_dropped() -> None:
    idx = pd.bdate_range("2014-12-01", periods=6, name="date")
    close = [20.0, 20.2, 12.0, 20.3, 20.1, 15.0]  # day 3 spike-reverse; day 6 a genuine drop
    raw = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                        "Adj Close": close, "Volume": [1] * 6}, index=idx)
    bad = prices.find_bad_ticks(raw["Close"], threshold=0.25, reversal_tolerance=0.5)
    assert list(bad) == [idx[2]]
    obs = prices.to_observations(raw, "CPER", "etf_close", "etf_open",
                                 now=pd.Timestamp("2030-01-01", tz="UTC"),
                                 bad_tick={"threshold": 0.25, "reversal_tolerance": 0.5})
    closes = obs[obs["series_id"] == "CPER:close"].set_index("obs_date")["value"]
    assert idx[2] not in closes.index and closes.loc[idx[5]] == 15.0


def test_floor_with_alfred_only_moves_later() -> None:
    raw = pd.DataFrame({"date": ["2020-12-23", "2021-01-06"], "value": ["1", "2"],
                        "realtime_start": "2026-12-13"})
    obs = fred.to_observations(raw, "WALCL", "fed_h41", vintages=False)
    vint = pd.DataFrame({"date": ["2020-12-23", "2021-01-06", "2021-01-06"],
                         "realtime_start": ["2020-12-28", "2021-01-07", "2021-01-14"],
                         "value": ["1", "2", "2.1"]})
    first = fred.alfred_first_release_dates(vint, max_lag_days=30)
    out = fred.floor_with_alfred(obs, first, "fed_h41").set_index("obs_date")["available_at"]
    # Christmas week: rule says Thu 2020-12-24, FRED posted Mon 12-28 -> moved later
    assert out.loc["2020-12-23"] == pd.Timestamp("2020-12-28 21:30", tz="UTC")
    # Normal week: rule (Thu 2021-01-07) equals ALFRED -> unchanged
    assert out.loc["2021-01-06"] == pd.Timestamp("2021-01-07 21:30", tz="UTC")
