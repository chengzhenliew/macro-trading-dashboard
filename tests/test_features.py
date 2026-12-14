"""Feature library: truncation (look-ahead) tests on synthetic data, and unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.calendar import trading_days
from regime.config import load_config
from regime.features import transforms as tf
from regime.features.inputs import FeatureInputs, Panels, max_read_time
from regime.features.library import (
    REGIME_BASE,
    SPECS,
    _days_to_month_end,
    _days_to_next,
    _opex_week,
    all_specs,
    build_features,
)
from regime.ingest.base import build_observations
from tests.helpers.synthetic import END, START, synthetic_inputs

pytestmark = pytest.mark.leakage


@pytest.fixture(scope="module")
def inputs() -> FeatureInputs:
    return synthetic_inputs()


@pytest.fixture(scope="module")
def dates() -> pd.DatetimeIndex:
    return trading_days(START, END)


@pytest.fixture(scope="module")
def full(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return build_features(inputs, dates)


def assert_rows_identical(a: pd.Series, b: pd.Series, t: pd.Timestamp) -> None:
    diff = [c for c in a.index if not (
        (pd.isna(a[c]) and pd.isna(b[c])) or (a[c] == b[c]))]
    assert not diff, f"{t.date()}: features differ after truncation: " + ", ".join(
        f"{c} full={a[c]!r} truncated={b[c]!r}" for c in diff[:5])


def test_truncation_synthetic(inputs: FeatureInputs, dates: pd.DatetimeIndex,
                              full: pd.DataFrame) -> None:
    """Master look-ahead test (CI version): features at t from data cut at t == full build."""
    rng = np.random.default_rng(1)
    for t in pd.DatetimeIndex(rng.choice(dates[300:], 30, replace=False)):
        cut = inputs.truncated(max_read_time(t))
        trunc = build_features(cut, dates[dates <= t])
        assert_rows_identical(full.loc[t], trunc.loc[t], t)


def test_features_are_populated(full: pd.DataFrame) -> None:
    late = full.loc["2011-06-01":]
    empty = [c for c in late.columns if late[c].isna().all()]
    assert not empty, f"features never populated on synthetic data: {empty}"


def test_columns_match_specs(full: pd.DataFrame) -> None:
    assert list(full.columns) == [s.name for s in all_specs()]
    assert len({s.name for s in SPECS}) == len(SPECS)


def test_regime_inputs_match_config() -> None:
    assert list(REGIME_BASE) == load_config("model")["regime"]["features"]


def test_feature_count_in_spec_range() -> None:
    signal = [s for s in all_specs() if s.used_by in ("both", "signal")]
    assert 40 <= len(signal) <= 70


@pytest.mark.parametrize("fn", [
    lambda x: tf.log_ret(x, 20), lambda x: tf.dist_ma(x, 50), lambda x: tf.drawdown(x, 60),
    lambda x: tf.realized_vol(x, 20), lambda x: tf.zscore(x, 60), lambda x: tf.smooth(x, 5),
    lambda x: tf.ratio_trend(x, x.shift(3).bfill() * 0 + 100, 20),
])
def test_transforms_ignore_future_values(fn: object) -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))))
    y = x.copy()
    y.iloc[300:] *= 3.0  # change only the future
    a, b = fn(x), fn(y)  # type: ignore[operator]
    pd.testing.assert_series_equal(a.iloc[:300], b.iloc[:300])


def test_zscore_needs_most_of_window() -> None:
    x = pd.Series(np.arange(100, dtype=float))
    z = tf.zscore(x, 50)
    assert z.iloc[:39].isna().all() and z.iloc[39:].notna().all()


def test_days_to_next_counts_trading_days_and_skips_same_day() -> None:
    dates = pd.DatetimeIndex(["2024-01-08", "2024-01-11", "2024-01-12"])
    ev = pd.DatetimeIndex(["2024-01-11", "2024-02-13"])  # CPI dates
    out = _days_to_next(dates, ev)
    assert out.iloc[0] == 3  # Mon -> Thu
    # On release day the 08:30 release is already out: count to the next one
    assert out.iloc[1] == _days_to_next(pd.DatetimeIndex(["2024-01-12"]), ev).iloc[0] + 1
    assert np.isnan(_days_to_next(pd.DatetimeIndex(["2024-03-01"]), ev).iloc[0])


def test_opex_week_and_month_end() -> None:
    d = pd.DatetimeIndex(["2024-06-17", "2024-06-21", "2024-06-24", "2024-06-28"])
    assert _opex_week(d).tolist() == [1.0, 1.0, 0.0, 0.0]  # 3rd Friday = 2024-06-21
    assert _days_to_month_end(d).tolist() == [8.0, 5.0, 4.0, 0.0]  # Juneteenth closed


def _one_series_inputs(sid: str, dates: list[str], vals: list[float], rule: str,
                       source: str) -> FeatureInputs:
    return FeatureInputs(build_observations(sid, dates, vals, rule, source))


def test_close_proxy_vs_decision_price_read() -> None:
    inp = _one_series_inputs("SPY:adj_close", ["2024-07-09", "2024-07-10"], [1.0, 2.0],
                             "etf_close", "prices")
    d = pd.DatetimeIndex(["2024-07-10"])
    assert Panels(inp, d, "close_proxy").get("SPY:adj_close").iloc[0] == 2.0
    # live mode at 15:30: today's 16:00 close does not exist yet
    assert Panels(inp, d, "decision").get("SPY:adj_close").iloc[0] == 1.0


def test_stale_weekly_value_becomes_missing() -> None:
    inp = _one_series_inputs("WALCL", ["2024-05-01"], [1.0], "fed_h41", "fred")
    d = trading_days("2024-05-02", "2024-06-10")
    s = Panels(inp, d).get("WALCL")
    assert pd.isna(s.loc["2024-05-02"])  # Thursday 16:30 release is after the 15:30 decision
    assert s.loc["2024-05-03"] == 1.0
    assert s.loc["2024-05-20"] == 1.0
    assert pd.isna(s.loc["2024-05-23"])  # 22 days after obs: older than 21


def test_rrp_zero_before_launch(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> None:
    """Before 2013-09-23 RRP counts as 0, so net liquidity ignores RRP rows."""
    obs = inputs.obs.copy()
    obs.loc[obs["series_id"] == "RRPONTSYD", "value"] *= 1000
    a = build_features(inputs, dates)["net_liq_chg4w"]
    b = build_features(FeatureInputs(obs, inputs.events), dates)["net_liq_chg4w"]
    pd.testing.assert_series_equal(a, b)


def test_macro_uses_first_release(full: pd.DataFrame, inputs: FeatureInputs) -> None:
    # synthetic revisions multiply every value by 1.001; m/m on first releases ignores them
    cpi = inputs.obs[inputs.obs["series_id"] == "CPIAUCSL"].sort_values("obs_date")
    assert cpi["obs_date"].is_unique
    first_release_changes = np.log(cpi["value"] / cpi["value"].shift()).dropna().to_numpy()
    seen = full["cpi_mom"].dropna().unique()
    assert len(seen) > 20
    assert all(np.isclose(first_release_changes, v, rtol=0, atol=1e-15).any() for v in seen)
