"""Phase 3 leakage and correctness tests: HMM filtering, labels, purge, execution timing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.backtest.engine import run_backtest
from regime.backtest.walk_forward import folds, purged_train_mask
from regime.calendar import trading_days
from regime.models.baselines import regime_filter, rule_regime
from regime.models.hmm import RegimeHMM
from regime.models.labels import forward_log_return, triple_barrier, vol_scaled_sign
from regime.models.signal import add_canaries, position_path

pytestmark = pytest.mark.leakage


def regime_data(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Two-regime synthetic inputs: calm (low vol) and stressed (high vol) spells."""
    rng = np.random.default_rng(seed)
    state = np.zeros(n, int)
    for i in range(1, n):
        state[i] = state[i - 1] if rng.random() > 0.02 else 1 - state[i - 1]
    mu = np.array([[0.5, -0.7], [-1.0, 1.4]])[state]
    x = mu + rng.normal(0, 0.4, (n, 2))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(x, index=idx, columns=["regime_spy_dist_ma200", "regime_rv20"])


def test_filtered_probabilities_do_not_change_when_future_is_appended() -> None:
    """Spec: regime probability at t must not change when data after t is appended."""
    X = regime_data()
    m = RegimeHMM(2, n_init=2).fit(X.iloc[:1000])
    full = m.filter(X)
    for cut in (200, 700, 1100, 1400):
        part = m.filter(X.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut])


def test_filter_handles_missing_rows_with_prediction_only() -> None:
    X = regime_data()
    m = RegimeHMM(2, n_init=2).fit(X)
    Xm = X.copy()
    Xm.iloc[500:505] = np.nan
    p = m.filter(Xm)
    assert p.notna().all().all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    pd.testing.assert_frame_equal(p.iloc[:500], m.filter(X).iloc[:500])


def test_states_ordered_by_volatility_input() -> None:
    X = regime_data()
    m = RegimeHMM(2, n_init=2).fit(X)
    rv = m.means_[:, m.columns_.index("regime_rv20")]
    assert rv[0] < rv[1]
    probs = m.filter(X)
    calm_days = X["regime_rv20"] < 0
    assert probs.loc[calm_days, "regime_p0"].mean() > 0.7


def test_bic_and_durations() -> None:
    m = RegimeHMM(2, n_init=2).fit(regime_data())
    assert np.isfinite(m.bic())
    assert (m.expected_durations() > 5).all()


def test_labels_look_forward_from_close_t() -> None:
    close = pd.Series([100.0, 101, 99, 102, 103], index=pd.bdate_range("2020-01-01", periods=5))
    fwd = forward_log_return(close, 2)
    assert fwd.iloc[0] == pytest.approx(np.log(99 / 100))
    assert fwd.iloc[-2:].isna().all()
    rv = pd.Series(0.2, index=close.index)
    lab, _ = vol_scaled_sign(close, rv, 2)
    assert lab.tolist()[:3] == [0.0, 1.0, 1.0] and lab.iloc[-2:].isna().all()


def test_triple_barrier() -> None:
    idx = pd.bdate_range("2020-01-01", periods=8)
    close = pd.Series([100, 100.5, 103, 90, 90, 90, 90, 90.0], index=idx)
    rv = pd.Series(0.02 * np.sqrt(252), index=idx)  # 2% daily vol: barriers at +-2%
    lab = triple_barrier(close, rv, k=1.0, timeout=3)
    assert lab.iloc[0] == 1.0  # +3% reached before the -10% fall
    assert lab.iloc[2] == 0.0
    assert lab.iloc[-3:].isna().all()


def test_purge_removes_overlapping_labels() -> None:
    dates = trading_days("2011-01-01", "2012-06-29")
    test_start = dates[dates >= pd.Timestamp("2012-01-01")][0]
    h = 10
    mask = purged_train_mask(dates, test_start, h, sample_start=dates[0])
    last_train = np.flatnonzero(mask)[-1]
    assert last_train + h < dates.get_loc(test_start)
    assert not mask[dates.get_loc(test_start):].any()


def test_quarterly_folds_cover_contiguously() -> None:
    dates = trading_days("2011-06-01", "2012-12-31")
    f = folds(dates, 3, first_test=pd.Timestamp("2012-01-01"))
    assert len(f) == 4
    assert f[0][0] == pd.Timestamp("2012-01-03")
    for (_, e1), (s2, _) in zip(f[:-1], f[1:], strict=True):
        assert dates.get_loc(s2) == dates.get_loc(e1) + 1


def test_execution_timing_exposure_at_t_earns_t_to_t_plus_1() -> None:
    """Spec: decide on the close of t, fill at the close of t, earn close t -> close t+1."""
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 99.0, 99.0], index=idx)
    cash = pd.Series(0.0, index=idx)
    exposure = pd.Series([0.0, 1.0, 0.0, 0.0], index=idx)  # long only at the close of day 2
    bt = run_backtest(exposure, close, cash, cost_bps=0)
    assert bt["net"].loc[idx[1]] == 0.0                    # the +10% day is not captured
    assert bt["net"].loc[idx[2]] == pytest.approx(-0.10)   # the next day's -10% is
    delayed = run_backtest(exposure, close, cash, cost_bps=0, delay_days=1)
    assert delayed["net"].loc[idx[2]] == 0.0


def test_costs_and_cash() -> None:
    idx = pd.bdate_range("2020-01-01", periods=3)
    close = pd.Series([100.0, 100.0, 100.0], index=idx)
    cash = pd.Series(2.52, index=idx)  # 2.52% a year = 1 bp a day
    bt = run_backtest(pd.Series([1.0, 0.0, 0.0], index=idx), close, cash, cost_bps=3)
    assert bt["cost"].loc[idx[1]] == pytest.approx(3e-4)   # entry at the first close
    assert bt["net"].loc[idx[2]] == pytest.approx(1e-4 - 3e-4)  # cash minus exit cost


def test_position_hysteresis() -> None:
    p = pd.Series([0.50, 0.62, 0.58, 0.54, 0.61, np.nan, 0.40])
    pos = position_path(p, entry=0.60, exit_=0.55)
    assert pos.tolist() == [0, 1, 1, 0, 1, 1, 0]


def test_canaries_are_deterministic_per_date() -> None:
    idx = trading_days("2015-01-01", "2015-03-31")
    X = pd.DataFrame({"a": 1.0}, index=idx)
    a = add_canaries(X, 2, seed=7)
    b = add_canaries(X.iloc[10:], 2, seed=7)
    pd.testing.assert_frame_equal(a.iloc[10:], b)
    assert abs(a["canary_0"].corr(a["canary_1"])) < 0.3


def test_rule_regime_and_filter() -> None:
    f = pd.DataFrame({"spy_dist_ma200": [0.05, 0.05, -0.05, -0.05, np.nan],
                      "vix_vix3m": [0.9, 1.1, 0.9, 1.1, 0.9]})
    assert rule_regime(f).tolist()[:4] == [0.0, 1.0, 2.0, 3.0]
    assert regime_filter(f).tolist() == [1.0, 1.0, 1.0, 0.0, 1.0]
