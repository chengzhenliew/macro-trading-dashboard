"""Cycle 2 building blocks: labels look forward only by h, exposure rule, borrow costs,
regime experts respect their feature groups."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.backtest.engine import run_backtest
from regime.backtest.overfitting import paired_sharpe_bootstrap
from regime.config import load_config
from regime.models.downside import RegimeExperts
from regime.models.exposure import exposure_path, long_tilt, regime_multiplier
from regime.models.labels import event_label, forward_min_return, forward_realized_vol
from regime.models.volatility import VolForecaster, har_inputs

IDX = pd.bdate_range("2020-01-01", periods=300)


def _close(seed: int = 0) -> pd.Series:
    r = np.random.default_rng(seed).normal(0.0003, 0.01, len(IDX))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=IDX)


@pytest.mark.leakage
@pytest.mark.parametrize("kind", ["fwd_return_below", "fwd_drawdown_below",
                                  "fwd_return_below_vol"])
def test_event_labels_use_only_t_to_t_plus_h(kind: str) -> None:
    close, rv = _close(), pd.Series(0.15, index=IDX)
    h, t = 20, 100
    base = event_label(close, rv, kind, h, -0.02, 0.5)
    assert base.iloc[-h:].isna().all() and base.iloc[:-h].notna().all()
    later = close.copy()
    later.iloc[t + h + 1:] *= 0.5          # beyond the window: no effect on label at t
    assert event_label(later, rv, kind, h, -0.02, 0.5).iloc[t] == base.iloc[t]


@pytest.mark.leakage
def test_forward_vol_and_min_use_only_window() -> None:
    close, h, t = _close(1), 20, 50
    v, m = forward_realized_vol(close, h), forward_min_return(close, h)
    later = close.copy()
    later.iloc[t + h + 1:] *= 2
    assert forward_realized_vol(later, h).iloc[t] == pytest.approx(v.iloc[t])
    assert forward_min_return(later, h).iloc[t] == pytest.approx(m.iloc[t])
    assert m.iloc[t] == pytest.approx(close.iloc[t + 1:t + h + 1].min() / close.iloc[t] - 1)


@pytest.mark.leakage
def test_har_inputs_are_backward_looking() -> None:
    close = _close(2)
    vix = pd.Series(20.0, index=IDX)
    a = har_inputs(close, vix)
    later = close.copy()
    later.iloc[200:] *= 3
    pd.testing.assert_frame_equal(har_inputs(later, vix).iloc[:200], a.iloc[:200])


def test_vol_forecaster_fits_and_predicts_positive() -> None:
    close = _close(3)
    X = har_inputs(close, pd.Series(18.0, index=IDX) + np.arange(len(IDX)) * 0.01)
    y = forward_realized_vol(close, 20)
    m = VolForecaster("har").fit(X.iloc[:250], y.iloc[:250])
    p = m.predict(X.iloc[250:])
    assert (p.dropna() > 0).all()


def _cfg() -> dict:
    return load_config("model")["cycle2"]


def test_tilt_and_multiplier() -> None:
    s = pd.Series([np.nan, 0.3, 0.5, 0.7, 0.9, 1.0])
    assert long_tilt(s, 0.5, 0.9).tolist() == pytest.approx([1, 1, 1, 0.5, 0, 0])
    p = pd.DataFrame([[1, 0, 0, 0], [0, 0, 0, 1], [np.nan] * 4])
    assert regime_multiplier(p, [1, .9, .7, .5]).tolist() == pytest.approx([1, .5, 1])


def _path(s: list[float], p_bear: float, mode: str, base: float = 1.0,
          p_stress: float = 0.0) -> pd.Series:
    n = len(s)
    i = pd.RangeIndex(n)
    return exposure_path(pd.Series(base, index=i), pd.Series(1.0, index=i),
                         pd.Series(s, index=i, dtype=float), pd.Series(p_bear, index=i),
                         pd.Series(p_stress, index=i), _cfg(), short_mode=mode)["exposure"]


def test_shorts_need_regime_gate_and_respect_limits() -> None:
    s = [0.2, 0.95, 0.95, 0.85, 0.79, 0.2]
    gated_off = _path(s, p_bear=0.3, mode="gate")
    assert (gated_off >= 0).all()                     # bullish regime: never short
    gated_on = _path(s, p_bear=0.9, mode="gate")
    assert gated_on.iloc[1] < 0 and gated_on.min() >= -0.5
    assert gated_on.iloc[3] < 0                       # held between exit and entry
    assert gated_on.iloc[4] >= 0                      # exits below 0.80
    assert (_path(s, 0.9, "none") >= 0).all()
    forecast_only = _path(s, p_bear=0.0, mode="forecast")
    assert forecast_only.iloc[1] < 0
    regime_only = _path([0.1] * 3, p_bear=0.0, mode="regime", p_stress=0.9)
    assert regime_only.tolist() == pytest.approx([-0.5] * 3)


def test_short_size_scales_with_vol_base() -> None:
    e = _path([0.95, 0.95], p_bear=0.9, mode="gate", base=0.4)
    assert e.iloc[0] == pytest.approx(-0.5 * 0.4 * 1.0)


def test_rebalance_band_holds_small_changes() -> None:
    i = pd.RangeIndex(4)
    base = pd.Series([1.0, 0.95, 0.85, 0.84], index=i)
    out = exposure_path(base, pd.Series(1.0, index=i), pd.Series(np.nan, index=i),
                        pd.Series(0.0, index=i), pd.Series(0.0, index=i), _cfg(),
                        use_tilt=False, short_mode="none")["exposure"]
    assert out.tolist() == pytest.approx([1.0, 1.0, 0.85, 0.85])


def test_borrow_fee_and_no_rebate_on_shorts() -> None:
    idx = pd.bdate_range("2021-01-04", periods=3)
    close = pd.Series([100.0, 101.0, 102.01], index=idx)
    cash = pd.Series(2.52, index=idx)                      # 0.01% per day
    bt = run_backtest(pd.Series(-0.5, index=idx), close, cash, cost_bps=0,
                      borrow_fee_annual=0.0252)            # 0.01% per day
    day = bt.iloc[-1]
    assert day["net"] == pytest.approx(-0.5 * 0.01 + 1.0 * 0.0001 - 0.5 * 0.0001)
    long_bt = run_backtest(pd.Series(0.5, index=idx), close, cash, cost_bps=0,
                           borrow_fee_annual=0.0252)
    assert long_bt.iloc[-1]["net"] == pytest.approx(0.5 * 0.01 + 0.5 * 0.0001)


def test_regime_experts_use_only_their_groups() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    probs = pd.DataFrame({"regime_p0": rng.uniform(size=n)})
    probs["regime_p1"] = 1 - probs["regime_p0"]
    y = pd.Series((X["c"] + rng.normal(scale=.5, size=n) > 1).astype(int))
    params = _cfg()["model_params"]
    m = RegimeExperts({0: ["a"], 1: ["a", "b"]}, params).fit(X, y, probs)
    imp = m.importance()
    assert set(imp.columns) == {"a", "b"}              # 'c' is never seen
    p = m.predict(X, probs)
    assert p.between(0, 1).all()
    pooled = RegimeExperts(None, params).fit(X, y, None).predict(X, None)
    assert roc_auc(y, pooled) > roc_auc(y, p)          # pooled can see 'c'


def roc_auc(y: pd.Series, p: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def test_paired_bootstrap_detects_better_series() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, 2500)
    a = pd.Series(noise + 0.001)
    b = pd.Series(noise)
    r = paired_sharpe_bootstrap(a, b, n_boot=300)
    assert r["sharpe_diff"] > 0 and r["p_value"] < 0.05
