"""Risk monitor: decision timing, signal store, parity, and the dashboard renders from a
synthetic signal store (never the real one)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime.backtest.walk_forward import regime_columns
from regime.dashboard import charts
from regime.live.run import expected_decision_date, parity, regime_inputs
from regime.live.signals import SignalStore


def test_decision_date_waits_for_close_plus_buffer() -> None:
    # Fri 2026-12-11 close 21:00 UTC; buffer 45 min
    assert expected_decision_date(pd.Timestamp("2026-12-11 21:30", tz="UTC")) == \
        pd.Timestamp("2026-12-10")
    assert expected_decision_date(pd.Timestamp("2026-12-11 21:46", tz="UTC")) == \
        pd.Timestamp("2026-12-11")
    # weekend: still Friday
    assert expected_decision_date(pd.Timestamp("2026-12-13 12:00", tz="UTC")) == \
        pd.Timestamp("2026-12-11")


def test_decision_date_half_day() -> None:
    # 2026-11-27 (day after Thanksgiving) closes 13:00 ET = 18:00 UTC
    assert expected_decision_date(pd.Timestamp("2026-11-27 18:50", tz="UTC")) == \
        pd.Timestamp("2026-11-27")


def _daily(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n, name="date")
    state = pd.Series(np.repeat(rng.integers(0, 4, n // 20 + 1), 20)[:n], index=idx)
    probs = pd.DataFrame(np.eye(4)[state.to_numpy()], index=idx,
                         columns=[f"regime_p{k}" for k in range(4)])
    close = pd.Series(400 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx)
    rv = pd.Series(rng.uniform(0.08, 0.3, n), index=idx)
    names = {0: "Calm bull", 1: "Quiet bull", 2: "Choppy", 3: "Stress"}
    return pd.DataFrame({"spy_close": close, "spy_adj_close": close, "rv20": rv,
                         "vol_forecast_20d": rv * 0.9, "vix": rv * 100, "vix_vix3m": 0.9,
                         "spy_dist_ma200": 0.02, "spy_dd_252": -0.05,
                         "exposure": (0.12 / rv).clip(upper=1), "regime_state": state,
                         "regime_name": state.map(names)}).join(probs)


def test_signal_store_roundtrip_and_atomic(tmp_path: Path) -> None:
    s = SignalStore(tmp_path)
    d = _daily()
    s.write("daily", d)
    pd.testing.assert_frame_equal(s.read("daily"), d, check_freq=False)
    assert s.latest_date() == d.index.max()
    assert not list(tmp_path.glob(".*tmp*"))
    with pytest.raises(ValueError):
        s.write("nope", d)
    s.log_run({"status": "ok"})
    s.log_run({"status": "warn"})
    assert s.runs()["status"].tolist() == ["ok", "warn"]


def test_parity_detects_changed_history() -> None:
    d = _daily()
    assert parity(pd.DataFrame(), d) == 0.0
    assert parity(d.iloc[:-1], d) == 0.0
    changed = d.copy()
    changed.iloc[10, changed.columns.get_loc("exposure")] += 0.3
    assert parity(d, changed) == pytest.approx(0.3)


def test_charts_build() -> None:
    d = _daily()
    names = {0: "Calm bull", 1: "Quiet bull", 2: "Choppy", 3: "Stress"}
    for theme in ("light", "dark"):
        assert len(charts.regime_history(d, names, theme).data) == 2 + 4
        charts.regime_bars(d.iloc[-1], names, theme)
        charts.lines(d, {"rv20": "rv", "vol_forecast_20d": "fc"}, theme, hline=0.1)
        charts.exposure_area(d, theme)
    perf = pd.DataFrame({"vt_net": 0.0003, "bh_net": 0.0004, "cash": 0.0001,
                         "exposure_held": 1.0,
                         "period": ["research"] * 300 + ["holdout"] * 200 + ["live"] * 100},
                        index=d.index)
    charts.performance(perf)
    st = charts.period_stats(perf)
    assert set(st["period"]) == {"All since 2012", "research", "holdout", "live"}


def test_dashboard_renders_from_synthetic_store(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    s = SignalStore(tmp_path)
    d = _daily()
    s.write("daily", d)
    s.write("macro", pd.DataFrame({c: 1.0 for c in ["dgs2", "dgs10", "slope_2s10s",
                                                     "slope_3m10y", "real10", "breakeven10",
                                                     "hyg_ief_z", "lqd_ief_z", "vix",
                                                     "vix_vix3m", "net_liquidity_tn"]},
                                   index=d.index))
    s.write("events", pd.DataFrame({"event": ["Next FOMC decision"],
                                    "date": [pd.Timestamp("2027-01-27")]}))
    s.write("regime_profile", pd.DataFrame({"period": "research", "state": [0, 1, 2, 3],
                                            "name": ["a", "b", "c", "d"],
                                            "share_of_days": .25, "fwd20_vol": .1,
                                            "next_day_ret_ann": .1, "next_day_vol_ann": .1}))
    cols = regime_columns()
    feats = pd.DataFrame(0.5, index=d.index, columns=cols + [c[7:] for c in cols])
    s.write("regime_inputs", regime_inputs(feats, np.zeros((4, len(cols))), cols))
    s.write("yield_curve", _curve(d.index))
    s.write("performance", pd.DataFrame({"vt_net": 0.0003, "bh_net": 0.0004, "cash": 0.0001,
                                         "exposure_held": 1.0, "period": "research"},
                                        index=d.index))
    s.write("health", pd.DataFrame({"series_id": ["SPY:adj_close"], "status": ["ok"]}))
    s.log_run({"run_at": "2026-12-14T07:00:00+00:00", "status": "ok", "version": "test"})
    monkeypatch.setenv("REGIME_SIGNALS_DIR", str(tmp_path))
    app = Path(__file__).parents[1] / "src" / "regime" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.subheader[0].value == "SPY risk monitor"
    assert any("Bull flattening" in m.value for m in at.tabs[3].markdown)
    assert any("What it captures" in m.value for m in at.tabs[1].markdown)
    assert any("Z-score" in t.value.columns for t in at.tabs[1].dataframe)
    assert len(at.tabs) == 7
    labels = [m.label for m in at.metric]
    assert "Suggested SPY exposure" in labels
    results = json.loads((Path(__file__).parents[1] / "research" /
                          "holdout_results.json").read_text())
    has_c2 = results["claims"]["C2"]["pass"]
    assert ("Vol forecast, next 20 days" in labels) == has_c2


def test_publish_is_append_only() -> None:
    from regime.live.run import publish
    d = _daily(50)
    t1, t2 = pd.Timestamp("2026-12-14", tz="UTC"), pd.Timestamp("2026-12-15", tz="UTC")
    first = publish(pd.DataFrame(), d.iloc[:40], t1)
    assert first["backfill"].iloc[:-1].all() and not first["backfill"].iloc[-1]
    revised = d.copy()
    revised["exposure"] = 0.123                       # recomputation differs everywhere
    second = publish(first, revised.iloc[:45], t2)
    pd.testing.assert_series_equal(second["exposure"].iloc[:40], first["exposure"],
                                   check_freq=False)   # published rows unchanged
    assert (second["exposure"].iloc[40:] == 0.123).all()
    assert (second["published_at"].iloc[40:] == t2.isoformat()).all()
    assert not second["backfill"].iloc[40:].any()


@pytest.mark.filterwarnings("ignore")
def test_registry_reuses_saved_hmm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from regime.backtest.walk_forward import HMMCache
    from regime.models import hmm as hmm_mod
    from regime.models.registry import ModelRegistry

    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2007-01-01", periods=900)
    X = pd.DataFrame(rng.normal(size=(900, 2)), index=idx, columns=["regime_rv20", "regime_x"])
    reg = ModelRegistry(tmp_path)
    start, end = idx[800], idx[-1]
    p1 = HMMCache(registry=reg).get(X, 2, start, end, seed=7)
    assert reg.has(f"hmm_2_{start:%Y%m%d}")
    calls = []
    orig = hmm_mod.RegimeHMM.fit
    monkeypatch.setattr(hmm_mod.RegimeHMM, "fit",
                        lambda self, *a, **k: calls.append(1) or orig(self, *a, **k))
    noisy = X + rng.normal(scale=1e-7, size=X.shape)  # vendor noise
    p2 = HMMCache(registry=reg).get(noisy, 2, start, end, seed=7)
    assert not calls                                   # loaded, not refit
    assert float((p1 - p2).abs().max().max()) < 1e-3


def test_bls_schedule_is_sane_and_upcoming_works() -> None:
    from regime.config import load_config
    from regime.live.run import upcoming_releases
    sched = load_config("events")["scheduled_releases"]
    cpi, nfp = pd.to_datetime(sched["cpi"]), pd.to_datetime(sched["payrolls"])
    assert len(cpi) == 12 and len(nfp) == 12
    assert cpi.is_monotonic_increasing and nfp.is_monotonic_increasing
    assert (cpi.dayofweek < 5).all()
    assert (nfp.dayofweek == 4).all()                  # payrolls are Fridays
    ev = {e["event"]: e["date"] for e in upcoming_releases(pd.Timestamp("2026-12-11"))}
    assert ev["Next CPI release"] == pd.Timestamp("2027-01-13")
    assert ev["Next payrolls release"] == pd.Timestamp("2027-01-08")
    late = {e["event"]: e["date"] for e in upcoming_releases(pd.Timestamp("2028-01-01"))}
    assert pd.isna(late["Next CPI release"])          # list ran out -> dashboard warns


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_tooltips_are_opaque_and_readable(theme: str) -> None:
    d = _daily()
    names = {0: "a", 1: "b", 2: "c", 3: "d"}
    figs = [charts.regime_history(d, names, theme), charts.regime_bars(d.iloc[-1], names, theme),
            charts.lines(d, {"rv20": "rv"}, theme), charts.exposure_area(d, theme)]
    for fig in figs:
        hl = fig.layout.hoverlabel
        assert hl.bgcolor.startswith("#") and len(hl.bgcolor) == 7     # opaque hex
        assert hl.font.color != hl.bgcolor


def test_every_hmm_input_is_explained() -> None:
    from regime.dashboard.explain import INPUT_GUIDE
    assert [f"regime_{k}" for k in INPUT_GUIDE] == regime_columns()


def test_regime_inputs_use_latest_row() -> None:
    cols = regime_columns()
    idx = pd.bdate_range("2026-12-10", periods=3)
    f = pd.DataFrame(0.0, index=idx, columns=cols + [c[7:] for c in cols])
    f.loc[idx[-1], cols[0]], f.loc[idx[-1], cols[0][7:]] = -2.7, -0.049
    means = np.arange(4 * len(cols), dtype=float).reshape(4, -1)
    out = regime_inputs(f, means, cols)
    assert out.loc[0, "z"] == -2.7 and out.loc[0, "value"] == -0.049
    assert out["typical_3"].tolist() == means[3].tolist()
    assert (out["date"] == idx[-1]).all()


def _curve(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Flat history, then a bull flattening on the last day."""
    y = pd.DataFrame({"DGS3MO": 4.32, "DGS2": 4.88, "DGS10": 5.15, "DGS30": 5.47,
                      "DFII10": 2.91, "T10YIE": 2.24}, index=idx)
    y.iloc[-1] = [4.39, 4.67, 4.84, 5.24, 2.77, 2.07]
    return y


@pytest.mark.parametrize(("d2", "d10", "name"), [
    (-21, -31, "Bull flattening"), (-31, -21, "Bull steepening"),
    (116, 66, "Bear flattening"), (10, 30, "Bear steepening"),
    (-20, 10, "Twist steepening"), (20, -10, "Twist flattening"),
    (20, 22, "Parallel rise"), (-20, -18, "Parallel fall"), (2, -3, "Little change"),
    (-1, 20, "Bear steepening")])
def test_curve_moves_are_named(d2: float, d10: float, name: str) -> None:
    from regime.dashboard import curve
    assert curve.classify(d2, d10) == name
    assert name in curve.STORIES


def test_curve_move_uses_last_curve_before_lookback() -> None:
    from regime.dashboard import curve
    y = _curve(pd.bdate_range("2026-09-01", "2026-12-15"))
    y.loc["2026-11-13", "DGS2"] = np.nan                  # gap: fall back one more day
    m = curve.curve_move(y, "1 month")
    assert m is not None and m.name == "Bull flattening"
    assert (m.start, m.end) == (pd.Timestamp("2026-11-12"), pd.Timestamp("2026-12-15"))
    assert m.change_bp["DGS10"] == -31 and m.slope_bp == pytest.approx((27, 17))
    assert "growth" in curve.move_text(m, -0.087)
    assert curve.curve_move(y, "1 year") is None
    assert curve.stock_check(-31, -0.087).startswith("Yields down, stocks down")


def test_yield_curve_chart_shows_both_dates() -> None:
    from regime.dashboard import curve
    y = _curve(pd.bdate_range("2026-11-02", "2026-12-15"))
    fig = charts.yield_curve(y, y.index[0], y.index[-1], curve.MATURITIES, "dark")
    assert [t.name for t in fig.data] == ["02 Nov 2026", "15 Dec 2026"]
    assert list(fig.data[1].y) == [4.39, 4.67, 4.84, 5.24]
