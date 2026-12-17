"""Daily risk-monitor job: ``uv run python -m regime.live.run [--force] [--no-ingest]``.

Runs after the NYSE close (``live.run_after_close_minutes``), so every value is computed
with exactly the read times used in research (``close_proxy`` prices, 15:30 ET for
everything else): the live numbers for a date equal the historical numbers for that date.

Steps: refresh data -> build features (the research code path) -> walk-forward HMM regime
probabilities and HAR vol forecast (quarterly refits, as researched) -> rv20 vol-target
exposure -> write the signal store -> health and parity checks -> run log. The job is
idempotent: if the latest completed session is already stored it exits immediately, so it
can be scheduled hourly (and catches up after the Mac wakes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from regime.backtest.cycle2 import SEED, vol_run
from regime.backtest.engine import run_backtest
from regime.backtest.walk_forward import HMMCache, folds, regime_columns, research_data
from regime.calendar import session_closes, trading_days
from regime.config import PROJECT_ROOT, load_config
from regime.features.inputs import FeatureInputs, Panels, load_inputs
from regime.features.library import REQUIRED_SERIES
from regime.holdout import holdout_start, is_unlocked
from regime.live.signals import SIGNALS_DIR, SignalStore
from regime.models.baselines import vol_targeted
from regime.models.labels import forward_realized_vol
from regime.models.registry import ModelRegistry
from regime.store import Store

log = logging.getLogger(__name__)
EXTRA_SERIES = ["SPY:close"]
PARITY_TOL = 1e-3          # exposure / vol forecast
REGIME_PARITY_TOL = 0.05   # regime probabilities (filtering with a saved model)
# Series the monitor's outputs depend on (regime inputs, rv20/HAR, cash, macro panel); the
# others feed only research models and are reported for information.
MONITOR_SERIES = {"SPY:adj_close", "SPY:close", "^VIX:close", "^VIX3M:close", "HYG:adj_close",
                  "LQD:adj_close", "IEF:adj_close", "DGS3MO", "DGS2", "DGS10", "DFII10",
                  "T10YIE", "WALCL", "WTREGEN", "RRPONTSYD"}
MACRO_COLS = ["dgs2", "dgs10", "slope_2s10s", "slope_3m10y", "real10", "breakeven10",
              "hyg_ief_z", "lqd_ief_z", "vix", "vix_vix3m", "net_liq_chg4w"]

CURVE_SERIES = ["DGS3MO", "DGS2", "DGS10", "DGS30", "DFII10", "T10YIE"]


def live_cfg() -> dict[str, Any]:
    return load_config("model")["live"]


def model_version() -> str:
    cfg = load_config("model")
    blob = json.dumps({k: cfg[k] for k in ("live", "regime", "cycle2", "features")},
                      sort_keys=True, default=str)
    return f"{live_cfg()['version']}+{hashlib.sha256(blob.encode()).hexdigest()[:8]}"


def expected_decision_date(now: pd.Timestamp) -> pd.Timestamp:
    """Latest NYSE session whose close + ``run_after_close_minutes`` is at or before ``now``."""
    now = pd.Timestamp(now).tz_convert("UTC")
    ny = now.tz_convert("America/New_York").tz_localize(None).normalize()
    days = trading_days(ny - pd.Timedelta(days=14), ny)
    ready = session_closes(days) + pd.Timedelta(minutes=int(live_cfg()["run_after_close_minutes"]))
    return pd.Timestamp(days[ready <= now][-1])


# ------------------------------------------------------------------ compute
def registry() -> ModelRegistry:
    """Saved quarterly models for the current model version."""
    return ModelRegistry(SIGNALS_DIR / "models" / model_version())


def regime_probabilities(data: Any, first: pd.Timestamp, reg: ModelRegistry | None = None
                         ) -> pd.DataFrame:
    """Walk-forward filtered HMM probabilities: each quarter uses the HMM fit once on data
    before that quarter (saved and reused), exactly as in research."""
    n_states = int(load_config("model")["cycle2"]["n_states"])
    regime_X = data.features[regime_columns()]
    cache = HMMCache(registry=reg)
    parts = [cache.get(regime_X, n_states, s, e, SEED).loc[s:e]
             for s, e in folds(data.dates, 3, first)]
    return pd.concat(parts)


def regime_inputs(features: pd.DataFrame, means: np.ndarray, columns: list[str]
                  ) -> pd.DataFrame:
    """Latest HMM inputs: raw value, the z-score the HMM sees, and each regime's average
    z-score in the HMM in use (``typical_0`` .. ``typical_3``)."""
    last = features.iloc[-1]
    base = [c.removeprefix("regime_") for c in columns]
    out = pd.DataFrame({"input": base, "value": [last[b] for b in base],
                        "z": [last[c] for c in columns]})
    for k in range(means.shape[0]):
        out[f"typical_{k}"] = means[k]
    out["date"] = features.index[-1]
    return out


def net_liquidity(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> pd.Series:
    """Fed assets - TGA - RRP in $ trillions (RRP is 0 before the facility, as in features)."""
    p = Panels(inputs, dates)
    rrp = p.get("RRPONTSYD")
    rrp_zero = pd.Timestamp(load_config("model")["features"]["rrp_zero_before"])
    rrp = rrp.where(~((rrp.index < rrp_zero) & rrp.isna()), 0.0)
    return (p.get("WALCL") - p.get("WTREGEN") - rrp * 1000) / 1e6


def yield_curve(store: Store, now: pd.Timestamp, months: int = 15) -> pd.DataFrame:
    """Treasury yields known at ``now``, by the date they refer to (display only). The macro
    table holds the same yields lagged to each decision time, so its dates run later."""
    obs = store.read_asof(now, CURVE_SERIES)
    y = obs.pivot(index="obs_date", columns="series_id", values="value")
    y = y.reindex(columns=CURVE_SERIES).astype(float)
    y.index.name = "date"
    return y[y.index >= y.index.max() - pd.DateOffset(months=months)]


def health_table(inputs: FeatureInputs, now: pd.Timestamp) -> pd.DataFrame:
    stale = {k: v for k, v in load_config("model")["features"]["max_stale_days"].items()}
    from regime.features.inputs import _frequency  # noqa: PLC0415 - internal helper
    obs = inputs.obs[inputs.obs["available_at"] <= now]
    last = obs.groupby("series_id").agg(last_obs=("obs_date", "max"),
                                        last_available=("available_at", "max"))
    rows = []
    for sid in sorted(set(REQUIRED_SERIES) | set(EXTRA_SERIES)):
        freq = _frequency(sid)
        if sid in last.index:
            lo = pd.Timestamp(last.loc[sid, "last_obs"])
            age = (now.tz_convert("UTC").tz_localize(None) - lo).days
        else:
            lo, age = pd.NaT, np.nan
        ok = bool(age == age and age <= stale[freq])
        used = sid in MONITOR_SERIES
        status = "ok" if ok else ("stale" if used else "stale (not used by monitor)")
        rows.append({"series_id": sid, "frequency": freq, "used_by_monitor": used,
                     "last_obs": lo, "age_days": age, "max_stale_days": stale[freq],
                     "status": status})
    return pd.DataFrame(rows)


def upcoming_releases(after: pd.Timestamp) -> list[dict[str, Any]]:
    """Next CPI and payrolls dates from the hand-maintained BLS list (config/events.yaml).
    A missing date means the list has run out and needs the next year's schedule."""
    sched = load_config("events").get("scheduled_releases", {})
    out = []
    for key, name in (("cpi", "Next CPI release"), ("payrolls", "Next payrolls release")):
        dates = pd.DatetimeIndex(pd.to_datetime(sched.get(key, [])))
        nxt = dates[dates > after]
        out.append({"event": name, "date": nxt.min() if len(nxt) else pd.NaT})
    return out


def regime_profile(daily: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Typical next-20-day vol and next-day return per regime, research vs holdout window."""
    names = live_cfg()["regime_names"]
    fwd_vol = forward_realized_vol(close, 20).reindex(daily.index)
    nxt = close.pct_change().shift(-1).reindex(daily.index)
    hs = holdout_start()
    rows = []
    for period, mask in (("research 2012-2021", daily.index < hs),
                         ("since 2022", daily.index >= hs)):
        st = daily.loc[mask, "regime_state"]
        for k in sorted(names):
            m = mask & (daily["regime_state"] == k)
            rows.append({"period": period, "state": int(k), "name": names[k],
                         "share_of_days": float((st == k).mean()) if len(st) else np.nan,
                         "fwd20_vol": float(fwd_vol[m].mean()),
                         "next_day_ret_ann": float(nxt[m].mean() * 252),
                         "next_day_vol_ann": float(nxt[m].std() * np.sqrt(252))})
    return pd.DataFrame(rows)


def compute(store: Store, decision_date: pd.Timestamp, now: pd.Timestamp
            ) -> dict[str, pd.DataFrame]:
    cfg = load_config("model")
    live = live_cfg()
    dates = trading_days(cfg["features"]["build_start"], decision_date)
    inputs = load_inputs(store, dates[-1], list(REQUIRED_SERIES) + EXTRA_SERIES)
    data = research_data(inputs, dates)
    first = pd.Timestamp(live["first_oos"])
    f = data.features

    reg = registry()
    probs = regime_probabilities(data, first, reg)
    n_states = int(cfg["cycle2"]["n_states"])
    hmm = reg.load(f"hmm_{n_states}_{folds(data.dates, 3, first)[-1][0]:%Y%m%d}")
    vol = vol_run("har", data, first_test=first, registry=reg)
    idx = probs.index
    exposure = vol_targeted(f["rv20"], float(live["vol_target_annual"])).reindex(idx)
    state = probs.idxmax(axis=1).str[-1].astype(int)
    names = live["regime_names"]
    spy_close = Panels(inputs, dates).get("SPY:close").reindex(idx)
    daily = pd.DataFrame({
        "spy_close": spy_close, "spy_adj_close": data.close.reindex(idx),
        "rv20": f["rv20"].reindex(idx), "vol_forecast_20d": vol["vol_hat"].reindex(idx),
        "vix": f["vix"].reindex(idx), "vix_vix3m": f["vix_vix3m"].reindex(idx),
        "spy_dist_ma200": f["spy_dist_ma200"].reindex(idx),
        "spy_dd_252": f["spy_dd_252"].reindex(idx),
        "exposure": exposure, "regime_state": state,
        "regime_name": state.map(lambda k: names[int(k)]),
    }).join(probs)
    daily.index.name = "date"

    market = pd.DataFrame({"close": data.close.reindex(idx), "cash_pct":
                           data.cash_pct.reindex(idx)})

    macro_start = decision_date - pd.DateOffset(years=int(live["macro_years"]))
    macro = f.loc[f.index >= macro_start, MACRO_COLS].copy()
    macro["net_liquidity_tn"] = net_liquidity(inputs, dates).reindex(macro.index)
    macro.index.name = "date"

    fomc = store.event_dates("fomc")
    ev = [{"event": "Next FOMC decision", "date": fomc[fomc > decision_date].min()},
          {"event": "Last FOMC decision", "date": fomc[fomc <= decision_date].max()}]
    ev += upcoming_releases(decision_date)
    for name, sid in (("Last CPI release", "CPIAUCSL"), ("Last payrolls release", "PAYEMS")):
        rd = store.release_dates(sid)
        ev.append({"event": name, "date": rd[rd <= decision_date].max()})
    events = pd.DataFrame(ev)
    return {"daily": daily, "market": market, "macro": macro, "events": events,
            "regime_inputs": regime_inputs(f, hmm.means_, hmm.columns_),
            "yield_curve": yield_curve(store, now),
            "health": health_table(inputs, now)}


def publish(old: pd.DataFrame, new: pd.DataFrame, run_at: pd.Timestamp) -> pd.DataFrame:
    """Append-only: rows already published never change; only later dates are added.
    ``published_at`` records when each row was first written (backfilled rows share the
    first run's time)."""
    new = new.copy()
    new["published_at"] = run_at.isoformat()
    if old.empty:
        new["backfill"] = True
        new.iloc[-1, new.columns.get_loc("backfill")] = False
        return new
    add = new.loc[new.index > old.index.max()].copy()
    add["backfill"] = False
    return pd.concat([old, add[old.columns]])


def performance_table(daily: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Vol target (published exposures) vs buy-and-hold, after costs, by period."""
    cost = float(load_config("model")["backtest"]["cost_bps_per_side"])
    idx = daily.index
    close, cash = market["close"].reindex(idx), market["cash_pct"].reindex(idx)
    vt = run_backtest(daily["exposure"], close, cash, cost)
    bh = run_backtest(pd.Series(1.0, index=idx), close, cash, cost)
    period = np.where(vt.index < holdout_start(), "research",
                      np.where(vt.index <= _holdout_end(), "holdout", "live"))
    return pd.DataFrame({"vt_net": vt["net"], "bh_net": bh["net"], "cash": vt["cash"],
                         "exposure_held": vt["exposure"], "period": period}, index=vt.index)


def _holdout_end() -> pd.Timestamp:
    p = PROJECT_ROOT / "research" / "holdout_results.json"
    if not p.exists():
        return holdout_start() - pd.Timedelta(days=1)
    return pd.Timestamp(json.loads(p.read_text())["period"][1])


def parity(old: pd.DataFrame, new: pd.DataFrame, cols: list[str] | None = None) -> float:
    """Largest gap between published values and today's recomputation of the same dates
    (should be ~0: no look-ahead; drift only from vendor revisions of past data)."""
    if old.empty:
        return 0.0
    cols = cols or (["exposure", "vol_forecast_20d"]
                    + [c for c in new if c.startswith("regime_p")])
    common = old.index.intersection(new.index)
    if not len(common):
        return 0.0
    d = (old.loc[common, cols].astype(float) - new.loc[common, cols].astype(float)).abs()
    return float(np.nanmax(d.to_numpy())) if d.size else 0.0


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recompute even if up to date")
    ap.add_argument("--no-ingest", action="store_true", help="skip the data refresh")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    now = pd.Timestamp.now(tz="UTC")
    sig = SignalStore()
    target = expected_decision_date(now)
    stored = sig.latest_date()
    if stored is not None and stored >= target and not args.force:
        log.info("up to date (%s); nothing to do", stored.date())
        return 0
    if not is_unlocked():
        log.error("holdout lock active: live reads need research/holdout_run.lock")
        return 2

    rec: dict[str, Any] = {"run_at": now.isoformat(), "version": model_version(),
                           "expected_date": str(target.date())}
    ingest_ok = True
    if not args.no_ingest:
        from regime.ingest.run import main as ingest_main  # noqa: PLC0415
        ingest_ok = ingest_main([]) == 0
    rec["ingest_ok"] = ingest_ok
    try:
        with Store(read_only=True) as store:
            spy = store.read_asof(now, ["SPY:adj_close"])
            latest = pd.Timestamp(spy["obs_date"].max()).normalize()
            decision = min(target, latest)
            if stored is not None and decision <= stored and not args.force:
                rec.update(status="waiting", decision_date=str(decision.date()),
                           message=f"SPY close for {target.date()} not available yet")
                sig.log_run(rec)
                log.warning(rec["message"])
                return 0
            out = compute(store, decision, now)
        old = sig.read("daily")
        regime_cols = [c for c in out["daily"] if c.startswith("regime_p")]
        diff = parity(old, out["daily"], ["exposure", "vol_forecast_20d"])
        diff_regime = parity(old, out["daily"], regime_cols)
        daily = publish(old, out["daily"], now)
        sig.write("daily", daily)
        sig.write("performance", performance_table(daily, out["market"]))
        sig.write("regime_profile", regime_profile(daily, out["market"]["close"]))
        for name in ("macro", "events", "regime_inputs", "yield_curve", "health"):
            sig.write(name, out[name])
        stale = out["health"].query("status == 'stale'")["series_id"].tolist()
        drift_ok = diff <= PARITY_TOL and diff_regime <= REGIME_PARITY_TOL
        status = "ok" if ingest_ok and not stale and drift_ok else "warn"
        if decision < target:
            status = "warn"
        rec.update(status=status, decision_date=str(decision.date()), parity_max_diff=diff,
                   parity_regime_max_diff=diff_regime,
                   stale_series=stale, duration_s=round(time.time() - t0, 1),
                   exposure=float(daily["exposure"].iloc[-1]),
                   regime=daily["regime_name"].iloc[-1])
        log.info("done %s: status %s exposure %.2f regime %s parity %.2g (%.0fs)",
                 decision.date(), status, rec["exposure"], rec["regime"], diff, time.time() - t0)
    except Exception as exc:  # noqa: BLE001 - record any failure in the run log
        rec.update(status="error", message=repr(exc), duration_s=round(time.time() - t0, 1))
        log.exception("live run failed")
        sig.log_run(rec)
        return 1
    sig.log_run(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
