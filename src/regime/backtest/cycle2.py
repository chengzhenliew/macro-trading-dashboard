"""Research cycle 2: ``uv run python -m regime.backtest.cycle2``.

Implements ``research/cycle2_plan.md`` (approved 2026-12-14, with Amendment 1). Everything
runs on the research window; the holdout is never read.

1. Forecast runs (walk-forward, quarterly expanding window, same HMM fits as cycle 1):
   20-day vol (HAR, LightGBM) and P(20-day downside event) from regime experts.
2. Trials 1-15: exposure paths built from those forecasts; each is one selection trial.
3. Hypotheses H1-H8, gates G1/G2, Deflated Sharpe on active returns, PBO, sensitivities.

Outputs: ``data/research/cycle2/`` (artifacts), ``research/cycle2_results.json``,
``research/cycle2_report.md``, ``research/cycle2_equity.html``, trial log entries.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from regime.backtest.engine import run_backtest
from regime.backtest.metrics import by_group, summarize
from regime.backtest.overfitting import (
    block_bootstrap,
    deflated_sharpe,
    paired_sharpe_bootstrap,
    pbo_cscv,
)
from regime.backtest.report import write_chart
from regime.backtest.research import baselines
from regime.backtest.trials import log_trial, n_selection_trials
from regime.backtest.walk_forward import (
    FIRST_TEST,
    HMMCache,
    ResearchData,
    folds,
    purged_train_mask,
    regime_columns,
    research_data,
    signal_columns,
)
from regime.config import DATA_DIR, PROJECT_ROOT, load_config
from regime.features.build import research_dates, research_inputs
from regime.models.downside import RegimeExperts
from regime.models.exposure import exposure_path, regime_multiplier
from regime.models.labels import event_label, forward_realized_vol
from regime.models.registry import ModelRegistry
from regime.models.volatility import VolForecaster, har_inputs
from regime.store import Store

log = logging.getLogger(__name__)
OUT = DATA_DIR / "research" / "cycle2"
RESULTS = PROJECT_ROOT / "research" / "cycle2_results.json"
REPORT = PROJECT_ROOT / "research" / "cycle2_report.md"
CHART = PROJECT_ROOT / "research" / "cycle2_equity.html"
PLANNED_TRIALS = 31   # 11 (cycle 1) + 20 (cycle 2 budget), per the plan
SEED = 7


def cfg2() -> dict[str, Any]:
    return load_config("model")["cycle2"]


# ------------------------------------------------------------------ forecasts
@dataclass(frozen=True)
class ForecastSpec:
    name: str
    label: str = "down"          # key in cycle2.labels
    groups: str = "priors"       # "priors", "pooled" or an ablation name
    retrain_months: int = 3


def regime_feature_sets(groups: str) -> dict[int, list[str]] | None:
    c = cfg2()
    if groups == "pooled":
        return None
    drop = set(c["ablations"][groups]) if groups != "priors" else set()
    out = {}
    for k, gs in c["regime_groups"].items():
        cols = [f for g in gs if g not in drop for f in c["feature_groups"][g]]
        out[int(k)] = cols
    return out


def make_event_label(data: ResearchData, key: str) -> pd.Series:
    c = cfg2()
    spec = c["labels"][key]
    return event_label(data.close, data.features["rv20"], spec["type"], int(c["horizon"]),
                       float(spec.get("threshold", 0.0)), float(spec.get("k", 0.0)))


def forecast_run(spec: ForecastSpec, data: ResearchData, cache: HMMCache,
                 first_test: pd.Timestamp = FIRST_TEST) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward P(down) and its validation percentile ``s``; also per-fold importance."""
    c = cfg2()
    h, n_states, val_days = int(c["horizon"]), int(c["n_states"]), int(c["val_days"])
    dates = data.dates
    y = make_event_label(data, spec.label)
    sets = regime_feature_sets(spec.groups)
    cols = sorted({f for v in sets.values() for f in v}) if sets else signal_columns()
    X = data.features[cols]
    regime_X = data.features[regime_columns()]
    parts, imps = [], []
    for test_start, test_end in folds(dates, spec.retrain_months, first_test):
        probs = cache.get(regime_X, n_states, test_start, test_end, SEED).reindex(dates)
        ok = y.notna().to_numpy() & probs.notna().all(axis=1).to_numpy()
        train = purged_train_mask(dates, test_start, h) & ok
        test = (dates >= test_start) & (dates <= test_end)
        tr_pos = np.flatnonzero(train)
        val_pos = tr_pos[-val_days:]
        fit_pos = tr_pos[tr_pos + h < val_pos[0]]

        def fit(pos: np.ndarray, probs: pd.DataFrame = probs) -> RegimeExperts:
            return RegimeExperts(sets, c["model_params"], SEED).fit(
                X.iloc[pos], y.iloc[pos], probs.iloc[pos])

        m_val = fit(fit_pos)
        p_val = np.sort(m_val.predict(X.iloc[val_pos], probs.iloc[val_pos]).to_numpy())
        m = fit(tr_pos)
        p_te = m.predict(X[test], probs[test])
        s = np.searchsorted(p_val, p_te.to_numpy(), side="right") / len(p_val)
        part = pd.DataFrame({"p_down": p_te, "s": s, "fold": test_start}, index=p_te.index)
        parts.append(part.join(probs[test]))
        imp = m.importance()
        imp["fold"] = test_start
        imps.append(imp.reset_index(names="regime"))
    return pd.concat(parts), pd.concat(imps, ignore_index=True)


def vol_run(kind: str, data: ResearchData, retrain_months: int = 3,
            first_test: pd.Timestamp = FIRST_TEST,
            registry: ModelRegistry | None = None) -> pd.DataFrame:
    """Walk-forward 20-day vol forecast: ``vol_hat`` and ``log_vol_hat`` per test date."""
    c = cfg2()
    h = int(c["horizon"])
    dates = data.dates
    target = forward_realized_vol(data.close, h)
    X = har_inputs(data.close, data.features["vix"])
    if kind == "lgbm":
        g = c["feature_groups"]
        extra = [f for f in g["vol_sentiment"] + g["credit"] + g["trend"] if f not in X]
        X = pd.concat([X, data.features[extra]], axis=1)
    parts = []
    for test_start, test_end in folds(dates, retrain_months, first_test):
        train = purged_train_mask(dates, test_start, h) & target.notna().to_numpy()
        test = (dates >= test_start) & (dates <= test_end)
        rkey = f"vol_{kind}_{retrain_months}m_{test_start:%Y%m%d}"
        if registry is not None and registry.has(rkey):
            m = registry.load(rkey)
        else:
            m = VolForecaster(kind, c["model_params"], SEED).fit(X[train], target[train])
            if registry is not None:
                registry.save(rkey, m)
        parts.append(pd.DataFrame({"vol_hat": m.predict(X[test]),
                                   "log_vol_hat": m.predict_log(X[test])}))
    return pd.concat(parts)


# ------------------------------------------------------------------ trials
@dataclass(frozen=True)
class Trial:
    name: str
    vol: str = "har"
    multipliers: str | None = None        # None, "primary", "alternative"
    forecast: str | None = None           # ForecastSpec name, None = no tilt
    short_mode: str = "none"


TRIALS = [
    Trial("t01_vol_har"),
    Trial("t02_vol_lgbm", vol="lgbm"),
    Trial("t03_regime_mult", multipliers="primary"),
    Trial("t04_regime_mult_alt", multipliers="alternative"),
    Trial("t05_full", multipliers="primary", forecast="primary", short_mode="gate"),
    Trial("t06_full_no_short", multipliers="primary", forecast="primary", short_mode="none"),
    Trial("t07_short_regime_only", multipliers="primary", forecast="primary",
          short_mode="regime"),
    Trial("t08_short_forecast_only", multipliers="primary", forecast="primary",
          short_mode="forecast"),
    Trial("t09_pooled_no_priors", multipliers="primary", forecast="pooled", short_mode="gate"),
    Trial("t10_no_rates_fed", multipliers="primary", forecast="no_rates_fed", short_mode="gate"),
    Trial("t11_no_credit", multipliers="primary", forecast="no_credit", short_mode="gate"),
    Trial("t12_no_liquidity", multipliers="primary", forecast="no_liquidity", short_mode="gate"),
    Trial("t13_no_positioning", multipliers="primary", forecast="no_positioning",
          short_mode="gate"),
    Trial("t14_label_drawdown", multipliers="primary", forecast="drawdown", short_mode="gate"),
    Trial("t15_label_vol_scaled", multipliers="primary", forecast="vol_scaled",
          short_mode="gate"),
]
FORECASTS = {
    "primary": ForecastSpec("primary"),
    "pooled": ForecastSpec("pooled", groups="pooled"),
    "no_rates_fed": ForecastSpec("no_rates_fed", groups="no_rates_fed"),
    "no_credit": ForecastSpec("no_credit", groups="no_credit"),
    "no_liquidity": ForecastSpec("no_liquidity", groups="no_liquidity"),
    "no_positioning": ForecastSpec("no_positioning", groups="no_positioning"),
    "drawdown": ForecastSpec("drawdown", label="drawdown"),
    "vol_scaled": ForecastSpec("vol_scaled", label="vol_scaled"),
}


def build_exposure(trial: Trial, vol: pd.DataFrame, fc: pd.DataFrame | None,
                   probs: pd.DataFrame) -> pd.DataFrame:
    c = cfg2()
    idx = vol.index
    base = (float(c["vol_target_annual"]) / vol["vol_hat"]).clip(upper=1.0)
    p = probs.reindex(idx)
    mult = (regime_multiplier(p, c["multipliers"][trial.multipliers])
            if trial.multipliers else pd.Series(1.0, index=idx))
    s = fc["s"].reindex(idx) if fc is not None else pd.Series(np.nan, index=idx)
    gate = [f"regime_p{k}" for k in c["tilt"]["gate_states"]]
    p_bear = p[gate].sum(axis=1)
    p_stress = p[f"regime_p{c['n_states'] - 1}"]
    out = exposure_path(base, mult, s, p_bear, p_stress, c, use_tilt=fc is not None,
                        short_mode=trial.short_mode)
    return out.assign(base=base, mult=mult, s=s)


def short_stats(bt: pd.DataFrame) -> dict[str, float]:
    sh = bt["exposure"] < 0
    ex = bt["excess"]
    if not sh.any():
        return {"pct_days_short": 0.0, "short_excess_sum": 0.0, "short_hit_rate": np.nan,
                "worst_short_spell": 0.0, "short_spells": 0}
    spell = (sh != sh.shift()).cumsum()[sh]
    by = ex[sh].groupby(spell).sum()
    return {"pct_days_short": float(sh.mean()), "short_excess_sum": float(ex[sh].sum()),
            "short_hit_rate": float((ex[sh] > 0).mean()), "worst_short_spell": float(by.min()),
            "short_spells": int(len(by))}


def _m(bt: pd.DataFrame) -> dict[str, Any]:
    out = {**summarize(bt), **short_stats(bt)}
    out["avg_exposure"] = float(bt["exposure"].mean())
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


# ------------------------------------------------------------------ main
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    t0 = time.time()
    c = cfg2()
    with Store(read_only=True) as st:
        inputs = research_inputs(st)
    data = research_data(inputs, research_dates())
    bt_cfg = load_config("model")["backtest"]
    cost = float(bt_cfg["cost_bps_per_side"])
    stress_cost = float(bt_cfg["stress_cost_bps_per_side"])
    fee = float(c["borrow_fee_annual"])
    cache = HMMCache()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. forecasts
    vols = {}
    for kind in ("har", "lgbm"):
        t = time.time()
        vols[kind] = vol_run(kind, data)
        vols[kind].to_parquet(OUT / f"vol_{kind}.parquet")
        log.info("vol %s done (%.0fs)", kind, time.time() - t)
    fcs, imps = {}, {}
    for name, spec in FORECASTS.items():
        t = time.time()
        fcs[name], imps[name] = forecast_run(spec, data, cache)
        fcs[name].to_parquet(OUT / f"fc_{name}.parquet")
        imps[name].to_parquet(OUT / f"imp_{name}.parquet")
        log.info("forecast %s done (%.0fs)", name, time.time() - t)
    idx = vols["har"].index
    probs = fcs["primary"].filter(like="regime_p")

    # 2. trials
    runs: dict[str, pd.DataFrame] = {}
    paths: dict[str, pd.DataFrame] = {}
    for tr in TRIALS:
        ex = build_exposure(tr, vols[tr.vol], fcs.get(tr.forecast) if tr.forecast else None,
                            probs)
        bt = run_backtest(ex["exposure"], data.close.loc[idx], data.cash_pct.loc[idx], cost,
                          borrow_fee_annual=fee)
        runs[tr.name], paths[tr.name] = bt, ex
        ex.join(bt[["net", "excess"]]).to_parquet(OUT / f"{tr.name}.parquet")
        conf = {"cycle": 2, **asdict(tr), "cost_bps": cost, "borrow_fee": fee,
                "forecast_spec": asdict(FORECASTS[tr.forecast]) if tr.forecast else None,
                "cycle2_config": c}
        m = _m(bt)
        log_trial(tr.name, conf, m, "selection")
        log.info("%-26s Sharpe %.3f CAGR %.3f maxDD %.3f short %.1f%%", tr.name, m["sharpe"],
                 m["cagr"], m["max_dd"], 100 * m["pct_days_short"])

    base = baselines(data, idx, cost)
    for k, bt in base.items():
        log_trial(f"c2_{k}", {"cycle": 2, "baseline": k, "cost_bps": cost}, _m(bt), "baseline")
    bh = base["buy_hold"]

    # 3. hypotheses
    h = int(c["horizon"])
    fwd_vol = forward_realized_vol(data.close, h).reindex(idx)
    def r2(log_hat: pd.Series) -> float:
        y = np.log(fwd_vol.clip(lower=0.02))
        ok = y.notna() & log_hat.notna()
        sse = ((y[ok] - log_hat[ok]) ** 2).sum()
        return float(1 - sse / ((y[ok] - y[ok].mean()) ** 2).sum())

    def auc(fc: pd.DataFrame, label: str) -> float:
        yv = make_event_label(data, label).reindex(fc.index)
        ok = yv.notna()
        return float(roc_auc_score(yv[ok].astype(int), fc["p_down"][ok]))

    aucs = {n: auc(fcs[n], FORECASTS[n].label) for n in FORECASTS}
    base_rates = {k: float(make_event_label(data, k).reindex(idx).mean()) for k in c["labels"]}
    H: dict[str, Any] = {}
    H["H1"] = {"vol_r2_har": r2(vols["har"]["log_vol_hat"]),
               "vol_r2_lgbm": r2(vols["lgbm"]["log_vol_hat"]),
               "drawdown_auc": aucs["drawdown"], "primary_down_auc": aucs["primary"],
               "aucs": aucs, "base_rates": base_rates}
    H["H1"]["pass"] = bool(H["H1"]["vol_r2_har"] > 0.3 and H["H1"]["drawdown_auc"] >= 0.60)
    s = {n: summarize(b)["sharpe"] for n, b in runs.items()}
    dd = {n: summarize(b)["max_dd"] for n, b in runs.items()}
    H["H2"] = {"sharpe_t03": s["t03_regime_mult"], "sharpe_t01": s["t01_vol_har"],
               "maxdd_t03": dd["t03_regime_mult"], "maxdd_t01": dd["t01_vol_har"]}
    H["H2"]["pass"] = bool(s["t03_regime_mult"] > s["t01_vol_har"]
                           and dd["t03_regime_mult"] > dd["t01_vol_har"])
    H["H3"] = paired_sharpe_bootstrap(runs["t05_full"]["excess"],
                                      runs["t03_regime_mult"]["excess"])
    H["H3"]["pass"] = bool(H["H3"]["p_value"] < 0.10)
    H["H4"] = short_stats(runs["t05_full"])
    H["H4"]["pass"] = bool(H["H4"]["short_excess_sum"] > 0)
    for hk, tk in (("H5", "t10_no_rates_fed"), ("H6", "t11_no_credit"),
                   ("H7", "t12_no_liquidity"), ("H8", "t13_no_positioning")):
        b = paired_sharpe_bootstrap(runs["t05_full"]["excess"], runs[tk]["excess"])
        H[hk] = {"trial": tk, "sharpe_without": s[tk], "sharpe_full": s["t05_full"],
                 "bootstrap_p": b["p_value"], "supported": bool(s[tk] < s["t05_full"])}

    # 4. final selection and gates
    final = "t05_full" if H["H4"]["pass"] else "t06_full_no_short"
    selection_note = ("primary trial 5" if final == "t05_full"
                      else "H4 failed: pre-agreed fallback to trial 6 (no shorts)")
    sel_names = [t.name for t in TRIALS]
    vt = runs["t01_vol_har"]["net"]
    active = pd.DataFrame({n: runs[n]["net"] - vt for n in sel_names if n != "t01_vol_har"})
    trial_sr = (active.mean() / active.std()).to_numpy()
    n_trials = max(PLANNED_TRIALS, n_selection_trials())
    excess_all = pd.DataFrame({n: runs[n]["excess"] for n in sel_names})
    pbo = pbo_cscv(excess_all)
    bh_s, bh_dd = summarize(bh)["sharpe"], summarize(bh)["max_dd"]

    def g2(name: str) -> dict[str, Any]:
        act = runs[name]["net"] - vt
        d = (deflated_sharpe(act, trial_sr, n_trials) if name != "t01_vol_har"
             else {"dsr": 0.0})
        chk = {"sharpe": s[name], "beats_buy_hold_sharpe": bool(s[name] > bh_s),
               "beats_vol_target_sharpe": bool(s[name] > s["t01_vol_har"]),
               "max_dd": dd[name], "max_dd_limit": 0.6 * bh_dd,
               "max_dd_ok": bool(dd[name] >= 0.6 * bh_dd),
               "dsr_active_vs_vol_target": d["dsr"], "dsr_ok": bool(d["dsr"] >= 0.90),
               "pbo": pbo["pbo"], "pbo_ok": bool(pbo["pbo"] < 0.5)}
        chk["pass"] = all(chk[k] for k in ("beats_buy_hold_sharpe", "beats_vol_target_sharpe",
                                           "max_dd_ok", "dsr_ok", "pbo_ok"))
        chk["dsr_detail"] = d
        return chk

    g2_all = {n: g2(n) for n in sel_names}
    switched = None
    if not g2_all[final]["pass"]:
        passing = [n for n in sel_names if g2_all[n]["pass"]]
        if passing:
            switched = max(passing, key=lambda n: s[n])
            selection_note += f"; failed G2, switched to {switched} (reported)"
            final = switched
    G1 = {"H1": H["H1"]["pass"], "H3": H["H3"]["pass"]}
    G1["pass"] = bool(all(G1.values()))
    G2 = g2_all[final]

    # 5. sensitivities on the final trial (diagnostic, not selection)
    ftr = next(t for t in TRIALS if t.name == final)
    fex = paths[final]["exposure"]
    sens = {
        "cost5": run_backtest(fex, data.close.loc[idx], data.cash_pct.loc[idx], stress_cost,
                              borrow_fee_annual=fee),
        "delay1": run_backtest(fex, data.close.loc[idx], data.cash_pct.loc[idx], cost,
                               delay_days=1, borrow_fee_annual=fee),
        "borrow1pct": run_backtest(fex, data.close.loc[idx], data.cash_pct.loc[idx], cost,
                                   borrow_fee_annual=0.01),
    }
    semi_vol = vol_run(ftr.vol, data, retrain_months=6)
    semi_fc = None
    if ftr.forecast:
        semi_fc, _ = forecast_run(
            ForecastSpec(f"{ftr.forecast}_semi", FORECASTS[ftr.forecast].label,
                         FORECASTS[ftr.forecast].groups, 6), data, cache)
    semi_ex = build_exposure(ftr, semi_vol, semi_fc, probs)
    sens["semiannual"] = run_backtest(semi_ex["exposure"], data.close.loc[idx],
                                      data.cash_pct.loc[idx], cost, borrow_fee_annual=fee)
    for k, bt in sens.items():
        log_trial(f"c2_{final}_{k}", {"cycle": 2, "sensitivity": k, "trial": final},
                  _m(bt), "diagnostic")

    # 6. descriptive: per-regime behaviour, drivers per regime
    state = probs.idxmax(axis=1).str[-1].astype(float).shift(1)
    per_regime = {"final": by_group(runs[final], state).round(4),
                  "buy_hold": by_group(bh, state).round(4)}
    exp_by_regime = paths[final]["exposure"].groupby(state.reindex(idx)).agg(
        ["mean", lambda x: (x < 0).mean()]).rename(columns={"<lambda_0>": "share_short"})
    imp = imps["primary"].drop(columns="fold").groupby("regime").mean()
    drivers = {int(k): (row.dropna() / row.dropna().sum()).sort_values(ascending=False)
               .head(8).round(3).to_dict() for k, row in imp.iterrows()}
    boot = block_bootstrap(runs[final]["excess"], runs[final]["net"])

    results = {
        "generated": pd.Timestamp.now(tz="UTC").isoformat(),
        "oos_period": [str(idx.min().date()), str(idx.max().date())],
        "costs": {"bps_per_side": cost, "borrow_fee_annual": fee},
        "trials": {n: _m(b) for n, b in runs.items()},
        "baselines": {k: _m(v) for k, v in base.items()},
        "hypotheses": H,
        "final": final, "selection_note": selection_note,
        "gates": {"G1": G1, "G2": G2, "G2_all_trials": {n: {k: v for k, v in g.items()
                                                             if k != "dsr_detail"}
                                                         for n, g in g2_all.items()}},
        "overfitting": {"pbo": pbo, "n_trials_for_dsr": n_trials,
                        "logged_selection_trials": n_selection_trials(), "bootstrap": boot},
        "sensitivity": {k: _m(v) for k, v in sens.items()},
        "per_regime": {k: v.reset_index(names="state").to_dict("records")
                       for k, v in per_regime.items()},
        "exposure_by_regime": exp_by_regime.round(3).reset_index(names="state")
        .to_dict("records"),
        "drivers_by_regime": drivers,
        "runtime_s": round(time.time() - t0, 1),
    }
    RESULTS.write_text(json.dumps(results, indent=2, default=str))
    write_chart({f"Cycle 2 final (trial {int(final[1:3])})": runs[final], "Buy and hold": bh,
                 "Vol target (trial 1)": runs["t01_vol_har"]}, path=CHART,
                note="Growth of $1 after 3 bp per side costs, 0.30%/yr short borrow fee, "
                     "T-bill interest on uninvested cash. Research window only; the 2022+ holdout "
                     "is not shown.")
    log.info("final %s; G1 %s G2 %s; wrote %s (%.0fs)", final, G1["pass"], G2["pass"],
             RESULTS, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
