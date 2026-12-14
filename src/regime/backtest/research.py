"""Phase 3 research run: ``uv run python -m regime.backtest.research``.

Steps (all on the research window; the holdout is never read):

1. HMM state count: BIC per training window for 2-4 states; the lowest median BIC among
   counts whose average expected regime duration is at least ``MIN_DURATION`` days.
2. Variants a-d at that state count (selection trials), plus the four baselines.
3. Sensitivity on the best variant (horizon 5/20, triple-barrier label, thresholds +-0.02,
   semiannual retraining, vol targeting: selection trials; cost 5 bp and one-day delay:
   diagnostics of the same model).
4. Label-permutation test, purged k-fold view, calibration, regime diagnostics.
5. Deflated Sharpe, PBO (CSCV), block-bootstrap CIs; gates G1 and G2.

Outputs: ``data/research/`` (run artifacts, gitignored), ``research/phase3_results.json``,
``research/phase3_report.md``, ``research/trials/trials.jsonl``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from regime.backtest.engine import run_backtest
from regime.backtest.metrics import by_group, summarize
from regime.backtest.overfitting import block_bootstrap, deflated_sharpe, pbo_cscv, purged_kfold
from regime.backtest.trials import log_trial, n_selection_trials, read_trials
from regime.backtest.walk_forward import (
    HMM_START,
    SAMPLE_START,
    VARIANTS,
    HMMCache,
    ResearchData,
    RunConfig,
    RunResult,
    folds,
    make_labels,
    regime_columns,
    research_data,
    run_walk_forward,
    signal_columns,
)
from regime.config import DATA_DIR, PROJECT_ROOT, load_config
from regime.features.build import research_dates, research_inputs
from regime.models.baselines import (
    buy_and_hold,
    ma200_trend,
    regime_filter,
    rule_regime,
    vol_targeted,
)
from regime.models.hmm import RegimeHMM
from regime.models.signal import GroupModel, add_canaries
from regime.store import Store

log = logging.getLogger(__name__)
OUT_DIR = DATA_DIR / "research"
RESULTS = PROJECT_ROOT / "research" / "phase3_results.json"
MIN_DURATION = 10.0  # trading days: regimes should last weeks, not days


# ----------------------------------------------------------------------------- helpers
def _metrics(bt: pd.DataFrame) -> dict[str, float]:
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in summarize(bt).items()}


def _save_run(r: RunResult) -> None:
    d = OUT_DIR / r.config.name
    d.mkdir(parents=True, exist_ok=True)
    r.oos.to_parquet(d / "oos.parquet")
    r.shap.to_parquet(d / "shap.parquet")
    r.backtest.to_parquet(d / "backtest.parquet")
    r.importance.to_parquet(d / "importance.parquet")
    r.fold_info.to_parquet(d / "folds.parquet")


def choose_n_states(data: ResearchData, months: int) -> tuple[int, pd.DataFrame]:
    """BIC and durations per training window; pick the state count (training data only)."""
    regime_X = data.features[regime_columns()]
    cfg = load_config("model")["regime"]
    rows = []
    for test_start, _ in folds(data.dates, months):
        train = regime_X[(regime_X.index >= HMM_START) & (regime_X.index < test_start)]
        for n in cfg["n_states_candidates"]:
            m = RegimeHMM(n, cfg["covariance_type"]).fit(train)
            rows.append({"test_start": test_start, "n_states": n, "bic": m.bic(),
                         "min_duration": float(m.expected_durations().min()),
                         "mean_duration": float(m.expected_durations().mean())})
    diag = pd.DataFrame(rows)
    summ = diag.groupby("n_states").agg(median_bic=("bic", "median"),
                                        mean_min_duration=("min_duration", "mean"))
    ok = summ[summ["mean_min_duration"] >= MIN_DURATION]
    chosen = int((ok if len(ok) else summ)["median_bic"].idxmin())
    return chosen, summ.reset_index()


def baselines(data: ResearchData, index: pd.DatetimeIndex, cost: float) -> dict[str, pd.DataFrame]:
    f = data.features
    target = float(load_config("model")["signal"]["position"]["vol_target_annual"])
    paths = {
        "buy_hold": buy_and_hold(f.index),
        "vol_target_buy_hold": vol_targeted(f["rv20"], target),
        "ma200_trend": ma200_trend(f),
        "rule_regime_filter": regime_filter(f),
    }
    return {k: run_backtest(v.loc[index], data.close.loc[index], data.cash_pct.loc[index], cost)
            for k, v in paths.items()}


def regime_diagnostics(data: ResearchData, best: RunResult, n_states: int,
                       cache: HMMCache) -> dict[str, Any]:
    """Durations, switches, forward return/vol per regime and refit stability (OOS)."""
    probs = best.oos.filter(like="regime_p")
    if probs.empty:  # best variant has no HMM input: rebuild OOS probabilities
        parts = []
        for (n, start), p in sorted(cache.store.items()):
            if n == n_states:
                end = next((e for s, e in folds(data.dates, best.config.retrain_months)
                            if s == start), None)
                parts.append(p.loc[start:end])
        probs = pd.concat(parts)
    state = probs.idxmax(axis=1).str.replace("regime_p", "").astype(int)
    runs = (state != state.shift()).cumsum()
    durations = state.groupby(runs).size()
    years = len(state) / 252
    fwd = np.log(data.close.shift(-10) / data.close).reindex(state.index)
    per_state = pd.DataFrame({
        "share_of_days": state.value_counts(normalize=True).sort_index(),
        "fwd10_mean": fwd.groupby(state).mean(),
        "fwd10_hit": (fwd > 0).groupby(state).mean(),
        "rv20_median": data.features["rv20"].reindex(state.index).groupby(state).median(),
    })
    # stability: how often consecutive refits agree on the most likely state, over the
    # shared history up to the earlier refit's test end
    keys = sorted(k for k in cache.store if k[0] == n_states)
    agree = []
    for (_, s1), (_, s2) in zip(keys[:-1], keys[1:], strict=True):
        a = cache.store[(n_states, s1)].idxmax(axis=1)
        b = cache.store[(n_states, s2)].reindex(a.index).idxmax(axis=1)
        agree.append(float((a == b).mean()))
    means = cache.info[keys[-1]]
    return {
        "n_states": n_states,
        "avg_duration_days": float(durations.mean()),
        "median_duration_days": float(durations.median()),
        "switches_per_year": float((len(durations) - 1) / years),
        "per_state": per_state.round(4).reset_index(names="state").to_dict("records"),
        "refit_agreement_mean": float(np.mean(agree)),
        "refit_agreement_min": float(np.min(agree)),
        "last_fit_state_means": pd.DataFrame(means["means"], columns=means["columns"])
        .round(3).to_dict("records"),
        "last_fit_expected_durations": np.round(means["durations"], 1).tolist(),
    }


def purged_kfold_view(data: ResearchData, cfg: RunConfig, k: int = 6) -> list[dict[str, Any]]:
    """Second view: purged k-fold with embargo, fixed default parameters, no regime input."""
    sig = load_config("model")["signal"]
    y = make_labels(data, cfg)
    mask = (data.dates >= SAMPLE_START) & y.notna().to_numpy()
    X = add_canaries(data.features[signal_columns()], int(sig["canary_features"]), cfg.seed)[mask]
    yy = y[mask].astype(int)
    out = []
    for tr, te in purged_kfold(len(X), k, cfg.horizon, embargo=cfg.horizon):
        m = GroupModel(sig["param_grid"][0], sig["fixed_params"], cfg.seed).fit(
            X.iloc[tr], yy.iloc[tr])
        p = m.predict_proba(X.iloc[te])
        base = np.full(len(te), yy.iloc[tr].mean())
        out.append({"test_start": str(X.index[te[0]].date()),
                    "test_end": str(X.index[te[-1]].date()),
                    "auc": float(roc_auc_score(yy.iloc[te], p)),
                    "logloss": float(log_loss(yy.iloc[te], p, labels=[0, 1])),
                    "logloss_base_rate": float(log_loss(yy.iloc[te], base, labels=[0, 1]))})
    return out


def calibration(data: ResearchData, r: RunResult) -> dict[str, Any]:
    y = make_labels(data, r.config).reindex(r.oos.index)
    ok = y.notna()
    p, yy = r.oos["proba"][ok], y[ok].astype(int)
    bins = pd.cut(p, [0, .4, .5, .55, .6, .65, .7, 1.0])
    rel = pd.DataFrame({"mean_pred": p.groupby(bins, observed=True).mean(),
                        "observed": yy.groupby(bins, observed=True).mean(),
                        "n": yy.groupby(bins, observed=True).size()})
    return {"auc": float(roc_auc_score(yy, p)), "brier": float(brier_score_loss(yy, p)),
            "brier_base_rate": float(brier_score_loss(yy, np.full(len(yy), yy.mean()))),
            "base_rate": float(yy.mean()),
            "reliability": rel.round(4).reset_index(names="bin").astype({"bin": str})
            .to_dict("records")}


# ----------------------------------------------------------------------------- main
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("regime.backtest.walk_forward").setLevel(logging.INFO)
    t0 = time.time()
    with Store(read_only=True) as s:
        inputs = research_inputs(s)
    data = research_data(inputs, research_dates())
    bt_cfg = load_config("model")["backtest"]
    cost, stress = float(bt_cfg["cost_bps_per_side"]), float(bt_cfg["stress_cost_bps_per_side"])
    cache = HMMCache()
    results: dict[str, Any] = {"generated": pd.Timestamp.now(tz="UTC").isoformat()}

    # 1. state count
    n_states, bic = choose_n_states(data, 3)
    results["hmm_selection"] = {"chosen": n_states, "min_duration_rule_days": MIN_DURATION,
                                "table": bic.round(2).to_dict("records")}
    log.info("HMM states chosen: %d\n%s", n_states, bic)

    runs: dict[str, RunResult] = {}

    def run(cfg: RunConfig, kind: str) -> RunResult:
        t = time.time()
        r = run_walk_forward(cfg, data, cache)
        runs[cfg.name] = r
        _save_run(r)
        m = _metrics(r.backtest)
        log_trial(cfg.name, cfg.as_dict(), m, kind)
        log.info("%-28s Sharpe %.3f  CAGR %.3f  maxDD %.3f  (%.0fs)", cfg.name, m["sharpe"],
                 m["cagr"], m["max_dd"], time.time() - t)
        return r

    # 2. variants
    for v in VARIANTS:
        run(RunConfig(name=v, variant=v, n_states=n_states, cost_bps=cost), "selection")
    oos_index = runs[VARIANTS[0]].backtest.index
    base = baselines(data, runs[VARIANTS[0]].oos.index, cost)
    for k, bt in base.items():
        log_trial(k, {"baseline": k, "cost_bps": cost}, _metrics(bt), "baseline")
    variant_sharpe = {v: summarize(runs[v].backtest)["sharpe"] for v in VARIANTS}
    best_name = max(variant_sharpe, key=variant_sharpe.get)
    best = runs[best_name]
    log.info("Best variant: %s", best_name)

    # 3. sensitivity
    bc = best.config
    sens = [
        (replace(bc, name="sens_h5", horizon=5), "selection"),
        (replace(bc, name="sens_h20", horizon=20), "selection"),
        (replace(bc, name="sens_triple_barrier", label="triple_barrier"), "selection"),
        (replace(bc, name="sens_thr_up", threshold_shift=0.02), "selection"),
        (replace(bc, name="sens_thr_down", threshold_shift=-0.02), "selection"),
        (replace(bc, name="sens_semiannual", retrain_months=6), "selection"),
        (replace(bc, name="sens_vol_target", vol_target=True), "selection"),
        (replace(bc, name="sens_cost5", cost_bps=stress), "diagnostic"),
        (replace(bc, name="sens_delay1", delay_days=1), "diagnostic"),
    ]
    for cfg, kind in sens:
        run(cfg, kind)

    # 4. permutation, k-fold, calibration, regimes
    perm = [run(replace(bc, name=f"perm_{s}", permute_labels=True, seed=100 + s), "diagnostic")
            for s in range(3)]
    kfold = purged_kfold_view(data, bc)
    calib = calibration(data, best)
    regimes = regime_diagnostics(data, best, n_states, cache)

    # per-regime performance (rule regime and HMM state at the start of each day)
    rule_state = rule_regime(data.features).shift(1)
    per_regime = {
        "best_by_rule_regime": by_group(best.backtest, rule_state).round(4),
        "buy_hold_by_rule_regime": by_group(base["buy_hold"], rule_state).round(4),
    }
    probs = best.oos.filter(like="regime_p")
    if not probs.empty:
        hstate = probs.idxmax(axis=1).str.replace("regime_p", "").astype(float).shift(1)
        per_regime["best_by_hmm_state"] = by_group(best.backtest, hstate).round(4)
        per_regime["buy_hold_by_hmm_state"] = by_group(base["buy_hold"], hstate).round(4)

    # 5. overfitting
    sel = [t for t in read_trials() if t["kind"] == "selection"]
    sel_names = sorted({t["name"] for t in sel} & set(runs))
    excess = pd.DataFrame({n: runs[n].backtest["excess"] for n in sel_names}).dropna()
    trial_sr = (excess.mean() / excess.std()).to_numpy()
    n_trials = n_selection_trials()
    dsr = deflated_sharpe(best.backtest["excess"], trial_sr, n_trials)
    pbo = pbo_cscv(excess)
    boot = block_bootstrap(best.backtest["excess"], best.backtest["net"])
    importance = best.importance.mean().sort_values(ascending=False)
    canary_rank = [int(list(importance.index).index(c)) + 1 for c in importance.index
                   if c.startswith("canary")]

    # gates
    leak = "run `uv run pytest -m leakage` (reported separately)"
    best_sr = variant_sharpe[best_name]
    base_sr = {k: summarize(v)["sharpe"] for k, v in base.items()}
    g1_checks = {
        "beats_all_baselines": bool(all(best_sr > s for s in base_sr.values())),
        "dsr_gt_0.95": bool(dsr["dsr"] > 0.95),
        "pbo_lt_0.3": bool(pbo["pbo"] < 0.3),
    }
    regime_aware = max(variant_sharpe["regime_as_features"], variant_sharpe["per_regime"])
    g2 = {
        "regime_aware_best_sharpe": regime_aware,
        "no_regime_sharpe": variant_sharpe["no_regime"],
        "rule_regime_sharpe": variant_sharpe["rule_regime"],
        "hmm_beats_no_regime": bool(regime_aware > variant_sharpe["no_regime"]),
        "hmm_beats_rule_regime": bool(regime_aware > variant_sharpe["rule_regime"]),
    }
    g2["pass"] = g2["hmm_beats_no_regime"]

    results.update({
        "oos_period": [str(oos_index.min().date()), str(oos_index.max().date())],
        "cost_bps_per_side": cost,
        "variants": {v: _metrics(runs[v].backtest) for v in VARIANTS},
        "baselines": {k: _metrics(v) for k, v in base.items()},
        "best_variant": best_name,
        "sensitivity": {c.name: _metrics(runs[c.name].backtest) for c, _ in sens},
        "permutation": [_metrics(r.backtest) for r in perm],
        "purged_kfold": kfold,
        "calibration": calib,
        "regimes": regimes,
        "per_regime": {k: v.reset_index(names="regime").to_dict("records")
                       for k, v in per_regime.items()},
        "overfitting": {"dsr": dsr, "pbo": pbo, "bootstrap": boot,
                        "selection_trials_in_pbo": sel_names},
        "canaries": {"ranks": canary_rank, "n_features": len(importance)},
        "top_features": importance.head(15).round(1).to_dict(),
        "best_folds": best.fold_info.astype({"test_start": str, "test_end": str,
                                             "train_end": str}).to_dict("records"),
        "gates": {"G1": {**g1_checks, "leakage_tests": leak,
                         "pass_excluding_leakage": bool(all(g1_checks.values()))},
                  "G2": g2},
        "runtime_s": round(time.time() - t0, 1),
    })
    RESULTS.write_text(json.dumps(results, indent=2, default=str))
    log.info("Wrote %s (%.0fs)", RESULTS, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
