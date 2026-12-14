"""Phase 4 holdout check for the risk monitor (``research/holdout_plan.md``).

Real run (once; needs the holdout unlocked by the user)::

    REGIME_PHASE=4 uv run python -m regime.backtest.holdout_check

Dry run on research data only (2019-2021 stands in for the holdout; nothing is locked)::

    uv run python -m regime.backtest.holdout_check --dry-run

The real run writes ``research/holdout_results.json``, ``research/holdout_report.md``,
``research/holdout_equity.html`` and ``research/holdout_run.lock``; it refuses to run again
once the lock file exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from regime.backtest.cycle2 import (
    FORECASTS,
    TRIALS,
    _m,
    build_exposure,
    cfg2,
    forecast_run,
    make_event_label,
    vol_run,
)
from regime.backtest.engine import run_backtest
from regime.backtest.report import write_chart
from regime.backtest.research import baselines
from regime.backtest.trials import log_trial, n_selection_trials
from regime.backtest.walk_forward import HMMCache, research_data
from regime.calendar import trading_days
from regime.config import DATA_DIR, PROJECT_ROOT, load_config
from regime.features.inputs import load_inputs
from regime.features.library import REQUIRED_SERIES
from regime.holdout import HoldoutLockedError, holdout_start, is_unlocked
from regime.models.labels import forward_realized_vol
from regime.store import Store

log = logging.getLogger(__name__)
RESEARCH = PROJECT_ROOT / "research"
LOCK = RESEARCH / "holdout_run.lock"
DRY_START, DRY_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2021-12-31")
FINAL_TRIAL = "t06_full_no_short"


def latest_close(store: Store) -> pd.Timestamp:
    rows = store.read_asof(pd.Timestamp.now(tz="UTC"), ["SPY:adj_close"])
    return pd.Timestamp(rows["obs_date"].max()).normalize()


def evaluate(data: Any, idx: pd.DatetimeIndex, first_test: pd.Timestamp) -> dict[str, Any]:
    """Run the frozen components over ``idx`` and test claims C1-C4 (holdout_plan.md)."""
    c = cfg2()
    cost = float(load_config("model")["backtest"]["cost_bps_per_side"])
    fee = float(c["borrow_fee_annual"])
    cache = HMMCache()
    vol = vol_run("har", data, first_test=first_test)
    fc, imp = forecast_run(FORECASTS["primary"], data, cache, first_test=first_test)
    vol, fc = vol.reindex(idx), fc.reindex(idx)
    probs = fc.filter(like="regime_p")
    trial = next(t for t in TRIALS if t.name == FINAL_TRIAL)
    t1 = next(t for t in TRIALS if t.name == "t01_vol_har")
    close, cash = data.close.loc[idx], data.cash_pct.loc[idx]
    runs = {k: v for k, v in baselines(data, idx, cost).items()}
    runs["har_vol_target_t01"] = run_backtest(build_exposure(t1, vol, None, probs)["exposure"],
                                              close, cash, cost, borrow_fee_annual=fee)
    runs["cycle2_final_t06"] = run_backtest(build_exposure(trial, vol, fc, probs)["exposure"],
                                            close, cash, cost, borrow_fee_annual=fee)
    m = {k: _m(v) for k, v in runs.items()}
    bh, vt = m["buy_hold"], m["vol_target_buy_hold"]

    # C1 vol targeting controls risk
    c1 = {"realised_vol": vt["vol"], "max_dd": vt["max_dd"], "max_dd_limit": 0.6 * bh["max_dd"]}
    c1["pass"] = bool(0.09 <= vt["vol"] <= 0.15 and vt["max_dd"] >= 0.6 * bh["max_dd"])
    # C2 vol forecast
    h = int(c["horizon"])
    y = np.log(forward_realized_vol(data.close, h).reindex(idx).clip(lower=0.02))
    ok = y.notna() & vol["log_vol_hat"].notna()
    sse = ((y[ok] - vol["log_vol_hat"][ok]) ** 2).sum()
    r2 = float(1 - sse / ((y[ok] - y[ok].mean()) ** 2).sum())
    c2 = {"r2_log_vol": r2, "n": int(ok.sum()), "pass": bool(r2 >= 0.20)}
    # C3 regime labels: forward vol rises with the regime number
    state = probs.idxmax(axis=1).str[-1].astype(int)
    fwd_vol = forward_realized_vol(data.close, h).reindex(idx)
    g = pd.DataFrame({"state": state, "fwd_vol": fwd_vol}).dropna()
    counts = g["state"].value_counts().sort_index()
    by = g.groupby("state")["fwd_vol"].mean()[counts[counts >= 20].index]
    c3 = {"days_by_state": counts.to_dict(), "fwd_vol_by_state": by.round(4).to_dict(),
          "pass": bool(len(by) >= 2 and by.is_monotonic_increasing)}
    # C4 downside probability
    yd = make_event_label(data, "down").reindex(idx)
    okd = yd.notna() & fc["p_down"].notna()
    auc = float(roc_auc_score(yd[okd].astype(int), fc["p_down"][okd]))
    c4 = {"auc": auc, "n": int(okd.sum()), "base_rate": float(yd[okd].mean()),
          "pass": bool(auc >= 0.55)}
    # spec G3 for the cycle 2 final configuration (recorded only)
    f6 = m["cycle2_final_t06"]
    g3 = {"sharpe": f6["sharpe"], "vol_target_sharpe": vt["sharpe"], "max_dd": f6["max_dd"],
          "buy_hold_max_dd": bh["max_dd"],
          "pass": bool(f6["sharpe"] >= vt["sharpe"] and f6["max_dd"] >= bh["max_dd"])}
    yearly = pd.DataFrame({k: (1 + v["net"]).groupby(v.index.year).prod() - 1
                           for k, v in runs.items()}).round(4)
    return {"period": [str(idx.min().date()), str(idx.max().date())], "days": len(idx),
            "costs": {"bps_per_side": cost, "borrow_fee_annual": fee},
            "metrics": m, "claims": {"C1": c1, "C2": c2, "C3": c3, "C4": c4},
            "G3_cycle2_final": g3, "yearly": {str(k): v for k, v in yearly.T.to_dict().items()},
            "selection_trials_logged": n_selection_trials(), "trials_counted": 31,
            "_runs": runs}


def write_report(res: dict[str, Any], path: Path) -> None:
    cl = res["claims"]

    def pf(b: bool) -> str:
        return "PASS" if b else "FAIL"

    cols = [("sharpe", "Sharpe", "{:.2f}"), ("cagr", "CAGR", "{:.1%}"), ("vol", "Vol", "{:.1%}"),
            ("max_dd", "Max DD", "{:.1%}"), ("avg_exposure", "Avg exp.", "{:.2f}")]
    rows = "\n".join(f"| {k} | " + " | ".join(f.format(v[c]) for c, _, f in cols) + " |"
                     for k, v in res["metrics"].items())
    g3 = res["G3_cycle2_final"]
    years = sorted(next(iter(res["yearly"].values())).keys()) if res["yearly"] else []
    yr = "\n".join(f"| {k} | " + " | ".join(f"{res['yearly'][k][y]:.1%}" for y in years) + " |"
                   for k in res["yearly"])
    md = f"""# Holdout check (Phase 4): risk monitor

Plan: `holdout_plan.md` (frozen before this run). Period {res['period'][0]} to {res['period'][1]}
({res['days']} trading days). Costs {res['costs']['bps_per_side']:.0f} bp per side, short borrow
{res['costs']['borrow_fee_annual']:.2%}/yr. Trials: {res['selection_trials_logged']} logged
selection trials, {res['trials_counted']} counted. Run once; nothing was changed afterwards.

## Claims

- **C1 vol targeting controls risk: {pf(cl['C1']['pass'])}.** Realised vol {cl['C1']['realised_vol']:.1%}
  (band 9-15%), max drawdown {cl['C1']['max_dd']:.1%} (limit {cl['C1']['max_dd_limit']:.1%}).
- **C2 vol forecast: {pf(cl['C2']['pass'])}.** R² on log forward 20-day vol {cl['C2']['r2_log_vol']:.2f}
  (needs ≥ 0.20; research 0.33).
- **C3 regime labels: {pf(cl['C3']['pass'])}.** Mean forward 20-day vol by regime
  {cl['C3']['fwd_vol_by_state']}; days by regime {cl['C3']['days_by_state']}.
- **C4 downside probability: {pf(cl['C4']['pass'])}.** AUC {cl['C4']['auc']:.3f} (needs ≥ 0.55; base
  rate {cl['C4']['base_rate']:.1%}).

Spec G3 for the cycle 2 final configuration (recorded only): **{pf(g3['pass'])}**. Sharpe
{g3['sharpe']:.2f} vs vol target {g3['vol_target_sharpe']:.2f}; max DD {g3['max_dd']:.1%} vs
buy-and-hold {g3['buy_hold_max_dd']:.1%}.

## Strategies on the holdout (after costs)

| | {' | '.join(c[1] for c in cols)} |
|---|{'---|' * len(cols)}
{rows}

## Calendar-year returns

| | {' | '.join(str(y) for y in years)} |
|---|{'---|' * len(years)}
{yr}
"""
    path.write_text(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="Use 2019-2021 (research data) in place of the holdout")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_dir = DATA_DIR / "research" / ("holdout_dry" if args.dry_run else "holdout")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        first, prefix = DRY_START, out_dir / "dry_"
    else:
        if not is_unlocked():
            raise HoldoutLockedError("The holdout is locked. The user runs this step with "
                                     "REGIME_PHASE=4 (see research/holdout_plan.md).")
        if LOCK.exists():
            raise SystemExit(f"Holdout already run ({LOCK.read_text().strip()}). It is read once.")
        first, prefix = holdout_start(), RESEARCH / "holdout_"
    cfg = load_config("model")["features"]
    with Store(read_only=True) as st:
        end = DRY_END if args.dry_run else latest_close(st)
        dates = trading_days(cfg["build_start"], end)
        inputs = load_inputs(st, dates[-1], list(REQUIRED_SERIES))
    data = research_data(inputs, dates)
    idx = data.dates[data.dates >= first]
    log.info("evaluating %s to %s (%d days)", idx.min().date(), idx.max().date(), len(idx))
    res = evaluate(data, idx, first)
    runs = res.pop("_runs")
    res["generated"] = pd.Timestamp.now(tz="UTC").isoformat()
    res["dry_run"] = args.dry_run
    Path(f"{prefix}results.json").write_text(json.dumps(res, indent=2, default=str))
    write_report(res, Path(f"{prefix}report.md"))
    write_chart({"Vol target (rv20)": runs["vol_target_buy_hold"],
                 "Buy and hold": runs["buy_hold"], "Cycle 2 final (trial 6)":
                 runs["cycle2_final_t06"]}, path=Path(f"{prefix}equity.html"),
                note="Holdout check (2022+ unless dry run). Growth of $1 after 3 bp per side "
                     "costs and T-bill interest on uninvested cash.")
    if not args.dry_run:
        LOCK.write_text(f"run {res['generated']} on {res['period'][0]}..{res['period'][1]}\n")
        log_trial("holdout_check", {"phase": 4, "plan": "research/holdout_plan.md"},
                  {k: v["sharpe"] for k, v in res["metrics"].items()}, "holdout")
    log.info("claims: %s", {k: v["pass"] for k, v in res["claims"].items()})
    print(f"Wrote {prefix}results.json / report.md / equity.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
