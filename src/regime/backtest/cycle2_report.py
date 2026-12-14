"""Cycle 2 report: ``uv run python -m regime.backtest.cycle2_report``.

Reads ``research/cycle2_results.json``; writes ``research/cycle2_report.md``.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from regime.backtest.cycle2 import REPORT, RESULTS

COLS = [("sharpe", "Sharpe", "{:.2f}"), ("cagr", "CAGR", "{:.1%}"), ("vol", "Vol", "{:.1%}"),
        ("max_dd", "Max DD", "{:.1%}"), ("avg_exposure", "Avg exp.", "{:.2f}"),
        ("pct_days_short", "% days short", "{:.1%}"),
        ("short_excess_sum", "Short P&L (sum)", "{:+.1%}"),
        ("turnover_per_year", "Turnover/yr", "{:.1f}")]


def _f(fmt: str, v: Any) -> str:
    try:
        return fmt.format(v) if v is not None else "–"
    except (TypeError, ValueError):
        return str(v)


def table(rows: dict[str, dict[str, Any]]) -> str:
    head = "| | " + " | ".join(c[1] for c in COLS) + " |\n|---|" + "---|" * len(COLS) + "\n"
    return head + "\n".join(f"| {k} | " + " | ".join(_f(f, r.get(c)) for c, _, f in COLS)
                            + " |" for k, r in rows.items())


def yes(b: bool) -> str:
    return "PASS" if b else "FAIL"


def main() -> int:
    r = json.loads(RESULTS.read_text())
    H, G1, G2 = r["hypotheses"], r["gates"]["G1"], r["gates"]["G2"]
    o = r["overfitting"]
    lines = [
        "# Research cycle 2 report",
        "",
        f"Out of sample {r['oos_period'][0]} to {r['oos_period'][1]}, quarterly walk-forward. "
        f"Costs: {r['costs']['bps_per_side']:.0f} bp per side, short borrow "
        f"{r['costs']['borrow_fee_annual']:.2%}/yr. Trials counted for the Deflated Sharpe: "
        f"{o['n_trials_for_dsr']} (logged selection trials: {o['logged_selection_trials']}). "
        "The holdout (2022+) was not read.",
        "",
        f"**Final configuration:** `{r['final']}` ({r['selection_note']}).",
        "",
        f"**G1 (forecast skill): {yes(G1['pass'])}.** "
        f"**G2 (vs benchmarks): {yes(G2['pass'])}.**",
        "",
        "## Trials and baselines",
        "",
        table({**r["trials"], **{f"baseline: {k}": v for k, v in r["baselines"].items()}}),
        "",
        "## Hypotheses",
        "",
        f"- **H1 risk is forecastable: {yes(H['H1']['pass'])}.** Vol R² (log, OOS) HAR "
        f"{H['H1']['vol_r2_har']:.2f} (needs > 0.30), LightGBM {H['H1']['vol_r2_lgbm']:.2f}. "
        f"Drawdown-event AUC {H['H1']['drawdown_auc']:.3f} (needs ≥ 0.60). Primary "
        f"P(20d return < −2%) AUC {H['H1']['primary_down_auc']:.3f}.",
        f"- **H2 regimes add to vol targeting: {yes(H['H2']['pass'])}.** Sharpe "
        f"{H['H2']['sharpe_t03']:.2f} vs {H['H2']['sharpe_t01']:.2f}; max DD "
        f"{H['H2']['maxdd_t03']:.1%} vs {H['H2']['maxdd_t01']:.1%}.",
        f"- **H3 the forecast adds to regimes: {yes(H['H3']['pass'])}.** Sharpe difference "
        f"trial 5 − trial 3 = {H['H3']['sharpe_diff']:+.2f}, bootstrap p = "
        f"{H['H3']['p_value']:.3f} (needs < 0.10), 90% CI {H['H3']['ci90'][0]:+.2f} to "
        f"{H['H3']['ci90'][1]:+.2f}.",
        f"- **H4 shorts pay: {yes(H['H4']['pass'])}.** Days short "
        f"{H['H4']['pct_days_short']:.1%}, summed short excess return "
        f"{H['H4']['short_excess_sum']:+.2%}, {H['H4']['short_spells']} short spells, worst "
        f"spell {H['H4']['worst_short_spell']:+.2%}.",
    ]
    names = {"H5": "Fed/rates", "H6": "credit", "H7": "liquidity", "H8": "positioning"}
    for k, nm in names.items():
        h = H[k]
        lines.append(f"- **{k} {nm} matters: {'supported' if h['supported'] else 'not supported'}"
                     f".** Sharpe without it {h['sharpe_without']:.2f} vs full "
                     f"{h['sharpe_full']:.2f} (bootstrap p {h['bootstrap_p']:.2f}).")
    lines += [
        "",
        "AUC by forecast: " + ", ".join(f"{k} {v:.3f}" for k, v in H["H1"]["aucs"].items())
        + ". Base rates: " + ", ".join(f"{k} {v:.1%}" for k, v in H["H1"]["base_rates"].items())
        + ".",
        "",
        "## Gate G2 detail (final configuration)",
        "",
        f"- Sharpe {G2['sharpe']:.2f}; beats buy-and-hold: {G2['beats_buy_hold_sharpe']}; "
        f"beats vol target: {G2['beats_vol_target_sharpe']}",
        f"- Max DD {G2['max_dd']:.1%} vs limit {G2['max_dd_limit']:.1%}: {G2['max_dd_ok']}",
        f"- Deflated Sharpe of active returns vs vol target: "
        f"{G2['dsr_active_vs_vol_target']:.3f} (needs ≥ 0.90)",
        f"- PBO across the 15 trials: {G2['pbo']:.2f} (needs < 0.5)",
        f"- Bootstrap 90% CI of the final Sharpe: {o['bootstrap']['sharpe_ci'][0]:.2f} to "
        f"{o['bootstrap']['sharpe_ci'][1]:.2f}",
        "",
        "Trials passing G2: " + (", ".join(k for k, v in r["gates"]["G2_all_trials"].items()
                                           if v["pass"]) or "none") + ".",
        "",
        "## Sensitivity (final configuration, not selection trials)",
        "",
        table(r["sensitivity"]),
        "",
        "## Behaviour by HMM regime (final configuration)",
        "",
        "| Regime | Avg exposure | Share of days short |",
        "|---|---|---|",
    ]
    lines += [f"| {int(e['state'])} | {e['mean']:.2f} | {e['share_short']:.1%} |"
              for e in r["exposure_by_regime"]]
    lines += ["", "## Downside-model drivers by regime (share of gain importance, primary)", ""]
    for k, d in r["drivers_by_regime"].items():
        lines.append(f"- Regime {k}: " + ", ".join(f"`{f}` {v:.0%}" for f, v in d.items()))
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
