"""Phase 3 research report: ``uv run python -m regime.backtest.report``.

Reads ``research/phase3_results.json`` and run artifacts in ``data/research/``; writes
``research/phase3_report.md`` and ``research/phase3_equity.html``.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime.backtest.research import OUT_DIR, RESULTS, baselines
from regime.backtest.walk_forward import research_data
from regime.config import PROJECT_ROOT, load_config
from regime.features.build import research_dates, research_inputs
from regime.store import Store

REPORT = PROJECT_ROOT / "research" / "phase3_report.md"
CHART = PROJECT_ROOT / "research" / "phase3_equity.html"

COLS = [("sharpe", "Sharpe", "{:.2f}"), ("cagr", "CAGR", "{:.1%}"), ("vol", "Vol", "{:.1%}"),
        ("max_dd", "Max DD", "{:.1%}"), ("calmar", "Calmar", "{:.2f}"),
        ("sortino", "Sortino", "{:.2f}"), ("pct_invested", "% invested", "{:.0%}"),
        ("trades_per_year", "Trades/yr", "{:.1f}"), ("avg_trade_days", "Avg trade (d)",
                                                      "{:.0f}")]


def _f(fmt: str, v: Any) -> str:
    try:
        return fmt.format(v) if v is not None and not pd.isna(v) else "–"
    except (TypeError, ValueError):
        return str(v)


def table(rows: dict[str, dict[str, Any]], cols: list[tuple[str, str, str]] = COLS) -> str:
    head = "| | " + " | ".join(c[1] for c in cols) + " |\n|---|" + "---:|" * len(cols) + "\n"
    return head + "\n".join(
        f"| {name} | " + " | ".join(_f(fmt, m.get(k)) for k, _, fmt in cols) + " |"
        for name, m in rows.items())


def records_table(recs: list[dict[str, Any]], fmt: dict[str, str] | None = None) -> str:
    if not recs:
        return "_none_"
    fmt = fmt or {}
    keys = list(recs[0])
    out = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
    for r in recs:
        out += "| " + " | ".join(_f(fmt.get(k, "{}"), r[k]) if isinstance(r[k], float)
                                 and k in fmt else (f"{r[k]:.3f}" if isinstance(r[k], float)
                                                    else str(r[k])) for k in keys) + " |\n"
    return out


def yes(b: bool) -> str:
    return "PASS" if b else "FAIL"


def write_markdown(res: dict[str, Any]) -> str:
    g1, g2 = res["gates"]["G1"], res["gates"]["G2"]
    of = res["overfitting"]
    best = res["best_variant"]
    bm = res["variants"][best]
    base_rows = {f"Baseline: {k}": v for k, v in res["baselines"].items()}
    perm = res["permutation"]
    cal = res["calibration"]
    reg = res["regimes"]
    kf = pd.DataFrame(res["purged_kfold"])
    sel = res["hmm_selection"]
    md = f"""# Phase 3 research report: walk-forward results (research window only)

Out-of-sample period {res['oos_period'][0]} to {res['oos_period'][1]} (40 quarterly test
blocks, expanding training window from 2007-07, retrained every quarter). All figures are
net of {res['cost_bps_per_side']:.0f} bp per side and include cash at the 3-month T-bill
rate when flat. Trial count for the Deflated Sharpe Ratio: **{of['dsr']['n_trials']}**
selection configurations. The holdout (2022 onward) was not read.

## Gates

| Gate | Check | Result |
|---|---|---|
| G1 | Best variant beats all four baselines on Sharpe after costs | {yes(g1['beats_all_baselines'])} |
| G1 | Deflated Sharpe > 0.95 (got {of['dsr']['dsr']:.3f}) | {yes(g1['dsr_gt_0.95'])} |
| G1 | PBO < 0.3 (got {of['pbo']['pbo']:.3f}) | {yes(g1['pbo_lt_0.3'])} |
| G1 | All leakage tests pass | see "Leakage checklist" |
| **G1** | **Overall** | **{yes(g1['pass_excluding_leakage'])}** |
| G2 | Regime-aware (HMM) beats no-regime: {g2['regime_aware_best_sharpe']:.3f} vs {g2['no_regime_sharpe']:.3f} | {yes(g2['hmm_beats_no_regime'])} |
| G2 | (also) HMM beats the rule-based 2x2 regime as input: vs {g2['rule_regime_sharpe']:.3f} | {yes(g2['hmm_beats_rule_regime'])} |
| **G2** | **Overall** | **{yes(g2['pass'])}** |

## Variants and baselines

Best variant by out-of-sample Sharpe: **{best}** (Sharpe {bm['sharpe']:.2f}). Choosing the
best of four is itself a selection, which the Deflated Sharpe accounts for.

{table({**{f"Variant: {k}": v for k, v in res['variants'].items()}, **base_rows})}

Variants: `regime_as_features` = all features + HMM probabilities; `per_regime` = one model
per most-likely HMM state (pooled fallback for small states); `no_regime` = no regime input;
`rule_regime` = the 2x2 rule regime one-hot instead of the HMM. Baselines: buy and hold;
buy and hold vol-targeted to 12%; long above the 200-day MA; flat only in the 2x2 stress
cell (below the 200-day MA with VIX/VIX3M at or above 1).

## Sensitivity (best variant)

{table(res['sensitivity'])}

`sens_cost5` (5 bp per side) and `sens_delay1` (every position one day late, bounding the
close-for-15:30 proxy) evaluate the same model; the other rows change the model and count
as trials.

## Overfitting and significance

- **Deflated Sharpe Ratio**: {of['dsr']['dsr']:.3f} (daily SR {of['dsr']['sr_daily']:.4f} vs
  expected best-of-{of['dsr']['n_trials']} under the null {of['dsr']['sr0_daily']:.4f}).
- **PBO (CSCV, {of['pbo']['n_splits']} splits over {of['pbo']['n_trials']} trials)**:
  {of['pbo']['pbo']:.3f}.
- **Block bootstrap ({of['bootstrap']['ci']:.0%} CI, 20-day blocks)**: Sharpe
  {of['bootstrap']['sharpe_ci'][0]:.2f} to {of['bootstrap']['sharpe_ci'][1]:.2f}; max
  drawdown {of['bootstrap']['max_dd_ci'][0]:.1%} to {of['bootstrap']['max_dd_ci'][1]:.1%}.
- **Label permutation** (best config retrained on shuffled labels, 3 seeds): Sharpe
  {', '.join(f"{p['sharpe']:.2f}" for p in perm)}; buy and hold
  {res['baselines']['buy_hold']['sharpe']:.2f}. Shuffled labels should do no better than
  the baselines.
- **Canary features**: ranks {res['canaries']['ranks']} of {res['canaries']['n_features']}
  by mean gain importance (1 = most important).
- **Purged k-fold view** (6 folds, purge and embargo 10 days, no regime input, fixed
  parameters): mean AUC {kf['auc'].mean():.3f}; log-loss {kf['logloss'].mean():.4f} vs
  {kf['logloss_base_rate'].mean():.4f} for the base rate.
- **Calibration** (best variant, out of sample): AUC {cal['auc']:.3f}, Brier
  {cal['brier']:.4f} vs {cal['brier_base_rate']:.4f} for the base rate
  ({cal['base_rate']:.1%} of 10-day windows up). Positions use tuned thresholds on the raw
  probability, so a monotone (isotonic) calibration would not change any decision.

{records_table(cal['reliability'])}

Top features (mean gain, best variant): {', '.join(f"`{k}`" for k in res['top_features'])}.

## Regime model (Stage 1)

State count chosen from training windows only: lowest median BIC among counts whose mean
shortest expected regime lasts at least {sel['min_duration_rule_days']:.0f} trading days.
Chosen: **{sel['chosen']} states**.

{records_table(sel['table'])}

Out-of-sample regime behaviour: average regime spell {reg['avg_duration_days']:.1f} trading
days (median {reg['median_duration_days']:.0f}), {reg['switches_per_year']:.1f} switches a
year. Consecutive refits agree on the most likely state {reg['refit_agreement_mean']:.1%}
of days on average (worst {reg['refit_agreement_min']:.1%}).

{records_table(reg['per_state'])}

State means at the last refit (z-scored inputs; state 0 = lowest volatility):

{records_table(reg['last_fit_state_means'])}

## Performance by regime (regime at the start of each day)

"""
    for k, recs in res["per_regime"].items():
        rows = {f"{r['regime']:.0f}": r for r in recs}
        md += f"### {k}\n\n" + table(rows, COLS[:6]) + "\n\n"
    md += """## Leakage checklist

| Item | Where it is enforced or tested |
|---|---|
| Truncation test (200 dates) | `tests/test_data_features.py` (real data), `tests/test_features.py` (CI) |
| Availability timestamps / injected future value | `tests/test_store.py`, `tests/test_data_features.py` |
| Release lags vs ALFRED | `tests/test_data_store.py` |
| First-release values | `tests/test_store.py`, `tests/test_data_store.py`, `tests/test_features.py` |
| No full-sample statistics | rolling transforms only (`tests/test_features.py`); tuning inside each training window (`regime.models.signal.tune`) |
| Filtered HMM only | `tests/test_models.py::test_filtered_probabilities_do_not_change_when_future_is_appended` |
| Label overlap (purge, embargo) | `tests/test_models.py::test_purge_removes_overlapping_labels`, `tests/test_overfitting.py` |
| Execution timing | `tests/test_models.py::test_execution_timing_exposure_at_t_earns_t_to_t_plus_1` |
| Survivorship | not applicable: no constituent-based features (ETF ratios only) |
| Holdout lock | `tests/test_holdout_lock.py`; store reads guard every date |
| Trial log | `research/trials/trials.jsonl`, `tests/test_overfitting.py` |
| Canary features | 3 noise features in every model; ranks above |
| Timezones and calendars | `tests/test_calendar.py`, `tests/test_availability.py` |

Run `uv run pytest -m leakage` to check them all.
"""
    REPORT.write_text(md)
    return md


# ------------------------------------------------------------------------- chart
PALETTE = {"light": ["#257de0", "#f47230", "#00b894"], "dark": ["#338ced", "#e76624", "#00a888"]}


def _svg_lines(series: dict[str, pd.Series], height: int, log_scale: bool, fmt: str,
               chart_id: str) -> str:
    w, pad_l, pad_r, pad_t, pad_b = 1000, 56, 200, 14, 28
    idx = next(iter(series.values())).index
    vals = np.column_stack([s.to_numpy() for s in series.values()])
    tv = np.log(vals) if log_scale else vals
    lo, hi = np.nanmin(tv), np.nanmax(tv)
    pw, ph = w - pad_l - pad_r, height - pad_t - pad_b

    def x(i: int) -> float:
        return pad_l + i / (len(idx) - 1) * pw

    def y(v: float) -> float:
        return pad_t + (hi - v) / (hi - lo) * ph

    parts = [f"<svg id='{chart_id}' viewBox='0 0 {w} {height}' role='img'>"]
    ticks = np.linspace(lo, hi, 5)
    for t in ticks:
        lab = np.exp(t) if log_scale else t
        parts.append(f"<line class='grid' x1='{pad_l}' x2='{pad_l + pw}' y1='{y(t):.1f}' "
                     f"y2='{y(t):.1f}'/><text class='tick' x='{pad_l - 6}' y='{y(t) + 4:.1f}' "
                     f"text-anchor='end'>{fmt.format(lab)}</text>")
    years = pd.DatetimeIndex(idx).year
    for i in np.flatnonzero(np.r_[True, years[1:] != years[:-1]]):
        parts.append(f"<text class='tick' x='{x(i):.1f}' y='{height - 8}' "
                     f"text-anchor='middle'>{years[i]}</text>")
    ends = []
    for k, (name, col) in enumerate(zip(series, tv.T, strict=True)):
        step = max(1, len(col) // 900)
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(col) if i % step == 0
                       or i == len(col) - 1)
        parts.append(f"<polyline class='s{k}' points='{pts}'/>")
        ends.append([y(col[-1]), name, k])
    ends.sort()
    for j in range(1, len(ends)):  # keep end labels apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 15)
    for yy, name, k in ends:
        parts.append(f"<text class='end' x='{pad_l + pw + 8}' y='{yy + 4:.1f}'>"
                     f"<tspan class='dot{k}'>●</tspan> {html.escape(name)}</text>")
    parts.append(f"<line class='xh' x1='0' x2='0' y1='{pad_t}' y2='{pad_t + ph}' "
                 f"style='display:none'/><rect class='hit' x='{pad_l}' y='{pad_t}' "
                 f"width='{pw}' height='{ph}' data-n='{len(idx)}' data-l='{pad_l}' "
                 f"data-w='{pw}'/></svg>")
    return "".join(parts)


def write_chart(curves: dict[str, pd.DataFrame], path: Path = CHART,
                note: str = ("Growth of $1 including 3 bp per side costs and T-bill interest when flat. "
                             "Research window only; the 2022+ holdout is not shown.")) -> None:
    wealth = {k: (1 + v["net"]).cumprod() for k, v in curves.items()}
    dd = {k: s / s.cummax() - 1 for k, s in wealth.items()}
    idx = next(iter(wealth.values())).index
    data = {"dates": [d.strftime("%Y-%m-%d") for d in idx], "names": list(wealth),
            "wealth": [np.round(s.to_numpy(), 4).tolist() for s in wealth.values()],
            "dd": [np.round(s.to_numpy(), 4).tolist() for s in dd.values()]}
    light, dark = PALETTE["light"], PALETTE["dark"]
    var_l = "".join(f"--s{i}:{c};" for i, c in enumerate(light))
    var_d = "".join(f"--s{i}:{c};" for i, c in enumerate(dark))
    css = f"""
.viz-root{{color-scheme:light;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;
--grid:#e6e6e6;{var_l}background:var(--surface-1);color:var(--text-primary);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;padding:24px 28px;min-height:100vh}}
@media (prefers-color-scheme:dark){{:root:where(:not([data-theme="light"])) .viz-root{{
color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;
--grid:#333;{var_d}}}}}
:root[data-theme="dark"] .viz-root{{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;{var_d}}}
body{{margin:0}}h1{{font-size:20px;margin:0 0 4px}}h2{{font-size:15px;margin:22px 0 6px}}
p{{color:var(--text-secondary);margin:0 0 8px;max-width:900px}}
.legend{{display:flex;gap:18px;font-size:13px;color:var(--text-secondary);margin:6px 0}}
.legend i{{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;
vertical-align:middle}}
svg{{width:100%;max-width:1100px;height:auto;display:block}}
.grid{{stroke:var(--grid);stroke-width:1}}.tick{{fill:var(--text-secondary);font-size:11px}}
polyline{{fill:none;stroke-width:2;stroke-linejoin:round}}
.s0{{stroke:var(--s0)}}.s1{{stroke:var(--s1)}}.s2{{stroke:var(--s2)}}
.dot0{{fill:var(--s0)}}.dot1{{fill:var(--s1)}}.dot2{{fill:var(--s2)}}
.end{{fill:var(--text-primary);font-size:12px}}.hit{{fill:transparent}}
.xh{{stroke:var(--text-secondary);stroke-width:1}}
#tip{{position:fixed;pointer-events:none;display:none;background:var(--surface-1);
border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:12px;
box-shadow:0 4px 14px rgba(0,0,0,.15);font-variant-numeric:tabular-nums}}
details{{margin-top:18px}}table{{border-collapse:collapse;font-size:12px;margin-top:8px}}
td,th{{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:right}}
"""
    legend = "".join(f"<span><i style='background:var(--s{i})'></i>{html.escape(n)}</span>"
                     for i, n in enumerate(wealth))
    yearly = pd.DataFrame({k: (1 + v["net"]).groupby(v.index.year).prod() - 1
                           for k, v in curves.items()})
    rows = "".join(f"<tr><td>{y}</td>" + "".join(f"<td>{v:.1%}</td>" for v in r) + "</tr>"
                   for y, r in yearly.iterrows())
    table_html = ("<details><summary>Table view: calendar-year returns</summary><table><tr>"
                  "<th>year</th>" + "".join(f"<th>{html.escape(c)}</th>" for c in yearly)
                  + f"</tr>{rows}</table></details>")
    js = """
const D=JSON.parse(document.getElementById('data').textContent);const tip=document.getElementById('tip');
function pct(v){return (v*100).toFixed(1)+'%'}
document.querySelectorAll('.hit').forEach(r=>{const svg=r.ownerSVGElement;const xh=svg.querySelector('.xh');
 const n=+r.dataset.n,l=+r.dataset.l,w=+r.dataset.w;const key=svg.id==='dd'?'dd':'wealth';
 r.addEventListener('mousemove',e=>{const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
  const p=pt.matrixTransform(svg.getScreenCTM().inverse());const i=Math.max(0,Math.min(n-1,Math.round((p.x-l)/w*(n-1))));
  const x=l+i/(n-1)*w;xh.setAttribute('x1',x);xh.setAttribute('x2',x);xh.style.display='';
  tip.innerHTML='<b>'+D.dates[i]+'</b><br>'+D.names.map((nm,k)=>'<span style="color:var(--s'+k+')">●</span> '+nm+': '+
   (key==='dd'?pct(D.dd[k][i]):(D.wealth[k][i]).toFixed(2)+'x')).join('<br>');
  tip.style.display='block';tip.style.left=Math.min(e.clientX+14,innerWidth-260)+'px';tip.style.top=(e.clientY+14)+'px';});
 r.addEventListener('mouseleave',()=>{tip.style.display='none';xh.style.display='none'});});
"""
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Equity and drawdown</title>
<style>{css}</style></head><body><div class="viz-root">
<h1>Walk-forward results, {idx.min():%b %Y} to {idx.max():%b %Y} (out of sample, after costs)</h1>
<p>{html.escape(note)} Hover for values.</p>
<div class="legend">{legend}</div>
<h2>Growth of $1 (log scale)</h2>{_svg_lines(wealth, 360, True, "{:.1f}x", "wealth")}
<h2>Drawdown</h2>{_svg_lines(dd, 220, False, "{:.0%}", "dd")}
{table_html}<div id="tip"></div></div>
<script id="data" type="application/json">{json.dumps(data)}</script><script>{js}</script>
</body></html>"""
    path.write_text(page)


def main() -> int:
    res = json.loads(RESULTS.read_text())
    write_markdown(res)
    best = res["best_variant"]
    bt_best = pd.read_parquet(OUT_DIR / best / "backtest.parquet")
    with Store(read_only=True) as s:
        inputs = research_inputs(s)
    data = research_data(inputs, research_dates())
    oos = pd.read_parquet(OUT_DIR / best / "oos.parquet")
    base = baselines(data, oos.index, float(load_config("model")["backtest"]["cost_bps_per_side"]))
    curves = {f"Model ({best})": bt_best, "Buy and hold": base["buy_hold"],
              "Vol-targeted buy and hold": base["vol_target_buy_hold"]}
    write_chart(curves)
    print(f"Wrote {REPORT} and {CHART}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
