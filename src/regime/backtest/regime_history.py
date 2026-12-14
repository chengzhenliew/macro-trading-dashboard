"""HMM regime history and per-regime model behaviour: ``uv run python -m regime.backtest.regime_history``.

Reads saved Phase 3 artifacts (out-of-sample 2012-2021 only) and writes
``research/regime_history.html`` and ``research/regime_rules.md``. Descriptive only: no
model is fitted that feeds back into the signal.
"""

from __future__ import annotations

import html
import json
import sys

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from regime.backtest.research import OUT_DIR
from regime.config import PROJECT_ROOT
from regime.features.build import research_dates
from regime.features.inputs import Panels, load_inputs
from regime.store import Store

CHART = PROJECT_ROOT / "research" / "regime_history.html"
RULES = PROJECT_ROOT / "research" / "regime_rules.md"

NAMES = {0: "Calm bull", 1: "Quiet bull, credit softening", 2: "Choppy / correction",
         3: "Stress / sell-off"}
# Ordinal blue ramp (light = calm, dark = stress), same steps as the feature report.
COLORS = {0: "#b6d5f8", 1: "#84b9f3", 2: "#257de0", 3: "#0e3d7e"}
SUMMARY = ["spy_dist_ma200", "rv20", "vix", "vix_vix3m", "hyg_ief_chg20", "slope_2s10s_chg20",
           "spy_dd_252"]
SURROGATE_DEPTH = 2


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """OOS regime state, SPY close, features, per-regime OOS rows and SHAP values."""
    oos = pd.read_parquet(OUT_DIR / "per_regime" / "oos.parquet")
    shap = pd.read_parquet(OUT_DIR / "per_regime" / "shap.parquet")
    feats = pd.read_parquet(PROJECT_ROOT / "data" / "features" / "research.parquet")
    probs = oos.filter(like="regime_p")
    state = probs.idxmax(axis=1).str[-1].astype(int).where(probs.notna().all(axis=1))
    dates = research_dates()
    with Store(read_only=True) as store:
        inputs = load_inputs(store, dates[-1], ["SPY:close"])
        close = Panels(inputs, dates).get("SPY:close").reindex(oos.index)
    return oos, state, close, feats.reindex(oos.index), shap.reindex(oos.index)


def spells(state: pd.Series) -> pd.DataFrame:
    s = state.dropna().astype(int)
    run = (s != s.shift()).cumsum()
    return pd.DataFrame({"state": s.groupby(run).first(),
                         "start": s.index.to_series().groupby(run.values).first().values,
                         "end": s.index.to_series().groupby(run.values).last().values,
                         "days": s.groupby(run).size()}).reset_index(drop=True)


def regime_stats(oos: pd.DataFrame, state: pd.Series, close: pd.Series,
                 feats: pd.DataFrame) -> pd.DataFrame:
    nxt = close.pct_change().shift(-1)
    sp = spells(state)
    g = feats[SUMMARY].groupby(state).median()
    g["share"] = state.value_counts(normalize=True)
    g["spells"] = sp.groupby("state").size()
    g["avg_spell"] = sp.groupby("state")["days"].mean()
    g["spy_ret_ann"] = nxt.groupby(state).mean() * 252
    g["spy_vol_ann"] = nxt.groupby(state).std() * np.sqrt(252)
    g["pct_invested"] = oos["position"].groupby(state).mean()
    g["mean_proba"] = oos["proba"].groupby(state).mean()
    strat = oos["position"] * nxt
    g["model_ret_ann"] = strat.groupby(state).mean() * 252
    return g


def drivers(shap: pd.DataFrame, feats: pd.DataFrame, state: pd.Series, k: int = 6
            ) -> dict[int, pd.DataFrame]:
    """Top features by mean |SHAP| per regime, with direction (corr of value with SHAP)."""
    cols = [c for c in shap.columns if c in feats.columns and not c.startswith("canary")]
    out = {}
    for s in range(4):
        m = state == s
        sh, fx = shap.loc[m, cols], feats.loc[m, cols]
        imp = sh.abs().mean().sort_values(ascending=False).head(k)
        rho = {c: sh[c].corr(fx[c], method="spearman") for c in imp.index}
        out[s] = pd.DataFrame({"mean_abs_shap": imp, "direction": pd.Series(rho)})
    return out


def surrogates(oos: pd.DataFrame, feats: pd.DataFrame, state: pd.Series, cols: list[str]
               ) -> dict[int, tuple[str, float, float]]:
    """Depth-2 tree mimicking the model's long/flat position in each regime."""
    out = {}
    for s in range(4):
        m = (state == s) & oos["position"].notna()
        X = feats.loc[m, cols].fillna(feats[cols].median())
        y = (oos.loc[m, "position"] > 0).astype(int)
        if y.nunique() < 2:
            out[s] = ("always " + ("long" if y.iloc[0] else "flat"), 1.0, float(y.mean()))
            continue
        t = DecisionTreeClassifier(max_depth=SURROGATE_DEPTH, min_samples_leaf=40,
                                   random_state=0).fit(X, y)
        out[s] = (export_text(t, feature_names=cols, decimals=3, show_weights=True), float(t.score(X, y)),
                  float(max(y.mean(), 1 - y.mean())))
    return out


def write_rules(st: pd.DataFrame, drv: dict[int, pd.DataFrame],
                sur: dict[int, tuple[str, float, float]]) -> None:
    lines = ["# HMM regimes and model behaviour per regime (OOS 2012-2021)", "",
             "Variant: `per_regime` (one LightGBM per regime). Descriptive only: the model had "
             "no measurable skill (OOS AUC 0.51; see phase3_findings.md), so these describe "
             "what it did, not rules that worked.", ""]
    for s in range(4):
        r = st.loc[s]
        lines += [f"## State {s}: {NAMES[s]}", "",
                  f"- {r.share:.0%} of days, {int(r.spells)} spells, avg {r.avg_spell:.0f} days",
                  f"- Medians: SPY vs 200d MA {r.spy_dist_ma200:+.1%}, 20d vol {r.rv20:.1%}, "
                  f"VIX {r.vix:.1f}, VIX/VIX3M {r.vix_vix3m:.2f}, HYG/IEF 20d "
                  f"{r.hyg_ief_chg20:+.1%}, drawdown {r.spy_dd_252:.1%}",
                  f"- SPY next-day return {r.spy_ret_ann:.0%} ann., vol {r.spy_vol_ann:.0%}",
                  f"- Model invested {r.pct_invested:.0%} of days, mean P(up) "
                  f"{r.mean_proba:.2f}", "", "Top drivers (mean |SHAP|; direction = higher "
                  "value pushes P(up) up (+) or down (−)):", ""]
        for c, d in drv[s].iterrows():
            lines.append(f"- `{c}` {d.mean_abs_shap:.3f} ({'+' if d.direction > 0 else '−'}"
                         f", ρ={d.direction:+.2f})")
        txt, fid, base = sur[s]
        lines += ["", f"Surrogate depth-{SURROGATE_DEPTH} tree (fidelity {fid:.0%} vs "
                  f"{base:.0%} for always predicting the majority):", "", "```", txt.strip(),
                  "```", ""]
    RULES.write_text("\n".join(lines))


def write_chart(close: pd.Series, state: pd.Series, oos: pd.DataFrame,
                st: pd.DataFrame) -> None:
    w, h, ph, pl, pr, pt, pb = 1100, 360, 70, 56, 16, 12, 26
    d = close.dropna()
    idx = d.index
    n = len(idx)
    lo, hi = np.log(d.min() * 0.95), np.log(d.max() * 1.03)

    def x(i: float) -> float:
        return pl + (w - pl - pr) * i / (n - 1)

    def y(v: float) -> float:
        return pt + (h - pt - pb) * (1 - (np.log(v) - lo) / (hi - lo))

    pos = {t: i for i, t in enumerate(idx)}
    bands = []
    for _, sp in spells(state.reindex(idx)).iterrows():
        a, b = pos[sp.start] - 0.5, pos[sp.end] + 0.5
        bands.append(f'<rect x="{x(max(a, 0)):.1f}" y="{pt}" width="{x(min(b, n - 1)) - x(max(a, 0)):.2f}" '
                     f'height="{h - pt - pb}" fill="{COLORS[sp.state]}" opacity="0.9"/>')
    path = "M" + " L".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(d.values))
    yt = [t for t in [100, 150, 200, 250, 300, 400, 500] if d.min() * 0.95 < t < d.max() * 1.03]
    ygrid = "".join(f'<line x1="{pl}" x2="{w - pr}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="g"/>'
                    f'<text x="{pl - 6}" y="{y(t) + 4:.1f}" class="ax" text-anchor="end">${t}</text>'
                    for t in yt)
    xt = "".join(f'<text x="{x(pos[t]):.1f}" y="{h - 8}" class="ax" text-anchor="middle">{t.year}</text>'
                 for t in [idx[idx.year == yr][0] for yr in sorted(set(idx.year))])
    # Stacked probability ribbon
    P = oos.filter(like="regime_p").reindex(idx).fillna(0).to_numpy()
    cum = np.cumsum(P, axis=1)
    ribbon = []
    for s in range(4):
        top = cum[:, s]
        bot = cum[:, s - 1] if s else np.zeros(n)
        pts = [f"{x(i):.1f},{ph * (1 - top[i]):.1f}" for i in range(n)]
        pts += [f"{x(i):.1f},{ph * (1 - bot[i]):.1f}" for i in range(n - 1, -1, -1)]
        ribbon.append(f'<polygon points="{" ".join(pts)}" fill="{COLORS[s]}"/>')
    data = json.dumps({"d": [t.strftime("%Y-%m-%d") for t in idx], "c": [round(v, 2) for v in d],
                       "s": [None if pd.isna(v) else int(v) for v in state.reindex(idx)],
                       "p": [round(float(v), 2) for v in P.max(axis=1)],
                       "pos": [None if pd.isna(v) else int(v > 0) for v in
                               oos["position"].reindex(idx)],
                       "names": NAMES})
    legend = "".join(f'<span class="lg"><i style="background:{COLORS[s]}"></i>{s}: '
                     f'{html.escape(NAMES[s])}</span>' for s in range(4))
    rows = "".join(
        f"<tr><td><i class='sw' style='background:{COLORS[s]}'></i>{s}: {html.escape(NAMES[s])}</td>"
        f"<td>{r.share:.0%}</td><td>{r.avg_spell:.0f}</td><td>{r.spy_dist_ma200:+.1%}</td>"
        f"<td>{r.rv20:.1%}</td><td>{r.vix:.1f}</td><td>{r.vix_vix3m:.2f}</td>"
        f"<td>{r.hyg_ief_chg20:+.1%}</td><td>{r.spy_dd_252:.1%}</td><td>{r.spy_ret_ann:.0%}</td>"
        f"<td>{r.spy_vol_ann:.0%}</td><td>{r.pct_invested:.0%}</td></tr>" for s, r in st.iterrows())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>HMM regimes on SPY, 2012-2021</title>
<style>
.viz-root{{color-scheme:light;--s1:#fff;--t1:#191919;--t2:#666;--grid:#e3e3e3;--line:#191919}}
@media (prefers-color-scheme:dark){{.viz-root{{color-scheme:dark;--s1:#191919;--t1:#efefef;--t2:#9c9c9c;--grid:#383838;--line:#efefef}}}}
body{{margin:0}} .viz-root{{background:var(--s1);color:var(--t1);font:13px/1.4 -apple-system,system-ui,sans-serif;padding:20px 24px;max-width:1120px}}
h1{{font-size:17px;margin:0 0 4px}} p.sub{{color:var(--t2);margin:0 0 10px}}
.g{{stroke:var(--s1);stroke-opacity:.5;stroke-width:1}} .ax{{fill:var(--t2);font-size:11px}}
.lg{{margin-right:16px;white-space:nowrap}} .lg i,.sw{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
#tip{{position:fixed;pointer-events:none;background:var(--s1);color:var(--t1);border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:12px;display:none;box-shadow:0 2px 8px #0002}}
table{{border-collapse:collapse;margin-top:14px;font-size:12px}} td,th{{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right}}
td:first-child,th:first-child{{text-align:left}} th{{color:var(--t2);font-weight:500}}
.note{{color:var(--t2);font-size:12px;margin-top:10px;max-width:900px}}
</style></head><body><div class="viz-root">
<h1>SPY price shaded by HMM regime (out-of-sample, 2012–2021)</h1>
<p class="sub">Background = most likely regime from the filtered HMM (only data known each day; refit quarterly). Log price scale. Lower strip = regime probabilities.</p>
<div>{legend}</div>
<svg id="ch" width="{w}" height="{h + ph + 18}" style="display:block;margin-top:8px">
{''.join(bands)}{ygrid}
<path d="{path}" fill="none" stroke="var(--s1)" stroke-width="4" stroke-linejoin="round"/><path d="{path}" fill="none" stroke="var(--line)" stroke-width="1.5" stroke-linejoin="round"/>
{xt}
<g transform="translate(0,{h + 8})">{''.join(ribbon)}<text x="{pl - 6}" y="{ph / 2 + 4}" class="ax" text-anchor="end">P(state)</text></g>
<line id="xh" y1="{pt}" y2="{h + ph + 8}" stroke="var(--t2)" stroke-width="1" style="display:none"/>
</svg>
<div id="tip"></div>
<table><thead><tr><th>Regime</th><th>% days</th><th>Avg spell (d)</th><th>SPY vs 200d MA</th><th>20d vol</th><th>VIX</th><th>VIX/VIX3M</th><th>HYG/IEF 20d</th><th>Drawdown</th><th>SPY ret ann.</th><th>SPY vol ann.</th><th>Model invested</th></tr></thead><tbody>{rows}</tbody></table>
<p class="note">Feature columns are medians within each regime. SPY return/vol are next-day returns while in the regime. "Model invested" = share of days the per-regime LightGBM variant was long. States are ordered by mean 20-day realised volatility; the names are my labels, the HMM only produces numbered states.</p>
</div>
<script>
const D={data}, svg=document.getElementById('ch'), tip=document.getElementById('tip'), xh=document.getElementById('xh');
const pl={pl}, pr={pr}, W={w}, n=D.d.length;
svg.addEventListener('mousemove',e=>{{const r=svg.getBoundingClientRect();let i=Math.round((e.clientX-r.left-pl)/(W-pl-pr)*(n-1));
if(i<0||i>=n){{tip.style.display='none';xh.style.display='none';return}}
const X=pl+(W-pl-pr)*i/(n-1);xh.setAttribute('x1',X);xh.setAttribute('x2',X);xh.style.display='';
const s=D.s[i];tip.innerHTML=`<b>${{D.d[i]}}</b><br>SPY $${{D.c[i]}}<br>Regime: ${{s===null?'n/a':s+' · '+D.names[s]}} (p=${{D.p[i]}})<br>Model: ${{D.pos[i]===null?'n/a':(D.pos[i]?'long':'flat')}}`;
tip.style.display='block';tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+10)+'px';}});
svg.addEventListener('mouseleave',()=>{{tip.style.display='none';xh.style.display='none'}});
</script></body></html>"""
    CHART.write_text(page)


def main() -> int:
    oos, state, close, feats, shap = load()
    st = regime_stats(oos, state, close, feats)
    drv = drivers(shap, feats, state)
    cols = sorted({c for d in drv.values() for c in d.index})
    sur = surrogates(oos, feats, state, cols)
    write_rules(st, drv, sur)
    write_chart(close, state, oos, st)
    pd.set_option("display.width", 200)
    print(st.round(3).T.to_string())
    for s in range(4):
        print(f"\n== state {s} {NAMES[s]}\n{drv[s].round(3).to_string()}")
        print(f"surrogate fidelity {sur[s][1]:.2f} vs majority {sur[s][2]:.2f}\n{sur[s][0]}")
    print(f"wrote {CHART} and {RULES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
