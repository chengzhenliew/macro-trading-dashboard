"""Feature distributions per regime era (Phase 2 exit criterion).

``uv run python -m regime.features.report`` reads ``data/features/research.parquet`` and
writes ``research/feature_distributions.html``: one small box plot per feature
(p5-p95 whisker, interquartile box, median tick) for each era, plus a table view.
Research window only.
"""

from __future__ import annotations

import html
import json
import sys

import numpy as np
import pandas as pd

from regime.config import PROJECT_ROOT
from regime.features.build import FEATURE_DIR
from regime.features.library import all_specs

ERAS: tuple[tuple[str, str, str], ...] = (
    ("GFC", "2007-07-01", "2009-06-30"),
    ("Recovery", "2009-07-01", "2012-12-31"),
    ("QE bull", "2013-01-01", "2019-12-31"),
    ("COVID", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
)
OUT = PROJECT_ROOT / "research" / "feature_distributions.html"


def era_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Quantiles per (feature, era): p5, p25, p50, p75, p95, n and missing share."""
    rows = []
    for era, start, end in ERAS:
        part = panel.loc[start:end]
        for col in panel.columns:
            x = part[col].dropna()
            q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy() if len(x) else \
                np.full(5, np.nan)
            rows.append({"feature": col, "era": era, "p5": q[0], "p25": q[1], "p50": q[2],
                         "p75": q[3], "p95": q[4], "n": len(x),
                         "missing_pct": round(100 * (1 - len(x) / max(len(part), 1)), 1)})
    return pd.DataFrame(rows)


def _fmt(v: float) -> str:
    if pd.isna(v):
        return "–"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 0.1:
        return f"{v:.2f}"
    return f"{v:.4f}"


W, ROW_H, LABEL_W, PAD_R, TOP, BOTTOM = 300, 20, 66, 10, 6, 22


def _panel_svg(feature: str, st: pd.DataFrame) -> str:
    lo, hi = st["p5"].min(), st["p95"].max()
    if pd.isna(lo) or pd.isna(hi):
        return "<p class='empty'>no data</p>"
    if hi == lo:
        lo, hi = lo - 1, hi + 1
    span = hi - lo
    lo, hi = lo - 0.04 * span, hi + 0.04 * span
    plot_w = W - LABEL_W - PAD_R
    h = TOP + ROW_H * len(ERAS) + BOTTOM

    def x(v: float) -> float:
        return LABEL_W + (v - lo) / (hi - lo) * plot_w

    parts = [f"<svg viewBox='0 0 {W} {h}' role='img' aria-label='{html.escape(feature)} by era'>"]
    if lo < 0 < hi:
        parts.append(f"<line class='zero' x1='{x(0):.1f}' x2='{x(0):.1f}' y1='{TOP}' "
                     f"y2='{TOP + ROW_H * len(ERAS)}'/>")
    for i, (era, _, _) in enumerate(ERAS):
        r = st[st["era"] == era].iloc[0]
        cy = TOP + ROW_H * i + ROW_H / 2
        parts.append(f"<text class='lab' x='{LABEL_W - 6}' y='{cy + 4:.1f}'>{era}</text>")
        if r["n"] == 0:
            parts.append(f"<text class='na' x='{LABEL_W + 4}' y='{cy + 4:.1f}'>missing</text>")
            continue
        tip = json.dumps({"f": feature, "e": era, "p5": _fmt(r.p5), "p25": _fmt(r.p25),
                          "p50": _fmt(r.p50), "p75": _fmt(r.p75), "p95": _fmt(r.p95),
                          "n": int(r.n), "m": r.missing_pct})
        bw = max(x(r.p75) - x(r.p25), 2)
        parts.append(
            f"<g class='era e{i}' data-tip='{html.escape(tip)}'>"
            f"<rect class='hit' x='{LABEL_W}' y='{cy - ROW_H / 2:.1f}' width='{plot_w}' "
            f"height='{ROW_H}'/>"
            f"<line class='wh' x1='{x(r.p5):.1f}' x2='{x(r.p95):.1f}' y1='{cy}' y2='{cy}'/>"
            f"<rect class='box' x='{x(r.p25):.1f}' y='{cy - 6:.1f}' width='{bw:.1f}' "
            f"height='12' rx='2'/>"
            f"<line class='med' x1='{x(r.p50):.1f}' x2='{x(r.p50):.1f}' y1='{cy - 7:.1f}' "
            f"y2='{cy + 7:.1f}'/></g>")
    base = TOP + ROW_H * len(ERAS)
    parts.append(f"<line class='axis' x1='{LABEL_W}' x2='{W - PAD_R}' y1='{base}' y2='{base}'/>")
    parts.append(f"<text class='tick' x='{LABEL_W}' y='{base + 15}'>{_fmt(lo)}</text>")
    parts.append(f"<text class='tick end' x='{W - PAD_R}' y='{base + 15}'>{_fmt(hi)}</text>")
    parts.append("</svg>")
    return "".join(parts)


CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;
--text-secondary:#666666;--grid:#e3e3e3;--e0:#84b9f3;--e1:#519ced;--e2:#257de0;--e3:#1b64be;
--e4:#0e3d7e;--med:#191919}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#383838;--e0:#b6d5f8;--e1:#84b9f3;--e2:#519ced;--e3:#2370cd;
--e4:#1757ac;--med:#efefef}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#383838;--e0:#b6d5f8;--e1:#84b9f3;
--e2:#519ced;--e3:#2370cd;--e4:#1757ac;--med:#efefef}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
padding:24px 28px 48px;min-height:100vh}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
p.sub{color:var(--text-secondary);margin:0 0 6px;max-width:900px}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0 4px;color:var(--text-secondary);
font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:14px;height:10px;border-radius:2px;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.card{background:var(--surface-2);border-radius:8px;padding:10px 10px 4px}
.card h3{font-size:13px;margin:0;font-weight:600}
.card .d{font-size:12px;color:var(--text-secondary);margin:0 0 4px;min-height:17px}
svg{width:100%;height:auto;display:block}
.lab{fill:var(--text-secondary);font-size:11px;text-anchor:end}
.tick{fill:var(--text-secondary);font-size:10px}.tick.end{text-anchor:end}
.na{fill:var(--text-secondary);font-size:10px;font-style:italic}
.axis{stroke:var(--grid);stroke-width:1}
.zero{stroke:var(--grid);stroke-width:1;stroke-dasharray:3 3}
.hit{fill:transparent}.wh{stroke-width:2;stroke-linecap:round}
.box{stroke:var(--surface-2);stroke-width:2}.med{stroke:var(--med);stroke-width:2}
.e0 .wh{stroke:var(--e0)}.e0 .box{fill:var(--e0)}.e1 .wh{stroke:var(--e1)}.e1 .box{fill:var(--e1)}
.e2 .wh{stroke:var(--e2)}.e2 .box{fill:var(--e2)}.e3 .wh{stroke:var(--e3)}.e3 .box{fill:var(--e3)}
.e4 .wh{stroke:var(--e4)}.e4 .box{fill:var(--e4)}
.era:hover .hit{fill:var(--grid);opacity:.5}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:12px;
box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:9;font-variant-numeric:tabular-nums}
#tip b{display:block;margin-bottom:2px}
details{margin-top:28px}summary{cursor:pointer;font-weight:600}
table{border-collapse:collapse;font-size:12px;margin-top:10px;font-variant-numeric:tabular-nums}
th,td{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.era').forEach(g=>{
 g.addEventListener('mousemove',ev=>{const d=JSON.parse(g.dataset.tip);
  tip.innerHTML=`<b>${d.f} · ${d.e}</b>median ${d.p50}<br>IQR ${d.p25} to ${d.p75}`+
   `<br>p5–p95 ${d.p5} to ${d.p95}<br>${d.n} days, ${d.m}% missing`;
  tip.style.display='block';
  const x=Math.min(ev.clientX+14,innerWidth-220);tip.style.left=x+'px';
  tip.style.top=(ev.clientY+14)+'px';});
 g.addEventListener('mouseleave',()=>{tip.style.display='none'});});
"""


def render(panel: pd.DataFrame) -> str:
    stats = era_stats(panel)
    specs = {s.name: s for s in all_specs()}
    families: dict[str, list[str]] = {}
    for col in panel.columns:
        families.setdefault(specs[col].family, []).append(col)
    def years(start: str, end: str) -> str:
        return start[:4] if start[:4] == end[:4] else f"{start[:4]}–{end[:4]}"

    legend = "".join(f"<span><i class='sw' style='background:var(--e{i})'></i>{e} "
                     f"<small>({years(s, t)})</small></span>"
                     for i, (e, s, t) in enumerate(ERAS))
    body = []
    for fam, cols in families.items():
        body.append(f"<h2>{html.escape(fam.replace('_', ' ').capitalize())}</h2><div class='grid'>")
        for c in cols:
            body.append(f"<div class='card'><h3>{html.escape(c)}</h3>"
                        f"<p class='d'>{html.escape(specs[c].description)}</p>"
                        f"{_panel_svg(c, stats[stats['feature'] == c])}</div>")
        body.append("</div>")
    med = stats.pivot(index="feature", columns="era", values="p50")[[e for e, _, _ in ERAS]]
    med = med.reindex(panel.columns)
    trs = "".join("<tr><td>" + html.escape(f) + "</td>" +
                  "".join(f"<td>{_fmt(v)}</td>" for v in r) + "</tr>"
                  for f, r in med.iterrows())
    table = ("<details><summary>Table view: median per era</summary><table><tr><th>feature</th>"
             + "".join(f"<th>{e}</th>" for e, _, _ in ERAS) + f"</tr>{trs}</table></details>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Feature distributions by era</title><style>{CSS}</style></head>
<body><div class="viz-root">
<h1>Feature distributions by regime era</h1>
<p class="sub">Research window only (2007-07 to 2021-12), point-in-time values as the model
would have seen them at each 15:30 ET decision. Each row: whisker = 5th to 95th percentile,
box = interquartile range, dark tick = median. Each panel has its own scale.
Hover a row for exact values.</p>
<div class="legend">{legend}</div>
{''.join(body)}
{table}
<div id="tip" role="tooltip"></div></div>
<script>{JS}</script></body></html>"""


def main() -> int:
    panel = pd.read_parquet(FEATURE_DIR / "research.parquet")
    OUT.write_text(render(panel))
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
