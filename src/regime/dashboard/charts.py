"""Plotly figures for the risk monitor. Pure functions of stored tables (no computation of
signals). Colours: regimes use one ordinal blue ramp (calm = light, stress = dark);
comparison lines use the fixed categorical order blue, orange, green."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REGIME_COLORS = {0: "#b6d5f8", 1: "#84b9f3", 2: "#257de0", 3: "#0e3d7e"}
SERIES = ["#257de0", "#f47230", "#00b894"]          # fixed order, never cycled
PERIOD_FILL = {"research": "rgba(0,0,0,0)", "holdout": "rgba(244,114,48,0.08)",
               "live": "rgba(0,184,148,0.10)"}


def ink(theme: str) -> tuple[str, str]:
    """(text/line ink, surface) for the active theme."""
    return ("#efefef", "#0e1117") if theme == "dark" else ("#191919", "#ffffff")


# Opaque tooltip surfaces: unified hover boxes otherwise inherit the transparent paper
# background and the text floats unreadably over the chart.
TOOLTIP = {"light": {"bg": "#ffffff", "border": "#c9c9c9", "text": "#191919"},
           "dark": {"bg": "#262730", "border": "#4a4a55", "text": "#efefef"}}


def _layout(fig: go.Figure, height: int, theme: str) -> go.Figure:
    fg, _ = ink(theme)
    grid = "#383838" if theme == "dark" else "#e6e6e6"
    tip = TOOLTIP["dark" if theme == "dark" else "light"]
    fig.update_layout(height=height, margin=dict(l=10, r=16, t=36, b=10), hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=fg, size=12),
                      hoverlabel=dict(bgcolor=tip["bg"], bordercolor=tip["border"],
                                      font=dict(color=tip["text"], size=13),
                                      namelength=-1),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0,
                                  traceorder="normal"))
    fig.update_xaxes(showgrid=False, linecolor=grid, automargin=True)
    fig.update_yaxes(gridcolor=grid, zeroline=False, automargin=True)
    return fig


def spells(state: pd.Series) -> pd.DataFrame:
    s = state.dropna().astype(int)
    run = (s != s.shift()).cumsum()
    idx = s.index.to_series()
    return pd.DataFrame({"state": s.groupby(run).first().values,
                         "start": idx.groupby(run.values).first().values,
                         "end": idx.groupby(run.values).last().values})


def regime_history(daily: pd.DataFrame, names: dict[int, str], theme: str = "light",
                   height: int = 520) -> go.Figure:
    """SPY price (log) over regime bands, with the stacked probability ribbon below."""
    fg, surface = ink(theme)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22],
                        vertical_spacing=0.03)
    nxt = daily.index.to_series().shift(-1).fillna(daily.index[-1] + pd.Timedelta(days=1))
    for _, sp in spells(daily["regime_state"]).iterrows():
        fig.add_vrect(x0=sp.start, x1=nxt[sp.end], fillcolor=REGIME_COLORS[sp.state],
                      opacity=0.85, line_width=0, layer="below", row=1, col=1)
    hover = [f"{n}" for n in daily["regime_name"]]
    fig.add_trace(go.Scatter(x=daily.index, y=daily["spy_close"], mode="lines",
                             line=dict(color=surface, width=4), hoverinfo="skip",
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily["spy_close"], mode="lines", name="SPY",
                             line=dict(color=fg, width=1.5), customdata=hover,
                             hovertemplate="SPY $%{y:.2f}<br>%{customdata}<extra></extra>",
                             showlegend=False), row=1, col=1)
    for k in sorted(names):
        col = f"regime_p{k}"
        fig.add_trace(go.Scatter(x=daily.index, y=daily[col], stackgroup="p", mode="none",
                                 fillcolor=REGIME_COLORS[k], name=f"{k}: {names[k]}",
                                 hovertemplate=f"P({names[k]}) %{{y:.0%}}<extra></extra>"),
                      row=2, col=1)
    fig.update_yaxes(type="log", title_text="SPY ($, log)", row=1, col=1)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="P(regime)", row=2, col=1)
    fig = _layout(fig, height, theme)
    # Pinned to the figure's top edge: placed relative to the plot, the legend overlaps it
    # when the chart is first drawn inside a hidden tab (its size is measured as zero).
    fig.update_layout(legend=dict(yref="container", y=0.99, yanchor="top"))
    return fig


def regime_bars(today: pd.Series, names: dict[int, str], theme: str = "light") -> go.Figure:
    ks = sorted(names)
    fig = go.Figure(go.Bar(
        y=[names[k] for k in ks], x=[float(today[f"regime_p{k}"]) for k in ks],
        orientation="h", marker=dict(color=[REGIME_COLORS[k] for k in ks],
                                     cornerradius=4),
        text=[f"{float(today[f'regime_p{k}']):.0%}" for k in ks], textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.3], tickformat=".0%", showgrid=False, showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    fig = _layout(fig, 220, theme)
    fig.update_layout(hovermode="closest")
    return fig


def lines(df: pd.DataFrame, cols: dict[str, str], theme: str = "light", height: int = 260,
          yfmt: str | None = None, title: str | None = None,
          hline: float | None = None) -> go.Figure:
    """Up to three series on one axis, colours in fixed order; ``cols`` maps column->label."""
    fig = go.Figure()
    for i, (c, label) in enumerate(cols.items()):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], mode="lines", name=label,
                                 line=dict(color=SERIES[i], width=2)))
    if hline is not None:
        fig.add_hline(y=hline, line=dict(color="#9c9c9c", width=1, dash="dot"))
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    fig = _layout(fig, height, theme)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=13), x=0, y=0.98),
                          margin=dict(t=44))
    if len(cols) == 1:
        fig.update_layout(showlegend=False)
    return fig


def yield_curve(yields: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                maturities: dict[str, tuple[str, float]], theme: str = "light",
                height: int = 320) -> go.Figure:
    """Treasury curve on two dates, maturity on a log axis. The past curve is dashed."""
    cols = list(maturities)
    years = [maturities[c][1] for c in cols]
    labels = [maturities[c][0] for c in cols]
    fig = go.Figure()
    for day, color, dash in ((start, SERIES[1], "dash"), (end, SERIES[0], "solid")):
        fig.add_trace(go.Scatter(x=years, y=yields.loc[day, cols], mode="lines+markers",
                                 name=f"{day:%d %b %Y}", line=dict(color=color, width=2, dash=dash),
                                 marker=dict(size=8), hovertemplate="%{y:.2f}%"))
    fig = _layout(fig, height, theme)
    fig.update_xaxes(type="log", tickvals=years, ticktext=labels)
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(title=dict(text="Treasury yield curve", font=dict(size=13), x=0, y=0.98),
                      margin=dict(t=44))
    return fig


def exposure_area(daily: pd.DataFrame, theme: str = "light", height: int = 220) -> go.Figure:
    fig = go.Figure(go.Scatter(x=daily.index, y=daily["exposure"], mode="lines", fill="tozeroy",
                               line=dict(color=SERIES[0], width=1.5),
                               fillcolor="rgba(37,125,224,0.25)", name="Exposure",
                               hovertemplate="%{y:.0%}<extra>exposure</extra>"))
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    fig = _layout(fig, height, theme)
    fig.update_layout(showlegend=False)
    return fig


def performance(perf: pd.DataFrame, theme: str = "light") -> go.Figure:
    """Growth of $1 (log) and drawdown, vol target vs SPY, with period shading."""
    wealth = pd.DataFrame({"Vol target (rv20, 12%)": (1 + perf["vt_net"]).cumprod(),
                           "Buy and hold SPY": (1 + perf["bh_net"]).cumprod()})
    dd = wealth / wealth.cummax() - 1
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35],
                        vertical_spacing=0.04)
    per = perf["period"]
    for name in ("holdout", "live"):
        m = per == name
        if m.any():
            for r in (1, 2):
                fig.add_vrect(x0=per.index[m][0], x1=per.index[m][-1],
                              fillcolor=PERIOD_FILL[name], line_width=0, layer="below",
                              row=r, col=1)
            fig.add_annotation(x=per.index[m][0], y=1, yref="y domain", xanchor="left",
                               text=name, showarrow=False, font=dict(size=11), row=1, col=1)
    for i, c in enumerate(wealth):
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth[c], name=c, mode="lines",
                                 line=dict(color=SERIES[i], width=2),
                                 hovertemplate="%{y:.2f}x"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd[c], name=c, mode="lines", showlegend=False,
                                 line=dict(color=SERIES[i], width=1.5),
                                 hovertemplate="%{y:.1%}"), row=2, col=1)
    fig.update_yaxes(type="log", title_text="Growth of $1", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", title_text="Drawdown", row=2, col=1)
    return _layout(fig, 520, theme)


def period_stats(perf: pd.DataFrame) -> pd.DataFrame:
    """Sharpe (excess over cash), CAGR, vol and max drawdown per period, after costs."""
    rows = []
    for name, g in [("All since 2012", perf), *perf.groupby("period", sort=False)]:
        for col, label in (("vt_net", "Vol target"), ("bh_net", "Buy and hold")):
            r = g[col]
            ex = r - g["cash"]
            years = len(r) / 252
            w = (1 + r).cumprod()
            rows.append({"period": name, "strategy": label,
                         "sharpe": float(ex.mean() / ex.std() * np.sqrt(252))
                         if ex.std() > 0 else float("nan"),
                         "cagr": float(w.iloc[-1] ** (1 / years) - 1),
                         "vol": float(r.std() * np.sqrt(252)),
                         "max_dd": float((w / w.cummax() - 1).min()),
                         "days": len(r)})
    return pd.DataFrame(rows)
