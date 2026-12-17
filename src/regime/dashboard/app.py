"""SPY risk monitor: ``uv run streamlit run src/regime/dashboard/app.py``.

Reads only the signal store (written by ``regime.live.run``) and saved research results.
Which panels are shown, and which carry warnings, follows the one-time holdout check
(``research/holdout_plan.md``, claims C1-C4) and is never changed by hand.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from regime.config import PROJECT_ROOT, load_config
from regime.dashboard import charts, curve
from regime.dashboard.explain import INPUT_GUIDE, READING_TOGETHER, guide_table, readings_table
from regime.live.signals import SIGNALS_DIR, TABLES, SignalStore

RESEARCH = PROJECT_ROOT / "research"


@st.cache_data(ttl=60)
def load(root: str, stamp: float) -> dict[str, Any]:
    s = SignalStore(Path(root))
    out = {t: s.read(t) for t in TABLES}
    out["runs"] = s.runs()
    for name in ("holdout_results", "cycle2_results", "phase3_results"):
        p = RESEARCH / f"{name}.json"
        out[name] = json.loads(p.read_text()) if p.exists() else {}
    return out


def _stamp(root: Path) -> float:
    files = list(root.glob("*.parquet")) + list(root.glob("runs.jsonl"))
    return max((f.stat().st_mtime for f in files), default=0.0)


def claims(d: dict[str, Any]) -> dict[str, bool]:
    c = d["holdout_results"].get("claims", {})
    return {k: bool(c.get(k, {}).get("pass", False)) for k in ("C1", "C2", "C3", "C4")}


MACRO_GRID = [
    ({"dgs2": "2y", "dgs10": "10y"}, "Treasury yields (%)", None),
    ({"slope_2s10s": "2s10s", "slope_3m10y": "3m10y"}, "Curve slope (pp)", 0.0),
    ({"real10": "10y real", "breakeven10": "10y breakeven"}, "Real yield & inflation (%)", None),
    ({"hyg_ief_z": "HY (HYG/IEF)", "lqd_ief_z": "IG (LQD/IEF)"},
     "Credit vs Treasuries (1y z-score)", 0.0),
    ({"net_liquidity_tn": "Net liquidity"}, "Fed assets − TGA − RRP ($tn)", None),
    ({"vix": "VIX"}, "VIX", None),
    ({"vix_vix3m": "VIX/VIX3M"}, "VIX term structure (>1 = inverted)", 1.0),
]


def macro_grid(m: pd.DataFrame, theme: str, ncols: int = 2, height: int = 250) -> None:
    """The macro charts in a grid; shared by the Today and Macro tabs."""
    for row in range(0, len(MACRO_GRID), ncols):
        cs = st.columns(ncols)
        for c_, (cols, title, hl) in zip(cs, MACRO_GRID[row:row + ncols], strict=False):
            c_.plotly_chart(charts.lines(m, cols, theme, height, None, title, hl),
                            width="stretch", theme=None)


def yield_curve_panel(yields: pd.DataFrame, spy: pd.Series, theme: str) -> None:
    """Latest Treasury curve against an earlier one, with the move named and explained."""
    if yields.empty:
        st.info("The yield curve appears after the next data update.")
        return
    back = st.radio("Compare the latest curve with", list(curve.LOOKBACKS), index=1,
                    horizontal=True, key="curve_lookback")
    move = curve.curve_move(yields, back)
    if move is None:
        st.info("Not enough yield history for this comparison.")
        return
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.yield_curve(yields, move.start, move.end, curve.MATURITIES, theme),
                      width="stretch", theme=None)
    with right:
        st.markdown(curve.move_text(move, curve.spy_return(spy, move.start, move.end)))
        tbl = pd.DataFrame([{"Maturity": label, f"{move.start:%d %b %Y}":
                             f"{yields.loc[move.start, c]:.2f}%", f"{move.end:%d %b %Y}":
                             f"{yields.loc[move.end, c]:.2f}%",
                             "Change": f"{move.change_bp[c]:+.0f} bp"}
                            for c, (label, _) in curve.MATURITIES.items()])
        st.dataframe(tbl, hide_index=True, width="stretch")
    st.caption("“Bull” and “bear” refer to bond prices, which rise when yields fall. The name uses "
               f"the 2-year and 10-year; moves under {curve.MIN_BP:.0f} bp are ignored "
               "(100 bp = 1 percentage point). These are the usual readings, not a forecast. "
               "FRED publishes yields the next business day.")


def main() -> None:
    st.set_page_config(page_title="SPY risk monitor", layout="wide")
    root = Path(os.environ.get("REGIME_SIGNALS_DIR", SIGNALS_DIR))
    d = load(str(root), _stamp(root))
    daily = d["daily"]
    if daily.empty:
        st.subheader("SPY risk monitor", anchor=False)
        st.error("No signals yet. Run `uv run python -m regime.live.run` first.")
        return
    theme = getattr(getattr(st.context, "theme", None), "type", None) or "light"
    names = {int(k): v for k, v in load_config("model")["live"]["regime_names"].items()}
    ok = claims(d)
    today, prev = daily.iloc[-1], daily.iloc[-2]
    asof = daily.index[-1]
    runs = d["runs"]
    last = runs.iloc[-1].to_dict() if not runs.empty else {}

    st.subheader("SPY risk monitor", anchor=False)
    status = last.get("status", "unknown")
    badge = {"ok": ":green[● data ok]", "warn": ":orange[● warnings]",
             "error": ":red[● last run failed]", "waiting": ":orange[● waiting for data]"}
    local_tz = datetime.now().astimezone().tzinfo
    ran = pd.Timestamp(last.get("run_at")).tz_convert(local_tz) if last else None
    st.markdown(f"As of the **{asof:%a %d %b %Y}** close · {badge.get(status, status)} · "
                f"last run {ran:%d %b %H:%M %Z} · model `{last.get('version', '?')}`"
                if last else f"As of {asof:%d %b %Y}")

    tabs = st.tabs(["Today", "Regimes", "Volatility & position", "Macro", "Performance",
                    "Research & gates", "Data health"])

    # ---------------------------------------------------------------- Today
    with tabs[0]:
        c = st.columns(5)
        c[0].metric("Suggested SPY exposure", f"{today.exposure:.0%}",
                    f"{(today.exposure - prev.exposure) * 100:+.1f} pp vs prior day",
                    delta_color="off",
                    help="min(100%, 12% / 20-day realised vol), decided at the close")
        p_top = today[f"regime_p{int(today.regime_state)}"]
        c[1].metric(f"Regime (probability {p_top:.0%})", today.regime_name,
                    help="Most likely state of the 4-state HMM, filtered with data known today")
        c[2].metric("20-day realised vol", f"{today.rv20:.1%}",
                    f"{today.rv20 - prev.rv20:+.1%}", delta_color="inverse")
        if ok["C2"]:
            c[3].metric("Vol forecast, next 20 days", f"{today.vol_forecast_20d:.1%}",
                        help="HAR model (realised vol + VIX), refit quarterly. Holdout R² "
                             f"{d['holdout_results']['claims']['C2']['r2_log_vol']:.2f}")
        term = "inverted" if today.vix_vix3m >= 1 else "normal"
        c[4].metric(f"VIX (VIX/VIX3M {today.vix_vix3m:.2f}, {term})", f"{today.vix:.1f}",
                    f"{today.vix - prev.vix:+.1f}", delta_color="inverse")
        left, right = st.columns([3, 1])
        with left:
            recent = daily[daily.index >= asof - pd.DateOffset(years=2)]
            st.plotly_chart(charts.regime_history(recent, names, theme, 420),
                            width="stretch", theme=None)
        with right:
            st.markdown("**Regime probabilities today**")
            st.plotly_chart(charts.regime_bars(today, names, theme), width="stretch",
                            theme=None)
            ev = d["events"].copy()
            missing = ev.loc[ev["date"].isna(), "event"].tolist()
            ev["date"] = pd.to_datetime(ev["date"]).dt.strftime("%a %d %b %Y").fillna("—")
            st.markdown("**Calendar**")
            st.dataframe(ev, hide_index=True, width="stretch")
            if missing:
                st.warning(f"No date for: {', '.join(missing)}. Add next year's BLS schedule "
                           "to config/events.yaml (scheduled_releases).")
            else:
                st.caption("CPI and payrolls dates: BLS schedule, kept by hand in "
                           "config/events.yaml; check bls.gov for changes.")
        recent_macro = d["macro"][d["macro"].index >= asof - pd.DateOffset(years=2)]
        macro_grid(recent_macro, theme, ncols=3, height=220)

    # ---------------------------------------------------------------- Regimes
    with tabs[1]:
        span = st.radio("Range", ["2 years", "5 years", "Since 2012"], horizontal=True,
                        index=1)
        yrs = {"2 years": 2, "5 years": 5}.get(span)
        view = daily if yrs is None else daily[daily.index >= asof - pd.DateOffset(years=yrs)]
        st.plotly_chart(charts.regime_history(view, names, theme), width="stretch",
                        theme=None)
        st.caption("Background = most likely regime from the HMM filtered with data known "
                   "each day; the HMM is refit every quarter on all earlier data. Before 2022: "
                   "research out-of-sample; 2022 on: holdout, then live.")
        prof = d["regime_profile"].copy()
        prof = prof.rename(columns={"share_of_days": "% of days", "fwd20_vol": "Next 20d vol",
                                    "next_day_ret_ann": "SPY return (ann.)",
                                    "next_day_vol_ann": "SPY vol (ann.)"})
        st.markdown("**Typical behaviour by regime**")
        st.dataframe(prof.drop(columns="state").style.format(
            {"% of days": "{:.0%}", "Next 20d vol": "{:.1%}", "SPY return (ann.)": "{:.0%}",
             "SPY vol (ann.)": "{:.0%}"}), hide_index=True, width="stretch")
        if not ok["C3"]:
            st.warning("Claim C3 failed out of sample: the two bull regimes are not "
                       "distinguishable by risk after 2021.")
        st.markdown("**What the regime model looks at**")
        if not d["regime_inputs"].empty:
            st.dataframe(readings_table(d["regime_inputs"], names), hide_index=True,
                         width="stretch")
            st.caption(f"Readings for {d['regime_inputs']['date'].iloc[0]:%a %d %b %Y}. "
                       "Z-score = the 5-day average compared with its own past year, in "
                       "standard deviations: 0 is normal, beyond ±2 is unusual. The regime "
                       "columns show each regime's average z-score in the current model.")
        st.markdown(guide_table(INPUT_GUIDE))
        st.markdown(READING_TOGETHER)

    # ---------------------------------------------------------------- Volatility
    with tabs[2]:
        recent = daily[daily.index >= asof - pd.DateOffset(years=5)]
        cols = {"rv20": "Realised vol (20d)"}
        if ok["C2"]:
            cols["vol_forecast_20d"] = "Forecast, next 20d"
        v = recent.assign(vix_frac=recent["vix"] / 100)
        cols["vix_frac"] = "VIX / 100"
        st.plotly_chart(charts.lines(v, cols, theme, 320, ".0%",
                                     "Volatility, annualised"),
                        width="stretch", theme=None)
        st.plotly_chart(charts.exposure_area(recent, theme), width="stretch",
                        theme=None)
        st.caption("Suggested exposure = min(100%, 12% ÷ 20-day realised vol), decided at "
                   "each close for the next day; the rest earns T-bills. Not tuned.")

    # ---------------------------------------------------------------- Macro
    with tabs[3]:
        yield_curve_panel(d["yield_curve"], daily["spy_adj_close"], theme)
        macro_grid(d["macro"], theme)
        st.caption("HY/IG option-adjusted spreads are not available free before Dec 2023, so "
                   "credit is shown as ETF ratios (higher = credit outperforming).")

    # ---------------------------------------------------------------- Performance
    with tabs[4]:
        perf = d["performance"]
        st.plotly_chart(charts.performance(perf, theme), width="stretch", theme=None)
        stats = charts.period_stats(perf)
        st.dataframe(stats.style.format({"sharpe": "{:.2f}", "cagr": "{:.1%}", "vol": "{:.1%}",
                                         "max_dd": "{:.1%}"}),
                     hide_index=True, width="stretch")
        st.caption("After 3 bp per side costs; uninvested cash earns 3-month T-bills; Sharpe "
                   "is on returns over cash. Research = 2012-2021 walk-forward, holdout = the "
                   "one-time 2022+ check, live = after the holdout run. The vol-target rule "
                   "was a pre-set baseline, not chosen from the 31 trials.")

    # ---------------------------------------------------------------- Research
    with tabs[5]:
        p3, c2, ho = d["phase3_results"], d["cycle2_results"], d["holdout_results"]
        g = [
            ("G1 skill", "Cycle 1: FAIL · Cycle 2: " +
             ("PASS" if c2.get("gates", {}).get("G1", {}).get("pass") else "FAIL")),
            ("G2 vs benchmarks", "Cycle 1: FAIL · Cycle 2: " +
             ("PASS" if c2.get("gates", {}).get("G2", {}).get("pass") else "FAIL")),
            ("G3 holdout (cycle 2 final)",
             "PASS" if ho.get("G3_cycle2_final", {}).get("pass") else "FAIL"),
            ("G4 paper trading", "not started (dashboard only, by choice)"),
        ]
        st.markdown("**Gates**")
        st.dataframe(pd.DataFrame(g, columns=["Gate", "Result"]), hide_index=True,
                     width="stretch")
        cl = ho.get("claims", {})
        conseq = {"C1": "position shown with a warning", "C2": "vol forecast hidden",
                  "C3": "regime panels carry a warning", "C4": "downside panel hidden"}
        rows = [{"Claim": k, "Result": "PASS" if v.get("pass") else "FAIL",
                 "Consequence": "none" if v.get("pass") else conseq[k],
                 "Detail": json.dumps({a: (round(b, 3) if isinstance(b, float) else b)
                                       for a, b in v.items() if a != "pass"})}
                for k, v in cl.items()]
        st.markdown(f"**Holdout claims** ({ho.get('period', ['?', '?'])[0]} to "
                    f"{ho.get('period', ['?', '?'])[1]}, run once)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("Reports: `research/phase3_findings.md`, `research/cycle2_findings.md`, "
                    "`research/holdout_report.md`, `research/holdout_plan.md`.")
        if p3:
            best = p3["variants"][p3["best_variant"]]["sharpe"]
            bh = p3["baselines"]["buy_hold"]["sharpe"]
            st.caption(f"Cycle 1 best variant Sharpe {best:.2f} vs buy-and-hold {bh:.2f} "
                       "(2012-2021, after costs).")

    # ---------------------------------------------------------------- Health
    with tabs[6]:
        st.markdown("**Recent runs**")
        if not runs.empty:
            st.dataframe(runs.iloc[::-1].head(20), hide_index=True, width="stretch")
        st.markdown("**Inputs**")
        h = d["health"]
        st.dataframe(h, hide_index=True, width="stretch")
        st.caption("Parity = largest change in previously published values when recomputed "
                   "(should be ~0). Series marked 'not used by monitor' feed only research "
                   "models.")


main()
