"""Yield-curve comparison on the Macro tab: what moved between two dates, named in the usual
bond-market terms, with the standard (not model-based) reading of each move."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MATURITIES: dict[str, tuple[str, float]] = {      # column -> (label, years)
    "DGS3MO": ("3-month", 0.25), "DGS2": ("2-year", 2.0),
    "DGS10": ("10-year", 10.0), "DGS30": ("30-year", 30.0)}
LOOKBACKS = {"1 week": pd.DateOffset(weeks=1), "1 month": pd.DateOffset(months=1),
             "3 months": pd.DateOffset(months=3), "6 months": pd.DateOffset(months=6),
             "1 year": pd.DateOffset(years=1)}
MIN_BP = 5.0        # smaller moves in yields or in the 2s10s gap are not given a name

STORIES = {
    "Bear steepening": "Long yields rose more. Usual story: stronger growth, higher inflation "
                       "or worry about government debt. For stocks: good if growth-led, bad if "
                       "inflation-led.",
    "Bear flattening": "Short yields rose more. Usual story: the Fed is hiking, or expected to. "
                       "For stocks: a headwind that builds, though they can still rise.",
    "Bull steepening": "Short yields fell more. Usual story: the Fed is cutting, or expected "
                       "to. For stocks: good if inflation is beaten, bad if a recession is "
                       "coming.",
    "Bull flattening": "Long yields fell more. Usual story: worry about growth, lower inflation "
                       "expectations or demand for safety. For stocks: often a cautious backdrop.",
    "Twist steepening": "Short yields fell while long yields rose. Usual story: easier Fed "
                        "policy expected, with more long-run inflation or debt risk.",
    "Twist flattening": "Short yields rose while long yields fell. Usual story: tighter Fed "
                        "policy expected to slow growth.",
    "Parallel rise": "Short and long yields rose by about the same. For stocks: higher rates "
                     "weigh on valuations unless growth is improving.",
    "Parallel fall": "Short and long yields fell by about the same. For stocks: helps "
                     "valuations, unless it reflects weaker growth.",
    "Little change": "The 2-year and 10-year barely moved.",
}


@dataclass(frozen=True)
class CurveMove:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    change_bp: pd.Series                # every stored column, in basis points
    slope_bp: tuple[float, float]       # 10Y - 2Y at start and end


def classify(d2: float, d10: float) -> str:
    """Name a move from the 2Y and 10Y changes in basis points. ``Bull`` means yields fell
    (bond prices rose)."""
    slope = d10 - d2
    if max(abs(d2), abs(d10)) < MIN_BP:
        return "Little change"
    if abs(slope) < MIN_BP:
        return "Parallel rise" if d2 + d10 > 0 else "Parallel fall"
    shape = "steepening" if slope > 0 else "flattening"
    if d2 * d10 < 0 and min(abs(d2), abs(d10)) >= MIN_BP:
        return f"Twist {shape}"
    return f"{'Bear' if d2 + d10 > 0 else 'Bull'} {shape}"


def curve_move(yields: pd.DataFrame, lookback: str) -> CurveMove | None:
    """Compare the latest full curve with the last one on or before the look-back date."""
    y = yields.dropna(subset=list(MATURITIES))
    if y.empty:
        return None
    end = y.index[-1]
    past = y.index[y.index <= end - LOOKBACKS[lookback]]
    if past.empty:
        return None
    start = past[-1]
    chg = ((y.loc[end] - y.loc[start]) * 100).round(1)
    slope = (y["DGS10"] - y["DGS2"]) * 100
    return CurveMove(classify(chg["DGS2"], chg["DGS10"]), start, end, chg,
                     (float(slope[start]), float(slope[end])))


def stock_check(d10: float, spy_ret: float) -> str:
    """Standard cross-reading of the 10-year yield and SPY; empty when either barely moved."""
    if pd.isna(spy_ret) or abs(d10) < MIN_BP or abs(spy_ret) < 0.01:
        return ""
    return {(False, True): "Yields down, stocks up: often relief about rates.",
            (False, False): "Yields down, stocks down: often fear about growth.",
            (True, True): "Yields up, stocks up: often optimism about growth.",
            (True, False): "Yields up, stocks down: often fear about rates or inflation.",
            }[(d10 > 0, spy_ret > 0)]


def move_text(m: CurveMove, spy_ret: float) -> str:
    """Markdown summary of the move."""
    c = m.change_bp
    out = [f"**{m.name}.** {STORIES[m.name]}", "",
           f"- **10-year minus 2-year:** {m.slope_bp[0]:+.0f} bp to {m.slope_bp[1]:+.0f} bp"
           + (" (inverted)" if m.slope_bp[1] < 0 else "")]
    if pd.notna(c.get("DFII10")) and pd.notna(c.get("T10YIE")):
        out.append(f"- **10-year change of {c['DGS10']:+.0f} bp:** real yield "
                   f"{c['DFII10']:+.0f}, expected inflation {c['T10YIE']:+.0f}")
    if pd.notna(spy_ret):
        check = stock_check(c["DGS10"], spy_ret)
        out.append(f"- **SPY over the same dates:** {spy_ret:+.1%}."
                   + (f" {check}" if check else ""))
    return "\n".join(out)


def spy_return(spy: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """SPY total return between the last closes on or before each date."""
    a, b = spy.loc[:start], spy.loc[:end]
    return float(b.iloc[-1] / a.iloc[-1] - 1) if len(a) and len(b) else float("nan")
