"""Plain-language guide to the six HMM inputs, shown on the Regimes tab.

The economic readings are standard interpretations; the HMM only sees the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class InputGuide:
    label: str
    fmt: str            # format for the raw value
    measures: str
    high: str
    low: str
    caveat: str


INPUT_GUIDE: dict[str, InputGuide] = {
    "spy_dist_ma200": InputGuide(
        "SPY vs 200-day average", "{:+.1%}", "Long-term trend",
        "Confidence in earnings and growth; dips tend to get bought",
        "Expectations are being marked down; trend-following funds often sell",
        "Slow: it confirms a downturn after it has begun"),
    "rv20": InputGuide(
        "20-day realised volatility", "{:.1%}", "How rough trading is now",
        "Big daily swings; can feed on itself as funds cut positions",
        "Little disagreement about the outlook; typical of steady bull markets",
        "Looks back 20 days, so it stays high after a shock. Also sets the suggested exposure"),
    "vix_vix3m": InputGuide(
        "VIX ÷ 3-month VIX", "{:.2f}", "How urgent the fear is",
        "Above 1 (inverted), investors are paying up for protection now; common in panics",
        "Below 1 is normal: the near term looks calmer than the months after",
        "Reacts fast, so short scares can move it"),
    "hyg_ief_chg20": InputGuide(
        "High-yield credit vs Treasuries, 20 days", "{:+.1%}", "Lenders\' nerves (HYG vs IEF)",
        "Investors are comfortable lending to weaker companies; funding is easy",
        "Worry about defaults and a move to safety; tighter funding can hurt earnings",
        "HYG and IEF react differently to interest rates, so it is not pure credit risk"),
    "slope_2s10s_chg20": InputGuide(
        "2s10s curve, 20-day change (pp)", "{:+.2f}", "Growth and Fed expectations",
        "Steepening is ambiguous: stronger growth (10y rising) or expected rate cuts (2y falling)",
        "Flattening often means tighter Fed policy or weaker long-term growth expectations",
        "Check which end moved, using the Macro tab"),
    "net_liq_chg4w": InputGuide(
        "Net liquidity, 4-week change", "{:+.1%}", "Cash in the system (Fed assets − TGA − RRP)",
        "More cash in markets, usually seen as supportive",
        "Cash is being drained, usually seen as a headwind",
        "Can rise in stress, because the Fed often adds cash when markets are in trouble"),
}

READING_TOGETHER = """**Reading them together**
- **Trend, volatility and credit all bad:** a broad sell-off.
- **Trend fine, credit weakening:** worth watching, though this regime has not been riskier \
than the calm one in our data.
- **Volatility high, credit fine:** more likely a stock-market wobble than a wider funding problem.

These are the usual economic interpretations. The model only sees patterns in the numbers, and \
it describes today\'s conditions; it does not forecast returns."""


def readings_table(inputs: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """Latest readings, formatted, with each regime's typical z-score."""
    out = pd.DataFrame({
        "Input": [INPUT_GUIDE[i].label for i in inputs["input"]],
        "Latest": ["—" if pd.isna(v) else INPUT_GUIDE[i].fmt.format(v)
                   for i, v in zip(inputs["input"], inputs["value"], strict=True)],
        "Z-score": _z(inputs["z"]),
    })
    for k, name in names.items():
        out[name] = _z(inputs[f"typical_{k}"])
    return out


def _z(s: pd.Series) -> list[str]:
    return ["—" if pd.isna(v) else f"{round(v, 1) + 0.0:+.1f}" for v in s]  # no "-0.0"


def guide_table(guide: dict[str, InputGuide]) -> str:
    """The explanations as a Markdown table (wraps long text, unlike a dataframe)."""
    rows = ["| Input | What it captures | When high or rising | When low or falling "
            "| Keep in mind |",
            "|---|---|---|---|---|"]
    rows += [f"| **{g.label}** | {g.measures} | {g.high} | {g.low} | {g.caveat} |"
             for g in guide.values()]
    return "\n".join(rows)
