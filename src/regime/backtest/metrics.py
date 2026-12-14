"""Performance metrics on daily backtest output (net of costs)."""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns.fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def sharpe(excess: pd.Series) -> float:
    sd = excess.std()
    return float(excess.mean() / sd * np.sqrt(ANN)) if sd and sd > 0 else 0.0


def trades(exposure: pd.Series) -> pd.DataFrame:
    """Contiguous invested spells: start, end and length in days."""
    inv = (exposure > 0).astype(int)
    starts = inv.index[(inv.diff().fillna(inv.iloc[0]) == 1).to_numpy()]
    ends = inv.index[(inv.diff().shift(-1).fillna(-inv.iloc[-1]) == -1).to_numpy()]
    lens = [int(((inv.index >= s) & (inv.index <= e)).sum()) for s, e in zip(starts, ends,
                                                                               strict=False)]
    return pd.DataFrame({"start": starts[:len(lens)], "end": ends[:len(lens)], "days": lens})


def summarize(bt: pd.DataFrame) -> dict[str, float]:
    """CAGR, vol, Sharpe, Sortino, max drawdown, Calmar, hit rate, trade length, turnover,
    time invested."""
    net, ex = bt["net"], bt["excess"]
    years = len(net) / ANN
    wealth = float((1 + net).prod())
    cagr = wealth ** (1 / years) - 1 if years > 0 else np.nan
    downside = ex[ex < 0].std() * np.sqrt(ANN)
    mdd = max_drawdown(net)
    invested = bt["exposure"] > 0
    tr = trades(bt["exposure"])
    return {
        "cagr": cagr,
        "vol": float(net.std() * np.sqrt(ANN)),
        "sharpe": sharpe(ex),
        "sortino": float(ex.mean() * ANN / downside) if downside > 0 else np.nan,
        "max_dd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "hit_rate": float((net[invested] > bt["cash"][invested]).mean()) if invested.any()
        else np.nan,
        "avg_trade_days": float(tr["days"].mean()) if len(tr) else np.nan,
        "trades_per_year": float(len(tr) / years) if years > 0 else np.nan,
        "turnover_per_year": float(bt["exposure"].diff().abs().sum() / years),
        "pct_invested": float(bt["exposure"].mean()),
        "days": int(len(net)),
    }


def by_group(bt: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """:func:`summarize` per group label (e.g. regime at the start of each day)."""
    g = groups.reindex(bt.index)
    rows = {k: summarize(bt[g == k]) for k in sorted(g.dropna().unique()) if (g == k).sum() > 20}
    return pd.DataFrame(rows).T
