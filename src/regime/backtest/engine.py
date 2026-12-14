"""Vectorised daily backtest. One decision per day, at the close.

Timing (``snapshot_close``, tested): exposure decided at the close of ``t`` earns SPY's
return from close ``t`` to close ``t+1``; the uninvested share earns the 3-month T-bill
rate known at ``t``. Trading cost is charged on the change in exposure at ``t``.
"""

from __future__ import annotations

import pandas as pd


def daily_returns(close: pd.Series) -> pd.Series:
    """Simple close-to-close returns, indexed by the day they are earned."""
    return close.pct_change(fill_method=None)


def run_backtest(
    exposure: pd.Series,
    spy_close: pd.Series,
    cash_rate_pct: pd.Series,
    cost_bps: float,
    delay_days: int = 0,
    borrow_fee_annual: float = 0.0,
) -> pd.DataFrame:
    """Daily P&L of an exposure path.

    Args:
        exposure: Exposure decided at each date's close (negative = short).
        spy_close: Total-return SPY price (same index).
        cash_rate_pct: Annual 3-month T-bill yield in percent, as known at each date.
        cost_bps: Cost per side in basis points, applied to ``|exposure change|``.
        delay_days: Shift exposure by this many days (feature-delay sensitivity).
        borrow_fee_annual: Fee on short exposure per year (e.g. 0.003). Short sale
            proceeds earn no interest; only the uninvested long share earns cash.

    Returns:
        Frame indexed by the earning day with ``exposure`` (held over the day), ``spy``,
        ``cash``, ``cost``, ``gross`` and ``net`` returns, and ``excess`` (net - cash).
    """
    # unknown exposure (before the first decision, or shifted in by the delay) = flat
    e = exposure.reindex(spy_close.index).shift(delay_days).fillna(0.0)
    held = e.shift(1)  # decided at the previous close
    spy = daily_returns(spy_close)
    cash = (cash_rate_pct.reindex(spy_close.index).ffill() / 100 / 252).shift(1)
    trade = e.diff().abs()
    trade.iloc[0] = abs(e.iloc[0])
    cost = (trade * cost_bps / 1e4).shift(1)
    short = (-held).clip(lower=0)
    borrow = short * borrow_fee_annual / 252
    gross = held * spy + (1 - held.clip(lower=0)) * cash
    net = gross - cost - borrow
    out = pd.DataFrame({"exposure": held, "spy": spy, "cash": cash, "cost": cost,
                        "borrow": borrow, "gross": gross, "net": net})
    out["excess"] = out["net"] - out["cash"]
    return out.dropna(subset=["exposure", "spy", "cash"])
