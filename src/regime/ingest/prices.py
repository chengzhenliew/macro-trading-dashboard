"""Daily ETF and Cboe index history from Yahoo Finance (history only).

The live pipeline must not depend on Yahoo; it uses a broker snapshot (Phase 5).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from regime.availability import compute_available_at
from regime.config import load_config
from regime.ingest.base import build_observations, cached_fetch
from regime.store import Store

log = logging.getLogger(__name__)

FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
          "Adj Close": "adj_close", "Volume": "volume"}
INDEX_FIELDS = ("open", "high", "low", "close")  # indices: no volume, adj_close == close
DOWNLOAD_START = "2005-01-01"


def tickers() -> dict[str, dict[str, Any]]:
    """``{ticker: {"rule", "rule_open", "bad_tick"}}`` for all configured tickers.

    The bad-tick filter applies to ETFs only: volatility indices genuinely spike and revert.
    """
    src = load_config("sources")
    out: dict[str, dict[str, Any]] = {}
    for block in ("prices", "volatility"):
        cfg = src[block]
        names = cfg["etfs"] if block == "prices" else cfg["tickers"]
        for t in names:
            out[t] = {"rule": cfg["rule"], "rule_open": cfg["rule_open"],
                      "bad_tick": cfg.get("bad_tick")}
    return out


def fetch_yahoo(ticker: str) -> pd.DataFrame:
    """Raw daily bars for one ticker: index ``date``, columns as Yahoo names them."""
    import yfinance as yf

    df = yf.download(ticker, start=DOWNLOAD_START, auto_adjust=False, actions=False,
                     progress=False, multi_level_index=False, threads=False)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df[[c for c in FIELDS if c in df.columns]]


def find_bad_ticks(close: pd.Series, threshold: float, reversal_tolerance: float
                   ) -> pd.DatetimeIndex:
    """Dates whose close is a one-day spike that fully reverses the next day.

    A bar ``t`` is bad if ``|r_t|`` and ``|r_{t+1}|`` both exceed ``log(1 + threshold)``,
    have opposite signs, and ``|r_t + r_{t+1}| < reversal_tolerance * |r_t|``.
    """
    r = np.log(close.astype(float)).diff()
    nxt = r.shift(-1)
    lim = np.log1p(threshold)
    bad = (r.abs() > lim) & (nxt.abs() > lim) & (np.sign(r) != np.sign(nxt)) & (
        (r + nxt).abs() < reversal_tolerance * r.abs())
    return pd.DatetimeIndex(close.index[bad.to_numpy()])


def to_observations(raw: pd.DataFrame, ticker: str, rule: str, rule_open: str,
                    now: pd.Timestamp | None = None,
                    bad_tick: dict[str, float] | None = None) -> pd.DataFrame:
    """Convert raw bars to observations, one series per field (``SPY:close`` etc.).

    Bars whose session has not closed by ``now`` are dropped: they are partial.
    With ``bad_tick``, spike-and-reverse bars (Yahoo errors) are dropped (left missing).
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    closes = compute_available_at(rule, raw.index)
    raw = raw.loc[(closes <= now)]
    if bad_tick is not None and "Close" in raw.columns:
        bad = find_bad_ticks(raw["Close"].dropna(), **bad_tick)
        if len(bad):
            log.warning("%s: %d bad tick(s) set missing: %s", ticker, len(bad),
                        ", ".join(str(d.date()) for d in bad))
            raw = raw.drop(index=bad)
    is_index = ticker.startswith("^")
    frames = []
    for col, field in FIELDS.items():
        if col not in raw.columns or (is_index and field not in INDEX_FIELDS):
            continue
        frames.append(build_observations(f"{ticker}:{field}", raw.index, raw[col],
                                         rule_open if field == "open" else rule, "prices"))
    return pd.concat(frames, ignore_index=True)


def ingest(store: Store, refresh: bool = True) -> dict[str, int]:
    """Ingest every configured ticker. Returns rows written per ticker."""
    written: dict[str, int] = {}
    for t, cfg in tickers().items():
        raw, cached = cached_fetch("prices", t, lambda t=t: fetch_yahoo(t), refresh)
        written[t] = store.write("prices", to_observations(
            raw, t, cfg["rule"], cfg["rule_open"], bad_tick=cfg["bad_tick"]))
        log.info("%s: %d rows%s", t, written[t], " (cache)" if cached else "")
    return written
