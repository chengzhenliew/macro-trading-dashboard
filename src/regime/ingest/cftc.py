"""CFTC Traders in Financial Futures (futures only), E-mini S&P 500, via Socrata."""

from __future__ import annotations

import logging

import pandas as pd

from regime.config import load_config
from regime.ingest.base import build_observations, cached_fetch, http_get
from regime.store import Store

log = logging.getLogger(__name__)

FIELDS = {
    "lev_money_positions_long": "lev_long",
    "lev_money_positions_short": "lev_short",
    "asset_mgr_positions_long": "am_long",
    "asset_mgr_positions_short": "am_short",
    "open_interest_all": "oi",
}
PREFIX = "CFTC_ES"


def fetch_tff(api_url: str, contract_code: str) -> pd.DataFrame:
    """All weekly TFF rows for one contract."""
    params = {
        "$select": ",".join(["report_date_as_yyyy_mm_dd", *FIELDS]),
        "$where": f"cftc_contract_market_code='{contract_code}'",
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50_000,
    }
    return pd.DataFrame(http_get(api_url, params).json())


def to_observations(raw: pd.DataFrame, rule: str) -> pd.DataFrame:
    """One series per position field, e.g. ``CFTC_ES:lev_long``."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize()
    if df["date"].duplicated().any():
        log.warning("CFTC: %d duplicate report dates; keeping first", df["date"].duplicated().sum())
        df = df.drop_duplicates("date")
    frames = [build_observations(f"{PREFIX}:{name}", df["date"], df[col], rule, "cftc")
              for col, name in FIELDS.items()]
    return pd.concat(frames, ignore_index=True)


def ingest(store: Store, refresh: bool = True) -> dict[str, int]:
    cfg = load_config("sources")["cftc"]
    raw, cached = cached_fetch("cftc", f"tff_{cfg['contract_code']}",
                               lambda: fetch_tff(cfg["api_url"], cfg["contract_code"]), refresh)
    n = store.write("cftc", to_observations(raw, cfg["rule"]))
    log.info("CFTC: %d rows%s", n, " (cache)" if cached else "")
    return {PREFIX: n}
