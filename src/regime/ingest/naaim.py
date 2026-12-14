"""NAAIM Exposure Index: weekly xlsx found via the naaim.org WordPress media search."""

from __future__ import annotations

import io
import logging
import re

import pandas as pd

from regime.config import load_config
from regime.ingest.base import FetchError, build_observations, cached_fetch, http_get
from regime.store import Store

log = logging.getLogger(__name__)

# Column-name keyword -> series suffix (matched case-insensitively).
COLUMNS = {
    "naaim number": "number",
    "most bearish": "bearish",
    "quart1": "q1",
    "quart2": "median",
    "quart3": "q3",
    "most bullish": "bullish",
    "standard deviation": "stdev",
}
PREFIX = "NAAIM"


def latest_file_url(search_url: str, prefix: str) -> str:
    """URL of the most recent data file (by the date in its file name)."""
    media = http_get(search_url, {"search": prefix, "per_page": 20, "orderby": "date"}).json()
    urls = [m.get("source_url", "") for m in media]
    dated = []
    for u in urls:
        m = re.search(rf"{prefix}.*?(\d{{4}}-\d{{2}}-\d{{2}})\.xlsx$", u)
        if m:
            dated.append((m.group(1), u))
    if not dated:
        raise FetchError("NAAIM: no data file found in media search")
    return max(dated)[1]


def fetch_naaim(search_url: str, prefix: str) -> pd.DataFrame:
    url = latest_file_url(search_url, prefix)
    log.info("NAAIM file: %s", url)
    raw = pd.read_excel(io.BytesIO(http_get(url).content))
    raw.columns = [str(c).strip() for c in raw.columns]
    return raw


def to_observations(raw: pd.DataFrame, rule: str) -> pd.DataFrame:
    """One series per statistic, e.g. ``NAAIM:number``."""
    date_col = next(c for c in raw.columns if c.lower() == "date")
    df = raw.dropna(subset=[date_col]).copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df = df.drop_duplicates(date_col).sort_values(date_col)
    frames = []
    for key, name in COLUMNS.items():
        col = next((c for c in df.columns if c.lower().startswith(key)), None)
        if col is None:
            log.warning("NAAIM: column %r not found", key)
            continue
        frames.append(build_observations(f"{PREFIX}:{name}", df[date_col], df[col], rule, "naaim"))
    return pd.concat(frames, ignore_index=True)


def ingest(store: Store, refresh: bool = True) -> dict[str, int]:
    cfg = load_config("sources")["naaim"]
    raw, cached = cached_fetch("naaim", "exposure",
                               lambda: fetch_naaim(cfg["media_search_url"], cfg["file_prefix"]),
                               refresh)
    n = store.write("naaim", to_observations(raw, cfg["rule"]))
    log.info("NAAIM: %d rows%s", n, " (cache)" if cached else "")
    return {PREFIX: n}
