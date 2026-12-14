"""Shared ingestion helpers: raw-response caching and observation building.

Ingestion is two steps: fetch the raw response (cached under ``data/raw/<source>/``)
and convert it with a pure function into observation rows. Because rules are applied
at conversion time, changing ``config/availability.yaml`` never needs a re-download.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import requests

from regime.availability import compute_available_at
from regime.config import DATA_DIR
from regime.schema import OBSERVATION_COLUMNS

log = logging.getLogger(__name__)

RAW_DIR = DATA_DIR / "raw"


class FetchError(RuntimeError):
    """A source could not be fetched and no cache exists."""


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def cached_fetch(
    source: str, name: str, fetch: Callable[[], pd.DataFrame], refresh: bool = True
) -> tuple[pd.DataFrame, bool]:
    """Fetch a raw frame, caching it as Parquet; fall back to the cache on failure.

    Args:
        source: Source folder under ``data/raw``.
        name: Cache file name (sanitised).
        fetch: Zero-argument callable returning the raw frame.
        refresh: If False, use the cache when it exists and skip the network.

    Returns:
        ``(frame, from_cache)``.

    Raises:
        FetchError: If the fetch fails and there is no cache.
    """
    path = RAW_DIR / source / f"{_safe(name)}.parquet"
    if not refresh and path.exists():
        return pd.read_parquet(path), True
    try:
        df = fetch()
        if df is None or df.empty:
            raise FetchError(f"{source}/{name}: empty response")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
        return df, False
    except Exception as exc:  # noqa: BLE001 - any failure falls back to cache
        if path.exists():
            log.warning("%s/%s: fetch failed (%s); using cache %s", source, name, exc, path)
            return pd.read_parquet(path), True
        raise FetchError(f"{source}/{name}: fetch failed and no cache: {exc}") from exc


def http_get(url: str, params: dict[str, Any] | None = None, *, retries: int = 3,
             timeout: float = 60, redact: tuple[str, ...] = ()) -> requests.Response:
    """GET with retries on 429/5xx. Error messages never include ``redact`` values."""
    last: str = ""
    for attempt in range(retries):
        try:
            # Default requests User-Agent: FRED stalls requests with custom agents.
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last = type(exc).__name__
        else:
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        time.sleep(2 ** attempt)
    msg = f"GET {url} failed: {last}"
    for secret in redact:
        msg = msg.replace(secret, "***")
    raise FetchError(msg)


def build_observations(
    series_id: str,
    obs_dates: Any,
    values: Any,
    rule: str,
    source: str,
    vintage_dates: Any | None = None,
) -> pd.DataFrame:
    """Build observation rows, computing ``available_at`` from ``rule``.

    Rows with missing values are dropped (missing stays missing; nothing is filled).
    For non-vintage rules, ``vintage_date`` is the New York date of ``available_at``.
    """
    df = pd.DataFrame({
        "obs_date": pd.DatetimeIndex(pd.to_datetime(pd.Series(obs_dates).to_numpy()))
        .normalize(),
        "value": pd.to_numeric(pd.Series(values).to_numpy(), errors="coerce"),
    })
    if vintage_dates is not None:
        df["vintage_date"] = pd.to_datetime(pd.Series(vintage_dates).to_numpy()).normalize()
    df = df.dropna(subset=["value"]).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in OBSERVATION_COLUMNS.items()})
    vint = df["vintage_date"] if vintage_dates is not None else None
    df["available_at"] = compute_available_at(rule, df["obs_date"], vint)
    if vintage_dates is None:
        df["vintage_date"] = df["available_at"].dt.tz_convert("America/New_York") \
            .dt.tz_localize(None).dt.normalize()
    df["series_id"] = series_id
    df["source"] = source
    return df[list(OBSERVATION_COLUMNS)].astype(OBSERVATION_COLUMNS)
