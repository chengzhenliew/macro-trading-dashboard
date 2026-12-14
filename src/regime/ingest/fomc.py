"""Scheduled FOMC decision dates from federalreserve.gov (approved 2026-12-14).

Only scheduled meetings are kept: unscheduled meetings, conference calls and notation votes
were not known in advance and would leak. Scheduled meetings that were later cancelled
(March 17-18, 2020) are kept: until cancelled they were the known next meeting, and
dropping them would leak the cancellation. The decision date is
the last day of the meeting (statement at 14:00 ET, before the 15:30 ET decision).
Dates are schedule information, not observations: they go to the ``events`` table.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from regime.ingest.base import cached_fetch, http_get
from regime.store import Store

log = logging.getLogger(__name__)

BASE = "https://www.federalreserve.gov/monetarypolicy"
CURRENT = f"{BASE}/fomccalendars.htm"
HISTORICAL = BASE + "/fomchistorical{year}.htm"
FIRST_YEAR = 2005
EXCLUDE = re.compile(r"unscheduled|notation|conference call", re.I)
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june",
                                      "july", "august", "september", "october", "november",
                                      "december"], start=1)}
MON3 = {m[:3]: i for m, i in MONTHS.items()}


def _month(name: str) -> int:
    key = name.strip().lower()
    return MONTHS.get(key) or MON3[key[:3]]


def parse_historical(html: str, year: int) -> list[pd.Timestamp]:
    """Decision dates from a ``fomchistorical{year}.htm`` page (headings like
    'January 29-30 Meeting - 2008', 'April/May 30-1 Meeting - 2013',
    'January 31-February 1 Meeting - 2006')."""
    out = []
    for h in re.findall(r"<h5[^>]*>(.*?)</h5>", html, re.S):
        text = re.sub(r"<[^>]+>|\s+", " ", h).strip()
        if "Meeting" not in text or EXCLUDE.search(text):
            continue
        m = re.match(r"([A-Za-z/]+) (\d+)(?:-(?:([A-Za-z]+) )?(\d+))?", text)
        if not m:
            continue
        month = _month(m.group(3) or m.group(1).split("/")[-1])
        day = int(m.group(4) or m.group(2))
        out.append(pd.Timestamp(year, month, day))
    return out


def parse_current(html: str) -> list[pd.Timestamp]:
    """Decision dates from ``fomccalendars.htm`` (per-year panels of month/date rows)."""
    out = []
    parts = re.split(r"(\d{4}) FOMC Meetings", html)
    for year_s, body in zip(parts[1::2], parts[2::2], strict=True):
        year = int(year_s)
        rows = re.findall(
            r'fomc-meeting__month[^>]*>\s*<strong>(.*?)</strong>.*?fomc-meeting__date[^>]*>(.*?)</div>',
            body, re.S)
        for month_s, date_s in rows:
            text = re.sub(r"<[^>]+>|\s+", " ", f"{month_s} {date_s}")
            if EXCLUDE.search(text):
                continue
            months = month_s.split("/")
            days = re.findall(r"\d+", re.sub(r"<[^>]+>", " ", date_s))
            if not days:
                continue
            out.append(pd.Timestamp(year, _month(months[-1]), int(days[-1])))
    return out


def fetch_fomc() -> pd.DataFrame:
    dates: set[pd.Timestamp] = set(parse_current(http_get(CURRENT).text))
    first_current = min(d.year for d in dates)
    for year in range(FIRST_YEAR, first_current):
        dates |= set(parse_historical(http_get(HISTORICAL.format(year=year)).text, year))
    return pd.DataFrame({"date": sorted(dates)})


def ingest(store: Store, refresh: bool = True) -> dict[str, int]:
    raw, cached = cached_fetch("events", "fomc_scheduled", fetch_fomc, refresh)
    dates = pd.DatetimeIndex(raw["date"])
    per_year = dates.year.value_counts().sort_index()
    odd = per_year[(per_year != 8) & (per_year.index < pd.Timestamp.now().year + 1)]
    if len(odd):
        log.warning("FOMC: years without exactly 8 scheduled meetings: %s", odd.to_dict())
    n = store.write_events("fomc", dates, source="federalreserve.gov")
    log.info("FOMC: %d scheduled decision dates%s", n, " (cache)" if cached else "")
    return {"fomc": n}
