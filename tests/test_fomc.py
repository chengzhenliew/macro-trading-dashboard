"""FOMC calendar parsing: scheduled meetings only, last day of the meeting."""

from __future__ import annotations

import pandas as pd

from regime.ingest.fomc import parse_current, parse_historical


def h5(*titles: str) -> str:
    return "".join(f"<h5 class='panel-heading'>{t}</h5>" for t in titles)


def test_historical_keeps_scheduled_and_handles_cross_month() -> None:
    html = h5("January 29-30 Meeting - 2013", "April/May 30-1 Meeting - 2013",
              "October 16 (unscheduled) - 2013", "May 9 Conference Call - 2010",
              "March 19 (notation vote) - 2020", "January 31-February 1 Meeting - 2006",
              "March 18 Meeting - 2008")
    got = parse_historical(html, 2013)
    assert got == [pd.Timestamp("2013-01-30"), pd.Timestamp("2013-05-01"),
                   pd.Timestamp("2013-02-01"), pd.Timestamp("2013-03-18")]


def test_historical_excludes_unscheduled_but_keeps_cancelled_scheduled() -> None:
    html = h5("March 2 (unscheduled) Meeting - 2020", "March 15 (unscheduled) Meeting - 2020",
              "March 17-18 (cancelled) Meeting - 2020", "April 28-29 Meeting - 2020")
    assert parse_historical(html, 2020) == [pd.Timestamp("2020-03-18"),
                                            pd.Timestamp("2020-04-29")]


def test_current_page_rows() -> None:
    row = ('<div class="fomc-meeting__month col"><strong>{m}</strong></div>'
           '<div class="fomc-meeting__date col">{d}</div>')
    html = ("2021 FOMC Meetings" + row.format(m="January", d="26-27")
            + row.format(m="March", d="16-17*") + row.format(m="Apr/May", d="30-1")
            + "2022 FOMC Meetings" + row.format(m="March", d="4 (unscheduled)")
            + row.format(m="December", d="13-14*"))
    assert parse_current(html) == [pd.Timestamp("2021-01-27"), pd.Timestamp("2021-03-17"),
                                   pd.Timestamp("2021-05-01"), pd.Timestamp("2022-12-14")]
