"""Point-in-time inputs for the feature library.

:class:`FeatureInputs` is everything the features may see: first-release observation
rows and scheduled event calendars. :class:`Panels` turns rows into daily series
aligned to decision dates, reading each series as of the right time:

- market prices (Yahoo history): the session close stands in for the 15:30 ET snapshot
  (``price_read="close_proxy"``, approved); live runs read at the decision time
  (``price_read="decision"``), where the stored snapshot has ``available_at`` 15:30 ET.
- everything else: the decision time (15:30 ET, earlier on half days).

Values are carried forward from their ``available_at`` and become missing once older
than ``max_stale_days`` for their frequency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from regime.calendar import decision_times, session_closes
from regime.config import load_config
from regime.ingest.fred import fred_series_config
from regime.store import Store, pit_asof

PriceRead = Literal["close_proxy", "decision"]
CBOE_SETTLE = pd.Timedelta(minutes=15)


@dataclass
class FeatureInputs:
    """Data a feature build may use.

    Attributes:
        obs: First-release observation rows (store schema) for all required series.
        events: Scheduled event dates by name (``cpi``, ``payrolls``, ``fomc``).
    """

    obs: pd.DataFrame
    events: dict[str, pd.DatetimeIndex] = field(default_factory=dict)

    def truncated(self, cutoff: pd.Timestamp) -> FeatureInputs:
        """Inputs with only rows available at or before ``cutoff`` (for truncation tests)."""
        return FeatureInputs(self.obs[self.obs["available_at"] <= cutoff], dict(self.events))


def max_read_time(day: pd.Timestamp) -> pd.Timestamp:
    """Latest instant any input is read at for decision date ``day``."""
    d = pd.DatetimeIndex([pd.Timestamp(day)])
    return max(decision_times(d)[0], session_closes(d)[0] + CBOE_SETTLE)


def load_inputs(store: Store, end: pd.Timestamp, series_ids: list[str]) -> FeatureInputs:
    """Read every input needed to build features for decision dates up to ``end``."""
    obs = store.read_asof(max_read_time(end), series_ids, first_release=True)
    events = {
        "cpi": store.release_dates("CPIAUCSL"),
        "payrolls": store.release_dates("PAYEMS"),
        "fomc": store.event_dates("fomc"),
    }
    return FeatureInputs(obs, events)


def _frequency(series_id: str) -> str:
    base = series_id.split(":")[0]
    fred = fred_series_config()
    if base in fred:
        return fred[base]["freq"]
    if base in ("CFTC_ES", "NAAIM"):
        return "weekly"
    return "daily"


class Panels:
    """Daily point-in-time series aligned to decision dates (cached per series)."""

    def __init__(self, inputs: FeatureInputs, dates: pd.DatetimeIndex,
                 price_read: PriceRead = "close_proxy") -> None:
        self.dates = pd.DatetimeIndex(dates).normalize()
        self.inputs = inputs
        cfg = load_config("model")["features"]
        self.max_stale = {k: pd.Timedelta(days=v) for k, v in cfg["max_stale_days"].items()}
        self.t_decision = decision_times(self.dates)
        if price_read == "close_proxy":
            self.t_price = session_closes(self.dates) + CBOE_SETTLE
        elif price_read == "decision":
            self.t_price = self.t_decision
        else:
            raise ValueError(f"Unknown price_read {price_read!r}")
        self._rows = dict(tuple(inputs.obs.groupby("series_id", sort=False)))
        self._cache: dict[str, pd.Series] = {}

    def _asof(self, rows: pd.DataFrame | None, times: pd.DatetimeIndex, freq: str) -> pd.Series:
        out = pit_asof(rows, times)
        age = times - pd.DatetimeIndex(out["obs_date"]).tz_localize("UTC")
        vals = out["value"].to_numpy().copy()
        vals[~(age <= self.max_stale[freq])] = np.nan  # also NaN where obs_date is NaT
        return pd.Series(vals, index=self.dates)

    def get(self, series_id: str) -> pd.Series:
        """Latest known value of a stored series at each decision date."""
        if series_id not in self._cache:
            rows = self._rows.get(series_id)
            is_price = rows is not None and len(rows) and rows["source"].iloc[0] == "prices"
            times = self.t_price if is_price else self.t_decision
            self._cache[series_id] = self._asof(rows, times, _frequency(series_id))
        return self._cache[series_id]

    def derived(self, name: str, series_id: str,
                fn: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.Series:
        """A release-level transform of a series (e.g. m/m change), then point-in-time.

        ``fn`` maps the series' rows (sorted by ``obs_date``) to rows with ``obs_date``,
        ``value`` and ``available_at``; it must only combine an observation with earlier
        ones, and its ``available_at`` must be the latest of the rows it used.
        """
        key = f"derived:{name}"
        if key not in self._cache:
            rows = self._rows.get(series_id)
            out = None if rows is None else fn(rows.sort_values("obs_date").reset_index(
                drop=True))
            self._cache[key] = self._asof(out, self.t_decision, _frequency(series_id))
        return self._cache[key]


# ---------------------------------------------------------------- release-level transforms
def _consecutive(rows: pd.DataFrame, lag: int, max_gap_days: int) -> pd.Series:
    gap = (rows["obs_date"] - rows["obs_date"].shift(lag)).dt.days
    return gap <= max_gap_days


def release_change(lag: int = 1, *, log: bool, max_gap_days: int
                   ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Change between an observation and the one ``lag`` releases earlier."""
    def fn(rows: pd.DataFrame) -> pd.DataFrame:
        v = rows["value"]
        chg = np.log(v / v.shift(lag)) if log else v - v.shift(lag)
        chg = chg.where(_consecutive(rows, lag, max_gap_days))
        avail = pd.concat([rows["available_at"], rows["available_at"].shift(lag)], axis=1) \
            .max(axis=1)
        return pd.DataFrame({"obs_date": rows["obs_date"], "value": chg,
                             "available_at": avail}).dropna(subset=["value"])
    return fn


def release_change_of_change(*, log: bool, max_gap_days: int
                             ) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Change in the release-to-release change: a simple surprise proxy."""
    first = release_change(1, log=log, max_gap_days=max_gap_days)

    def fn(rows: pd.DataFrame) -> pd.DataFrame:
        c = first(rows).reset_index(drop=True)
        return release_change(1, log=False, max_gap_days=max_gap_days)(c)
    return fn
