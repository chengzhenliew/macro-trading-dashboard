"""Point-in-time observation store (DuckDB, one table per source).

Writes replace every row of the series they contain (ingestion always pulls full
history). Reads are point-in-time: they only return rows with
``available_at <= as_of``, and never return holdout rows while the holdout is locked.

``available_at`` is stored as a naive TIMESTAMP that is always UTC, and returned as
tz-aware UTC.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType

import duckdb
import numpy as np
import pandas as pd

from regime.config import DATA_DIR
from regime.holdout import guard, holdout_start, is_unlocked
from regime.schema import OBSERVATION_COLUMNS, validate_observations

SOURCES: tuple[str, ...] = ("fred", "alfred", "prices", "cftc", "naaim")
_COLS = ", ".join(OBSERVATION_COLUMNS)


def pit_asof(rows: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Point-in-time "latest known value" of one series at each time (vectorised).

    For each ``t`` in ``times``: among ``rows`` with ``available_at <= t``, take the latest
    ``obs_date`` and the most recently available value for it (so a revision of the latest
    observation replaces it; revisions of older observations do not).

    Args:
        rows: One series with ``obs_date``, ``value`` and tz-aware ``available_at``.
        times: tz-aware times.

    Returns:
        Frame indexed by ``times`` with ``value``, ``obs_date`` and ``available_at`` (of the
        row that set the value); NaN/NaT before the first available row.
    """
    times = pd.DatetimeIndex(times).tz_convert("UTC").as_unit("ns")
    n = len(times)
    if rows is None or rows.empty:
        return pd.DataFrame({
            "value": np.full(n, np.nan),
            "obs_date": pd.DatetimeIndex(np.full(n, np.datetime64("NaT", "ns"))),
            "available_at": pd.DatetimeIndex(np.full(n, np.datetime64("NaT", "ns")))
            .tz_localize("UTC"),
        }, index=times)
    r = rows.sort_values(["available_at", "obs_date"], kind="stable")
    avail = pd.DatetimeIndex(r["available_at"]).tz_convert("UTC").as_unit("ns")
    obs = pd.DatetimeIndex(r["obs_date"]).as_unit("ns").to_numpy()
    vals = r["value"].to_numpy(dtype=float)
    is_new = obs == np.maximum.accumulate(obs)  # sets or revises the latest observation
    setter = np.maximum.accumulate(np.where(is_new, np.arange(len(r)), 0))
    idx = np.searchsorted(avail.asi8, times.asi8, side="right") - 1
    ok = idx >= 0
    take = setter[np.where(ok, idx, 0)]
    out = pd.DataFrame({
        "value": np.where(ok, vals[take], np.nan),
        "obs_date": pd.DatetimeIndex(np.where(ok, obs[take], np.datetime64("NaT", "ns"))),
        "available_at": pd.DatetimeIndex(np.where(ok, avail.asi8[take], pd.NaT.value))
        .tz_localize("UTC"),
    }, index=times)
    return out


def _table(source: str) -> str:
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}; expected one of {SOURCES}")
    return f"obs_{source}"


def _to_utc(ts: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        raise ValueError("as_of / decision times must be timezone-aware")
    return t.tz_convert("UTC")


class Store:
    """DuckDB-backed point-in-time store.

    Args:
        path: Database file; defaults to ``data/store.duckdb``.
        read_only: Open without write access (e.g. for the dashboard).
    """

    def __init__(self, path: str | Path | None = None, read_only: bool = False) -> None:
        self.path = Path(path) if path is not None else DATA_DIR / "store.duckdb"
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path), read_only=read_only)
        if not read_only:
            self._init_schema()

    def _init_schema(self) -> None:
        for src in SOURCES:
            self.con.execute(
                f"""CREATE TABLE IF NOT EXISTS {_table(src)} (
                    series_id VARCHAR NOT NULL,
                    obs_date TIMESTAMP NOT NULL,
                    value DOUBLE,
                    available_at TIMESTAMP NOT NULL,
                    vintage_date TIMESTAMP,
                    source VARCHAR NOT NULL)"""
            )
        self.con.execute("""CREATE TABLE IF NOT EXISTS events (
            event VARCHAR NOT NULL, date TIMESTAMP NOT NULL, source VARCHAR)""")
        union = " UNION ALL ".join(f"SELECT {_COLS} FROM {_table(s)}" for s in SOURCES)
        self.con.execute(f"CREATE OR REPLACE VIEW observations AS {union}")

    # ------------------------------------------------------------------ write
    def write(self, source: str, df: pd.DataFrame) -> int:
        """Replace all rows of the series in ``df`` for ``source``. Returns rows written."""
        df = validate_observations(df)
        if (df["source"] != source).any():
            raise ValueError(f"All rows must have source={source!r}")
        incoming = df.copy()
        incoming["available_at"] = incoming["available_at"].dt.tz_convert("UTC").dt.tz_localize(
            None)
        tbl = _table(source)
        self.con.register("incoming", incoming)
        try:
            self.con.execute("BEGIN TRANSACTION")
            self.con.execute(
                f"DELETE FROM {tbl} WHERE series_id IN (SELECT DISTINCT series_id FROM incoming)")
            self.con.execute(f"INSERT INTO {tbl} SELECT {_COLS} FROM incoming")
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise
        finally:
            self.con.unregister("incoming")
        return len(incoming)

    def write_events(self, event: str, dates: pd.DatetimeIndex, source: str) -> int:
        """Replace the scheduled dates of one event calendar (e.g. ``fomc``)."""
        df = pd.DataFrame({"event": event, "date": pd.DatetimeIndex(dates).normalize(),
                           "source": source})
        self.con.register("incoming_events", df)
        try:
            self.con.execute("BEGIN TRANSACTION")
            self.con.execute("DELETE FROM events WHERE event = ?", [event])
            self.con.execute("INSERT INTO events SELECT event, date, source FROM incoming_events")
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise
        finally:
            self.con.unregister("incoming_events")
        return len(df)

    def event_dates(self, event: str) -> pd.DatetimeIndex:
        """Scheduled dates of an event calendar. Schedules are known in advance, so dates
        after the holdout start carry no holdout information and are returned."""
        tables = {r[0] for r in self.con.execute("SHOW TABLES").fetchall()}
        if "events" not in tables:
            return pd.DatetimeIndex([], name="date")
        rows = self.con.execute("SELECT date FROM events WHERE event = ? ORDER BY date",
                                [event]).fetchall()
        return pd.DatetimeIndex([r[0] for r in rows], name="date")

    # ------------------------------------------------------------------- read
    def series_ids(self, source: str | None = None) -> list[str]:
        """List stored series ids (metadata only; no values are read)."""
        rel = _table(source) if source else "observations"
        rows = self.con.execute(f"SELECT DISTINCT series_id FROM {rel} ORDER BY 1").fetchall()
        return [r[0] for r in rows]

    def _select(
        self, as_of: pd.Timestamp, series_ids: Sequence[str] | None, first_release: bool
    ) -> pd.DataFrame:
        where = ["available_at <= ?"]
        params: list[object] = [as_of.tz_localize(None)]
        if not is_unlocked():
            where.append("obs_date < ?")
            params.append(holdout_start().to_pydatetime())
        if series_ids is not None:
            where.append("series_id IN (SELECT UNNEST(?))")
            params.append(list(series_ids))
        order = "available_at ASC, vintage_date ASC" if first_release \
            else "available_at DESC, vintage_date DESC"
        # first release: earliest row per (series, obs_date) among ALL rows, then filter
        # by availability; equivalent to filtering first because it is the earliest.
        sql = f"""
            SELECT {_COLS} FROM observations
            WHERE {' AND '.join(where)}
            QUALIFY row_number() OVER (PARTITION BY series_id, obs_date ORDER BY {order}) = 1
            ORDER BY series_id, obs_date"""
        out = self.con.execute(sql, params).df()
        out["available_at"] = pd.to_datetime(out["available_at"]).dt.tz_localize("UTC")
        return out.astype(OBSERVATION_COLUMNS)

    def read_asof(
        self,
        as_of: str | pd.Timestamp,
        series_ids: Iterable[str] | None = None,
        first_release: bool = True,
    ) -> pd.DataFrame:
        """Return every observation known at ``as_of`` (UTC, tz-aware).

        Args:
            as_of: Decision time. Rows with ``available_at > as_of`` are excluded.
            series_ids: Restrict to these series; all if ``None``.
            first_release: One row per (series, obs_date): the first release if True,
                else the latest vintage known at ``as_of``.

        Raises:
            HoldoutLockedError: If ``as_of`` falls in the locked holdout.
        """
        ts = _to_utc(as_of)
        guard(ts)
        ids = list(series_ids) if series_ids is not None else None
        return self._select(ts, ids, first_release)

    def asof_values(
        self,
        series_id: str,
        decision_times: pd.DatetimeIndex,
        first_release: bool = True,
    ) -> pd.DataFrame:
        """The latest value of ``series_id`` known at each decision time.

        For each ``t`` this returns the value of the most recent ``obs_date`` among rows
        with ``available_at <= t``. Low-frequency values are therefore carried forward
        from their availability time, never from their observation date.

        Returns:
            Frame indexed by ``decision_times`` with ``value``, ``obs_date`` and
            ``available_at`` (of the row that set the value); NaN before the first release.
        """
        times = pd.DatetimeIndex(decision_times)
        if times.tz is None:
            raise ValueError("decision_times must be timezone-aware")
        times = times.tz_convert("UTC")
        if len(times) == 0:
            return pd.DataFrame(columns=["value", "obs_date", "available_at"])
        guard(times.max())
        rows = self._select(times.max(), [series_id], first_release=first_release) \
            if first_release else self._all_vintages(series_id, times.max())
        return pit_asof(rows, times).rename_axis("decision_time")

    def release_dates(self, series_id: str) -> pd.DatetimeIndex:
        """First-release dates (ALFRED vintage dates) of a revised series: its release calendar.

        Only dates are returned, never values. Releases of research-window observations
        may fall just after the holdout start (e.g. December CPI released in January); those
        dates are scheduled in advance and carry no holdout information.
        """
        params: list[object] = [series_id]
        extra = ""
        if not is_unlocked():
            extra = "AND obs_date < ?"
            params.append(holdout_start().to_pydatetime())
        rows = self.con.execute(
            f"""SELECT obs_date, min(vintage_date) AS first_vintage FROM observations
                WHERE series_id = ? {extra} GROUP BY obs_date ORDER BY 2""", params).fetchall()
        return pd.DatetimeIndex(sorted({r[1] for r in rows}), name="release_date")

    def _all_vintages(self, series_id: str, as_of: pd.Timestamp) -> pd.DataFrame:
        params: list[object] = [series_id, as_of.tz_localize(None)]
        extra = ""
        if not is_unlocked():
            extra = "AND obs_date < ?"
            params.append(holdout_start().to_pydatetime())
        out = self.con.execute(
            f"SELECT {_COLS} FROM observations WHERE series_id = ? AND available_at <= ? {extra}",
            params).df()
        out["available_at"] = pd.to_datetime(out["available_at"]).dt.tz_localize("UTC")
        return out.astype(OBSERVATION_COLUMNS)

    # -------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
