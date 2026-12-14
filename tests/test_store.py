"""Point-in-time store: the leakage checks on reads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from regime.calendar import decision_time_utc, trading_days
from regime.holdout import HoldoutLockedError
from regime.ingest.base import build_observations
from regime.schema import OBSERVATION_COLUMNS
from regime.store import Store

pytestmark = pytest.mark.leakage


def utc(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def rows(series_id: str, data: list[tuple[str, float, str, str]], source: str = "alfred"
         ) -> pd.DataFrame:
    """(obs_date, value, available_at_utc, vintage_date) tuples -> observation frame."""
    df = pd.DataFrame(data, columns=["obs_date", "value", "available_at", "vintage_date"])
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    df["vintage_date"] = pd.to_datetime(df["vintage_date"])
    df["available_at"] = pd.to_datetime(df["available_at"]).dt.tz_localize("UTC")
    df["series_id"] = series_id
    df["source"] = source
    return df[list(OBSERVATION_COLUMNS)]


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "test.duckdb")
    yield s
    s.close()


@pytest.fixture
def cpi(store: Store) -> Store:
    store.write("alfred", rows("CPI", [
        ("2019-11-01", 100.0, "2019-12-11 18:00", "2019-12-11"),
        ("2019-11-01", 100.5, "2020-01-14 18:00", "2020-01-14"),   # revision
        ("2019-12-01", 101.0, "2020-01-14 18:00", "2020-01-14"),
        ("2019-12-01", 101.2, "2020-02-13 18:00", "2020-02-13"),   # revision
        ("2020-01-01", 102.0, "2020-02-13 18:00", "2020-02-13"),
    ]))
    return store


def test_future_available_value_is_never_returned(store: Store) -> None:
    """Spec: inject a fake value with a future available_at; it must never appear."""
    store.write("fred", rows("DGS10", [
        ("2020-03-02", 1.10, "2020-03-03 23:00", "2020-03-03"),
        ("2020-03-03", 999.0, "2030-01-01 00:00", "2030-01-01"),  # injected
    ], source="fred"))
    out = store.read_asof(utc("2021-06-30 20:00"), ["DGS10"])
    assert 999.0 not in out["value"].to_list()
    times = pd.DatetimeIndex([decision_time_utc(d) for d in trading_days("2020-03-02",
                                                                          "2021-12-30")])
    vals = store.asof_values("DGS10", times)
    assert not (vals["value"] == 999.0).any()


def test_value_appears_only_at_available_at(store: Store) -> None:
    store.write("fred", rows("X", [("2020-03-02", 1.0, "2020-03-03 23:00", "2020-03-03")],
                             source="fred"))
    assert store.read_asof(utc("2020-03-03 22:59:59"), ["X"]).empty
    assert len(store.read_asof(utc("2020-03-03 23:00"), ["X"])) == 1


def test_first_release_ignores_later_revisions(cpi: Store) -> None:
    out = cpi.read_asof(utc("2021-01-01"), ["CPI"], first_release=True)
    assert out.set_index("obs_date")["value"].to_dict() == {
        pd.Timestamp("2019-11-01"): 100.0, pd.Timestamp("2019-12-01"): 101.0,
        pd.Timestamp("2020-01-01"): 102.0}


def test_latest_vintage_respects_as_of(cpi: Store) -> None:
    out = cpi.read_asof(utc("2020-01-20"), ["CPI"], first_release=False)
    assert out.set_index("obs_date")["value"].to_dict() == {
        pd.Timestamp("2019-11-01"): 100.5, pd.Timestamp("2019-12-01"): 101.0}


def test_asof_values_switch_only_on_release_dates(cpi: Store) -> None:
    """Release-lag test: a monthly series changes value only at its release time."""
    days = trading_days("2019-12-02", "2020-03-31")
    times = pd.DatetimeIndex([decision_time_utc(d) for d in days])
    vals = cpi.asof_values("CPI", times)
    changes = vals["value"].ne(vals["value"].shift()) & vals["value"].notna()
    change_days = [t.tz_convert("America/New_York").normalize().tz_localize(None)
                   for t in vals.index[changes]]
    # 13:00 ET release is before the 15:30 ET decision: the change lands the same day
    assert change_days == [pd.Timestamp("2019-12-11"), pd.Timestamp("2020-01-14"),
                           pd.Timestamp("2020-02-13")]
    assert vals.loc[vals.index < utc("2019-12-11"), "value"].isna().all()
    # The value carried forward is the latest obs_date, from its availability time
    assert vals["value"].iloc[-1] == 102.0
    assert vals["obs_date"].iloc[-1] == pd.Timestamp("2020-01-01")


def test_release_after_decision_time_waits_for_next_day(store: Store) -> None:
    # Available 18:00 ET (after the 15:30 ET decision): first used the next day.
    store.write("fred", build_observations("Y", ["2020-03-02"], [5.0], "fred_daily", "fred"))
    times = pd.DatetimeIndex([decision_time_utc(d) for d in ["2020-03-03", "2020-03-04"]])
    vals = store.asof_values("Y", times)["value"]
    assert pd.isna(vals.iloc[0]) and vals.iloc[1] == 5.0


def test_holdout_reads_raise(cpi: Store) -> None:
    with pytest.raises(HoldoutLockedError):
        cpi.read_asof(utc("2022-01-05"))
    with pytest.raises(HoldoutLockedError):
        cpi.asof_values("CPI", pd.DatetimeIndex([utc("2021-12-30"), utc("2022-02-01")]))


def test_holdout_rows_hidden_until_phase_4(store: Store, monkeypatch: pytest.MonkeyPatch
                                           ) -> None:
    store.write("fred", rows("Z", [("2021-12-30", 1.0, "2021-12-30 23:00", "2021-12-30"),
                                   ("2022-01-03", 2.0, "2022-01-03 23:00", "2022-01-03")],
                             source="fred"))
    assert store.read_asof(utc("2021-12-31 23:00"), ["Z"])["value"].to_list() == [1.0]
    with pytest.raises(HoldoutLockedError):
        store.read_asof(utc("2022-01-04 23:00"), ["Z"])
    monkeypatch.setenv("REGIME_PHASE", "4")
    assert store.read_asof(utc("2022-01-04 23:00"), ["Z"])["value"].to_list() == [1.0, 2.0]


def test_naive_as_of_rejected(cpi: Store) -> None:
    with pytest.raises(ValueError):
        cpi.read_asof("2020-06-01")


def test_write_replaces_series_and_is_idempotent(cpi: Store) -> None:
    new = rows("CPI", [("2019-11-01", 1.0, "2019-12-11 18:00", "2019-12-11")])
    cpi.write("alfred", new)
    cpi.write("alfred", new)
    assert len(cpi.read_asof(utc("2021-01-01"), ["CPI"])) == 1


def test_write_rejects_wrong_source(store: Store) -> None:
    with pytest.raises(ValueError):
        store.write("fred", rows("A", [("2020-01-02", 1.0, "2020-01-03 23:00", "2020-01-03")]))


def test_pit_asof_empty_rows() -> None:
    from regime.store import pit_asof

    out = pit_asof(None, pd.DatetimeIndex([utc("2020-01-02")]))
    assert out["value"].isna().all() and out["obs_date"].isna().all()
