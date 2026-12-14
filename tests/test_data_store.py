"""Checks on the real ingested store (run after `python -m regime.ingest.run`).

Marked `data`: skipped in CI and when the store does not exist.
"""

from __future__ import annotations

import pandas as pd
import pytest

from regime.calendar import decision_time_utc, trading_days
from regime.config import DATA_DIR, load_config
from regime.ingest.coverage import alfred_check, research_as_of
from regime.ingest.fred import fred_series_config
from regime.store import Store

pytestmark = [pytest.mark.data, pytest.mark.leakage]

STORE = DATA_DIR / "store.duckdb"
ALFRED = [s for s, c in fred_series_config().items() if c["rule"] == "alfred_release"]


@pytest.fixture(scope="module")
def store() -> Store:
    if not STORE.exists():
        pytest.skip("no data store; run ingestion first")
    s = Store(STORE, read_only=True)
    yield s
    s.close()


@pytest.fixture(scope="module")
def decision_times() -> pd.DatetimeIndex:
    days = trading_days("2008-01-01", "2021-12-30")
    return pd.DatetimeIndex([decision_time_utc(d) for d in days])


@pytest.mark.parametrize(("series_id", "obs", "release"), [
    ("CPIAUCSL", "2019-12-01", "2020-01-14"),   # Dec 2019 CPI
    ("PAYEMS", "2019-12-01", "2020-01-10"),     # Dec 2019 payrolls
    ("UNRATE", "2019-12-01", "2020-01-10"),
])
def test_known_first_release_dates(store: Store, series_id: str, obs: str, release: str
                                   ) -> None:
    row = store.read_asof(research_as_of(), [series_id]).set_index("obs_date").loc[obs]
    assert row["vintage_date"] == pd.Timestamp(release)
    ny = row["available_at"].tz_convert("America/New_York")
    assert ny.normalize().tz_localize(None) == pd.Timestamp(release)


@pytest.mark.parametrize("series_id", ALFRED)
def test_macro_series_switch_only_on_release_dates(store: Store, series_id: str,
                                                   decision_times: pd.DatetimeIndex) -> None:
    """Spec release-lag test: values change only on an ALFRED first-release date."""
    vals = store.asof_values(series_id, decision_times)
    changed = vals["value"].ne(vals["value"].shift()) & vals["value"].notna()
    first = store.read_asof(decision_times.max(), [series_id])
    allowed = pd.DatetimeIndex(first["available_at"])
    # the first decision at or after each release time
    pos = decision_times.searchsorted(allowed, side="left")
    allowed_times = set(decision_times[pos[pos < len(decision_times)]])
    bad = [t for t in vals.index[changed] if t not in allowed_times]
    assert not bad, f"{series_id} changed off a release date: {bad[:5]}"
    # and the value in force is always the first release of the latest obs known
    assert (vals["available_at"].dropna() <= vals.index[vals["available_at"].notna()]).all()


@pytest.mark.parametrize("series_id", load_config("sources")["alfred_floor_series"])
def test_h41_never_earlier_than_alfred(store: Store, series_id: str) -> None:
    res = alfred_check(store, series_id, fred_series_config()[series_id]["rule"],
                       research_as_of())
    assert res["compared"] > 400
    assert res["stored_EARLIER_leak"] == 0


def test_every_row_available_after_observation(store: Store) -> None:
    df = store.read_asof(research_as_of(), first_release=False)
    assert (df["available_at"] >= df["obs_date"].dt.tz_localize("UTC")).all()


def test_research_reads_contain_no_holdout_rows(store: Store) -> None:
    df = store.read_asof(research_as_of())
    assert df["obs_date"].max() < pd.Timestamp(load_config("holdout")["start"])


def test_spec_series_present(store: Store) -> None:
    ids = set(store.read_asof(research_as_of())["series_id"])
    src = load_config("sources")
    need = {s for s in fred_series_config() if not s.startswith("BAML")}
    need |= {f"{t}:close" for t in src["prices"]["etfs"] + src["volatility"]["tickers"]}
    need |= {"CFTC_ES:lev_long", "CFTC_ES:am_long", "NAAIM:number"}
    assert need <= ids, sorted(need - ids)
