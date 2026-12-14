"""Holdout lock: Phase 0 exit criterion. Reading holdout data before Phase 4 must raise."""

from __future__ import annotations

import pandas as pd
import pytest

from regime.holdout import (
    HoldoutLockedError,
    clip_to_research,
    guard,
    holdout_start,
)

pytestmark = pytest.mark.leakage


def test_holdout_start_matches_config() -> None:
    assert holdout_start() == pd.Timestamp("2022-01-01")


def test_guard_raises_on_holdout_date() -> None:
    with pytest.raises(HoldoutLockedError):
        guard("2022-01-03")


def test_guard_raises_on_holdout_start_exactly() -> None:
    with pytest.raises(HoldoutLockedError):
        guard(holdout_start())


def test_guard_raises_on_tz_aware_timestamp() -> None:
    # 2022-01-01 03:00 UTC is still 2021-12-31 in New York, but stored data is UTC.
    with pytest.raises(HoldoutLockedError):
        guard(pd.Timestamp("2022-01-01 03:00", tz="UTC"))


def test_guard_allows_research_dates() -> None:
    guard("2021-12-31")
    guard(None)


@pytest.mark.parametrize("phase", ["0", "1", "2", "3"])
def test_guard_still_locked_before_phase_4(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    monkeypatch.setenv("REGIME_PHASE", phase)
    with pytest.raises(HoldoutLockedError):
        guard("2023-06-01")


def test_guard_unlocks_in_phase_4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIME_PHASE", "4")
    guard("2023-06-01")


def test_invalid_phase_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIME_PHASE", "four")
    with pytest.raises(ValueError):
        guard("2023-06-01")


def test_clip_to_research_drops_holdout_rows() -> None:
    idx = pd.date_range("2021-12-28", "2022-01-05", freq="D")
    df = pd.DataFrame({"v": range(len(idx))}, index=idx)
    out = clip_to_research(df)
    assert out.index.max() < holdout_start()
    assert len(out) == 4


def test_clip_to_research_on_column(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"obs_date": pd.to_datetime(["2021-06-01", "2022-06-01"]), "v": [1, 2]})
    assert list(clip_to_research(df, "obs_date")["v"]) == [1]
    monkeypatch.setenv("REGIME_PHASE", "4")
    assert list(clip_to_research(df, "obs_date")["v"]) == [1, 2]


def test_consumed_marker_unlocks(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    marker = tmp_path / "holdout_run.lock"
    monkeypatch.setattr("regime.holdout.consumed_marker", lambda: marker)
    with pytest.raises(HoldoutLockedError):
        guard("2023-06-01")
    marker.write_text("run once")
    guard("2023-06-01")


def test_repo_marker_path_is_configured() -> None:
    from regime.config import load_config
    assert load_config("holdout")["consumed_marker"] == "research/holdout_run.lock"
