"""Phase 2 exit test on real data: the truncation test on 200 random research dates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.config import DATA_DIR
from regime.features.build import research_dates, research_inputs
from regime.features.inputs import FeatureInputs, max_read_time
from regime.features.library import build_features
from regime.store import Store
from tests.test_features import assert_rows_identical

pytestmark = [pytest.mark.data, pytest.mark.leakage]
N_DATES = 200


@pytest.fixture(scope="module")
def inputs() -> FeatureInputs:
    path = DATA_DIR / "store.duckdb"
    if not path.exists():
        pytest.skip("no data store; run ingestion first")
    with Store(path, read_only=True) as s:
        return research_inputs(s)


def test_truncation_200_dates(inputs: FeatureInputs) -> None:
    """Features at t computed on data cut at t equal the full-history build, 200 dates."""
    dates = research_dates()
    full = build_features(inputs, dates)
    candidates = dates[dates >= pd.Timestamp("2007-01-01")]
    rng = np.random.default_rng(20261214)
    sample = pd.DatetimeIndex(np.sort(rng.choice(candidates, N_DATES, replace=False)))
    populated = 0
    for t in sample:
        trunc = build_features(inputs.truncated(max_read_time(t)), dates[dates <= t])
        assert_rows_identical(full.loc[t], trunc.loc[t], t)
        populated += int(full.loc[t].notna().sum())
    assert populated > 0.85 * N_DATES * full.shape[1]  # the test compared real values


def test_injected_future_row_never_changes_features(inputs: FeatureInputs) -> None:
    """A wild value made available just after t must not move any feature at t."""
    dates = research_dates()
    t = pd.Timestamp("2015-06-17")
    base = build_features(inputs, dates[dates <= t]).loc[t]
    obs = inputs.obs.copy()
    spy = obs[obs["series_id"] == "SPY:adj_close"].iloc[[-1]].copy()
    spy["obs_date"] = t
    spy["value"] = 1e9
    spy["available_at"] = max_read_time(t) + pd.Timedelta(seconds=1)
    poisoned = FeatureInputs(pd.concat([obs, spy], ignore_index=True), inputs.events)
    after = build_features(poisoned, dates[dates <= t]).loc[t]
    assert_rows_identical(base, after, t)
