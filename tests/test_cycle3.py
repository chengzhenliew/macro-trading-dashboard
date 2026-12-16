"""Cycle 3 (policy-path slope in the HMM): inputs, no look-ahead, scoring and pass rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regime.backtest.cycle3 import (
    ar1_noise,
    compare,
    error_bootstrap,
    input_sets,
    verdict,
    walk_forward,
)
from regime.backtest.walk_forward import regime_columns, signal_columns
from regime.features.library import CANDIDATE_BASE


def _features(n_end: str = "2012-12-31", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2007-01-01", n_end)
    cols = regime_columns() + [f"regime_{b}" for b in CANDIDATE_BASE]
    state = np.repeat(rng.integers(0, 4, len(idx) // 25 + 1), 25)[: len(idx)]
    return pd.DataFrame(rng.normal(size=(len(idx), len(cols))) * 0.5 + state[:, None],
                        index=idx, columns=cols)


def test_candidates_do_not_reach_existing_models() -> None:
    used = set(regime_columns()) | set(signal_columns())
    assert not used & {x for b in CANDIDATE_BASE for x in (b, f"regime_{b}")}


def test_input_sets_follow_the_plan() -> None:
    s = input_sets(_features(), 2)
    old, new = "regime_slope_2s10s_chg20", "regime_slope_3m2y_chg20"
    assert list(s["S0"]) == regime_columns()
    assert old not in s["S1"] and new in s["S1"] and s["S1"].shape[1] == 6
    assert {old, new} <= set(s["S2"]) and s["S2"].shape[1] == 7
    assert "regime_curve_fly_chg20" in s["S3"] and old not in s["S3"]
    assert list(s["S4_00"]) == regime_columns()
    assert not np.allclose(s["S4_00"][old], s["S4_01"][old])
    assert s["S4_00"].drop(columns=old).equals(s["S0"].drop(columns=old))


def test_noise_matches_persistence_and_gaps() -> None:
    f = _features("2021-12-31")["regime_slope_2s10s_chg20"].copy()
    f.iloc[100:110] = np.nan
    x = ar1_noise(f, 1)
    assert x.isna().equals(f.isna())
    assert x.autocorr(1) == pytest.approx(f[f.index < "2012"].autocorr(1), abs=0.05)


@pytest.mark.filterwarnings("ignore")
def test_forecasts_do_not_use_the_future() -> None:
    """Changing inputs and targets after a quarter leaves that quarter's forecasts unchanged."""
    f = _features()
    rng = np.random.default_rng(1)
    har = pd.DataFrame(rng.normal(size=(len(f), 4)), index=f.index, columns=list("abcd"))
    y = pd.Series(rng.normal(size=len(f)), index=f.index)
    X = f[regime_columns()]
    a, _ = walk_forward(X, har, y)
    X2, har2, y2 = X.copy(), har.copy(), y.copy()
    late = f.index > "2012-03-30"
    X2.loc[late] += 3.0
    har2.loc[late] -= 2.0
    y2.loc[f.index > f.index[f.index.get_loc(pd.Timestamp("2012-01-02")) - 21]] += 5.0
    b, _ = walk_forward(X2, har2, y2)
    pd.testing.assert_frame_equal(a.loc[:"2012-03-30"], b.loc[:"2012-03-30"])


def test_bootstrap_separates_signal_from_none() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2012-01-02", "2021-12-31")
    y = pd.Series(rng.normal(size=len(idx)), index=idx)
    good, bad = y * 0.5, y * 0.0
    boot = {"block": 60, "n_boot": 500, "seed": 0}
    out = compare(y, bad, good, boot)
    assert out["p_value"] < 0.01 and min(out["gain"].values()) > 0
    assert error_bootstrap(pd.Series(rng.normal(size=2000)) - 1.0, **boot) > 0.99


def test_verdict_needs_every_rule() -> None:
    s1 = {"r2": 0.4, "p_value": 0.01, "gain": {"all": 0.02, "2012-2016": 0.01, "2017-2021": 0.03}}
    assert all(verdict(s1, 0.3, 12.0, 0.01).values())
    assert not all(verdict(s1, 0.41, 12.0, 0.01).values())
    assert not all(verdict(s1, 0.3, 9.0, 0.01).values())
    assert not all(verdict({**s1, "p_value": 0.06}, 0.3, 12.0, 0.01).values())
