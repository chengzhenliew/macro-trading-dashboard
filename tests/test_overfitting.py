"""Overfitting statistics and the trial log."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regime.backtest.overfitting import (
    block_bootstrap,
    deflated_sharpe,
    expected_max_sharpe,
    pbo_cscv,
    purged_kfold,
)
from regime.backtest.trials import log_trial, n_selection_trials


def test_expected_max_sharpe_grows_with_trials() -> None:
    assert expected_max_sharpe(0.001, 1) == 0
    assert expected_max_sharpe(0.001, 10) < expected_max_sharpe(0.001, 100)


def test_dsr_penalises_many_trials() -> None:
    rng = np.random.default_rng(0)
    ex = pd.Series(rng.normal(0.0004, 0.01, 2500))
    trials = rng.normal(0, 0.02, 50)
    few = deflated_sharpe(ex, trials, 2)["dsr"]
    many = deflated_sharpe(ex, trials, 200)["dsr"]
    assert 0 <= many < few <= 1


def test_pbo_noise_is_high_and_skill_is_low() -> None:
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.01, (2000, 10)))
    assert pbo_cscv(noise, 8)["pbo"] > 0.3
    skill = noise.copy()
    skill[0] += 0.003  # one trial genuinely better everywhere
    assert pbo_cscv(skill, 8)["pbo"] < 0.1


def test_block_bootstrap_ci_contains_point_estimate() -> None:
    rng = np.random.default_rng(2)
    ex = pd.Series(rng.normal(0.0005, 0.01, 1500))
    res = block_bootstrap(ex, ex, n_boot=300)
    sr = ex.mean() / ex.std() * np.sqrt(252)
    assert res["sharpe_ci"][0] < sr < res["sharpe_ci"][1]


def test_purged_kfold_no_overlap_and_embargo() -> None:
    for tr, te in purged_kfold(600, 6, horizon=10, embargo=10):
        a, b = te[0], te[-1]
        assert not np.intersect1d(tr, te).size
        assert not ((tr + 10 >= a) & (tr <= b + 10)).any()


def test_trial_log_counts_unique_selection_configs(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    log_trial("a", {"x": 1}, {"sharpe": 1.0}, "selection", path=p)
    log_trial("a again", {"x": 1}, {"sharpe": 1.0}, "selection", path=p)
    log_trial("b", {"x": 2}, {"sharpe": 0.5}, "selection", path=p)
    log_trial("perm", {"x": 3}, {}, "diagnostic", path=p)
    assert n_selection_trials(p) == 2
