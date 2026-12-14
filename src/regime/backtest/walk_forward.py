"""Walk-forward research: expanding window, retrain every quarter, test on the next quarter.

For each fold:

1. Training rows: from ``sample_start`` up to the test start, purged so every training
   label window (t+1 .. t+h) ends before the test block starts.
2. Stage 1: the HMM is fit on regime inputs dated before the test start, then filtered
   forward from the start of the data through the test block (filtered probabilities only).
3. Stage 2: hyperparameters and entry/exit thresholds are tuned on the training window's
   own purged validation tail, the model is refit on all training rows, and the test block
   is predicted, with SHAP values.
4. Positions follow the hysteresis rule, carried across folds.

Every run is one call to :func:`run_walk_forward` with a :class:`RunConfig`.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from regime.backtest.engine import run_backtest
from regime.backtest.metrics import sharpe
from regime.config import load_config
from regime.features.inputs import FeatureInputs, Panels
from regime.features.library import all_specs, build_features
from regime.models.baselines import rule_regime_onehot
from regime.models.hmm import RegimeHMM
from regime.models.labels import triple_barrier, vol_scaled_sign
from regime.models.registry import ModelRegistry
from regime.models.signal import GroupModel, add_canaries, position_path, tune

log = logging.getLogger(__name__)

VARIANTS = ("regime_as_features", "per_regime", "no_regime", "rule_regime")
SAMPLE_START = pd.Timestamp("2007-07-02")   # first decision date with warmed-up features
HMM_START = pd.Timestamp("2007-01-01")
FIRST_TEST = pd.Timestamp("2012-01-01")      # 5 years after the history start


@dataclass(frozen=True)
class RunConfig:
    """One walk-forward configuration (one trial)."""

    name: str
    variant: str = "regime_as_features"
    horizon: int = 10
    label: str = "vol_scaled_sign"          # or "triple_barrier"
    n_states: int = 3
    retrain_months: int = 3
    cost_bps: float = 3.0
    delay_days: int = 0
    threshold_shift: float = 0.0
    vol_target: bool = False
    permute_labels: bool = False
    seed: int = 7

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("name")
        return d


@dataclass
class ResearchData:
    """Everything a research run reads: features, SPY total-return close, cash rate."""

    features: pd.DataFrame
    close: pd.Series
    cash_pct: pd.Series

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.features.index)


def research_data(inputs: FeatureInputs, dates: pd.DatetimeIndex) -> ResearchData:
    """Build features and market series with the same point-in-time code as live."""
    feats = build_features(inputs, dates)
    p = Panels(inputs, dates)
    return ResearchData(feats, p.get("SPY:adj_close"), p.get("DGS3MO"))


def folds(dates: pd.DatetimeIndex, months: int, first_test: pd.Timestamp = FIRST_TEST
          ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(test_start, test_end) blocks of ``months`` months from ``first_test`` to the end."""
    out = []
    start = first_test
    last = dates.max()
    while start <= last:
        end = start + pd.DateOffset(months=months) - pd.Timedelta(days=1)
        block = dates[(dates >= start) & (dates <= end)]
        if len(block):
            out.append((block[0], block[-1]))
        start = start + pd.DateOffset(months=months)
    return out


def purged_train_mask(dates: pd.DatetimeIndex, test_start: pd.Timestamp, horizon: int,
                      sample_start: pd.Timestamp = SAMPLE_START) -> np.ndarray:
    """Training rows whose label window (t+1 .. t+h) ends before ``test_start``."""
    pos = np.arange(len(dates))
    test_pos = dates.get_loc(test_start)
    return (dates >= sample_start) & (pos + horizon < test_pos)


@dataclass
class HMMCache:
    """Filtered regime probabilities per (n_states, test_start), shared across variants."""

    store: dict[tuple[int, pd.Timestamp], pd.DataFrame] = field(default_factory=dict)
    info: dict[tuple[int, pd.Timestamp], dict[str, Any]] = field(default_factory=dict)
    registry: ModelRegistry | None = None    # live: fit each quarter's HMM once, reuse it

    def get(self, regime_X: pd.DataFrame, n_states: int, test_start: pd.Timestamp,
            test_end: pd.Timestamp, seed: int) -> pd.DataFrame:
        key = (n_states, test_start)
        if key not in self.store:
            hmm_cfg = load_config("model")["regime"]
            rkey = f"hmm_{n_states}_{test_start:%Y%m%d}"
            if self.registry is not None and self.registry.has(rkey):
                model = self.registry.load(rkey)
            else:
                train = regime_X[(regime_X.index >= HMM_START) & (regime_X.index < test_start)]
                model = RegimeHMM(n_states, hmm_cfg["covariance_type"], seed=seed).fit(train)
                if self.registry is not None:
                    self.registry.save(rkey, model)
            probs = model.filter(regime_X[regime_X.index >= HMM_START])
            self.store[key] = probs
            self.info[key] = {"bic": model.bic(), "durations": model.expected_durations(),
                              "means": model.means_, "transmat": model.transmat_,
                              "columns": model.columns_}
        return self.store[key].loc[:test_end]


def signal_columns() -> list[str]:
    return [s.name for s in all_specs() if s.used_by in ("both", "signal")]


def regime_columns() -> list[str]:
    return [s.name for s in all_specs() if s.used_by == "regime"]


def make_labels(data: ResearchData, cfg: RunConfig) -> pd.Series:
    rv = data.features["rv20"]
    if cfg.label == "vol_scaled_sign":
        return vol_scaled_sign(data.close, rv, cfg.horizon)[0]
    if cfg.label == "triple_barrier":
        return triple_barrier(data.close, rv, k=1.0, timeout=cfg.horizon)
    raise ValueError(f"Unknown label {cfg.label!r}")


@dataclass
class RunResult:
    config: RunConfig
    oos: pd.DataFrame            # per test date: proba, position, exposure, fold, entry, exit
    shap: pd.DataFrame           # per test date and feature
    importance: pd.DataFrame     # per fold, gain importance
    fold_info: pd.DataFrame
    backtest: pd.DataFrame


def run_walk_forward(cfg: RunConfig, data: ResearchData, cache: HMMCache) -> RunResult:
    """Run one configuration over every fold and backtest its out-of-sample positions."""
    if cfg.variant not in VARIANTS:
        raise ValueError(f"Unknown variant {cfg.variant!r}")
    sig_cfg = load_config("model")["signal"]
    dates = data.dates
    y_all = make_labels(data, cfg)
    X_base = data.features[signal_columns()]
    regime_X = data.features[regime_columns()]
    rule = rule_regime_onehot(data.features)
    rng = np.random.default_rng(cfg.seed)

    oos_parts, shap_parts, imp_rows, info_rows = [], [], [], []
    position = 0.0
    for test_start, test_end in folds(dates, cfg.retrain_months):
        train = purged_train_mask(dates, test_start, cfg.horizon) & y_all.notna().to_numpy()
        test = (dates >= test_start) & (dates <= test_end)
        X = X_base
        groups = None
        if cfg.variant in ("regime_as_features", "per_regime"):
            probs = cache.get(regime_X, cfg.n_states, test_start, test_end, cfg.seed)
            probs = probs.reindex(dates)
            X = pd.concat([X_base, probs], axis=1)
            if cfg.variant == "per_regime":
                complete = probs.dropna()
                groups = complete.idxmax(axis=1).reindex(dates)  # NaN before the HMM starts
        elif cfg.variant == "rule_regime":
            X = pd.concat([X_base, rule], axis=1)
        X = add_canaries(X, int(sig_cfg["canary_features"]), cfg.seed)

        X_tr, X_te = X[train], X[test]
        y_tr = y_all[train].astype(int)
        if cfg.permute_labels:
            y_tr = pd.Series(rng.permutation(y_tr.to_numpy()), index=y_tr.index)
        g_tr = None if groups is None else groups[train]
        g_te = None if groups is None else groups[test]

        def score(pos: pd.Series) -> float:
            exp = pos
            bt = run_backtest(exp, data.close.loc[pos.index], data.cash_pct.loc[pos.index],
                              cfg.cost_bps)
            return sharpe(bt["excess"])

        tuned = tune(X_tr, y_tr, g_tr, cfg.horizon, sig_cfg, score)
        model = GroupModel(tuned.params, sig_cfg["fixed_params"], cfg.seed,
                           int(sig_cfg["per_regime_min_rows"])).fit(X_tr, y_tr, g_tr)
        proba = pd.Series(model.predict_proba(X_te, g_te), index=X_te.index)
        entry = tuned.entry + cfg.threshold_shift
        exit_ = tuned.exit + cfg.threshold_shift
        pos = position_path(proba, entry, exit_, start=position)
        position = float(pos.iloc[-1])
        part = pd.DataFrame({"proba": proba, "position": pos, "fold": test_start,
                             "entry": entry, "exit": exit_})
        if cfg.variant in ("regime_as_features", "per_regime"):
            part = part.join(X_te.filter(like="regime_p"))
        oos_parts.append(part)
        shap_parts.append(model.shap(X_te, g_te))
        imp = model.importance()
        imp_rows.append(imp.rename(test_start))
        info_rows.append({"test_start": test_start, "test_end": test_end,
                          "n_train": int(train.sum()), "train_end": dates[train].max(),
                          **{f"param_{k}": v for k, v in tuned.params.items()},
                          "entry": entry, "exit": exit_, "val_logloss": tuned.val_logloss,
                          "val_sharpe": tuned.val_score})
        log.debug("%s fold %s: entry %.2f exit %.2f", cfg.name, test_start.date(), entry, exit_)

    oos = pd.concat(oos_parts)
    exposure = oos["position"]
    if cfg.vol_target:
        target = float(sig_cfg["position"]["vol_target_annual"])
        lev = float(sig_cfg["position"]["max_leverage"])
        exposure = exposure * (target / data.features["rv20"].reindex(oos.index)).clip(
            upper=lev).fillna(1.0)
    oos["exposure"] = exposure
    bt = run_backtest(oos["exposure"], data.close.loc[oos.index], data.cash_pct.loc[oos.index],
                      cfg.cost_bps, delay_days=cfg.delay_days)
    return RunResult(cfg, oos, pd.concat(shap_parts), pd.DataFrame(imp_rows),
                     pd.DataFrame(info_rows), bt)
