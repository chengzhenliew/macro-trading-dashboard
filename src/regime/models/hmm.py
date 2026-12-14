"""Stage 1: Gaussian HMM regime model with filtered (forward-only) probabilities.

``predict``/``predict_proba`` from hmmlearn use the whole sequence (smoothed or Viterbi)
and leak the future, so they are never used. :meth:`RegimeHMM.filter` runs the forward
algorithm: P(state at t | data up to t). Rows with missing inputs get the prediction
step only (the transition, no update).

States are ordered by their mean of ``order_by`` (ascending), so state 0 is always the
calmest regime across refits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp


@dataclass
class RegimeHMM:
    """Gaussian HMM with deterministic state ordering and a forward filter."""

    n_states: int = 3
    covariance_type: str = "diag"
    order_by: str = "regime_rv20"
    n_init: int = 5
    n_iter: int = 300
    seed: int = 0

    def fit(self, X: pd.DataFrame) -> RegimeHMM:
        """Fit on complete rows of ``X`` (best of ``n_init`` random starts), then order states."""
        self.columns_ = list(X.columns)
        data = X.dropna().to_numpy()
        if len(data) < 50 * self.n_states:
            raise ValueError(f"Too few complete rows to fit the HMM: {len(data)}")
        best, best_ll = None, -np.inf
        for i in range(self.n_init):
            m = GaussianHMM(n_components=self.n_states, covariance_type=self.covariance_type,
                            n_iter=self.n_iter, random_state=self.seed + i, tol=1e-4)
            try:
                m.fit(data)
                ll = m.score(data)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError("HMM failed to fit from every start")
        order = np.argsort(best.means_[:, self.columns_.index(self.order_by)])
        self.startprob_ = best.startprob_[order]
        self.transmat_ = best.transmat_[np.ix_(order, order)]
        self.means_ = best.means_[order]
        self.covars_ = np.asarray(best.covars_)[order]  # full matrices for every type
        self.loglik_ = best_ll  # total log-likelihood of the fitted rows
        self.n_fit_rows_ = len(data)
        return self

    # ------------------------------------------------------------------ filtering
    def _log_emission(self, data: np.ndarray) -> np.ndarray:
        n, d = data.shape
        out = np.empty((n, self.n_states))
        for k in range(self.n_states):
            cov = self.covars_[k]
            chol = np.linalg.cholesky(cov)
            diff = np.linalg.solve(chol, (data - self.means_[k]).T)
            logdet = 2 * np.log(np.diag(chol)).sum()
            out[:, k] = -0.5 * (d * np.log(2 * np.pi) + logdet + (diff ** 2).sum(axis=0))
        return out

    def filter(self, X: pd.DataFrame) -> pd.DataFrame:
        """Filtered state probabilities P(s_t | x_1..x_t) for every row of ``X`` in order."""
        data = X[self.columns_].to_numpy()
        ok = ~np.isnan(data).any(axis=1)
        logb = np.zeros((len(data), self.n_states))
        if ok.any():
            logb[ok] = self._log_emission(data[ok])
        log_a = np.log(np.maximum(self.transmat_, 1e-300))
        out = np.empty((len(data), self.n_states))
        prev = None
        for t in range(len(data)):
            prior = np.log(np.maximum(self.startprob_, 1e-300)) if prev is None else logsumexp(
                prev[:, None] + log_a, axis=0)
            post = prior + logb[t] if ok[t] else prior
            post -= logsumexp(post)
            out[t] = np.exp(post)
            prev = post
        return pd.DataFrame(out, index=X.index,
                            columns=[f"regime_p{k}" for k in range(self.n_states)])

    # ------------------------------------------------------------------ diagnostics
    def n_params(self) -> int:
        d = len(self.columns_)
        cov = self.n_states * (d if self.covariance_type == "diag" else d * (d + 1) // 2)
        return (self.n_states - 1) + self.n_states * (self.n_states - 1) \
            + self.n_states * d + cov

    def bic(self) -> float:
        """BIC on the fitted rows (lower is better)."""
        return -2 * self.loglik_ + self.n_params() * np.log(self.n_fit_rows_)

    def expected_durations(self) -> np.ndarray:
        """Expected days in each state per visit: 1 / (1 - p_kk)."""
        return 1.0 / (1.0 - np.diag(self.transmat_))
