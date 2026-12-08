"""Post-hoc calibration, conformal prediction and the abstention policy.

* Temperature scaling (fit on the degraded *val* split) - softmax outputs are not
  treated as calibrated until this step, and ECE is reported before/after.
* Split-conformal prediction sets (LAC score, Mondrian by evidence regime = number of
  present modalities) fit on the separate degraded *calib* split. Under exchangeability
  each regime's set contains the true class with prob >= 1 - alpha.
* Decision policy: CONFIDENT / AMBIGUOUS / INSUFFICIENT_EVIDENCE / NO_EVIDENCE.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from app.uncertainty.metrics import log_softmax, softmax


class TemperatureScaler:
    def __init__(self):
        self.T = 1.0

    def fit(self, logits, y):
        def f(logT):
            lp = log_softmax(logits / np.exp(logT))
            return -lp[np.arange(len(y)), y].mean()
        self.T = float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))
        return self

    def __call__(self, logits):
        return softmax(logits / self.T)


class MondrianConformal:
    """LAC conformal sets, group-conditional on the evidence regime."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.qhat: dict[int, float] = {}

    def fit(self, p, y, groups):
        scores = 1.0 - p[np.arange(len(y)), y]
        for g in np.unique(groups):
            s = np.sort(scores[groups == g])
            n = len(s)
            if n < 20:
                continue
            k = int(np.ceil((n + 1) * (1 - self.alpha))) - 1
            self.qhat[int(g)] = float(s[min(k, n - 1)])
        allk = int(np.ceil((len(scores) + 1) * (1 - self.alpha))) - 1
        self.qhat_global = float(np.sort(scores)[min(allk, len(scores) - 1)])
        return self

    def sets(self, p, groups) -> np.ndarray:
        q = np.array([self.qhat.get(int(g), self.qhat_global) for g in groups])
        S = p >= (1.0 - q)[:, None]
        # never return an empty set: keep the argmax
        empty = ~S.any(1)
        S[empty, p[empty].argmax(1)] = True
        return S


DECISIONS = ["CONFIDENT", "AMBIGUOUS", "INSUFFICIENT_EVIDENCE", "NO_EVIDENCE"]


class AbstentionPolicy:
    """Accept a prediction only if the conformal set is a singleton AND the calibrated
    probability clears a threshold chosen on validation for a target selective risk."""

    def __init__(self, target_risk: float = 0.05, max_ambiguous: int = 3):
        self.target_risk = target_risk
        self.max_ambiguous = max_ambiguous
        self.tau = 0.5

    def fit(self, p, y, sets, n_present):
        conf = p.max(1)
        ok = (sets.sum(1) == 1) & (n_present > 0)
        err = p.argmax(1) != y
        best = 1.0
        for tau in np.linspace(0.3, 0.99, 70):
            acc = ok & (conf >= tau)
            if acc.sum() < 30:
                continue
            if err[acc].mean() <= self.target_risk:
                best = tau
                break
        self.tau = float(best)
        return self

    def decide(self, p, sets, n_present):
        size = sets.sum(1)
        conf = p.max(1)
        out = np.empty(len(p), dtype=object)
        out[:] = "INSUFFICIENT_EVIDENCE"
        out[(size >= 2) & (size <= self.max_ambiguous)] = "AMBIGUOUS"
        out[(size == 1) & (conf >= self.tau)] = "CONFIDENT"
        out[(size == 1) & (conf < self.tau)] = "AMBIGUOUS"
        out[n_present == 0] = "NO_EVIDENCE"
        return out
