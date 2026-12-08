"""Per-modality readouts, sensor-health and reliability estimation.

Two distinct, measurable quantities per modality:

* **health**      P(sensor signal is nominal | quality indicators).
                  Answers "is the sensor itself OK?" (signal integrity).
* **reliability** P(this modality's own prediction is correct | quality indicators,
                  ensemble uncertainty, health). Answers "should fusion trust its evidence?".
                  A perfectly healthy sensor can still be unreliable for a sample it is
                  inherently blind to (e.g. vibration for pure overheating).

Both are gradient-boosted classifiers trained on the degraded ``fusion_train`` split
and isotonic-calibrated on the degraded ``val`` split. They are evaluated with AUROC /
Brier on held-out data (see benchmark report) - they are not hand-tuned indicators.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from app.core.config import N_CLASSES
from app.encoders.models import ModalityEnsemble
from app.encoders.processing import ProcessedBatch
from app.reliability.quality import QUALITY_NAMES, OODScorer
from app.uncertainty.metrics import ensemble_decomposition

Q_OOD = QUALITY_NAMES.index("ood_score")


@dataclass
class Readout:
    """Everything one modality contributes for N samples."""
    present: np.ndarray        # (N,) bool
    probs: np.ndarray          # (N, C) ensemble-mean probabilities (uniform where absent)
    member_probs: np.ndarray   # (M, N, C)
    entropy: np.ndarray        # (N,)
    aleatoric: np.ndarray
    epistemic: np.ndarray      # mutual information
    reg_mu: np.ndarray         # (N, L)
    reg_var: np.ndarray        # (N, L) aleatoric + epistemic variance
    emb: np.ndarray            # (N, EMB)
    quality: np.ndarray        # (N, Q) incl. OOD
    summary: np.ndarray        # (N, S) engineered features
    health: np.ndarray = field(default=None)
    reliability: np.ndarray = field(default=None)

    def subset(self, idx):
        kw = {}
        for k, v in self.__dict__.items():
            if v is None:
                kw[k] = None
            elif k == "member_probs":
                kw[k] = v[:, idx]
            else:
                kw[k] = v[idx]
        return Readout(**kw)


def make_readout(ens: ModalityEnsemble, ood: OODScorer, b: ProcessedBatch) -> Readout:
    N = len(b.present)
    q = b.quality.copy()
    M = ens.M
    C = N_CLASSES
    member_probs = np.full((M, N, C), 1.0 / C, dtype=np.float32)
    L = 5
    reg_mu = np.full((N, L), 0.5, np.float32)
    reg_var = np.full((N, L), 1.0, np.float32)
    emb = np.zeros((N, 32), np.float32)
    idx = np.where(b.present)[0]
    if idx.size:
        out = ens.predict(b.inputs[idx])
        member_probs[:, idx] = out.probs
        reg_mu[idx] = out.reg_mu.mean(0)
        reg_var[idx] = np.exp(out.reg_logvar).mean(0) + out.reg_mu.var(0)
        emb[idx] = out.emb.mean(0)
        q[idx, Q_OOD] = ood.score(b.summary[idx])
    mean, tot, alea, epi = ensemble_decomposition(member_probs)
    absent = ~b.present
    tot[absent] = np.log(C)
    alea[absent] = np.log(C)
    epi[absent] = 0.0
    return Readout(b.present.copy(), mean.astype(np.float32), member_probs, tot, alea, epi,
                   reg_mu, reg_var, emb, q, b.summary)


def _health_X(r: Readout) -> np.ndarray:
    return r.quality


def _rel_X(r: Readout) -> np.ndarray:
    return np.column_stack([r.quality, r.entropy, r.epistemic, r.probs.max(1), r.health])


class _CalibratedGBM:
    def __init__(self, seed=0):
        self.clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24,
                                                  l2_regularization=1.0, random_state=seed)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, X, y, Xv, yv):
        self.clf.fit(X, y)
        self.iso.fit(self.clf.predict_proba(Xv)[:, 1], yv)
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.zeros(0, np.float32)
        return self.iso.predict(self.clf.predict_proba(X)[:, 1]).astype(np.float32)


class ModalityReliabilityModel:
    """Health + reliability estimators for one modality."""

    def __init__(self, mod: str, seed: int = 0):
        self.mod = mod
        self.health = _CalibratedGBM(seed)
        self.rel = _CalibratedGBM(seed + 1)

    def fit(self, r: Readout, nominal: np.ndarray, y: np.ndarray,
            rv: Readout, nominal_v: np.ndarray, yv: np.ndarray,
            groups: np.ndarray | None = None, n_folds: int = 5):
        """Fit health + reliability, and leave *out-of-fold* estimates on ``r``.

        The fusion networks are trained on ``r``. If they saw in-sample GBM outputs,
        those would be sharper than anything seen at test time and the gate would learn
        to over-trust them (stacking leakage). So the training readout gets cross-fitted
        estimates (folds grouped by ``groups`` = underlying sample, so degraded copies of
        one sample never straddle folds); val / calib / test get the final models.
        """
        p = r.present
        pv = rv.present
        g = np.arange(len(p)) if groups is None else np.asarray(groups)
        nom, nom_v = nominal.astype(int), nominal_v.astype(int)
        correct = (r.probs.argmax(1) == y).astype(int)
        correct_v = (rv.probs.argmax(1) == yv).astype(int)
        seed = self.health.clf.random_state

        # ---- health: final model + OOF estimates for the training readout
        self.health.fit(_health_X(r)[p], nom[p], _health_X(rv)[pv], nom_v[pv])
        rv.health = np.zeros(len(pv), np.float32)
        rv.health[pv] = self.health.predict(_health_X(rv)[pv])
        r.health = self._oof(lambda: _CalibratedGBM(seed), _health_X(r), nom, p, g, _health_X(rv)[pv],
                             nom_v[pv], n_folds)

        # ---- reliability (its features include health: OOF health on train, final on val)
        self.rel.fit(_rel_X(r)[p], correct[p], _rel_X(rv)[pv], correct_v[pv])
        rv.reliability = np.zeros(len(pv), np.float32)
        rv.reliability[pv] = self.rel.predict(_rel_X(rv)[pv])
        r.reliability = self._oof(lambda: _CalibratedGBM(seed + 1), _rel_X(r), correct, p, g,
                                  _rel_X(rv)[pv], correct_v[pv], n_folds)
        return self

    @staticmethod
    def _oof(make, X, t, present, groups, Xv, tv, n_folds):
        from sklearn.model_selection import GroupKFold
        out = np.zeros(len(X), np.float32)
        idx = np.where(present)[0]
        for tr, te in GroupKFold(n_folds).split(idx, groups=groups[idx]):
            m = make().fit(X[idx[tr]], t[idx[tr]], Xv, tv)
            out[idx[te]] = m.predict(X[idx[te]])
        return out

    def apply(self, r: Readout) -> Readout:
        N = len(r.present)
        h = np.zeros(N, np.float32)
        p = r.present
        if p.any():
            h[p] = self.health.predict(_health_X(r)[p])
        r.health = h
        rel = np.zeros(N, np.float32)
        if p.any() and hasattr(self.rel.iso, "X_thresholds_"):
            rel[p] = self.rel.predict(_rel_X(r)[p])
        r.reliability = rel
        return r
