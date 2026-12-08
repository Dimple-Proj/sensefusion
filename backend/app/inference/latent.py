"""Continuous latent-state estimation with explicit observation status.

Per latent variable l and modality m the encoders give a heteroscedastic Gaussian
(mu_ml, var_ml). Fusion is precision-weighted with weights scaled by sensor health:

    pi_ml = h_m / var_ml ,  mu_l = sum_m pi_ml mu_ml / sum_m pi_ml

Intervals are made valid with split-conformal calibration of the normalised residual
|z - mu| / sigma (fit on the degraded calib split), giving distribution-free 90 %
intervals instead of trusting the Gaussian assumption.

Status per variable (this is what the UI shows - inferred values are never displayed
as sensor observations):

  OBSERVED     a present, healthy modality that is *directly informative* for the
               variable (validation R^2 >= R2_DIRECT on clean data) supports it.
  INFERRED     no direct healthy sensor, but the estimate is still constrained
               (calibrated interval half-width <= MAX_HALF_WIDTH) via indirect
               modalities and/or temporal context.
  UNAVAILABLE  the remaining evidence cannot constrain the variable.
"""
from __future__ import annotations

import numpy as np

from app.core.config import LATENT_VARS, MODALITIES
from app.reliability.estimator import Readout

R2_DIRECT = 0.60
HEALTH_OK = 0.5
MAX_HALF_WIDTH = 0.22
PRIOR_MU = 0.25        # population prior (broad) used when nothing constrains a variable
PRIOR_VAR = 0.09


def fuse_latent(rs: list[Readout]):
    N, L = rs[0].reg_mu.shape
    num = np.zeros((N, L))
    den = np.full((N, L), 1.0 / PRIOR_VAR)        # weak population prior
    num += PRIOR_MU / PRIOR_VAR
    for r in rs:
        w = (r.health * r.present)[:, None] / np.maximum(r.reg_var, 1e-4)
        num += w * r.reg_mu
        den += w
    return (num / den).astype(np.float32), (1.0 / den).astype(np.float32)


class LatentCalibrator:
    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q = np.ones(len(LATENT_VARS))

    def fit(self, mu, var, z):
        s = np.abs(z - mu) / np.sqrt(var)
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - self.alpha))) - 1
        self.q = np.sort(s, axis=0)[min(k, n - 1)]
        return self

    def half_width(self, var):
        return self.q[None, :] * np.sqrt(var)


def latent_status(rs: list[Readout], half_width: np.ndarray, r2: dict[str, list[float]]):
    """Returns status array (N, L) of strings and supporting-modality lists."""
    N, L = half_width.shape
    status = np.empty((N, L), dtype=object)
    support = [[[] for _ in range(L)] for _ in range(N)]
    for i in range(N):
        for l in range(L):
            direct = []
            for m, r in zip(MODALITIES, rs):
                if r.present[i] and r.health[i] >= HEALTH_OK and r2[m][l] >= R2_DIRECT:
                    direct.append(m)
            support[i][l] = direct
            if direct:
                status[i, l] = "OBSERVED"
            elif half_width[i, l] <= MAX_HALF_WIDTH:
                status[i, l] = "INFERRED"
            else:
                status[i, l] = "UNAVAILABLE"
    return status, support
