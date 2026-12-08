"""Signal-quality indicators computed from the *raw delivered* observation.

These are measurements, not labels: none of them uses the fault-injection metadata
(except staleness, which a real system gets from acquisition timestamps).
The same indicator vector layout is shared by all modalities so that new modalities
plug into the health/reliability estimators without changing them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.core.config import AUDIO_SR, VIB_FS

QUALITY_NAMES = [
    "present",          # 1 if anything was delivered
    "missing_frac",     # fraction of NaN samples/pixels
    "max_gap_frac",     # longest contiguous gap / length
    "saturation_frac",  # fraction of samples pinned at the extreme values
    "stuck_frac",       # fraction of exactly-repeated consecutive samples
    "noise_level",      # log noise-floor estimate in a signal-free band
    "offset_level",     # DC / radiometric reference offset
    "trend_level",      # low-frequency trend magnitude
    "staleness_s",      # acquisition age in seconds
    "ood_score",        # log Mahalanobis distance of features vs clean training data
]
N_QUALITY = len(QUALITY_NAMES)


def _longest_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((ends - starts).max())


def _hf_noise(x: np.ndarray, fs: float, lo: float) -> float:
    spec = np.fft.rfft(x * np.hanning(x.size))
    f = np.fft.rfftfreq(x.size, 1 / fs)
    p = np.abs(spec[f >= lo]) ** 2
    return float(np.log(np.sqrt(p.mean()) + 1e-8))


def _immerkaer_sigma(img: np.ndarray) -> float:
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    import cv2
    conv = cv2.filter2D(img.astype(np.float32), -1, k)
    h, w = img.shape
    s = np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2))
    return float(np.log(s + 1e-8))


def quality_vector(mod: str, data: Optional[np.ndarray], staleness_s: float = 0.0,
                   ood_score: float = 0.0) -> np.ndarray:
    q = np.zeros(len(QUALITY_NAMES), dtype=np.float32)
    if data is None:
        q[QUALITY_NAMES.index("staleness_s")] = staleness_s
        return q
    q[0] = 1.0
    nan = np.isnan(data)
    q[1] = float(nan.mean())
    if mod == "vision":
        row_nan = nan.all(axis=1)
        q[2] = _longest_run(row_nan) / data.shape[0]
        valid = data[~nan]
        if valid.size == 0:
            q[1] = 1.0
            return q
        mx = valid.max()
        q[3] = float(np.mean(np.abs(valid - mx) < 1e-6))
        flat = np.diff(np.where(nan, 0, data), axis=1)
        q[4] = float(np.mean(np.abs(flat) < 1e-7))
        filled = np.where(nan, np.nanmedian(data), data)
        q[5] = _immerkaer_sigma(filled)
        q[6] = float(np.nanmedian(data[0:9, :])) if not np.isnan(data[0:9, :]).all() else float(np.nanmedian(data))
        top_rows = data[0:9, :]
        ok = ~np.isnan(top_rows).all(axis=1)          # rows with at least one valid pixel
        if ok.sum() >= 2:
            top = np.nanmean(top_rows[ok], axis=1)
            q[7] = float(top.max() - top.min())
    else:
        fs, lo = (VIB_FS, 1950.0) if mod == "vibration" else (AUDIO_SR, 6500.0)
        q[2] = _longest_run(nan) / data.size
        valid = data[~nan]
        if valid.size < 16:
            q[1] = 1.0
            return q
        mx, mn = valid.max(), valid.min()
        q[3] = float((np.sum(np.abs(valid - mx) < 1e-7) + np.sum(np.abs(valid - mn) < 1e-7) - 2) / valid.size)
        d = np.diff(valid)
        q[4] = float(np.mean(np.abs(d) < 1e-9))
        filled = np.interp(np.arange(data.size), np.where(~nan)[0], valid) if nan.any() else data
        q[5] = _hf_noise(filled.astype(np.float64), fs, lo)
        q[6] = float(abs(valid.mean()))
        n4 = filled.size // 4
        seg = [filled[i * n4:(i + 1) * n4].mean() for i in range(4)]
        q[7] = float(abs(seg[-1] - seg[0]))
    q[8] = staleness_s
    q[9] = ood_score
    return np.nan_to_num(q)


class OODScorer:
    """Mahalanobis distance of summary features against clean training data
    (Ledoit-Wolf shrinkage covariance)."""

    def __init__(self):
        self.mu = None
        self.prec = None

    def fit(self, feats: np.ndarray) -> "OODScorer":
        from sklearn.covariance import LedoitWolf
        self.mu = feats.mean(axis=0)
        self.sd = feats.std(axis=0) + 1e-6
        z = (feats - self.mu) / self.sd
        self.prec = LedoitWolf().fit(z).precision_
        return self

    def score(self, feats: np.ndarray) -> np.ndarray:
        feats = np.atleast_2d(feats)
        z = (feats - self.mu) / self.sd
        d2 = np.einsum("ij,jk,ik->i", z, self.prec, z)
        return np.log1p(np.maximum(d2, 0) / feats.shape[1]).astype(np.float32)
