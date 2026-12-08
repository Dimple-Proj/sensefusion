"""Modality-specific signal processing.

Each modality produces:
  * ``model_input`` : array consumed by that modality's neural encoder
  * ``summary``     : interpretable engineered features (UI display + OOD detection)

Missing samples (NaN) are imputed *for feature computation only* (linear interpolation
for waveforms, normalised-convolution inpainting for frames); the amount of
imputation is reported separately by the quality module and never hidden.
"""
from __future__ import annotations

import cv2
import librosa
import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

from app.core.config import AUDIO_SR, BPFO_RATIO, VIB_FS

EPS = 1e-8


# --------------------------------------------------------------------------- imputation
def interp_nan_1d(x: np.ndarray) -> np.ndarray:
    m = np.isnan(x)
    if not m.any():
        return x
    if m.all():
        return np.zeros_like(x)
    idx = np.arange(x.size)
    y = x.copy()
    y[m] = np.interp(idx[m], idx[~m], x[~m])
    return y


def inpaint_nan_2d(img: np.ndarray) -> np.ndarray:
    m = np.isnan(img)
    if not m.any():
        return img
    if m.all():
        return np.zeros_like(img)
    valid = (~m).astype(np.float32)
    filled = np.where(m, 0.0, img).astype(np.float32)
    out = img.copy()
    for sigma in (1.5, 3, 6, 12, 24):
        num = cv2.GaussianBlur(filled, (0, 0), sigma)
        den = cv2.GaussianBlur(valid, (0, 0), sigma)
        est = num / np.maximum(den, 1e-6)
        still = np.isnan(out) & (den > 1e-3)
        out[still] = est[still]
        if not np.isnan(out).any():
            break
    out[np.isnan(out)] = float(np.nanmedian(img))
    return out


# --------------------------------------------------------------------------- vibration
def _amp_at(freqs, mag, f0, tol=1.5):
    sel = (freqs > f0 - tol) & (freqs < f0 + tol)
    return float(mag[sel].max()) if sel.any() else 0.0


def _band_rms(freqs, power, lo, hi):
    sel = (freqs >= lo) & (freqs < hi)
    return float(np.sqrt(power[sel].sum() + EPS))


VIB_FEATURE_NAMES = [
    "rms", "peak", "crest", "kurtosis", "skew", "shaft_hz",
    "amp_1x", "amp_2x", "amp_3x", "amp_100hz",
    "band_0_200", "band_200_900", "band_900_1900", "band_1900_2048",
    "spec_centroid", "spec_flatness_hf", "env_bpfo_ratio", "env_kurtosis",
]


def vibration_features(x: np.ndarray) -> np.ndarray:
    x = interp_nan_1d(x.astype(np.float64))
    x = x - x.mean()                                   # AC coupling (standard practice)
    n = x.size
    rms = float(np.sqrt(np.mean(x ** 2)) + EPS)
    peak = float(np.max(np.abs(x)))
    win = np.hanning(n)
    spec = np.fft.rfft(x * win)
    mag = np.abs(spec) * 2 / win.sum()
    power = mag ** 2
    freqs = np.fft.rfftfreq(n, 1 / VIB_FS)
    sel = (freqs > 18) & (freqs < 32)
    fr = float(freqs[sel][np.argmax(mag[sel])]) if np.any(mag[sel] > 0) else 25.0
    # envelope analysis around the bearing resonance
    band = np.fft.rfft(x)
    band[(freqs < 1300) | (freqs > 1900)] = 0
    xb = np.fft.irfft(band, n)
    env = np.abs(hilbert(xb))
    env = env - env.mean()
    espec = np.abs(np.fft.rfft(env * win))
    bpfo = BPFO_RATIO * fr
    e_at = _amp_at(freqs, espec, bpfo, tol=2.0) + 0.5 * _amp_at(freqs, espec, 2 * bpfo, tol=3.0)
    e_ref = float(np.median(espec[(freqs > 20) & (freqs < 300)]) + EPS)
    hf = power[(freqs > 500) & (freqs < 2000)] + EPS
    flat = float(np.exp(np.mean(np.log(hf))) / np.mean(hf))
    f = [
        np.log(rms), np.log(peak + EPS), peak / rms, np.log1p(max(kurtosis(x), -2) + 3), skew(x), fr,
        np.log(_amp_at(freqs, mag, fr) + 1e-4), np.log(_amp_at(freqs, mag, 2 * fr) + 1e-4),
        np.log(_amp_at(freqs, mag, 3 * fr) + 1e-4), np.log(_amp_at(freqs, mag, 100.0) + 1e-4),
        np.log(_band_rms(freqs, power, 2, 200)), np.log(_band_rms(freqs, power, 200, 900)),
        np.log(_band_rms(freqs, power, 900, 1900)), np.log(_band_rms(freqs, power, 1900, 2049)),
        float((freqs * power).sum() / (power.sum() + EPS)) / 1000.0, flat,
        np.log(e_at / e_ref + EPS), np.log1p(max(kurtosis(env), -2) + 3),
    ]
    return np.nan_to_num(np.asarray(f, dtype=np.float32), nan=0.0, posinf=20.0, neginf=-20.0)


# --------------------------------------------------------------------------- audio
N_MELS = 64
_MEL_FB = librosa.filters.mel(sr=AUDIO_SR, n_fft=1024, n_mels=N_MELS, fmin=20, fmax=8000)


def audio_logmel(y: np.ndarray) -> np.ndarray:
    y = interp_nan_1d(y.astype(np.float64))
    S = np.abs(librosa.stft(y.astype(np.float32), n_fft=1024, hop_length=256, center=True)) ** 2
    mel = _MEL_FB @ S
    db = 10.0 * np.log10(mel + 1e-10)                  # absolute reference: level matters
    return np.clip(db, -100.0, 40.0).astype(np.float32)   # (64, frames)


AUDIO_SUMMARY_NAMES = [f"mel_mean_{i}" for i in range(0, N_MELS, 4)] + [
    "rms_db", "zcr", "spec_centroid_khz", "temporal_mod_depth", "mfcc1", "mfcc2", "mfcc3", "mfcc4"]


def audio_summary(y: np.ndarray, logmel: np.ndarray) -> np.ndarray:
    y = interp_nan_1d(y.astype(np.float64))
    band_means = logmel.mean(axis=1)[::4]
    rms = np.sqrt(np.mean(y ** 2)) + EPS
    zcr = np.mean(np.abs(np.diff(np.sign(y)))) / 2
    p = np.power(10, logmel / 10).sum(axis=1)
    mel_f = librosa.mel_frequencies(n_mels=N_MELS, fmin=20, fmax=8000)
    cent = float((mel_f * p).sum() / (p.sum() + EPS)) / 1000
    frame_e = np.power(10, logmel / 10).sum(axis=0)
    mod = float(frame_e.std() / (frame_e.mean() + EPS))
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=5)[1:5].mean(axis=1)
    f = np.concatenate([band_means, [20 * np.log10(rms), zcr, cent, mod], mfcc])
    return np.nan_to_num(f.astype(np.float32))


# --------------------------------------------------------------------------- vision
VISION_SUMMARY_NAMES = [
    "bg_reference", "motor_mean", "bearing_left_max", "bearing_right_max", "load_mean",
    "global_max", "hotspot_frac", "shaft_sharpness", "assembly_vertical_spread", "frame_std",
]


def vision_prepare(img: np.ndarray) -> np.ndarray:
    return inpaint_nan_2d(img.astype(np.float32))


def vision_summary(img: np.ndarray) -> np.ndarray:
    """Interpretable thermal features (layout-aware, robust to +/-2 px jitter)."""
    bg = float(np.median(img[0:9, :]))
    motor = float(np.median(img[22:44, 8:24]))
    b_left = float(np.max(img[28:40, 26:35]))
    b_right = float(np.max(img[28:40, 42:51]))
    load = float(np.median(img[24:42, 51:60]))
    gmax = float(np.max(img))
    hot = float(np.mean(img > bg + 0.30))
    shaft = img[22:46, 34:42]
    lap = cv2.Laplacian(shaft.astype(np.float32), cv2.CV_32F)
    sharp = float(np.log(lap.var() + 1e-6))
    col = img[18:50, 36:40].mean(axis=1)
    above = col > (col.min() + 0.5 * (col.max() - col.min()))
    spread = float(above.sum())
    f = [bg, motor, b_left, b_right, load, gmax, hot, sharp, spread, float(img.std())]
    return np.nan_to_num(np.asarray(f, dtype=np.float32))


# --------------------------------------------------------------------------- dispatch
def extract(mod: str, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (model_input, summary_features) for a *present* observation."""
    if mod == "vibration":
        f = vibration_features(data)
        return f, f
    if mod == "audio":
        lm = audio_logmel(data)
        return lm, audio_summary(data, lm)
    if mod == "vision":
        img = vision_prepare(data)
        return img, vision_summary(img)
    raise ValueError(mod)


SUMMARY_NAMES = {"vibration": VIB_FEATURE_NAMES, "audio": AUDIO_SUMMARY_NAMES, "vision": VISION_SUMMARY_NAMES}
