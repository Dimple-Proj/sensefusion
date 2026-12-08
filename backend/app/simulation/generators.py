"""Correlated multimodal sensor generators driven by a shared latent MachineState.

Physical intent (each modality has *different* strengths, so fusion is meaningful):

* Vibration (accelerometer, 4096 Hz): 1x shaft component grows with imbalance,
  2x line-frequency (100 Hz) electrical component grows with load, outer-race
  bearing impacts at BPFO excite a ~1.6 kHz structural resonance, lubrication loss
  raises a broadband 0.9-1.9 kHz friction floor. Nearly blind to pure overheating.
* Audio (microphone, 16 kHz): motor hum + load-dependent whine pitch, amplitude
  modulation at shaft rate from imbalance, bearing clicks (resonance ~4.2 kHz),
  lubrication squeal (~2.6 kHz, wobbling), cooling-fan broadband noise that rises
  with thermal stress, plus varying factory background noise.
* Vision (thermal camera, 64x64): motor housing heat (load, thermal stress),
  bearing-housing hotspots (lubrication, bearing wear), whole-body heating
  (thermal stress), and vertical ghosting of the rotating assembly (imbalance).
  Cannot "hear" early bearing defects.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.core.config import (
    AUDIO_N,
    AUDIO_SR,
    BPFO_RATIO,
    IMG_SIZE,
    IMG_T_MAX,
    IMG_T_MIN,
    VIB_FS,
    VIB_N,
)
from app.simulation.latent import MachineState


def _band_noise(rng: np.random.Generator, n: int, fs: float, lo: float, hi: float) -> np.ndarray:
    """Unit-variance Gaussian noise band-limited to [lo, hi] Hz."""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    spec[(f < lo) | (f > hi)] = 0.0
    x = np.fft.irfft(spec, n)
    sd = x.std()
    return x / sd if sd > 0 else x


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.arange(spec.size, dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / x.std()


def _impact_train(rng, n, fs, rate_hz, amp, f_res, decay, jitter=0.015):
    """Decaying-resonance impacts at ``rate_hz`` (bearing defect model)."""
    if amp <= 0:
        return np.zeros(n)
    period = fs / rate_hz
    times = np.arange(rng.uniform(0, period), n, period)
    times = times + rng.normal(0, jitter * period, times.size)
    times = times[(times >= 0) & (times < n)].astype(int)
    train = np.zeros(n)
    train[times] = amp * rng.uniform(0.6, 1.4, times.size)
    klen = int(fs * 0.012)
    tk = np.arange(klen) / fs
    kernel = np.exp(-decay * tk) * np.sin(2 * np.pi * f_res * tk)
    return np.convolve(train, kernel, mode="full")[:n]


# --------------------------------------------------------------------------- vibration
def gen_vibration(s: MachineState, rng: np.random.Generator) -> np.ndarray:
    n, fs = VIB_N, VIB_FS
    t = np.arange(n) / fs
    fr = s.rpm / 60.0 * (1 + rng.normal(0, 0.003))
    ph = rng.uniform(0, 2 * np.pi, 5)
    x = (0.22 + 1.5 * s.imbalance) * np.sin(2 * np.pi * fr * t + ph[0])
    x += (0.10 + 0.20 * s.load) * np.sin(2 * np.pi * 2 * fr * t + ph[1])
    x += 0.05 * np.sin(2 * np.pi * 3 * fr * t + ph[2])
    x += (0.04 + 0.55 * s.load ** 2) * np.sin(2 * np.pi * 100.0 * t + ph[3])
    x += _impact_train(rng, n, fs, BPFO_RATIO * fr, 2.4 * s.bearing_wear ** 1.5, 1600.0, 550.0)
    x += 0.55 * s.lubrication_loss ** 1.2 * _band_noise(rng, n, fs, 900, 1900)
    x += 0.6 * s.background_noise * _band_noise(rng, n, fs, 2, 400)   # floor vibration
    x *= rng.uniform(0.75, 1.3)          # mounting / coupling gain varies per installation
    x += rng.normal(0, 0.035, n)                                         # sensor noise
    return x.astype(np.float32)


# --------------------------------------------------------------------------- audio
def gen_audio(s: MachineState, rng: np.random.Generator) -> np.ndarray:
    n, sr = AUDIO_N, AUDIO_SR
    t = np.arange(n) / sr
    fr = s.rpm / 60.0
    ph = rng.uniform(0, 2 * np.pi, 6)
    hum = (0.06 + 0.10 * s.load) * (
        np.sin(2 * np.pi * 100 * t + ph[0])
        + 0.5 * np.sin(2 * np.pi * 200 * t + ph[1])
        + 0.25 * np.sin(2 * np.pi * 300 * t + ph[2])
    )
    whine_f = rng.uniform(560, 720) + 480 * s.load          # motor model varies per machine
    whine = (0.020 + 0.035 * s.load) * (np.sin(2 * np.pi * whine_f * t + ph[3])
                                        + 0.4 * np.sin(2 * np.pi * 2 * whine_f * t))
    am = 1.0 + (0.04 + 0.35 * s.imbalance) * np.sin(2 * np.pi * fr * t + ph[4])
    y = (hum + whine) * am
    y += (0.015 + 0.10 * s.imbalance) * np.sin(2 * np.pi * fr * t + ph[5])
    fan_base = rng.uniform(0.7, 1.4)                         # fan model / distance
    y += fan_base * (0.012 + 0.030 * s.thermal_stress) * _band_noise(rng, n, sr, 200, 2500)
    y += _impact_train(rng, n, sr, BPFO_RATIO * fr, 0.30 * s.bearing_wear ** 1.5,
                       rng.uniform(3500, 5000), 1800.0)
    sq_f = 2600 + 250 * np.sin(2 * np.pi * 2.7 * t + rng.uniform(0, 6.28))
    sq_phase = 2 * np.pi * np.cumsum(sq_f) / sr
    trem = 0.6 + 0.4 * np.sin(2 * np.pi * 5.3 * t)
    y += 0.07 * s.lubrication_loss ** 1.4 * trem * np.sin(sq_phase)
    # factory interference: neighbouring machines' tones and random knocks
    for _ in range(rng.poisson(1.5)):
        y += rng.uniform(0.005, 0.035) * np.sin(2 * np.pi * rng.uniform(300, 3500) * t + rng.uniform(0, 6.28))
    for _ in range(rng.poisson(3)):
        k = int(rng.integers(0, n - 400))
        tk = np.arange(400) / sr
        y[k:k + 400] += rng.uniform(0, 0.2) * np.exp(-300 * tk) * np.sin(2 * np.pi * rng.uniform(2000, 6000) * tk)
    y += 0.6 * s.background_noise * _pink_noise(rng, n)                           # factory floor
    y *= rng.uniform(0.6, 1.5)                                                     # mic gain / distance
    y += rng.normal(0, 0.003, n)
    return y.astype(np.float32)


# --------------------------------------------------------------------------- vision
_HI = IMG_SIZE * 2   # render at 2x then downsample (anti-aliasing)


def _to_norm(temp_c: np.ndarray) -> np.ndarray:
    return (temp_c - IMG_T_MIN) / (IMG_T_MAX - IMG_T_MIN)


def gen_image(s: MachineState, rng: np.random.Generator) -> np.ndarray:
    """Thermal frame, values are normalised temperature (0 = 10 C, 1 = 120 C)."""
    H = W = _HI
    amb = s.ambient_c
    emis = rng.uniform(0.80, 1.20)                       # emissivity / calibration nuisance
    yy, xx = np.mgrid[0:H, 0:W]
    bg = amb + 1.5 * (yy / H) + rng.normal(0, 0.3)       # slight vertical gradient
    static = bg.copy()

    def rise(v: float) -> float:
        return v * emis

    t_motor = amb + rise(16 + 26 * s.load + 38 * s.thermal_stress)
    t_base = amb + rise(4 + 12 * s.thermal_stress)
    t_load = amb + rise(8 + 14 * s.load + 14 * s.thermal_stress)
    t_shaft = amb + rise(7 + 10 * s.thermal_stress + 6 * s.lubrication_loss)
    t_b1 = amb + rise(10 + 18 * s.lubrication_loss + 3 * s.bearing_wear + 12 * s.thermal_stress + 4 * s.load)
    t_b2 = amb + rise(10 + 18 * s.lubrication_loss + 9 * s.bearing_wear + 12 * s.thermal_stress + 4 * s.load)

    # static parts: base plate + motor housing (with cooling fins = slight texture)
    cv2.rectangle(static, (8, 92), (120, 104), float(t_base), -1)
    cv2.rectangle(static, (12, 40), (52, 92), float(t_motor), -1)
    for fy in range(44, 90, 8):
        cv2.line(static, (14, fy), (50, fy), float(t_motor - 2.5), 1)

    # rotating assembly (shaft, bearings, driven load) rendered on its own layer
    def assembly(dy: int) -> tuple[np.ndarray, np.ndarray]:
        layer = np.zeros((H, W))
        mask = np.zeros((H, W))
        cy = 66 + dy
        for img, val in ((layer, None), (mask, 1.0)):
            cv2.rectangle(img, (52, cy - 4), (100, cy + 4), val if val else float(t_shaft), -1)
            cv2.circle(img, (60, cy), 9, val if val else float(t_b1), -1)
            cv2.circle(img, (92, cy), 9, val if val else float(t_b2), -1)
            cv2.rectangle(img, (100, cy - 22), (122, cy + 22), val if val else float(t_load), -1)
        return layer, mask

    disp = 1.0 + 4.0 * s.imbalance                      # vibration displacement (px @ 2x)
    acc = np.zeros((H, W))
    accm = np.zeros((H, W))
    offsets = np.linspace(-disp, disp, 7)
    for off in offsets:
        lyr, msk = assembly(int(round(off)))
        acc += lyr
        accm += msk
    accm /= len(offsets)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(accm > 0, acc / np.maximum(accm * len(offsets), 1e-9), 0.0)
    frame = static * (1 - accm) + avg * accm
    # nuisance: reflections / nearby warm objects
    for _ in range(rng.poisson(1.2)):
        cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rng.uniform(4, 14) ** 2))
        frame = frame + rng.uniform(3, 14) * g

    # pose jitter of the camera, optics blur, downsample, sensor noise
    dx, dy = rng.integers(-3, 4, size=2)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    frame = cv2.warpAffine(frame.astype(np.float32), M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 1.6)
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = _to_norm(frame) + rng.normal(0, 0.012, frame.shape)
    return img.astype(np.float32)


GENERATORS = {"vision": gen_image, "audio": gen_audio, "vibration": gen_vibration}
