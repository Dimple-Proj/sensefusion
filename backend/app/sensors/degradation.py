"""Configurable sensor fault-injection framework.

Faults act on *raw* sensor observations (waveforms / frames) before any feature
extraction, so the downstream pipeline sees exactly what a real degraded sensor
would deliver. The same code is used by the benchmark (static, per-sample) and by
the live runtime (per tick, with time-varying severity).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

FAULT_TYPES = [
    "disconnect",       # complete loss
    "random_missing",   # random dropped samples / pixels
    "burst_missing",    # contiguous gap (packet loss burst)
    "noise",            # increasing additive noise
    "drift",            # offset + gain drift (calibration drift)
    "stuck",            # constant / frozen readings
    "saturation",       # clipping
    "delay",            # stale observation (latency)
    "intermittent",     # random on/off connectivity
    # ---- out-of-distribution faults: NEVER sampled for training (see TRAINING_FAULT_TYPES);
    #      used to test validated reintegration on faults the fusion network has not seen
    "crossed",          # miswired channel: fresh, clean readings of a *different* machine
    "attenuation",      # loose mount / blocked mic / obscured lens: signal scaled down
]

# Fault types used to synthesise training degradations. Frozen explicitly (order matters for
# reproducible random plans) so adding new fault types never changes the training data.
TRAINING_FAULT_TYPES = ["random_missing", "burst_missing", "noise", "drift", "stuck", "saturation", "delay"]
OOD_FAULT_TYPES = ["crossed", "attenuation"]

# modality-specific scales (chosen relative to each signal's natural amplitude)
_NOISE_SCALE = {"vibration": 1.0, "audio": 0.22, "vision": 0.10}
_DRIFT_OFFSET = {"vibration": 0.9, "audio": 0.25, "vision": 0.30}
_DRIFT_GAIN = {"vibration": 1.2, "audio": 1.8, "vision": 0.25}
MAX_DELAY_S = 6.0


@dataclass
class FaultSpec:
    type: str
    severity: float = 0.5
    seed: int = 0
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in FAULT_TYPES:
            raise ValueError(f"unknown fault type {self.type}")
        self.severity = float(np.clip(self.severity, 0.0, 1.0))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Observation:
    """A single delivered sensor reading (possibly degraded / absent)."""
    modality: str
    data: Optional[np.ndarray]           # None => nothing delivered
    staleness_s: float = 0.0             # age of the reading when it arrives
    faults: list = field(default_factory=list)

    @property
    def present(self) -> bool:
        return self.data is not None


def _apply_one(mod: str, x: np.ndarray, f: FaultSpec, rng: np.random.Generator,
               stale_fn: Optional[Callable[[], np.ndarray]], t_index: int = 0):
    """Returns (data or None, extra_staleness)."""
    s = f.severity
    x = x.astype(np.float32, copy=True)
    if f.type == "disconnect":
        return None, 0.0
    if f.type == "intermittent":
        p_off = 0.25 + 0.6 * s
        return (None, 0.0) if rng.random() < p_off else (x, 0.0)
    if f.type == "random_missing":
        frac = 0.05 + 0.55 * s
        if mod == "vision":
            # dropped pixel blocks (4x4) as a camera link would lose them
            h, w = x.shape
            blocks = rng.random((h // 4, w // 4)) < frac
            x[np.kron(blocks, np.ones((4, 4), bool))] = np.nan
        else:
            x[rng.random(x.size) < frac] = np.nan
        return x, 0.0
    if f.type == "burst_missing":
        frac = 0.10 + 0.60 * s
        if mod == "vision":
            h = x.shape[0]
            L = max(1, int(frac * h))
            st = int(rng.integers(0, h - L + 1))
            x[st:st + L, :] = np.nan
        else:
            L = max(1, int(frac * x.size))
            st = int(rng.integers(0, x.size - L + 1))
            x[st:st + L] = np.nan
        return x, 0.0
    if f.type == "noise":
        return x + rng.normal(0, _NOISE_SCALE[mod] * s, x.shape).astype(np.float32), 0.0
    if f.type == "drift":
        if mod == "vision":
            # radiometric calibration drift: reads hotter + slight gain error
            return (x * (1 + _DRIFT_GAIN[mod] * s * 0.5) + _DRIFT_OFFSET[mod] * s).astype(np.float32), 0.0
        ramp = np.linspace(0, 1, x.size, dtype=np.float32)
        return (x * (1 + _DRIFT_GAIN[mod] * s) + _DRIFT_OFFSET[mod] * s * (0.5 + ramp)).astype(np.float32), 0.0
    if f.type == "stuck":
        if mod == "vision":
            # frozen frame: the camera keeps re-sending an old image
            if stale_fn is not None:
                return stale_fn().astype(np.float32), MAX_DELAY_S * (0.3 + 0.7 * s)
            return np.full_like(x, float(np.nanmedian(x))), 0.0
        frac = 0.3 + 0.7 * s
        k = int((1 - frac) * x.size)
        x[k:] = x[max(k - 1, 0)]
        return x, 0.0
    if f.type == "saturation":
        q = 1.0 - (0.03 + 0.5 * s)
        if mod == "vision":
            hi = float(np.nanquantile(x, q))
            return np.minimum(x, hi), 0.0
        lvl = float(np.nanquantile(np.abs(x), q))
        return np.clip(x, -lvl, lvl), 0.0
    if f.type == "crossed":
        # the channel carries another machine's live signal: no staleness, no gaps
        if stale_fn is None:
            raise ValueError("crossed fault needs a source signal (stale_fn)")
        return stale_fn().astype(np.float32), 0.0
    if f.type == "attenuation":
        return (x * (1.0 - 0.8 * s)).astype(np.float32), 0.0
    if f.type == "delay":
        delay = MAX_DELAY_S * (0.15 + 0.85 * s)
        if stale_fn is not None:
            return stale_fn().astype(np.float32), delay
        return x, delay
    raise ValueError(f.type)


def apply_faults(mod: str, x: Optional[np.ndarray], faults: list[FaultSpec],
                 rng: np.random.Generator,
                 stale_fn: Optional[Callable[[], np.ndarray]] = None) -> Observation:
    """Apply a list of faults (in order) to a raw observation."""
    obs = Observation(modality=mod, data=x, faults=[f.to_dict() for f in faults])
    for f in faults:
        if obs.data is None:
            break
        data, extra = _apply_one(mod, obs.data, f, rng, stale_fn)
        obs.data = data
        obs.staleness_s += extra
    return obs


# --------------------------------------------------------------------------- sampling
def sample_random_faults(rng: np.random.Generator, p_clean: float = 0.45,
                         p_missing: float = 0.15) -> list[FaultSpec]:
    """Random degradation configuration used for training the health/reliability
    estimators and the fusion network (augmentation)."""
    u = rng.random()
    if u < p_clean:
        return []
    if u < p_clean + p_missing:
        return [FaultSpec("disconnect", 1.0)]
    types = TRAINING_FAULT_TYPES
    k = 1 if rng.random() < 0.8 else 2
    chosen = rng.choice(types, size=k, replace=False)
    return [FaultSpec(str(t), float(rng.uniform(0.1, 1.0)), int(rng.integers(1 << 30))) for t in chosen]
