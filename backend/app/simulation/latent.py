"""Latent (ground-truth) machine state.

The latent state is the *only* source of truth. Every sensor stream is generated
from it; models never see it at inference time. It is used for labels and evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from app.core.config import (
    CLASSES,
    FAULT_THRESHOLD,
    LATENT_TO_CLASS,
    LATENT_VARS,
    OVERLOAD_THRESHOLD,
)


@dataclass
class MachineState:
    # fault-relevant latent variables, all in [0, 1]
    bearing_wear: float = 0.05
    imbalance: float = 0.05
    lubrication_loss: float = 0.05
    thermal_stress: float = 0.05
    load: float = 0.45
    # nuisance operating conditions (not prediction targets)
    rpm: float = 1500.0
    ambient_c: float = 24.0
    background_noise: float = 0.05
    extra: dict = field(default_factory=dict)

    def severities(self) -> np.ndarray:
        return np.array([getattr(self, v) for v in LATENT_VARS], dtype=np.float32)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        return d

    @staticmethod
    def from_dict(d: dict) -> "MachineState":
        keys = {k: float(d[k]) for k in
                ["bearing_wear", "imbalance", "lubrication_loss", "thermal_stress", "load",
                 "rpm", "ambient_c", "background_noise"]}
        return MachineState(**keys)


def active_faults(s: MachineState) -> list[str]:
    out = []
    for v in LATENT_VARS:
        thr = OVERLOAD_THRESHOLD if v == "load" else FAULT_THRESHOLD
        if getattr(s, v) > thr:
            out.append(v)
    return out


def label_from_state(s: MachineState) -> int:
    act = active_faults(s)
    if not act:
        return 0
    if len(act) >= 2:
        return CLASSES.index("multiple_faults")
    return LATENT_TO_CLASS[act[0]]


_FAULT_VARS = ["bearing_wear", "imbalance", "lubrication_loss", "thermal_stress", "load"]


def _fault_value(rng: np.random.Generator, var: str) -> float:
    if var == "load":
        return float(rng.uniform(0.83, 1.0))
    # skewed toward subtle faults so the task is not trivially separable
    return float(FAULT_THRESHOLD + 0.03 + (1.0 - FAULT_THRESHOLD - 0.03) * rng.beta(1.3, 1.6))


def sample_state(rng: np.random.Generator, cls: int) -> MachineState:
    """Sample a latent state belonging to class index ``cls``."""
    s = MachineState(
        bearing_wear=float(rng.uniform(0.0, 0.28)),
        imbalance=float(rng.uniform(0.0, 0.28)),
        lubrication_loss=float(rng.uniform(0.0, 0.28)),
        thermal_stress=float(rng.uniform(0.0, 0.28)),
        load=float(rng.uniform(0.25, 0.70)),
        rpm=float(rng.uniform(1300, 1700)),
        ambient_c=float(rng.uniform(18, 32)),
        background_noise=float(rng.uniform(0.02, 0.10)),
    )
    name = CLASSES[cls]
    if name == "normal":
        pass
    elif name == "multiple_faults":
        k = int(rng.choice([2, 2, 3]))
        for v in rng.choice(_FAULT_VARS, size=k, replace=False):
            setattr(s, str(v), _fault_value(rng, str(v)))
    else:
        var = {c: v for v, c in LATENT_TO_CLASS.items()}[cls]
        setattr(s, var, _fault_value(rng, var))
    assert label_from_state(s) == cls, (cls, s)
    return s
