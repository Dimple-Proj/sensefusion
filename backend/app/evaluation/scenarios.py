"""Benchmark failure scenarios (applied identically to every method)."""
from __future__ import annotations

from app.core.config import MODALITIES

D = {"type": "disconnect", "severity": 1.0}


def _f(t, s):
    return {"type": t, "severity": s}


def build_scenarios() -> dict[str, dict]:
    sc: dict[str, dict] = {}
    sc["clean"] = {"group": "reference", "faults": {}}
    for m in MODALITIES:
        sc[f"missing:{m}"] = {"group": "single_missing", "faults": {m: [D]}}
    for i, a in enumerate(MODALITIES):
        for b in MODALITIES[i + 1:]:
            sc[f"missing:{a}+{b}"] = {"group": "double_missing", "faults": {a: [D], b: [D]}}
    sc["missing:all"] = {"group": "total_loss", "faults": {m: [D] for m in MODALITIES}}
    for t, s in [("noise", 0.7), ("drift", 0.7), ("stuck", 0.7), ("saturation", 0.7),
                 ("burst_missing", 0.7), ("random_missing", 0.6), ("delay", 0.8)]:
        for m in MODALITIES:
            sc[f"{t}:{m}"] = {"group": "degradation", "faults": {m: [_f(t, s)]}}
    sc["combo:missing_vision+noise_audio"] = {"group": "compound",
                                              "faults": {"vision": [D], "audio": [_f("noise", 0.7)]}}
    sc["combo:missing_audio+drift_vibration"] = {"group": "compound",
                                                 "faults": {"audio": [D], "vibration": [_f("drift", 0.7)]}}
    sc["combo:drift_vision+missing_vibration"] = {"group": "compound",
                                                  "faults": {"vision": [_f("drift", 0.7)], "vibration": [D]}}
    sc["combo:noise_all"] = {"group": "compound", "faults": {m: [_f("noise", 0.5)] for m in MODALITIES}}
    for s in (0.2, 0.4, 0.6, 0.8, 1.0):
        sc[f"gradual:noise_audio@{s}"] = {"group": "gradual_noise_audio", "severity": s,
                                          "faults": {"audio": [_f("noise", s)]}}
        sc[f"gradual:drift_vision@{s}"] = {"group": "gradual_drift_vision", "severity": s,
                                           "faults": {"vision": [_f("drift", s)]}}
    sc["random_mixed"] = {"group": "random", "faults": None}
    return sc
