"""Global constants and paths for SenseFusion.

Everything that defines the *experimental contract* (class list, latent variables,
signal geometry, split sizes) lives here so that simulation, models, benchmarks and
API all agree on one definition.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[3]          # .../sensefusion
DATA_DIR = ROOT / "datasets"
MANIFEST_DIR = DATA_DIR / "manifests"
GENERATED_DIR = DATA_DIR / "generated"
EXPERIMENTS_DIR = ROOT / "experiments"
ARTIFACTS_DIR = EXPERIMENTS_DIR / "artifacts"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
DB_PATH = Path(os.environ.get("SENSEFUSION_DB", str(EXPERIMENTS_DIR / "sensefusion.sqlite3")))

for _d in (MANIFEST_DIR, GENERATED_DIR, ARTIFACTS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- task
CLASSES: list[str] = [
    "normal",
    "bearing_wear",
    "imbalance",
    "lubrication",
    "overheating",
    "overload",
    "multiple_faults",
]
N_CLASSES = len(CLASSES)

# Continuous latent machine variables (all scaled to [0, 1]).
LATENT_VARS: list[str] = ["bearing_wear", "imbalance", "lubrication_loss", "thermal_stress", "load"]
N_LATENT = len(LATENT_VARS)

# A fault is "active" when its latent severity exceeds this threshold.
FAULT_THRESHOLD = 0.40
OVERLOAD_THRESHOLD = 0.80
# Single-fault class index for each latent variable (same order as LATENT_VARS).
LATENT_TO_CLASS = {
    "bearing_wear": 1,
    "imbalance": 2,
    "lubrication_loss": 3,
    "thermal_stress": 4,
    "load": 5,
}

MODALITIES: list[str] = ["vision", "audio", "vibration"]

# --------------------------------------------------------------------------- signals
VIB_FS = 4096          # Hz, accelerometer sample rate
VIB_N = 4096           # 1.0 s window
AUDIO_SR = 16000       # Hz
AUDIO_N = 12000        # 0.75 s window
IMG_SIZE = 64          # thermal camera frame (IMG_SIZE x IMG_SIZE), normalised temperature
IMG_T_MIN = 10.0       # deg C mapped to 0.0
IMG_T_MAX = 120.0      # deg C mapped to 1.0

# Mechanical constants of the simulated asset
BPFO_RATIO = 3.58      # outer-race ball-pass frequency / shaft frequency

# --------------------------------------------------------------------------- data splits
# encoder_train: trains modality encoders
# fusion_train : trains health/reliability estimators and fusion (with degradations)
# val          : model selection, early stopping, isotonic calibration of reliability
# calib        : temperature scaling + conformal calibration (never used for fitting weights)
# test         : held-out evaluation only
SPLIT_SIZES = {"encoder_train": 4200, "fusion_train": 2800, "val": 1050, "calib": 1400, "test": 2100}
DATASET_SEED = 20261207

DEVICE = "cpu"


def rng_for(*keys: int) -> np.random.Generator:
    """Deterministic RNG derived from a tuple of integer keys."""
    return np.random.default_rng([int(k) & 0xFFFFFFFF for k in keys])


MODALITY_INDEX = {m: i for i, m in enumerate(MODALITIES)}
