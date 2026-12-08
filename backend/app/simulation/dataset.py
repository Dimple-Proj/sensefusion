"""Reproducible dataset manifest.

The manifest (Parquet) stores the latent ground truth and the per-sample seed.
Raw observations are regenerated deterministically on demand, which keeps the
dataset tiny on disk while letting benchmarks apply degradations to *raw* signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import (
    CLASSES,
    DATASET_SEED,
    LATENT_VARS,
    MANIFEST_DIR,
    MODALITY_INDEX,
    N_CLASSES,
    SPLIT_SIZES,
    rng_for,
)
from app.simulation.generators import GENERATORS
from app.simulation.latent import MachineState, label_from_state, sample_state

MANIFEST_PATH = MANIFEST_DIR / "machine_dataset.parquet"


def build_manifest(seed: int = DATASET_SEED, sizes: dict | None = None) -> pd.DataFrame:
    sizes = sizes or SPLIT_SIZES
    rows = []
    sid = 0
    for split_i, (split, n) in enumerate(sizes.items()):
        rng = rng_for(seed, 7919, split_i)
        # balanced classes per split
        classes = np.resize(np.arange(N_CLASSES), n)
        rng.shuffle(classes)
        for c in classes:
            st = sample_state(rng, int(c))
            row = {"sample_id": sid, "split": split, "label": int(c), "label_name": CLASSES[int(c)]}
            row.update(st.to_dict())
            rows.append(row)
            sid += 1
    df = pd.DataFrame(rows)
    assert (df.apply(lambda r: label_from_state(MachineState.from_dict(r)), axis=1) == df["label"]).all()
    return df


def load_manifest(rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not MANIFEST_PATH.exists():
        df = build_manifest()
        df.to_parquet(MANIFEST_PATH, index=False)
        return df
    return pd.read_parquet(MANIFEST_PATH)


def state_of(row) -> MachineState:
    return MachineState.from_dict(row)


def generate_raw(row, modality: str, seed: int = DATASET_SEED) -> np.ndarray:
    rng = rng_for(seed, int(row["sample_id"]), MODALITY_INDEX[modality], 1)
    return GENERATORS[modality](state_of(row), rng)


def latents(df: pd.DataFrame) -> np.ndarray:
    return df[LATENT_VARS].to_numpy(np.float32)
