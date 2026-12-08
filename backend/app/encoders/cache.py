"""On-disk cache of clean processed features per split (regenerable, deterministic)."""
from __future__ import annotations

import numpy as np

from app.core.config import GENERATED_DIR
from app.encoders.processing import ProcessedBatch, build_batch
from app.simulation.dataset import load_manifest


def clean_batch(split: str, mod: str) -> ProcessedBatch:
    path = GENERATED_DIR / f"clean_{split}_{mod}.npz"
    if path.exists():
        z = np.load(path)
        return ProcessedBatch(z["present"], z["inputs"], z["summary"], z["quality"])
    df = load_manifest()
    df = df[df.split == split]
    b = build_batch(df, mod)
    np.savez(path, present=b.present, inputs=b.inputs, summary=b.summary, quality=b.quality)
    return b


def split_df(split: str):
    df = load_manifest()
    return df[df.split == split].reset_index(drop=True)
