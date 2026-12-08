"""Turn (possibly degraded) raw observations into model-ready batches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from app.core.config import DATASET_SEED, MODALITIES, MODALITY_INDEX, rng_for
from app.encoders.features import extract
from app.reliability.quality import quality_vector
from app.sensors.degradation import FaultSpec, Observation, apply_faults
from app.simulation.dataset import generate_raw


@dataclass
class ProcessedBatch:
    """Per-modality processed data for N samples."""
    present: np.ndarray            # (N,) bool
    inputs: np.ndarray             # (N, ...) model inputs (zeros where absent — never fed to models)
    summary: np.ndarray            # (N, S)
    quality: np.ndarray            # (N, Q) without OOD (filled later)


def process_observation(obs: Observation):
    if obs.data is None:
        return None, None, quality_vector(obs.modality, None, obs.staleness_s)
    data = obs.data
    if np.isnan(data).mean() > 0.98:
        q = quality_vector(obs.modality, data, obs.staleness_s)
        return None, None, q
    inp, summ = extract(obs.modality, data)
    return inp, summ, quality_vector(obs.modality, data, obs.staleness_s)


def _process_row(row: dict, mod: str, faults: list[dict], deg_seed: int, stale_row: Optional[dict]):
    raw = generate_raw(row, mod)
    rng = rng_for(deg_seed, int(row["sample_id"]), MODALITY_INDEX[mod], 99)
    stale_fn = (lambda: generate_raw(stale_row, mod)) if stale_row is not None else None
    specs = [FaultSpec(**f) for f in faults]
    obs = apply_faults(mod, raw, specs, rng, stale_fn)
    return process_observation(obs)


def build_batch(df: pd.DataFrame, mod: str, faults_per_row: Optional[list[list[dict]]] = None,
                deg_seed: int = 0, n_jobs: int = 8, stale_pool: Optional[pd.DataFrame] = None) -> ProcessedBatch:
    """Generate + degrade + featurize every row of ``df`` for one modality.

    ``stale_pool``: rows used as the source of stale observations for delay/stuck
    faults (a stale reading reflects a *different*, earlier machine state).
    """
    records = df.to_dict("records")
    faults_per_row = faults_per_row or [[] for _ in records]
    rng = rng_for(deg_seed, 4242, MODALITY_INDEX[mod])
    stale_rows = []
    pool = (stale_pool if stale_pool is not None else df).to_dict("records")
    for i, fl in enumerate(faults_per_row):
        needs = any(f["type"] in ("delay", "stuck") for f in fl)
        # a delayed reading has a 50 % chance of describing a now-changed state
        if needs and rng.random() < 0.5:
            stale_rows.append(pool[int(rng.integers(len(pool)))])
        elif needs:
            stale_rows.append(records[i])
        else:
            stale_rows.append(None)
    out = Parallel(n_jobs=n_jobs, prefer="threads", batch_size=32)(
        delayed(_process_row)(r, mod, fl, deg_seed, sr)
        for r, fl, sr in zip(records, faults_per_row, stale_rows))
    present = np.array([o[0] is not None for o in out])
    ref = next((o for o in out if o[0] is not None), None)
    if ref is None:   # every observation absent: shapes from a dummy reading
        dummy = generate_raw(records[0], mod)
        ref = extract(mod, dummy)
    inputs = np.stack([o[0] if o[0] is not None else np.zeros_like(ref[0]) for o in out]).astype(np.float32)
    summary = np.stack([o[1] if o[1] is not None else np.zeros_like(ref[1]) for o in out]).astype(np.float32)
    quality = np.stack([o[2] for o in out]).astype(np.float32)
    return ProcessedBatch(present, inputs, summary, quality)


def build_all(df, faults: Optional[dict] = None, deg_seed: int = 0, stale_pool=None) -> dict[str, ProcessedBatch]:
    faults = faults or {}
    return {m: build_batch(df, m, faults.get(m), deg_seed, stale_pool=stale_pool) for m in MODALITIES}
