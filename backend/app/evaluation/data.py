"""Degraded dataset construction (shared by training of fusion/reliability and benchmarks)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.core.config import GENERATED_DIR, MODALITIES, MODALITY_INDEX, rng_for
from app.encoders.processing import ProcessedBatch, build_batch
from app.encoders.cache import split_df
from app.sensors.degradation import FaultSpec, sample_random_faults


def random_fault_plan(n: int, seed: int) -> dict[str, list[list[dict]]]:
    """Independent random degradations per modality + occasional correlated outages."""
    plan = {m: [] for m in MODALITIES}
    for i in range(n):
        rng = rng_for(seed, 555, i)
        per = {m: [f.to_dict() for f in sample_random_faults(rng)] for m in MODALITIES}
        if rng.random() < 0.08:      # correlated outage of two sensors (e.g. shared gateway)
            for m in rng.choice(MODALITIES, 2, replace=False):
                per[str(m)] = [FaultSpec("disconnect", 1.0).to_dict()]
        for m in MODALITIES:
            plan[m].append(per[m])
    return plan


def scenario_plan(n: int, spec: dict[str, list[dict]]) -> dict[str, list[list[dict]]]:
    """Same fault list for every row (benchmark scenario)."""
    return {m: [list(spec.get(m, [])) for _ in range(n)] for m in MODALITIES}


def _save(path, b: ProcessedBatch):
    np.savez(path, present=b.present, inputs=b.inputs, summary=b.summary, quality=b.quality)


def _load(path) -> ProcessedBatch:
    z = np.load(path)
    return ProcessedBatch(z["present"], z["inputs"], z["summary"], z["quality"])


def degraded_batches(split: str, copies: int, deg_seed: int, plan_fn=None, tag: str = "rand",
                     cache: bool = True):
    """Returns (df_rep, batches{mod: ProcessedBatch}, plan) for ``copies`` replicated rows."""
    df = split_df(split)
    df_rep = pd.concat([df] * copies, ignore_index=True)
    n = len(df_rep)
    plan = plan_fn(n) if plan_fn else random_fault_plan(n, deg_seed)
    out = {}
    for m in MODALITIES:
        path = GENERATED_DIR / f"deg_{tag}_{split}_x{copies}_s{deg_seed}_{m}.npz"
        if cache and path.exists():
            out[m] = _load(path)
            continue
        b = build_batch(df_rep, m, plan[m], deg_seed=deg_seed + 31 * MODALITY_INDEX[m], stale_pool=df)
        if cache:
            _save(path, b)
        out[m] = b
    return df_rep, out, plan


def nominal_mask(plan_m: list[list[dict]]) -> np.ndarray:
    return np.array([len(f) == 0 for f in plan_m])


def fault_names(plan_m):
    return [",".join(f["type"] for f in fl) or "clean" for fl in plan_m]
