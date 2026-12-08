"""Fusion strategies (baselines and SenseFusion candidates).

All methods consume the same per-modality ``Readout`` objects so that comparisons
isolate the *fusion strategy*. Absent modalities are handled by explicit masking -
never by feeding zeros as if they were real observations (except Baseline C, whose
naive imputation is exactly the failure mode we benchmark against).

Methods
-------
B  static_poe        fixed-weight product of experts over present modalities
C  naive_impute      early-fusion MLP trained on clean complete data, missing -> train mean
D  reliability_poe   log-linear pooling with weights = estimated reliability (no calibration/abstention)
E  early_masked      early-fusion MLP over [emb*mask, mask, quality] trained with modality dropout
G  gated_poe         learned reliability gate per modality (shared across modalities) -> tempered PoE
H  gated_moe_joint   G + cross-modal joint head over gate-weighted embeddings
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.config import MODALITIES, N_CLASSES
from app.reliability.estimator import Readout
from app.uncertainty.metrics import log_softmax

M = len(MODALITIES)


# --------------------------------------------------------------------------- tensors
def stack_inputs(rs: list[Readout], q_stats=None) -> dict[str, np.ndarray]:
    """(N, M, ...) arrays from per-modality readouts, ordered as MODALITIES."""
    present = np.stack([r.present for r in rs], 1).astype(np.float32)
    logp = np.stack([np.log(np.clip(r.probs, 1e-7, 1)) for r in rs], 1).astype(np.float32)
    emb = np.stack([r.emb for r in rs], 1).astype(np.float32)
    q = np.stack([r.quality for r in rs], 1).astype(np.float32)
    if q_stats is None:
        flat = q.reshape(-1, q.shape[-1])[present.reshape(-1) > 0]
        q_stats = (flat.mean(0), flat.std(0) + 1e-3)
    qn = (q - q_stats[0]) / q_stats[1]
    qn = qn * present[..., None]
    scal = np.stack([np.stack([r.entropy, r.epistemic, r.probs.max(1), r.health, r.reliability], 1)
                     for r in rs], 1).astype(np.float32) * present[..., None]
    return {"present": present, "logp": logp, "emb": emb, "q": qn, "scal": scal, "q_stats": q_stats}


def _t(d):
    return {k: torch.tensor(v) for k, v in d.items() if k != "q_stats"}


# --------------------------------------------------------------------------- fixed rules
def static_poe(d) -> np.ndarray:
    z = (d["logp"] * d["present"][..., None]).sum(1)
    return log_softmax(z)


def reliability_poe(d) -> np.ndarray:
    w = d["scal"][..., 4] * d["present"]
    z = (d["logp"] * w[..., None]).sum(1)
    return log_softmax(z)


# --------------------------------------------------------------------------- learned
class GatedFusion(nn.Module):
    """Reliability-aware gating. The gate is *shared* across modalities and receives a
    modality-agnostic descriptor (+ a learned modality bias), so a new modality only
    needs an encoder and a reliability model, not a new fusion network."""

    def __init__(self, n_q: int, joint: bool = False, emb: int = 32):
        super().__init__()
        d_in = N_CLASSES + 5 + n_q
        self.gate = nn.Sequential(nn.Linear(d_in, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        self.mod_bias = nn.Parameter(torch.zeros(M))
        self.joint = joint
        if joint:
            self.proj = nn.Linear(emb, 48)
            self.joint_head = nn.Sequential(nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, N_CLASSES))

    def gates(self, b):
        desc = torch.cat([b["logp"], b["scal"], b["q"]], -1)          # (N, M, D)
        g = F.softplus(self.gate(desc).squeeze(-1) + self.mod_bias)    # (N, M)
        return g * b["present"]

    def forward(self, b):
        g = self.gates(b)
        z = (g.unsqueeze(-1) * b["logp"]).sum(1)
        if self.joint:
            a = g / (g.sum(1, keepdim=True) + 1e-6)
            h = (a.unsqueeze(-1) * self.proj(b["emb"])).sum(1)
            any_p = (b["present"].sum(1, keepdim=True) > 0).float()
            z = z + self.joint_head(h) * any_p
        return z, g


class EarlyFusion(nn.Module):
    def __init__(self, n_q: int, emb: int = 32, use_quality: bool = True):
        super().__init__()
        self.use_quality = use_quality
        d_in = M * (emb + 1 + ((n_q + 5) if use_quality else 0))
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, N_CLASSES))

    def forward(self, b):
        parts = [b["emb"] * b["present"].unsqueeze(-1), b["present"].unsqueeze(-1)]
        if self.use_quality:
            parts += [b["q"], b["scal"]]
        x = torch.cat(parts, -1).flatten(1)
        return self.net(x), b["present"]


def _modality_dropout(b, gen, p_drop=0.3):
    """Randomly hide present modalities (keeps >=1 present where possible) and make the
    hidden ones look exactly like genuinely absent sensors."""
    pres = b["present"]
    drop = (torch.rand(pres.shape, generator=gen) < p_drop).float() * pres
    keep = pres - drop
    none_left = keep.sum(1) == 0
    keep[none_left] = pres[none_left]
    # occasionally drop everything so the model learns "no evidence => uniform"
    all_drop = torch.rand(len(pres), generator=gen) < 0.02
    keep[all_drop] = 0
    nb = dict(b)
    nb["present"] = keep
    k = keep.unsqueeze(-1)
    nb["logp"] = torch.where(k > 0, b["logp"], torch.full_like(b["logp"], -np.log(N_CLASSES)))
    nb["emb"] = b["emb"] * k
    nb["q"] = b["q"] * k
    nb["scal"] = b["scal"] * k
    return nb


def train_torch_fusion(model: nn.Module, d_tr, y_tr, d_va, y_va, epochs=80, lr=2e-3, seed=0,
                       dropout=True, log=print, name=""):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    btr, bva = _t(d_tr), _t(d_va)
    yt, yv = torch.tensor(y_tr), torch.tensor(y_va)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    N = len(yt)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, 128):
            idx = perm[i:i + 128]
            b = {k: v[idx] for k, v in btr.items()}
            if dropout:
                b = _modality_dropout(b, gen)
            z, _ = model(b)
            loss = F.cross_entropy(z, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            z, _ = model(bva)
            vl = float(F.cross_entropy(z, yv))
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    log(f"  fusion[{name}] best val NLL={best:.4f}")
    return model


@torch.no_grad()
def torch_fusion_predict(model, d):
    z, g = model(_t(d))
    return z.numpy(), g.numpy()


# --------------------------------------------------------------------------- baseline C
class NaiveImputeFusion:
    """Early fusion trained on clean complete data; missing embeddings imputed with the
    training mean (the system does not 'know' a sensor is gone)."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, d_tr, y_tr, d_va, y_va, log=print):
        self.mean_emb = d_tr["emb"].mean(0)          # (M, EMB)
        self.model = EarlyFusion(n_q=0, use_quality=False)
        self.model = train_torch_fusion(self.model, d_tr, y_tr, d_va, y_va, epochs=60, seed=self.seed,
                                        dropout=False, log=log, name="naive_impute")
        return self

    def predict(self, d):
        d2 = dict(d)
        pres = d["present"][..., None]
        d2["emb"] = np.where(pres > 0, d["emb"], self.mean_emb[None]).astype(np.float32)
        d2["present"] = np.ones_like(d["present"])   # it believes everything is there
        z, _ = torch_fusion_predict(self.model, d2)
        return z
