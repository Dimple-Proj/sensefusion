"""Independent modality encoders as deep ensembles.

Every encoder is multi-task:
  * class logits over machine conditions,
  * heteroscedastic regression (mean, log-variance) of the 5 latent variables,
  * a 32-d embedding (penultimate layer).

A deep ensemble (M independently initialised members) gives epistemic uncertainty
(mutual information / ensemble variance) on top of each member's aleatoric output.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.config import N_CLASSES, N_LATENT

EMB = 32


class _Heads(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(d_in, EMB), nn.ReLU())
        self.cls = nn.Linear(EMB, N_CLASSES)
        self.reg = nn.Linear(EMB, 2 * N_LATENT)

    def forward(self, h):
        e = self.emb(h)
        r = self.reg(e)
        return self.cls(e), r[:, :N_LATENT], r[:, N_LATENT:].clamp(-9, 3), e


class VibrationNet(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 96), nn.ReLU(), nn.Dropout(0.1), nn.Linear(96, 64), nn.ReLU())
        self.heads = _Heads(64)

    def forward(self, x):
        return self.heads(self.body(x))


def _conv(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU())


class AudioNet(nn.Module):
    """Small CNN over log-mel (64 mel x T frames); keeps frequency resolution."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(_conv(1, 16), nn.MaxPool2d(2), _conv(16, 32), nn.MaxPool2d(2),
                                  _conv(32, 48), nn.AdaptiveAvgPool2d((8, 1)), nn.Flatten())
        self.heads = _Heads(48 * 8)

    def forward(self, x):
        return self.heads(self.body(x.unsqueeze(1)))


class VisionNet(nn.Module):
    """Small CNN over the 64x64 thermal frame; keeps coarse spatial layout
    (where the heat is matters: bearings vs motor vs body)."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(_conv(1, 16), nn.MaxPool2d(2), _conv(16, 32), nn.MaxPool2d(2),
                                  _conv(32, 48), nn.MaxPool2d(2), nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten())
        self.heads = _Heads(48 * 16)

    def forward(self, x):
        return self.heads(self.body(x.unsqueeze(1)))


class Normalizer:
    """Per-feature standardisation for vectors, global for spectrograms/images."""
    def __init__(self, per_feature: bool):
        self.per_feature = per_feature

    def fit(self, x: np.ndarray):
        if self.per_feature:
            self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        else:
            self.mu, self.sd = float(x.mean()), float(x.std() + 1e-6)
        return self

    def __call__(self, x):
        return (x - self.mu) / self.sd


@dataclass
class EnsembleOutput:
    logits: np.ndarray     # (M, N, C)
    reg_mu: np.ndarray     # (M, N, L)
    reg_logvar: np.ndarray  # (M, N, L)
    emb: np.ndarray        # (M, N, EMB)

    @property
    def probs(self):
        z = self.logits - self.logits.max(-1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(-1, keepdims=True)


def make_net(mod: str, d_in: int | None = None) -> nn.Module:
    if mod == "vibration":
        return VibrationNet(d_in)
    if mod == "audio":
        return AudioNet()
    if mod == "vision":
        return VisionNet()
    raise ValueError(mod)


TRAIN_CFG = {
    "vibration": {"epochs": 80, "lr": 2e-3, "bs": 128},
    "audio": {"epochs": 22, "lr": 2e-3, "bs": 64},
    "vision": {"epochs": 22, "lr": 2e-3, "bs": 64},
}


class ModalityEnsemble:
    def __init__(self, mod: str, n_members: int = 5, seed: int = 0):
        self.mod, self.M, self.seed = mod, n_members, seed
        self.members: list[nn.Module] = []
        self.norm = Normalizer(per_feature=(mod == "vibration"))
        self.d_in = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ training
    def fit(self, X, y, Z, Xv, yv, Zv, log=print):
        torch.set_num_threads(8)
        self.norm.fit(X)
        self.d_in = X.shape[1] if X.ndim == 2 else None
        Xt, yt, Zt = (torch.tensor(self.norm(X), dtype=torch.float32), torch.tensor(y), torch.tensor(Z))
        Xvt, yvt, Zvt = (torch.tensor(self.norm(Xv), dtype=torch.float32), torch.tensor(yv), torch.tensor(Zv))
        import os
        cfg = dict(TRAIN_CFG[self.mod])
        cfg["epochs"] = max(3, int(cfg["epochs"] * float(os.environ.get("SF_EPOCH_SCALE", "1"))))
        for m in range(self.M):
            torch.manual_seed(self.seed * 1000 + m)
            g = torch.Generator().manual_seed(self.seed * 1000 + m)
            net = make_net(self.mod, self.d_in)
            opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
            best, best_state, t0 = 1e9, None, time.time()
            for ep in range(cfg["epochs"]):
                net.train()
                perm = torch.randperm(len(Xt), generator=g)
                for i in range(0, len(Xt), cfg["bs"]):
                    idx = perm[i:i + cfg["bs"]]
                    lo, mu, lv, _ = net(Xt[idx])
                    loss = F.cross_entropy(lo, yt[idx]) + _gauss_nll(mu, lv, Zt[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    lo, mu, lv, _ = net(Xvt)
                    vl = float(F.cross_entropy(lo, yvt) + _gauss_nll(mu, lv, Zvt))
                    acc = float((lo.argmax(1) == yvt).float().mean())
                if vl < best:
                    best, best_state, best_acc = vl, copy.deepcopy(net.state_dict()), acc
            net.load_state_dict(best_state)
            net.eval()
            self.members.append(net)
            rec = {"member": m, "val_loss": best, "val_acc": best_acc, "seconds": time.time() - t0}
            self.history.append(rec)
            log(f"  [{self.mod}] member {m}: val_loss={best:.3f} val_acc={best_acc:.3f} ({rec['seconds']:.0f}s)")
        return self

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, X: np.ndarray, bs: int = 512) -> EnsembleOutput:
        X = torch.tensor(self.norm(X), dtype=torch.float32)
        outs = [[], [], [], []]
        for net in self.members:
            parts = [net(X[i:i + bs]) for i in range(0, len(X), bs)] if len(X) else []
            for k in range(4):
                outs[k].append(torch.cat([p[k] for p in parts]).numpy() if parts else
                               np.zeros((0, [N_CLASSES, N_LATENT, N_LATENT, EMB][k]), np.float32))
        return EnsembleOutput(*(np.stack(o) for o in outs))

    def state(self):
        return {"mod": self.mod, "M": self.M, "seed": self.seed, "d_in": self.d_in,
                "norm": self.norm.__dict__, "history": self.history,
                "weights": [n.state_dict() for n in self.members]}

    @staticmethod
    def from_state(st) -> "ModalityEnsemble":
        e = ModalityEnsemble(st["mod"], st["M"], st["seed"])
        e.d_in = st["d_in"]
        e.norm.__dict__.update(st["norm"])
        e.history = st["history"]
        for w in st["weights"]:
            net = make_net(e.mod, e.d_in)
            net.load_state_dict(w)
            net.eval()
            e.members.append(net)
        return e


def _gauss_nll(mu, lv, z):
    return 0.5 * (lv + (z - mu) ** 2 / lv.exp()).mean()
