"""Uncertainty decomposition and evaluation metrics (numpy only)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

EPS = 1e-12


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def entropy(p, axis=-1):
    return -(p * np.log(p + EPS)).sum(axis=axis)


def ensemble_decomposition(member_probs: np.ndarray):
    """member_probs (M, N, C) -> mean probs, total entropy, aleatoric (expected entropy),
    epistemic (mutual information)."""
    mean = member_probs.mean(0)
    total = entropy(mean)
    alea = entropy(member_probs).mean(0)
    return mean, total, alea, np.maximum(total - alea, 0.0)


# --------------------------------------------------------------------------- metrics
def nll(p, y):
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + EPS)))


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ece(p, y, n_bins=15):
    conf = p.max(1)
    pred = p.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def reliability_diagram(p, y, n_bins=10):
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": int(m.sum()),
                    "confidence": float(conf[m].mean()) if m.any() else None,
                    "accuracy": float(acc[m].mean()) if m.any() else None})
    return out


def macro_auroc(p, y):
    try:
        present = np.unique(y)
        if len(present) < 2:
            return None
        return float(roc_auc_score(y, p[:, present] / p[:, present].sum(1, keepdims=True),
                                   multi_class="ovr", average="macro", labels=present))
    except ValueError:
        return None


def abnormal_auroc(p, y):
    """AUROC for 'any fault' vs normal using P(not normal) = 1 - p[:,0]."""
    yb = (y != 0).astype(int)
    if yb.min() == yb.max():
        return None
    return float(roc_auc_score(yb, 1 - p[:, 0]))


def risk_coverage(p, y, score=None):
    """Selective-prediction curve. ``score`` = confidence (higher = keep first)."""
    score = p.max(1) if score is None else score
    order = np.argsort(-score)
    err = (p.argmax(1) != y).astype(float)[order]
    n = len(y)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    aurc = float(np.mean(risk))
    idx = np.linspace(0, n - 1, min(50, n)).astype(int)
    return aurc, [{"coverage": float(cov[i]), "risk": float(risk[i])} for i in idx]


def classification_report(p, y, accept: np.ndarray | None = None) -> dict:
    pred = p.argmax(1)
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=np.arange(p.shape[1]), zero_division=0)),
        "macro_auroc": macro_auroc(p, y),
        "abnormal_auroc": abnormal_auroc(p, y),
        "nll": nll(p, y),
        "brier": brier(p, y),
        "ece": ece(p, y),
        "mean_entropy": float(entropy(p).mean()),
    }
    out["aurc"], _ = risk_coverage(p, y)
    if accept is not None:
        out["coverage"] = float(accept.mean())
        out["selective_risk"] = float((pred[accept] != y[accept]).mean()) if accept.any() else None
        out["selective_accuracy"] = float((pred[accept] == y[accept]).mean()) if accept.any() else None
    return out


def bootstrap_ci(values_fn, n: int, n_boot: int = 300, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for a statistic computed on index subsets."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = values_fn(idx)
        if v is not None:
            stats.append(v)
    if not stats:
        return None
    return [float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))]
