"""Phase 2: train independent modality encoders (deep ensembles) on clean data.

Usage:  python scripts/train_encoders.py --seed 0 [--members 5]
Outputs experiments/artifacts/seed_<s>/encoders.pt and a JSON report.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np
import torch

from app.core.config import ARTIFACTS_DIR, MODALITIES, RESULTS_DIR
from app.encoders.cache import clean_batch, split_df
from app.encoders.models import ModalityEnsemble
from app.reliability.quality import OODScorer
from app.simulation.dataset import latents
from app.uncertainty.metrics import classification_report, ensemble_decomposition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out_dir = ARTIFACTS_DIR / f"seed_{a.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = split_df("encoder_train"), split_df("val")
    y, yv = tr.label.to_numpy(), va.label.to_numpy()
    Z, Zv = latents(tr), latents(va)
    path = out_dir / "encoders.pt"
    bundle = torch.load(path, weights_only=False) if path.exists() else {}
    report = {}
    for mod in MODALITIES:
        if a.only and mod != a.only:
            continue
        t0 = time.time()
        b, bv = clean_batch("encoder_train", mod), clean_batch("val", mod)
        print(f"[{mod}] features ready ({time.time() - t0:.0f}s) input={b.inputs.shape}")
        ens = ModalityEnsemble(mod, a.members, seed=a.seed).fit(b.inputs, y, Z, bv.inputs, yv, Zv)
        ood = OODScorer().fit(b.summary)
        out = ens.predict(bv.inputs)
        mean, tot, alea, epi = ensemble_decomposition(out.probs)
        rep = classification_report(mean, yv)
        mu = out.reg_mu.mean(0)
        rep["latent_mae"] = np.abs(mu - Zv).mean(0).round(4).tolist()
        rep["latent_r2"] = (1 - ((mu - Zv) ** 2).sum(0) / ((Zv - Zv.mean(0)) ** 2).sum(0)).round(4).tolist()
        rep["mean_mutual_info"] = float(epi.mean())
        rep["train_seconds"] = time.time() - t0
        report[mod] = rep
        print(f"[{mod}] VAL acc={rep['accuracy']:.3f} f1={rep['macro_f1']:.3f} nll={rep['nll']:.3f} "
              f"ece={rep['ece']:.3f} latent_r2={rep['latent_r2']}")
        bundle[mod] = {"ensemble": ens.state(), "ood": ood.__dict__}
        torch.save(bundle, path)
    rp = RESULTS_DIR / f"encoders_seed{a.seed}.json"
    old = json.loads(rp.read_text()) if rp.exists() else {}
    old.update(report)
    rp.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
