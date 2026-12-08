"""Phases 3-5: fit reliability, fusion candidates, calibration, conformal and latent
calibration on top of trained encoders.  Usage: python scripts/fit_system.py --seed 0"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import RESULTS_DIR
from app.inference.system import SenseFusionSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    s = SenseFusionSystem(a.seed).load_encoders().fit()
    p = s.save()
    (RESULTS_DIR / f"selection_seed{a.seed}.json").write_text(json.dumps(
        {"selected": s.selected, "candidates": s.selection_report, "temperature": s.temp.T,
         "conformal_qhat": s.conformal.qhat, "abstention_tau": s.policy.tau,
         "latent_conformal_q": s.latent_cal.q.tolist()}, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
