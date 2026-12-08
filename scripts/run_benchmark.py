"""Phase 8: run every method x scenario on the held-out test split for several seeds,
aggregate (mean/std over seeds), and write experiments/results/benchmark_summary.json.

Usage: python scripts/run_benchmark.py --seeds 0 1 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np

from app.core.config import RESULTS_DIR
from app.evaluation.benchmark import METHOD_LABELS, evaluate_seed

AGG_METRICS = ["accuracy", "macro_f1", "macro_auroc", "abnormal_auroc", "nll", "brier", "ece", "aurc",
               "coverage", "selective_risk", "selective_accuracy", "conformal_coverage",
               "conformal_mean_set_size", "latent_mae_mean", "fusion_ms_per_sample"]


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "values": [float(x) for x in v]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--reuse", action="store_true",
                    help="reuse experiments/results/benchmark_seed<s>.json when present (aggregate only)")
    ap.add_argument("--only-seed", action="store_true",
                    help="evaluate the given seeds and write per-seed JSON, skip aggregation")
    a = ap.parse_args()
    t0 = time.time()
    per_seed = {}
    for s in a.seeds:
        path = RESULTS_DIR / f"benchmark_seed{s}.json"
        if a.reuse and path.exists():
            per_seed[s] = json.loads(path.read_text())
            print(f"seed {s}: reusing {path.name}")
            continue
        per_seed[s] = evaluate_seed(s)
        path.write_text(json.dumps(per_seed[s], indent=1, default=float))
    if a.only_seed:
        return
    s0 = a.seeds[0]
    names = list(per_seed[s0].keys())
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seeds": a.seeds,
               "n_test_per_scenario": per_seed[s0]["clean"]["methods"]["sensefusion"]["n"],
               "method_labels": METHOD_LABELS, "scenarios": {}, "groups": {}, "estimators": {},
               "selection": {}, "runtime_seconds": None}
    for name in names:
        r0 = per_seed[s0][name]
        entry = {"group": r0["group"], "severity": r0.get("severity"), "methods": {}}
        for meth in r0["methods"]:
            entry["methods"][meth] = None if r0["methods"][meth] is None else {
                k: agg([per_seed[s][name]["methods"][meth].get(k) for s in a.seeds
                        if per_seed[s][name]["methods"][meth] is not None])
                for k in AGG_METRICS if k in r0["methods"][meth]}
        sf0 = r0["methods"]["sensefusion"]
        entry["sensefusion_detail"] = {k: sf0.get(k) for k in
                                       ["reliability_diagram", "risk_coverage", "reliability_diagram_uncalibrated_static",
                                        "accuracy_ci95", "acc_gain_vs_static_ci95", "decisions", "latent",
                                        "mean_contribution", "mean_health", "mean_reliability"]}
        summary["scenarios"][name] = entry
        if "estimators" in r0:
            for m in r0["estimators"]:
                summary["estimators"][m] = {k: agg([per_seed[s][name]["estimators"][m][k] for s in a.seeds])
                                            for k in r0["estimators"][m]}
    # group-level means (per seed mean over scenarios in group, then across seeds)
    groups = sorted({v["group"] for v in summary["scenarios"].values()})
    for g in groups:
        sc = [n for n in names if per_seed[s0][n]["group"] == g]
        summary["groups"][g] = {"scenarios": sc, "methods": {}}
        for meth in per_seed[s0][sc[0]]["methods"]:
            vals = {}
            for k in ["accuracy", "macro_f1", "nll", "ece", "brier"]:
                per = []
                for s in a.seeds:
                    xs = [per_seed[s][n]["methods"][meth][k] for n in sc if per_seed[s][n]["methods"].get(meth)]
                    if len(xs) == len(sc):
                        per.append(float(np.mean(xs)))
                vals[k] = agg(per)
            summary["groups"][g]["methods"][meth] = vals
    for s in a.seeds:
        p = RESULTS_DIR / f"selection_seed{s}.json"
        if p.exists():
            summary["selection"][str(s)] = json.loads(p.read_text())
        p = RESULTS_DIR / f"encoders_seed{s}.json"
        if p.exists():
            summary.setdefault("encoders", {})[str(s)] = {
                m: {k: v for k, v in r.items() if k in ("accuracy", "macro_f1", "nll", "ece", "latent_r2", "latent_mae")}
                for m, r in json.loads(p.read_text()).items()}
    summary["runtime_seconds"] = time.time() - t0
    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s -> {RESULTS_DIR / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
