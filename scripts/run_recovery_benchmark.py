"""Recovery benchmark: validated reintegration vs. blind trust, paired runs.

For each run the machine trajectory and every raw sensor reading are identical under
both policies (same seeds); only the reintegration policy differs.

Protocol per run: set machine condition -> 20 warm-up ticks -> sensor disconnected for
30 ticks -> sensor reconnects (clean, or with a residual fault) -> 30 evaluation ticks.
Metrics over the 30 post-reconnection ticks (ground truth used for scoring only).

Usage: python scripts/run_recovery_benchmark.py --runs 8 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np

from app.core.config import CLASSES, RESULTS_DIR
from app.inference.system import SenseFusionSystem
from app.runtime.engine import DT, Engine

SCENARIOS = [
    ("camera returns clean", "vision", None),
    ("camera returns mis-calibrated (drift 0.6)", "vision", ("drift", 0.6)),
    ("accelerometer returns drifting (drift 0.7)", "vibration", ("drift", 0.7)),
    ("accelerometer returns noisy (noise 0.7)", "vibration", ("noise", 0.7)),
    ("microphone returns clean", "audio", None),
]
# Pre-registered out-of-distribution suite (EXPERIMENT_LOG 2026-12-08): fault types the
# fusion network never saw in training.
OOD_SCENARIOS = [
    ("camera returns cross-wired", "vision", ("crossed", 1.0)),
    ("microphone returns cross-wired", "audio", ("crossed", 1.0)),
    ("accelerometer returns cross-wired", "vibration", ("crossed", 1.0)),
    ("camera returns attenuated (0.8)", "vision", ("attenuation", 0.8)),
    ("accelerometer returns attenuated (0.8)", "vibration", ("attenuation", 0.8)),
]
WARM, OUT, EVAL = 20, 30, 30


def run_one(system, seed, cls, mod, residual, validated):
    e = Engine(system, store=None, validated_recovery=validated, seed=seed)
    e.proc.set_condition(cls)
    # neighbour machine (source of a cross-wired channel) is always in a different condition
    e.neighbour.set_condition(CLASSES[(CLASSES.index(cls) + 3) % len(CLASSES)])
    for _ in range(WARM):
        e.step()
    fid = e.add_fault(mod, "disconnect", 1.0)["id"]
    if residual:
        e.add_fault(mod, residual[0], residual[1])
    for _ in range(OUT):
        e.step()
    e.remove_fault(fid)
    rec_tick = e.tick + 1
    rows = []
    for _ in range(EVAL):
        f = e.step()
        rows.append((f["fusion"]["prediction"], f["evaluation_oracle"]["label"], f["fusion"]["decision"]))
    pred = np.array([r[0] for r in rows])
    truth = np.array([r[1] for r in rows])
    conf = np.array([r[2] == "CONFIDENT" for r in rows])
    full = [r for r in e.life.records if r["reconnect_tick"] >= rec_tick and r["modality"] == mod]
    ttf = (full[0]["recovery_ticks"] * DT) if full else EVAL * DT   # censored at window length
    normal = truth == "normal"
    return {
        "accuracy_after": float((pred == truth).mean()),
        "confident_error_rate": float((conf & (pred != truth)).mean()),
        "false_alarm_rate": float((conf & normal & (pred != "normal")).sum() / max(normal.sum(), 1)) if normal.any() else None,
        "time_to_full_trust_s": float(ttf),
        "recalibrated": bool(full[0]["recalibrated"]) if full else None,
    }


def agg(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite", choices=["in_distribution", "ood"], default="in_distribution")
    a = ap.parse_args()
    scenarios = OOD_SCENARIOS if a.suite == "ood" else SCENARIOS
    out_name = "recovery_benchmark_ood.json" if a.suite == "ood" else "recovery_benchmark.json"
    system = SenseFusionSystem.load(a.seed)
    t0 = time.time()
    rows, raw = [], []
    for name, mod, residual in scenarios:
        res = {"validated": [], "blind": []}
        for r in range(a.runs):
            # half the runs keep the machine normal (false alarms are visible there), half are faults
            cls = "normal" if r % 2 == 0 else CLASSES[1 + (r // 2) % (len(CLASSES) - 1)]
            for pol in ("validated", "blind"):
                out = run_one(system, 1000 + r, cls, mod, residual, pol == "validated")
                out.update({"scenario": name, "policy": pol, "run": r, "condition": cls})
                res[pol].append(out)
                raw.append(out)
        for pol in ("validated", "blind"):
            rows.append({"scenario": name, "policy": pol, "n_runs": a.runs,
                         **{k: agg([x[k] for x in res[pol]]) for k in
                            ["accuracy_after", "confident_error_rate", "false_alarm_rate", "time_to_full_trust_s"]}})
            print(f"{name:45s} {pol:9s} acc={rows[-1]['accuracy_after']['mean']:.3f} "
                  f"conf_err={rows[-1]['confident_error_rate']['mean']:.3f} "
                  f"ttf={rows[-1]['time_to_full_trust_s']['mean']:.1f}s ({time.time() - t0:.0f}s)", flush=True)
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seed": a.seed, "runs": a.runs, "suite": a.suite,
           "protocol": {"warmup_ticks": WARM, "outage_ticks": OUT, "eval_ticks": EVAL, "tick_s": DT},
           "description": (f"Paired runs (identical trajectories & sensor noise). Metrics over the {EVAL} ticks "
                           f"({EVAL * DT:.0f} s) after reconnection. Confident-error rate = share of ticks with a "
                           "CONFIDENT but wrong decision. False-alarm rate = confident abnormal call while the machine "
                           "is normal (normal-condition runs only). Time to full trust is censored at the window."),
           "rows": rows, "raw": raw}
    (RESULTS_DIR / out_name).write_text(json.dumps(out, indent=1))
    print("saved", RESULTS_DIR / out_name)


if __name__ == "__main__":
    main()
