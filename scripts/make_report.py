"""Regenerate the auto-generated tables in BENCHMARK_REPORT.md from result JSON.

Every number in the tables comes from experiments/results/*.json. Nothing is typed by hand.
Hand-written analysis lives outside the AUTO markers and is preserved.

Usage: python scripts/make_report.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
REPORT = ROOT / "BENCHMARK_REPORT.md"
BEGIN, END = "<!-- AUTO:BEGIN (scripts/make_report.py) -->", "<!-- AUTO:END -->"

ORDER = ["single:vision", "single:audio", "single:vibration", "static_poe", "naive_impute", "reliability_poe",
         "early_masked", "gated_poe", "gated_moe_joint", "sensefusion"]
SHORT = {"single:vision": "A·vision", "single:audio": "A·audio", "single:vibration": "A·vibration",
         "static_poe": "B·static", "naive_impute": "C·naive imp.", "reliability_poe": "D·rel.-weighted",
         "early_masked": "E·early+masks", "gated_poe": "G·gated PoE", "gated_moe_joint": "H·gated MoE",
         "sensefusion": "**SenseFusion**"}
GROUPS = ["reference", "single_missing", "double_missing", "total_loss", "degradation", "compound",
          "gradual_noise_audio", "gradual_drift_vision", "random"]


def ms(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, dict):
        if x.get("mean") is None:
            return "–"
        return f"{x['mean']:.{d}f} ± {x['std']:.{d}f}" if x.get("std") else f"{x['mean']:.{d}f}"
    return f"{x:.{d}f}"


def best_marks(row):
    """All methods tied for the best mean (none if every method ties)."""
    vals = {k: round(v["mean"], 3) for k, v in row.items() if isinstance(v, dict) and v.get("mean") is not None}
    if not vals or len(set(vals.values())) == 1:
        return set()
    top = max(vals.values())
    return {k for k, v in vals.items() if v == top}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    b = json.loads((RES / "benchmark_summary.json").read_text())
    L = []
    L.append(f"_Generated from `experiments/results/benchmark_summary.json` ({b['generated_at']}); "
             f"seeds {b['seeds']}; {b['n_test_per_scenario']} held-out test samples per scenario; "
             f"values are mean ± std over seeds._\n")

    # ---- 1. group accuracy
    L.append("### A. Accuracy by failure group (mean over the group's scenarios)\n")
    groups = [g for g in GROUPS if g in b["groups"]]
    rows = []
    for m in ORDER:
        r = [SHORT[m]]
        for g in groups:
            v = b["groups"][g]["methods"].get(m, {}).get("accuracy") if b["groups"][g]["methods"].get(m) else None
            col = {k: (vv or {}).get("accuracy") for k, vv in b["groups"][g]["methods"].items()}
            best = best_marks({k: v2 for k, v2 in col.items() if v2})
            s = ms(v)
            r.append(f"**{s}**" if m in best and v else s)
        rows.append(r)
    L.append(table(["method"] + groups, rows))
    L.append("\nBold = best in column. `–` = not applicable (e.g. a single-modality model whose sensor is absent).\n")

    # ---- 2. per scenario, key metrics
    L.append("### B. Every scenario: accuracy (B, C, D, SenseFusion) and SenseFusion's uncertainty behaviour\n")
    rows = []
    for name, sc in b["scenarios"].items():
        mt = sc["methods"]
        sf = mt["sensefusion"]
        rows.append([f"`{name}`", ms(mt["static_poe"]["accuracy"]), ms(mt["naive_impute"]["accuracy"]),
                     ms(mt["reliability_poe"]["accuracy"]), ms(sf["accuracy"]), ms(sf["macro_f1"]),
                     ms(sf.get("coverage"), 2), ms(sf.get("selective_risk")), ms(sf.get("conformal_coverage"), 2),
                     ms(sf.get("conformal_mean_set_size"), 2), ms(sf["ece"]), ms(sf["nll"], 2)])
    L.append(table(["scenario", "B acc", "C acc", "D acc", "SF acc", "SF F1", "coverage", "sel. risk",
                    "conf. cov.", "set size", "SF ECE", "SF NLL"], rows))
    L.append("\n*Coverage* = share of samples with a CONFIDENT decision. *Sel. risk* = error rate among them "
             "(τ targets ≤ 0.05 on val). *Conf. cov.* = P(true class ∈ conformal set), target 0.90.\n")

    # ---- 3. calibration
    L.append("### C. Calibration and probabilistic quality (scenario `random_mixed`)\n")
    rm = b["scenarios"]["random_mixed"]["methods"]
    rows = [[SHORT[m], ms(rm[m]["accuracy"]), ms(rm[m]["nll"]), ms(rm[m]["brier"]), ms(rm[m]["ece"]),
             ms(rm[m].get("macro_auroc")), ms(rm[m].get("aurc"))] for m in ORDER if rm.get(m)]
    L.append(table(["method", "accuracy", "NLL", "Brier", "ECE", "macro AUROC", "AURC"], rows))
    d = b["scenarios"]["random_mixed"]["sensefusion_detail"]
    if d.get("accuracy_ci95"):
        L.append(f"\nSeed-0 bootstrap 95% CI: SenseFusion accuracy {d['accuracy_ci95'][0]:.3f}–{d['accuracy_ci95'][1]:.3f}; "
                 f"gain over static fusion {d['acc_gain_vs_static_ci95'][0]:+.3f} … {d['acc_gain_vs_static_ci95'][1]:+.3f}.")
    if d.get("decisions"):
        L.append("Decision mix: " + ", ".join(f"{k} {v:.1%}" for k, v in d["decisions"].items()) + ".\n")

    # ---- 4. estimators
    L.append("### D. Sensor health and reliability estimators (held-out `random_mixed`)\n")
    rows = [[m, ms(v["health_auroc_detect_degradation"]), ms(v["reliability_auroc_predict_correct"]),
             ms(v["naive_maxprob_auroc_predict_correct"]), ms(v["reliability_brier"])]
            for m, v in b["estimators"].items()]
    L.append(table(["modality", "health AUROC (detect degradation)", "reliability AUROC (predict correctness)",
                    "max-softmax AUROC (baseline)", "reliability Brier"], rows))

    # ---- 5. latent
    L.append("\n### E. Latent state estimation (seed 0)\n")
    rows = []
    for name in ["clean", "missing:vision", "missing:vision+audio", "missing:audio+vibration", "random_mixed"]:
        lat = b["scenarios"][name]["sensefusion_detail"]["latent"]
        for v, x in lat.items():
            st = x["status"]
            rows.append([f"`{name}`", v, f"{x['mae']:.3f}", f"{x['interval_coverage']:.2f}", f"{x['mean_half_width']:.3f}",
                         " / ".join(f"{st[s]:.0%}" for s in ["OBSERVED", "INFERRED", "UNAVAILABLE"])])
    L.append(table(["scenario", "variable", "MAE", "90% interval coverage", "half-width",
                    "OBSERVED / INFERRED / UNAVAILABLE"], rows))

    # ---- 6. selection + encoders
    L.append("\n### F. Fusion model selection (validation NLL after temperature scaling; lower is better)\n")
    rows = []
    for s, v in b["selection"].items():
        c = v["candidates"]
        rows.append([s, *(f"{c[k]['val_nll_ts']:.4f}" for k in ["early_masked", "gated_poe", "gated_moe_joint"]),
                     f"`{v['selected']}`", f"{v['temperature']:.3f}", f"{v['abstention_tau']:.3f}"])
    L.append(table(["seed", "E early+masks", "G gated PoE", "H gated MoE", "selected", "T", "τ"], rows))
    if b.get("encoders"):
        L.append("\n### G. Independent modality encoders (clean val split, 7 classes)\n")
        rows = []
        for s, mods in b["encoders"].items():
            for m, r in mods.items():
                rows.append([s, m, f"{r['accuracy']:.3f}", f"{r['macro_f1']:.3f}", f"{r['ece']:.3f}",
                             ", ".join(f"{x:.2f}" for x in r["latent_r2"])])
        L.append(table(["seed", "modality", "acc", "macro-F1", "ECE",
                        "latent R² (wear, imbalance, lubrication, thermal, load)"], rows))

    # ---- 7. recovery
    for fname, title in [("recovery_benchmark.json", "H. Recovery (in-distribution faults)"),
                         ("recovery_benchmark_ood.json",
                          "H2. Recovery (pre-registered OUT-OF-DISTRIBUTION faults, never seen in training)")]:
        rp = RES / fname
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        L.append(f"\n### {title}: validated reintegration vs blind trust (seed {r['seed']}, {r['runs']} paired runs)\n")
        rows = [[x["scenario"], x["policy"], ms(x["accuracy_after"]), ms(x["confident_error_rate"]),
                 ms(x["false_alarm_rate"]), ms(x["time_to_full_trust_s"], 1)] for x in r["rows"]]
        L.append(table(["sensor returns…", "policy", "accuracy after", "confident-error rate", "false-alarm rate",
                        "time to full trust (s)"], rows))
        L.append(f"\n{r['description']}")

    # ---- 8. runtime
    clean = b["scenarios"]["clean"]["methods"]["sensefusion"]
    L.append(f"\n### I. Runtime\n\nBatch fusion + calibration + conformal + latent status: "
             f"{ms(clean['fusion_ms_per_sample'], 3)} ms per sample (CPU, batched). "
             "Live single-sample tick latency is reported in the analysis section.")

    auto = "\n".join(L)
    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else f"# Benchmark Report\n\n{BEGIN}\n{END}\n"
    if BEGIN not in text:
        text += f"\n{BEGIN}\n{END}\n"
    pre, rest = text.split(BEGIN, 1)
    post = rest.split(END, 1)[1]
    REPORT.write_text(f"{pre}{BEGIN}\n{auto}\n{END}{post}", encoding="utf-8")
    print("updated", REPORT)


if __name__ == "__main__":
    sys.exit(main())
