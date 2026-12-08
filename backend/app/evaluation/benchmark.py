"""Benchmark: every method x every failure scenario on the held-out test split."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import roc_auc_score

from app.core.config import LATENT_VARS, MODALITIES
from app.evaluation.data import degraded_batches, nominal_mask, scenario_plan
from app.evaluation.scenarios import build_scenarios
from app.fusion.methods import stack_inputs
from app.inference.system import CANDIDATES, SenseFusionSystem
from app.simulation.dataset import latents
from app.uncertainty.metrics import bootstrap_ci, classification_report, reliability_diagram, risk_coverage, softmax

METHOD_LABELS = {
    "single:vision": "A  Single-modality (vision)",
    "single:audio": "A  Single-modality (audio)",
    "single:vibration": "A  Single-modality (vibration)",
    "static_poe": "B  Static fusion (fixed-weight PoE)",
    "naive_impute": "C  Naive imputation + early fusion",
    "reliability_poe": "D  Reliability-weighted fusion",
    "early_masked": "E  Early fusion + masks + modality dropout",
    "gated_poe": "G  Reliability-gated PoE (learned)",
    "gated_moe_joint": "H  Gated MoE + joint head (learned)",
    "sensefusion": "SenseFusion (selected + calibrated + conformal + abstention)",
}


def scenario_batches(name: str, spec: dict):
    if spec["faults"] is None:
        return degraded_batches("test", 1, 9000, tag="rand")
    tag = "sc_" + name.replace(":", "_").replace("+", "-").replace("@", "_")
    return degraded_batches("test", 1, 7000, plan_fn=lambda n: scenario_plan(n, spec["faults"]), tag=tag)


def evaluate_seed(seed: int, scenarios: dict | None = None, log=print) -> dict:
    sysm = SenseFusionSystem.load(seed)
    scenarios = scenarios or build_scenarios()
    results = {}
    for name, spec in scenarios.items():
        t0 = time.time()
        df, batches, plan = scenario_batches(name, spec)
        y = df.label.to_numpy()
        Z = latents(df)
        rs = sysm.readouts(batches)
        d = stack_inputs(rs, sysm.q_stats)
        res = {"group": spec["group"], "severity": spec.get("severity"), "methods": {}}
        for i, m in enumerate(MODALITIES):
            pres = rs[i].present
            if pres.mean() < 0.5:
                res["methods"][f"single:{m}"] = None      # sensor unavailable: not applicable
                continue
            res["methods"][f"single:{m}"] = classification_report(rs[i].probs, y)
        for meth in ["static_poe", "naive_impute", "reliability_poe"] + CANDIDATES:
            p = softmax(sysm.raw_logits(meth, d))
            res["methods"][meth] = classification_report(p, y)
        t1 = time.time()
        out = sysm.predict(rs, with_status=True)
        infer_ms = (time.time() - t1) / len(y) * 1000
        p = out["probs"]
        accept = out["decision"] == "CONFIDENT"
        rep = classification_report(p, y, accept=accept)
        sets = out["sets"]
        rep["conformal_coverage"] = float(sets[np.arange(len(y)), y].mean())
        rep["conformal_mean_set_size"] = float(sets.sum(1).mean())
        rep["decisions"] = {k: float((out["decision"] == k).mean())
                            for k in ["CONFIDENT", "AMBIGUOUS", "INSUFFICIENT_EVIDENCE", "NO_EVIDENCE"]}
        rep["fusion_ms_per_sample"] = infer_ms
        mu, hw = out["latent_mu"], out["latent_hw"]
        st = out["latent_status"]
        lat = {}
        for l, v in enumerate(LATENT_VARS):
            inside = np.abs(Z[:, l] - mu[:, l]) <= hw[:, l]
            lat[v] = {"mae": float(np.abs(Z[:, l] - mu[:, l]).mean()),
                      "interval_coverage": float(inside.mean()),
                      "mean_half_width": float(hw[:, l].mean()),
                      "status": {s: float((st[:, l] == s).mean()) for s in ["OBSERVED", "INFERRED", "UNAVAILABLE"]},
                      "mae_by_status": {s: (float(np.abs(Z[st[:, l] == s, l] - mu[st[:, l] == s, l]).mean())
                                            if (st[:, l] == s).any() else None)
                                        for s in ["OBSERVED", "INFERRED", "UNAVAILABLE"]}}
        rep["latent"] = lat
        rep["latent_mae_mean"] = float(np.mean([lat[v]["mae"] for v in LATENT_VARS]))
        rep["mean_contribution"] = {m: float(out["contrib"][:, i].mean()) for i, m in enumerate(MODALITIES)}
        rep["mean_health"] = {m: float(rs[i].health[rs[i].present].mean()) if rs[i].present.any() else None
                              for i, m in enumerate(MODALITIES)}
        rep["mean_reliability"] = {m: float(rs[i].reliability[rs[i].present].mean()) if rs[i].present.any()
                                   else None for i, m in enumerate(MODALITIES)}
        if seed == 0 or name in ("clean", "random_mixed"):
            rep["reliability_diagram"] = reliability_diagram(p, y)
            rep["risk_coverage"] = risk_coverage(p, y)[1]
            rep["reliability_diagram_uncalibrated_static"] = reliability_diagram(
                softmax(sysm.raw_logits("static_poe", d)), y)
        if seed == 0:
            pred = p.argmax(1)
            pred_b = softmax(sysm.raw_logits("static_poe", d)).argmax(1)
            rep["accuracy_ci95"] = bootstrap_ci(lambda idx: float((pred[idx] == y[idx]).mean()), len(y))
            rep["acc_gain_vs_static_ci95"] = bootstrap_ci(
                lambda idx: float((pred[idx] == y[idx]).mean() - (pred_b[idx] == y[idx]).mean()), len(y))
        res["methods"]["sensefusion"] = rep
        # sensor health / reliability estimator quality (random_mixed has both nominal & degraded)
        if name == "random_mixed":
            est = {}
            for i, m in enumerate(MODALITIES):
                pr = rs[i].present
                nom = nominal_mask(plan[m])[pr]
                corr = (rs[i].probs.argmax(1) == y)[pr]
                est[m] = {
                    "health_auroc_detect_degradation": float(roc_auc_score(~nom, -rs[i].health[pr])),
                    "reliability_auroc_predict_correct": float(roc_auc_score(corr, rs[i].reliability[pr])),
                    "reliability_brier": float(np.mean((rs[i].reliability[pr] - corr) ** 2)),
                    "naive_maxprob_auroc_predict_correct": float(roc_auc_score(corr, rs[i].probs.max(1)[pr])),
                }
            res["estimators"] = est
        results[name] = res
        sf = res["methods"]["sensefusion"]
        log(f"[seed {seed}] {name:42s} SF acc={sf['accuracy']:.3f} cov={sf['coverage']:.2f} "
            f"selrisk={sf['selective_risk'] if sf['selective_risk'] is None else round(sf['selective_risk'], 3)} | "
            f"static={res['methods']['static_poe']['accuracy']:.3f} naive={res['methods']['naive_impute']['accuracy']:.3f} "
            f"relw={res['methods']['reliability_poe']['accuracy']:.3f} ({time.time() - t0:.0f}s)")
    return results
