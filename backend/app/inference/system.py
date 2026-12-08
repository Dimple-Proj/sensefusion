"""SenseFusionSystem: the trained end-to-end pipeline for one seed.

Fitting order (each component uses its own split - no component is calibrated on
data it was fit on):

  encoder_train   modality encoders (scripts/train_encoders.py)
  fusion_train    health + reliability GBMs, fusion networks          (degraded x2)
  val             isotonic calibration of reliability, early stopping,
                  fusion model selection, temperature, abstention tau  (degraded x2)
  calib           Mondrian conformal sets, latent interval calibration (degraded x2)
  test            evaluation only (scripts/run_benchmark.py)
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import torch

from app.core.config import ARTIFACTS_DIR, LATENT_VARS, MODALITIES, RESULTS_DIR
from app.encoders.cache import clean_batch, split_df
from app.encoders.models import ModalityEnsemble
from app.encoders.processing import ProcessedBatch
from app.evaluation.data import degraded_batches, nominal_mask
from app.fusion.methods import (
    EarlyFusion,
    GatedFusion,
    NaiveImputeFusion,
    reliability_poe,
    stack_inputs,
    static_poe,
    torch_fusion_predict,
    train_torch_fusion,
)
from app.inference.latent import LatentCalibrator, fuse_latent, latent_status
from app.reliability.estimator import ModalityReliabilityModel, Readout, make_readout
from app.reliability.quality import N_QUALITY, OODScorer
from app.simulation.dataset import latents
from app.uncertainty.calibration import AbstentionPolicy, MondrianConformal, TemperatureScaler
from app.uncertainty.metrics import log_softmax, nll, softmax

CANDIDATES = ["early_masked", "gated_poe", "gated_moe_joint"]


class SenseFusionSystem:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.encoders: dict[str, ModalityEnsemble] = {}
        self.ood: dict[str, OODScorer] = {}
        self.rel: dict[str, ModalityReliabilityModel] = {}
        self.fusion: dict = {}
        self.selected = None
        self.selection_report = {}
        self.r2: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ loading
    def load_encoders(self):
        b = torch.load(ARTIFACTS_DIR / f"seed_{self.seed}" / "encoders.pt", weights_only=False)
        rep = json.loads((RESULTS_DIR / f"encoders_seed{self.seed}.json").read_text())
        for m in MODALITIES:
            self.encoders[m] = ModalityEnsemble.from_state(b[m]["ensemble"])
            o = OODScorer()
            o.__dict__.update(b[m]["ood"])
            self.ood[m] = o
            self.r2[m] = rep[m]["latent_r2"]
        return self

    # ------------------------------------------------------------------ readouts
    def readouts(self, batches: dict[str, ProcessedBatch], apply_rel: bool = True) -> list[Readout]:
        rs = [make_readout(self.encoders[m], self.ood[m], batches[m]) for m in MODALITIES]
        if apply_rel and self.rel:
            for m, r in zip(MODALITIES, rs):
                self.rel[m].apply(r)
        return rs

    # ------------------------------------------------------------------ fitting
    def fit(self, log=print):
        t0 = time.time()
        log("building degraded fusion_train / val / calib sets ...")
        df_tr, b_tr, plan_tr = degraded_batches("fusion_train", 2, 1000)
        df_va, b_va, plan_va = degraded_batches("val", 2, 2000)
        df_ca, b_ca, plan_ca = degraded_batches("calib", 2, 3000)
        y_tr, y_va, y_ca = (d.label.to_numpy() for d in (df_tr, df_va, df_ca))
        log(f"  done ({time.time() - t0:.0f}s)")

        r_tr = self.readouts(b_tr, apply_rel=False)
        r_va = self.readouts(b_va, apply_rel=False)
        r_ca = self.readouts(b_ca, apply_rel=False)
        groups_tr = df_tr.sample_id.to_numpy()      # degraded copies of a sample share a fold
        for i, m in enumerate(MODALITIES):
            self.rel[m] = ModalityReliabilityModel(m, self.seed).fit(
                r_tr[i], nominal_mask(plan_tr[m]), y_tr, r_va[i], nominal_mask(plan_va[m]), y_va,
                groups=groups_tr)
            self.rel[m].apply(r_ca[i])
        log(f"  reliability models fitted ({time.time() - t0:.0f}s)")

        d_tr = stack_inputs(r_tr)
        self.q_stats = d_tr["q_stats"]
        d_va = stack_inputs(r_va, self.q_stats)
        d_ca = stack_inputs(r_ca, self.q_stats)

        # baseline C trains on clean, complete fusion_train readouts
        clean_tr = {m: clean_batch("fusion_train", m) for m in MODALITIES}
        clean_va = {m: clean_batch("val", m) for m in MODALITIES}
        dc_tr = stack_inputs(self.readouts(clean_tr), self.q_stats)
        rc_va = self.readouts(clean_va)
        dc_va = stack_inputs(rc_va, self.q_stats)
        # distribution-shift threshold for recovery validation: 97.5th pct of clean OOD scores
        self.ood_threshold = {m: float(np.quantile(r.quality[:, -1], 0.975)) for m, r in zip(MODALITIES, rc_va)}
        self.fusion["naive_impute"] = NaiveImputeFusion(self.seed).fit(
            dc_tr, split_df("fusion_train").label.to_numpy(), dc_va, split_df("val").label.to_numpy(), log=log)

        self.fusion["early_masked"] = train_torch_fusion(
            EarlyFusion(N_QUALITY), d_tr, y_tr, d_va, y_va, seed=self.seed, log=log, name="early_masked")
        self.fusion["gated_poe"] = train_torch_fusion(
            GatedFusion(N_QUALITY), d_tr, y_tr, d_va, y_va, seed=self.seed, log=log, name="gated_poe")
        self.fusion["gated_moe_joint"] = train_torch_fusion(
            GatedFusion(N_QUALITY, joint=True), d_tr, y_tr, d_va, y_va, seed=self.seed, log=log,
            name="gated_moe_joint")

        # ---- model selection on val (NLL after temperature scaling, accuracy tiebreak)
        sel = {}
        for c in CANDIDATES:
            z = self.raw_logits(c, d_va)
            ts = TemperatureScaler().fit(z, y_va)
            p = ts(z)
            sel[c] = {"val_nll_raw": nll(softmax(z), y_va), "val_nll_ts": nll(p, y_va),
                      "val_acc": float((p.argmax(1) == y_va).mean()), "T": ts.T}
        for c in ["static_poe", "reliability_poe", "naive_impute"]:
            p = softmax(self.raw_logits(c, d_va))
            sel[c] = {"val_nll_raw": nll(p, y_va), "val_acc": float((p.argmax(1) == y_va).mean())}
        self.selected = min(CANDIDATES, key=lambda c: sel[c]["val_nll_ts"])
        self.selection_report = sel
        log(f"  selection: {json.dumps({k: round(v.get('val_nll_ts', v['val_nll_raw']), 4) for k, v in sel.items()})}"
            f" -> {self.selected}")

        # ---- calibration + conformal + abstention for the selected method
        self.temp = TemperatureScaler().fit(self.raw_logits(self.selected, d_va), y_va)
        p_ca = self.temp(self.raw_logits(self.selected, d_ca))
        g_ca = d_ca["present"].sum(1).astype(int)
        self.conformal = MondrianConformal(0.10).fit(p_ca, y_ca, g_ca)
        p_va = self.temp(self.raw_logits(self.selected, d_va))
        g_va = d_va["present"].sum(1).astype(int)
        self.policy = AbstentionPolicy(0.05).fit(p_va, y_va, self.conformal.sets(p_va, g_va), g_va)
        log(f"  T={self.temp.T:.3f} conformal qhat={self.conformal.qhat} tau={self.policy.tau:.3f}")

        # ---- latent-state interval calibration
        mu, var = fuse_latent(r_ca)
        self.latent_cal = LatentCalibrator(0.10).fit(mu, var, latents(df_ca))
        log(f"  latent conformal multipliers={np.round(self.latent_cal.q, 3).tolist()}")
        log(f"system fitted in {time.time() - t0:.0f}s")
        return self

    # ------------------------------------------------------------------ prediction
    def raw_logits(self, method: str, d) -> np.ndarray:
        if method == "static_poe":
            return static_poe(d)
        if method == "reliability_poe":
            return reliability_poe(d)
        if method == "naive_impute":
            # baseline C deliberately keeps its failure mode: it believes absent sensors are present
            return self.fusion["naive_impute"].predict(d)
        z, _ = torch_fusion_predict(self.fusion[method], d)
        # Structural guarantee for every SenseFusion candidate: no evidence => exactly uniform.
        # A learned network (e.g. early fusion) only approximates this from the 2 % all-dropped
        # training rows; an approximation would be fabricated evidence.
        z[d["present"].sum(1) == 0] = 0.0
        return z

    def contributions(self, d) -> np.ndarray:
        """Normalised gate weights (N, M) for gated methods; leave-one-out influence otherwise."""
        if self.selected.startswith("gated"):
            _, g = torch_fusion_predict(self.fusion[self.selected], d)
            s = g.sum(1, keepdims=True)
            return np.where(s > 0, g / np.maximum(s, 1e-9), 0.0)
        return self.loo_influence(d)

    def loo_influence(self, d) -> np.ndarray:
        p = self.temp(self.raw_logits(self.selected, d))
        infl = np.zeros(d["present"].shape)
        for j in range(len(MODALITIES)):
            d2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            d2["present"][:, j] = 0
            d2["logp"][:, j] = -np.log(p.shape[1])
            d2["emb"][:, j] = 0
            d2["q"][:, j] = 0
            d2["scal"][:, j] = 0
            pj = self.temp(self.raw_logits(self.selected, d2))
            infl[:, j] = (p * (np.log(p + 1e-12) - np.log(pj + 1e-12))).sum(1) * d["present"][:, j]
        s = infl.sum(1, keepdims=True)
        return np.where(s > 0, infl / np.maximum(s, 1e-12), 0.0)

    def predict(self, rs: list[Readout], with_status: bool = True, probs_only: bool = False) -> dict:
        """``probs_only`` skips contributions / influence / latent (used by the runtime for
        its leave-one-sensor-out posteriors, where only the probabilities are needed)."""
        d = stack_inputs(rs, self.q_stats)
        p = self.temp(self.raw_logits(self.selected, d))
        if probs_only:
            return {"probs": p}
        n_present = d["present"].sum(1).astype(int)
        sets = self.conformal.sets(p, n_present)
        decision = self.policy.decide(p, sets, n_present)
        mu, var = fuse_latent(rs)
        hw = self.latent_cal.half_width(var)
        influence = self.loo_influence(d)
        contrib = influence if not self.selected.startswith("gated") else self.contributions(d)
        out = {"probs": p, "sets": sets, "decision": decision, "n_present": n_present,
               "contrib": contrib, "influence": influence,
               "latent_mu": mu, "latent_hw": hw, "d": d}
        if with_status:
            out["latent_status"], out["latent_support"] = latent_status(rs, hw, self.r2)
        return out

    # ------------------------------------------------------------------ persistence
    def save(self):
        path = ARTIFACTS_DIR / f"seed_{self.seed}" / "system.joblib"
        enc, self.encoders = self.encoders, {}
        joblib.dump(self, path)
        self.encoders = enc
        return path

    @staticmethod
    def load(seed: int = 0) -> "SenseFusionSystem":
        s = joblib.load(ARTIFACTS_DIR / f"seed_{seed}" / "system.joblib")
        s.encoders = {}
        b = torch.load(ARTIFACTS_DIR / f"seed_{seed}" / "encoders.pt", weights_only=False)
        for m in MODALITIES:
            s.encoders[m] = ModalityEnsemble.from_state(b[m]["ensemble"])
        return s
