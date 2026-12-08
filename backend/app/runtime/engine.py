"""Live streaming runtime: evolving machine, fault injection, inference, recovery.

One ``tick`` = 0.5 s of simulated time. Per tick:
  latent state evolves -> raw sensor readings generated -> active faults applied ->
  lifecycle re-zeroing correction -> features + quality -> encoders -> health/reliability ->
  trust-weighted SenseFusion -> conformal set + decision -> temporal context
  (HMM class belief, Kalman latent filter) -> lifecycle checks -> events -> frame.

The simulator's ground truth is attached to the frame under ``evaluation_oracle`` for
display/scoring only; it never enters any model input.
"""
from __future__ import annotations

import collections
import copy
import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

from app.core.config import CLASSES, LATENT_VARS, MODALITIES, N_CLASSES, rng_for
from app.encoders.processing import ProcessedBatch, process_observation
from app.inference.latent import HEALTH_OK, MAX_HALF_WIDTH, R2_DIRECT
from app.inference.system import SenseFusionSystem
from app.recovery.lifecycle import LifecycleManager
from app.reliability.estimator import Readout
from app.sensors.degradation import FAULT_TYPES, MAX_DELAY_S, FaultSpec, apply_faults
from app.simulation.generators import GENERATORS
from app.simulation.latent import MachineState, active_faults, label_from_state, sample_state

DT = 0.5
STICKY = 0.97            # HMM self-transition probability per tick
LATENT_Q = 0.0015        # Kalman process noise per tick (variance units)


# --------------------------------------------------------------------------- helpers
def mask_readout(r: Readout) -> Readout:
    """Return a copy of a readout that looks exactly like an absent sensor."""
    r2 = copy.copy(r)
    r2.present = np.zeros_like(r.present)
    r2.probs = np.full_like(r.probs, 1.0 / N_CLASSES)
    r2.member_probs = np.full_like(r.member_probs, 1.0 / N_CLASSES)
    r2.entropy = np.full_like(r.entropy, np.log(N_CLASSES))
    r2.epistemic = np.zeros_like(r.epistemic)
    r2.emb = np.zeros_like(r.emb)
    r2.quality = np.zeros_like(r.quality)
    r2.health = np.zeros_like(r.health)
    r2.reliability = np.zeros_like(r.reliability)
    return r2


def _u8(a, lo, hi):
    a = np.nan_to_num((a - lo) / (hi - lo), nan=-1)
    out = np.clip(a * 255, 0, 255).astype(int)
    out[a < 0] = -1                                     # -1 => missing pixel/sample
    return out.tolist()


@dataclass
class ActiveFault:
    id: str
    modality: str
    type: str
    severity: float
    ramp_s: float = 0.0
    duration_s: float | None = None
    start_tick: int = 0
    frozen: np.ndarray | None = field(default=None, repr=False)

    def effective_severity(self, tick: int) -> float:
        if self.ramp_s <= 0:
            return self.severity
        el = (tick - self.start_tick) * DT
        return float(self.severity * min(1.0, el / self.ramp_s))

    def to_dict(self, tick: int):
        return {"id": self.id, "modality": self.modality, "type": self.type, "severity": self.severity,
                "effective_severity": round(self.effective_severity(tick), 3), "ramp_s": self.ramp_s,
                "duration_s": self.duration_s, "start_tick": self.start_tick,
                "age_s": (tick - self.start_tick) * DT}


class MachineProcess:
    """Smoothly evolving latent machine state."""

    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.state = sample_state(self.rng, 0)
        self.target = copy.deepcopy(self.state)
        self.mode = "auto"
        self.condition = "normal"
        self.next_switch = 60
        self.tau_s = 4.0

    def set_condition(self, cls_name: str):
        if cls_name == "auto":
            self.mode = "auto"
            return
        self.mode = "manual"
        self.condition = cls_name
        t = sample_state(self.rng, CLASSES.index(cls_name))
        for k in ("rpm", "ambient_c", "background_noise"):
            setattr(t, k, getattr(self.state, k))
        self.target = t

    def step(self, tick: int):
        if self.mode == "auto" and tick >= self.next_switch:
            self.condition = CLASSES[int(self.rng.integers(N_CLASSES))]
            t = sample_state(self.rng, CLASSES.index(self.condition))
            for k in ("rpm", "ambient_c", "background_noise"):
                setattr(t, k, getattr(self.state, k))
            self.target = t
            self.next_switch = tick + int(self.rng.integers(50, 90))
        a = 1 - np.exp(-DT / self.tau_s)
        for v in LATENT_VARS:
            cur, tgt = getattr(self.state, v), getattr(self.target, v)
            nv = cur + a * (tgt - cur) + self.rng.normal(0, 0.004)
            setattr(self.state, v, float(np.clip(nv, 0, 1)))
        self.state.rpm = float(np.clip(self.state.rpm + self.rng.normal(0, 3), 1300, 1700))
        self.state.ambient_c = float(np.clip(self.state.ambient_c + self.rng.normal(0, 0.02), 18, 32))
        self.state.background_noise = float(np.clip(self.state.background_noise + self.rng.normal(0, 0.001), 0.02, 0.1))


# --------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, system: SenseFusionSystem, store=None, validated_recovery: bool = True, seed: int = 7):
        self.sys = system
        self.store = store
        self.seed = seed
        self.lock = threading.RLock()
        self.reset(validated_recovery)

    def reset(self, validated_recovery: bool = True):
        with self.lock:
            self.tick = 0
            self.proc = MachineProcess(self.seed)
            # a neighbouring machine whose signals a cross-wired ("crossed") channel carries
            self.neighbour = MachineProcess(self.seed + 1000)
            self.neighbour.set_condition("bearing_wear")
            self.history = {m: collections.deque(maxlen=int(MAX_DELAY_S / DT) + 4) for m in MODALITIES}
            self.faults: dict[str, ActiveFault] = {}
            ood_thr = getattr(self.sys, "ood_threshold", {m: 1.5 for m in MODALITIES})
            self.life = LifecycleManager(ood_thr, validated=validated_recovery)
            self.belief = np.full(N_CLASSES, 1.0 / N_CLASSES)
            self.kf_mu = np.full(len(LATENT_VARS), 0.25)
            self.kf_var = np.full(len(LATENT_VARS), 0.09)
            self.last_frame = None
            self.running = True
            self.speed = 1.0
            self.last_decision = None
            self.score = collections.deque(maxlen=400)
            self.pending_events = []

    # ------------------------------------------------------------------ control
    def add_fault(self, modality, type, severity=0.7, ramp_s=0.0, duration_s=None) -> dict:
        if modality not in MODALITIES or type not in FAULT_TYPES:
            raise ValueError("bad modality or fault type")
        with self.lock:
            f = ActiveFault(uuid.uuid4().hex[:8], modality, type, float(severity), float(ramp_s or 0),
                            duration_s, self.tick)
            if type == "stuck" and self.history[modality]:
                f.frozen = self.history[modality][-1].copy()
            self.faults[f.id] = f
            self._event("fault_injected", modality, f"{type} injected on {modality} (severity {severity:.2f}"
                        + (f", ramp {ramp_s:.0f}s" if ramp_s else "") + ")", f.to_dict(self.tick))
            if self.store:
                self.store.add_fault(f.to_dict(self.tick), self.tick)
            return f.to_dict(self.tick)

    def remove_fault(self, fid: str) -> bool:
        with self.lock:
            f = self.faults.pop(fid, None)
            if f is None:
                return False
            self._event("fault_removed", f.modality, f"{f.type} removed from {f.modality}", {"id": fid})
            if self.store:
                self.store.end_fault(fid, self.tick)
            return True

    def restore(self, modality: str):
        with self.lock:
            for fid in [k for k, f in self.faults.items() if f.modality == modality]:
                self.remove_fault(fid)

    def recalibrate(self, modality: str):
        with self.lock:
            ev = []
            self.life.force_revalidation(self.tick, modality, ev, keep_trust=0.5)
            self._event("manual_revalidation", modality, f"operator requested re-validation of {modality}")

    def _event(self, kind, modality, msg, data=None):
        self.pending_events.append({"tick": self.tick, "kind": kind, "modality": modality, "message": msg,
                                    "data": data or {}})
        if self.store:
            self.store.add_event(self.tick, kind, modality, msg, data)

    # ------------------------------------------------------------------ one tick
    def step(self) -> dict:
        with self.lock:
            t_start = time.perf_counter()
            self.tick += 1
            tick = self.tick
            self.proc.step(tick)
            self.neighbour.step(tick)
            st = self.proc.state
            # expire timed faults
            for fid, f in list(self.faults.items()):
                if f.duration_s is not None and (tick - f.start_tick) * DT >= f.duration_s:
                    self.remove_fault(fid)

            raws, obs, batches, offsets, viz = {}, {}, {}, {}, {}
            for i, m in enumerate(MODALITIES):
                raw = GENERATORS[m](st, rng_for(self.seed, tick, i))
                self.history[m].append(raw)
                raws[m] = raw
                specs, stale = [], None
                for f in self.faults.values():
                    if f.modality != m:
                        continue
                    sev = f.effective_severity(tick)
                    if f.type == "delay":
                        k = int(round(MAX_DELAY_S * (0.15 + 0.85 * sev) / DT))
                        h = self.history[m]
                        stale = h[max(0, len(h) - 1 - k)]
                    if f.type == "stuck" and m == "vision" and f.frozen is not None:
                        stale = f.frozen
                    if f.type == "crossed":
                        stale = GENERATORS[m](self.neighbour.state, rng_for(self.seed, tick, i, 55))
                    specs.append(FaultSpec(f.type, sev))
                o = apply_faults(m, raw, specs, rng_for(self.seed, tick, i, 77),
                                 stale_fn=(lambda s=stale: s) if stale is not None else None)
                if any(f.type == "delay" for f in specs):
                    k_s = [MAX_DELAY_S * (0.15 + 0.85 * s.severity) for s in specs if s.type == "delay"][0]
                    o.staleness_s = round(k_s / DT) * DT
                if o.data is not None:
                    o.data = o.data + np.float32(self.life.correction_for(m))   # operational re-zeroing
                    offsets[m] = self._signed_offset(m, o.data)
                obs[m] = o
                inp, summ, q = process_observation(o)
                present = inp is not None
                batches[m] = ProcessedBatch(np.array([present]),
                                            (inp if present else self._zeros_like_input(m))[None].astype(np.float32),
                                            (summ if present else np.zeros(self._summary_dim(m), np.float32))[None],
                                            q[None])
                viz[m] = self._viz(m, o.data, inp, summ)

            rs = self.sys.readouts(batches)
            # availability transitions first, so a reconnecting sensor enters fusion on this
            # very tick with its policy trust (validated: 0, blind: 1)
            ev = []
            for j, m in enumerate(MODALITIES):
                self.life.presence(tick, m, bool(rs[j].present[0]), ev)
            trust = self.life.trust()
            # full prediction and leave-one-out variants (for agreement checks + influence)
            full = self.sys.predict(rs, with_status=False)
            without = {}
            for j, m in enumerate(MODALITIES):
                rr = [mask_readout(r) if k == j else r for k, r in enumerate(rs)]
                without[m] = self.sys.predict(rr, with_status=False, probs_only=True)
            # trust-weighted reintegration: log p = t log p_with + (1 - t) log p_without
            logp = np.log(full["probs"][0] + 1e-12)
            for j, m in enumerate(MODALITIES):
                if rs[j].present[0] and trust[m] < 1.0:
                    lw = np.log(without[m]["probs"][0] + 1e-12)
                    logp = trust[m] * logp + (1 - trust[m]) * lw
            p = np.exp(logp - logp.max())
            p /= p.sum()
            eff_present = np.array([rs[j].present[0] and trust[m] > 0.05 for j, m in enumerate(MODALITIES)])
            n_eff = int(eff_present.sum())
            sets = self.sys.conformal.sets(p[None], np.array([max(n_eff, 0)]))[0]
            decision = self.sys.policy.decide(p[None], sets[None], np.array([n_eff]))[0]

            # temporal context: sticky-HMM belief (context only; decision uses calibrated frame output)
            A = STICKY * np.eye(N_CLASSES) + (1 - STICKY) / (N_CLASSES - 1) * (1 - np.eye(N_CLASSES))
            prior = A.T @ self.belief
            post = prior * (p if n_eff > 0 else np.ones(N_CLASSES))
            self.belief = post / post.sum()

            # latent Kalman filter with health*trust weighted measurements
            self.kf_var = self.kf_var + LATENT_Q
            prec = np.zeros(len(LATENT_VARS))
            num = np.zeros(len(LATENT_VARS))
            direct = {m: np.array(self.sys.r2[m]) >= R2_DIRECT for m in MODALITIES}
            meas_src = []
            for j, m in enumerate(MODALITIES):
                r = rs[j]
                if not r.present[0]:
                    continue
                w = r.health[0] * trust[m] / np.maximum(r.reg_var[0], 1e-4)
                prec += w
                num += w * r.reg_mu[0]
            kf_prior_mu, kf_prior_var = self.kf_mu.copy(), self.kf_var.copy()
            upd = prec > 1e-6
            meas_mu = np.where(upd, num / np.maximum(prec, 1e-9), 0)
            meas_var = np.where(upd, 1 / np.maximum(prec, 1e-9), np.inf)
            K = np.where(upd, self.kf_var / (self.kf_var + meas_var), 0)
            self.kf_mu = np.clip(self.kf_mu + K * (meas_mu - self.kf_mu), 0, 1)
            self.kf_var = (1 - K) * self.kf_var
            # mean-revert toward the population prior when unobserved (bounded uncertainty)
            self.kf_var = np.minimum(self.kf_var, 0.09)
            hw = self.sys.latent_cal.q * np.sqrt(self.kf_var)

            lat_out = []
            for l, v in enumerate(LATENT_VARS):
                sup = [m for j, m in enumerate(MODALITIES) if rs[j].present[0] and rs[j].health[0] >= HEALTH_OK
                       and trust[m] >= 0.5 and direct[m][l]]
                indirect = [m for j, m in enumerate(MODALITIES) if rs[j].present[0] and m not in sup
                            and rs[j].health[0] >= HEALTH_OK * 0.5]
                if sup:
                    status, basis = "OBSERVED", "direct sensor evidence"
                elif hw[l] <= MAX_HALF_WIDTH:
                    status = "INFERRED"
                    basis = ("cross-modal evidence (" + ", ".join(indirect) + ")") if indirect and meas_var[l] < 0.05 \
                        else "temporal context (last estimates)"
                else:
                    status, basis = "UNAVAILABLE", "insufficient evidence"
                lat_out.append({"name": v, "estimate": round(float(self.kf_mu[l]), 3),
                                "interval": [round(float(max(0, self.kf_mu[l] - hw[l])), 3),
                                             round(float(min(1, self.kf_mu[l] + hw[l])), 3)],
                                "half_width": round(float(hw[l]), 3), "status": status, "basis": basis,
                                "supporting": sup})

            # lifecycle updates (quality / reference / agreement checks)
            for j, m in enumerate(MODALITIES):
                r = rs[j]
                pres = bool(r.present[0])
                p_mod = r.probs[0] if pres else None
                others_n = sum(rs[k].present[0] for k in range(3) if k != j)
                p_oth = without[m]["probs"][0] if others_n > 0 else self.belief
                self.life.update(tick, m, pres, float(r.health[0]), float(r.quality[0, -1]),
                                 offsets.get(m, 0.0), p_mod, p_oth,
                                 r.reg_mu[0] if pres else None, r.reg_var[0] if pres else None,
                                 kf_prior_mu, kf_prior_var, direct[m], offsets.get(m, 0.0), ev)
            for kind, m, msg in ev:
                self._event(kind, m, msg)
            for rec in self.life.records:
                if not rec.get("_stored"):
                    rec["_stored"] = True
                    if self.store:
                        self.store.add_recovery({k: v for k, v in rec.items() if k != "_stored"})

            pred = int(p.argmax())
            truth = label_from_state(st)
            if decision != self.last_decision:
                if decision in ("INSUFFICIENT_EVIDENCE", "NO_EVIDENCE"):
                    self._event("abstention", None, f"system abstains: {decision.replace('_', ' ').lower()}")
                elif decision == "CONFIDENT" and pred != 0:
                    self._event("alert", None, f"fault detected: {CLASSES[pred]} (p={p[pred]:.2f})")
                self.last_decision = decision
            self.score.append({"tick": tick, "pred": pred, "truth": truth, "decision": decision})
            contrib = full["contrib"][0] * np.array([trust[m] for m in MODALITIES])
            contrib = contrib / contrib.sum() if contrib.sum() > 0 else contrib
            frame = {
                "tick": tick, "sim_time_s": tick * DT, "latency_ms": None,
                "sensors": {m: {
                    "present": bool(rs[j].present[0]),
                    "lifecycle": self.life.s[m].to_dict(),
                    "health": round(float(rs[j].health[0]), 3),
                    "reliability": round(float(rs[j].reliability[0]), 3),
                    "contribution": round(float(contrib[j]), 3),
                    "influence": round(float(full["influence"][0, j]), 3),
                    "trust": round(trust[m], 3),
                    "staleness_s": float(obs[m].staleness_s),
                    "quality": {k: round(float(x), 4) for k, x in
                                zip(__import__("app.reliability.quality", fromlist=["QUALITY_NAMES"]).QUALITY_NAMES,
                                    rs[j].quality[0])},
                    "uncertainty": {"entropy": round(float(rs[j].entropy[0]), 3),
                                    "epistemic": round(float(rs[j].epistemic[0]), 4)},
                    "prediction": {CLASSES[c]: round(float(rs[j].probs[0, c]), 4) for c in range(N_CLASSES)}
                    if rs[j].present[0] else None,
                    "faults": [f.to_dict(tick) for f in self.faults.values() if f.modality == m],
                    "viz": viz[m],
                } for j, m in enumerate(MODALITIES)},
                "fusion": {
                    "method": self.sys.selected,
                    "probs": {CLASSES[c]: round(float(p[c]), 4) for c in range(N_CLASSES)},
                    "prediction": CLASSES[pred],
                    "confidence": round(float(p[pred]), 4),
                    "conformal_set": [CLASSES[c] for c in np.where(sets)[0]],
                    "decision": decision,
                    "trustworthy": decision == "CONFIDENT",
                    "entropy": round(float(-(p * np.log(p + 1e-12)).sum()), 4),
                    "n_effective_modalities": n_eff,
                    "abnormality_probability": round(float(1 - p[0]), 4),
                },
                "temporal_belief": {CLASSES[c]: round(float(self.belief[c]), 4) for c in range(N_CLASSES)},
                "latent": lat_out,
                "missing_information": [x["name"] for x in lat_out if x["status"] == "UNAVAILABLE"],
                "faults": [f.to_dict(tick) for f in self.faults.values()],
                "events": self.pending_events[-20:],
                "evaluation_oracle": {
                    "note": "simulation ground truth - for evaluation display only, never a model input",
                    "label": CLASSES[truth], "latent": {v: round(getattr(st, v), 3) for v in LATENT_VARS},
                    "active_faults": active_faults(st), "condition_target": self.proc.condition,
                    "mode": self.proc.mode,
                    "rolling_accuracy": self._rolling_acc(),
                },
                "control": {"running": self.running, "speed": self.speed, "mode": self.proc.mode,
                            "condition": self.proc.condition},
            }
            self.pending_events = []
            frame["latency_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            self.last_frame = frame
            return frame

    def _rolling_acc(self):
        s = list(self.score)[-60:]
        if not s:
            return None
        acc = np.mean([x["pred"] == x["truth"] for x in s])
        conf = [x for x in s if x["decision"] == "CONFIDENT"]
        return {"window_ticks": len(s), "accuracy": round(float(acc), 3),
                "coverage": round(len(conf) / len(s), 3),
                "selective_accuracy": round(float(np.mean([x["pred"] == x["truth"] for x in conf])), 3) if conf else None}

    # ------------------------------------------------------------------ viz helpers
    _shapes: dict = {}

    def _zeros_like_input(self, m):
        if m not in self._shapes:
            from app.encoders.features import extract
            inp, summ = extract(m, GENERATORS[m](MachineState(), rng_for(0)))
            self._shapes[m] = (inp.shape, summ.shape)
        return np.zeros(self._shapes[m][0], np.float32)

    def _summary_dim(self, m):
        self._zeros_like_input(m)
        return self._shapes[m][1]

    @staticmethod
    def _signed_offset(m, data):
        if m == "vision":
            top = data[0:9, :]
            return float(np.nanmedian(top)) if not np.isnan(top).all() else 0.0
        return float(np.nanmean(data)) if not np.isnan(data).all() else 0.0

    @staticmethod
    def _viz(m, data, inp, summ):
        from app.encoders.features import SUMMARY_NAMES
        out = {"features": None}
        if summ is not None:
            out["features"] = {k: round(float(v), 4) for k, v in zip(SUMMARY_NAMES[m], summ)}
        if data is None:
            return out
        if m == "vision":
            out["frame"] = _u8(data, 0.0, 0.85)
            out["shape"] = list(data.shape)
        elif m == "audio":
            seg = data[:4000]
            out["waveform"] = [None if np.isnan(x) else round(float(x), 4) for x in seg[::10]]
            if inp is not None:
                out["logmel"] = _u8(inp[::-1], -60.0, 10.0)
                out["logmel_shape"] = list(inp.shape)
        else:
            seg = data[:1024]
            out["waveform"] = [None if np.isnan(x) else round(float(x), 4) for x in seg[::2]]
            x = np.nan_to_num(data - np.nanmean(data))
            mag = np.abs(np.fft.rfft(x * np.hanning(x.size))) / x.size
            mag = mag[:2048].reshape(256, 8).max(1)
            out["spectrum"] = [round(float(20 * np.log10(v + 1e-6)), 2) for v in mag]
            out["spectrum_hz_per_bin"] = 8.0
        return out
