"""Sensor lifecycle manager: health states, validated reintegration, recalibration.

States: HEALTHY, DEGRADED, UNAVAILABLE, RECOVERING, RECALIBRATED.

On reconnection a sensor is *not* trusted immediately. Each tick in RECOVERING runs:
  1. availability            - data delivered
  2. signal quality          - learned health score >= HEALTH_MIN
  3. distribution shift      - OOD score <= the 97.5th percentile observed on clean val
  4. reference check         - offset vs the sensor's own pre-outage reference
                               (e.g. thermal background, accelerometer DC); if it is off,
                               an *operational* re-zeroing correction is estimated and applied
                               (no model retraining)
  5. cross-modal agreement   - JS divergence between this sensor's prediction and the
                               posterior from the *other* evidence (fused others, or the
                               temporal belief if it is alone)
  6. latent discrepancy      - standardised difference between what the sensor now reports
                               and what the system had *inferred* while it was missing
Trust ramps 0 -> 1 only over consecutive passing ticks; any failure halves it.
Integration into fusion is model-agnostic: log p = t log p_with + (1-t) log p_without.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core.config import LATENT_VARS, MODALITIES

HEALTH_MIN = 0.5
JS_MAX = 0.35
PASS_STREAK_FOR_RAMP = 2
RAMP_STEP = 0.25
STABLE_TICKS_TO_HEALTHY = 8
OFFSET_TOL = {"vision": 0.04, "vibration": 0.08, "audio": 0.03}


def js_div(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * (np.log(a + 1e-12) - np.log(b + 1e-12))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@dataclass
class SensorLifecycle:
    modality: str
    state: str = "HEALTHY"
    trust: float = 1.0
    pass_streak: int = 0
    stable_ticks: int = 0
    low_health_ticks: int = 0
    deviation_ticks: int = 0
    outage_start: int | None = None
    reconnect_tick: int | None = None
    reference_offset: float | None = None     # rolling reference while healthy
    correction: float = 0.0                   # active operational recalibration (additive)
    recalibrated: bool = False
    checks: dict = field(default_factory=dict)
    discrepancy: dict = field(default_factory=dict)
    current_record: dict | None = None

    def to_dict(self):
        return {"modality": self.modality, "state": self.state, "trust": round(self.trust, 3),
                "pass_streak": self.pass_streak, "correction": round(self.correction, 4),
                "recalibrated": self.recalibrated, "checks": self.checks,
                "discrepancy": self.discrepancy, "reconnect_tick": self.reconnect_tick,
                "outage_start": self.outage_start}


class LifecycleManager:
    def __init__(self, ood_threshold: dict[str, float], validated: bool = True):
        self.s = {m: SensorLifecycle(m) for m in MODALITIES}
        self.ood_thr = ood_threshold
        self.validated = validated            # False => "blind trust" baseline
        self.records: list[dict] = []

    # --------------------------------------------------------------- pre-processing hook
    def correction_for(self, mod: str) -> float:
        return self.s[mod].correction

    # --------------------------------------------------------------- availability transitions
    def presence(self, tick: int, mod: str, present: bool, events: list) -> None:
        """Handle loss / reconnection. Must run *before* trust is read for fusion on a tick,
        so that a reconnecting sensor gets its policy trust (0 validated, 1 blind) on the
        very tick it returns. Idempotent within a tick."""
        L = self.s[mod]
        if not present:
            if L.state != "UNAVAILABLE":
                L.outage_start = tick
                events.append(("sensor_lost", mod, f"{mod} unavailable"))
            L.state, L.trust, L.pass_streak = "UNAVAILABLE", 0.0, 0
            L.checks = {}
            return
        if L.state == "UNAVAILABLE":
            L.state = "RECOVERING"
            L.reconnect_tick = tick
            L.trust = 1.0 if not self.validated else 0.0
            L.pass_streak = 0
            L.recalibrated = False
            L.current_record = {"modality": mod, "outage_start": L.outage_start, "reconnect_tick": tick,
                                "full_trust_tick": None, "recovery_ticks": None, "recalibrated": False,
                                "correction": 0.0, "max_discrepancy": 0.0, "checks_failed": {},
                                "validated": self.validated}
            events.append(("sensor_reconnected", mod, f"{mod} reconnected - entering validation"
                           if self.validated else f"{mod} reconnected - trusted immediately (blind policy)"))
            if not self.validated:
                self._finish(L, tick, events)

    # --------------------------------------------------------------- per tick update
    def update(self, tick: int, mod: str, present: bool, health: float, ood: float, offset: float,
               p_mod: np.ndarray | None, p_others: np.ndarray | None,
               lat_mod: np.ndarray | None, lat_var_mod: np.ndarray | None,
               lat_prior: np.ndarray | None, lat_prior_var: np.ndarray | None,
               direct_mask: np.ndarray, raw_offset: float, events: list):
        L = self.s[mod]
        prev = L.state
        self.presence(tick, mod, present, events)
        if not present or (not self.validated and L.reconnect_tick == tick):
            return

        if L.state == "RECOVERING":
            ch = {}
            ch["signal_quality"] = bool(health >= HEALTH_MIN)
            ch["distribution"] = bool(ood <= self.ood_thr[mod])
            ref_ok = True
            if L.reference_offset is not None:
                dev = raw_offset - L.reference_offset
                if abs(dev) > OFFSET_TOL[mod]:
                    ref_ok = False
                    # operational re-zeroing against the pre-outage reference
                    L.correction += -dev
                    L.recalibrated = True
                    L.current_record["recalibrated"] = True
                    L.current_record["correction"] = float(L.correction)
                    events.append(("recalibration", mod,
                                   f"{mod}: reference offset {dev:+.3f} - applying re-zeroing correction"))
                elif L.recalibrated:
                    ref_ok = True
            ch["reference"] = ref_ok
            if p_mod is not None and p_others is not None:
                js = js_div(p_mod, p_others)
                ch["agreement"] = bool(js <= JS_MAX)
                ch["js_divergence"] = round(js, 4)
            if lat_mod is not None and lat_prior is not None:
                z = np.abs(lat_mod - lat_prior) / np.sqrt(lat_var_mod + lat_prior_var + 1e-6)
                disc = {v: round(float(z[i]), 3) for i, v in enumerate(LATENT_VARS) if direct_mask[i]}
                L.discrepancy = {"z": disc,
                                 "predicted": {v: round(float(lat_prior[i]), 3) for i, v in enumerate(LATENT_VARS)
                                               if direct_mask[i]},
                                 "observed": {v: round(float(lat_mod[i]), 3) for i, v in enumerate(LATENT_VARS)
                                              if direct_mask[i]}}
                if disc:
                    L.current_record["max_discrepancy"] = max(L.current_record["max_discrepancy"],
                                                              max(disc.values()))
            passed = all(v for k, v in ch.items() if isinstance(v, bool))
            ch["passed"] = passed
            L.checks = ch
            if passed:
                L.pass_streak += 1
                if L.pass_streak >= PASS_STREAK_FOR_RAMP:
                    L.trust = min(1.0, L.trust + RAMP_STEP)
            else:
                for k, v in ch.items():
                    if isinstance(v, bool) and not v and k != "passed":
                        L.current_record["checks_failed"][k] = L.current_record["checks_failed"].get(k, 0) + 1
                L.pass_streak = 0
                L.trust *= 0.5
            if L.trust >= 1.0:
                self._finish(L, tick, events)
            return

        # ---------------- HEALTHY / DEGRADED / RECALIBRATED
        dev = None if L.reference_offset is None else raw_offset - L.reference_offset
        if self.validated and dev is not None and abs(dev) > OFFSET_TOL[mod]:
            L.deviation_ticks += 1
            if L.deviation_ticks >= 3:
                # persistent reference deviation => possible calibration drift: quarantine and re-validate
                events.append(("reference_deviation", mod,
                               f"{mod}: persistent reference deviation {dev:+.3f} - re-validating sensor"))
                self.force_revalidation(tick, mod, events, keep_trust=0.25)
                return
        else:
            L.deviation_ticks = 0
        if health < HEALTH_MIN:
            L.low_health_ticks += 1
            L.stable_ticks = 0
            if L.low_health_ticks >= 2 and L.state != "DEGRADED":
                L.state = "DEGRADED"
                events.append(("sensor_degraded", mod, f"{mod} degraded (health {health:.2f})"))
        else:
            L.low_health_ticks = 0
            L.stable_ticks += 1
            if L.state == "DEGRADED" and L.stable_ticks >= 3:
                L.state = "HEALTHY"
                events.append(("sensor_healthy", mod, f"{mod} back to healthy"))
            elif L.state == "RECALIBRATED" and L.stable_ticks >= STABLE_TICKS_TO_HEALTHY:
                L.state = "HEALTHY"
                events.append(("sensor_healthy", mod, f"{mod} stable after recalibration"))
            if L.state == "HEALTHY" and health >= 0.7 and (dev is None or abs(dev) <= OFFSET_TOL[mod]):
                # reference tracks the sensor's nominal offset only while it is trusted and in tolerance
                L.reference_offset = raw_offset if L.reference_offset is None else                     0.9 * L.reference_offset + 0.1 * raw_offset
        L.trust = 1.0
        if prev != L.state:
            L.checks = {}

    def force_revalidation(self, tick: int, mod: str, events: list, keep_trust: float = 0.0):
        L = self.s[mod]
        if L.state in ("UNAVAILABLE", "RECOVERING"):
            return
        L.state = "RECOVERING"
        L.reconnect_tick = tick
        L.trust = keep_trust
        L.pass_streak = 0
        L.deviation_ticks = 0
        L.current_record = {"modality": mod, "outage_start": None, "reconnect_tick": tick,
                            "full_trust_tick": None, "recovery_ticks": None, "recalibrated": False,
                            "correction": float(L.correction), "max_discrepancy": 0.0, "checks_failed": {},
                            "validated": self.validated, "trigger": "revalidation"}

    def _finish(self, L: SensorLifecycle, tick: int, events: list):
        L.trust = 1.0
        L.state = "RECALIBRATED" if L.recalibrated else "HEALTHY"
        L.stable_ticks = 0
        rec = L.current_record
        rec["full_trust_tick"] = tick
        rec["recovery_ticks"] = tick - rec["reconnect_tick"]
        self.records.append(rec)
        L.current_record = None
        events.append(("sensor_reintegrated", L.modality,
                       f"{L.modality} reintegrated after {rec['recovery_ticks']} ticks"
                       + (" (recalibrated)" if rec["recalibrated"] else "")))

    def trust(self) -> dict[str, float]:
        return {m: L.trust for m, L in self.s.items()}
