# SenseFusion — Architecture

> "When perception fails, intelligence should adapt rather than blindly guess."

SenseFusion estimates the condition of an industrial motor–pump train from three
sensing modalities (thermal camera, microphone, accelerometer). It keeps working when
sensors are missing, noisy, drifting, stuck, saturated, delayed or intermittent. It
says when it cannot know, and it re-admits returning sensors only after validating them.

---

## 1. Phase-0 audit (environment & feasibility)

| Item | Finding | Consequence |
|---|---|---|
| Workspace | `D:\Specto` was empty (no repo, nothing to preserve) | Fresh project in `D:\Specto\sensefusion` |
| CPU | Intel Core Ultra 5 125H, 18 logical cores | All training/inference on CPU |
| GPU | none (no `nvidia-smi`) | No large pretrained vision/audio models |
| RAM / disk | 15.7 GB / 34 GB free | Datasets regenerated from seeds, features cached as `.npz` |
| Python | 3.11.9 (+3.13) → isolated `.venv` on 3.11 | torch 2.15 CPU, librosa 0.11, OpenCV 5.1 |
| Node | 24.15 / npm 11.12 | React 18 + Vite 5 + Tailwind 3 |
| Speed probe | small CNN epoch over 5,000 64×64 images: **4.1 s** | 5-member CNN ensembles are feasible (~4–5 min/modality) |
| Runtime | one live tick (3 generators + features + 15 encoder members + GBMs + 4 fusion passes) ≈ tens of ms | 2 Hz live stream on a laptop CPU |

**Model-size decision.** Pretrained encoders (ResNet, PANNs, AST) would need downloads and
a GPU to be practical. They would also add little: the inputs are 64×64 thermal frames and
0.75 s audio clips. We use small, purpose-built encoders and train them from scratch in
minutes. The trade-off is documented: the encoders are not transferable to real plant data
without retraining.

---

## 2. System overview

```
              ┌──────────── latent ground truth (MachineState) ────────────┐
              │ bearing_wear, imbalance, lubrication_loss, thermal_stress,  │  evaluation only
              │ load + nuisance: rpm, ambient °C, background noise          │  (never a model input)
              └──────────────┬──────────────┬──────────────┬───────────────┘
                     generate │              │              │
                 thermal frame│        audio │   vibration  │
                              ▼              ▼              ▼
                   ┌──────────────── Fault injection engine ───────────────┐
                   │ disconnect · random/burst missing · noise · drift ·    │
                   │ stuck · saturation · delay · intermittent (+ ramps)    │
                   └──────┬──────────────┬──────────────┬──────────────────┘
                          ▼              ▼              ▼
   quality indicators  [Q_v]          [Q_a]          [Q_x]   missing, gaps, clipping, stuck, noise floor,
   (raw, pre-imputation)                                     offset, trend, staleness, OOD (Mahalanobis)
                          ▼              ▼              ▼
   features            inpaint+frame  log-mel 64×47  18 DSP features (RMS, kurtosis, 1×/2×/3×,
                          ▼              ▼              ▼  100 Hz, bands, envelope@BPFO …)
   encoders (×5 deep ensembles, multitask: class logits + heteroscedastic latent regression + 32-d embedding)
                          ▼              ▼              ▼
   health  P(signal nominal | Q)        ── HistGBM + isotonic
   reliability P(modality correct | Q, entropy, MI, max-p, health) ── HistGBM + isotonic
                          └──────────────┼──────────────┘
                                         ▼
          Fusion (selected by validation NLL among E / G / H; baselines B, C, D kept for benchmarking)
                                         ▼
          temperature scaling (val) → Mondrian split-conformal sets (calib) → abstention policy
                                         ▼
          latent fusion: health-weighted precision fusion + conformal intervals → OBSERVED/INFERRED/UNAVAILABLE
                                         ▼
          runtime only: lifecycle manager (validated reintegration, re-zeroing), sticky-HMM belief, Kalman latent filter
```

---

## 3. Simulated industrial environment (`backend/app/simulation`)

**Latent state** (`latent.py`). There are five fault-relevant variables in [0, 1] and three
nuisance variables. A fault is active above 0.40 (overload: load > 0.80). The class is
`normal`, one of five single faults, or `multiple_faults`. Sampling is class-balanced.
Fault severities are drawn from a Beta distribution skewed toward subtle values just above
threshold, so the task is not trivially separable.

**Generators** (`generators.py`). All three streams are physics-inspired functions of
the *same* latent state, with independent nuisance:

| Modality | Signal model | Strong for | Blind/weak for |
|---|---|---|---|
| Vibration (4096 Hz, 1 s) | 1× ∝ imbalance; 2× and 100 Hz electrical ∝ load; outer-race impacts at BPFO = 3.58× exciting a 1.6 kHz resonance ∝ wear^1.5; 0.9–1.9 kHz friction floor ∝ lubrication loss; per-installation mounting gain 0.75–1.3 | bearing, imbalance, lubrication, load | **thermal stress (R²≈0.17)** |
| Audio (16 kHz, 0.75 s) | hum and load-dependent whine (per-machine motor variant); AM at shaft rate ∝ imbalance; bearing clicks 3.5–5 kHz; lubrication squeal ≈2.6 kHz; cooling-fan noise ∝ thermal; **factory interference** (random tones and knocks), pink background, mic gain 0.6–1.5 | everything moderately (thermal R² ≈ 0.73, above the 0.6 direct threshold) | nothing strongly |
| Vision (thermal 64×64) | motor housing ∝ load, thermal; bearing housings ∝ lubrication (+ mild wear); body ∝ thermal; vertical ghosting ∝ imbalance; emissivity 0.8–1.2, warm reflections, pose jitter, optics blur, NETD noise | thermal, lubrication, load | **bearing wear (R² 0.29–0.46 across seeds; below the 0.6 "direct" threshold)** |

The complementary blind spots are deliberate. Without them a single sensor would suffice,
and missing-modality reasoning would be untestable.

**Reproducibility** (`dataset.py`). The Parquet manifest stores only latent state, label,
split and `sample_id` (11,550 rows). Raw signals are regenerated deterministically from
`rng_for(DATASET_SEED, sample_id, modality)`. Degradations are applied to *raw* signals,
so every benchmark scenario is regenerated from the same clean source.

**Splits** (each component is fit and calibrated on different data):

| split | n | used for |
|---|---|---|
| encoder_train | 4200 | modality encoders (clean) |
| fusion_train | 2800 ×2 degraded copies | health/reliability GBMs, fusion networks |
| val | 1050 ×2 degraded | early stopping, isotonic calibration, fusion model selection, temperature, abstention τ |
| calib | 1400 ×2 degraded | conformal quantiles, latent-interval calibration |
| test | 2100 per scenario | evaluation only |

---

## 4. Fault injection (`backend/app/sensors/degradation.py`)

There are nine fault types, each with severity in [0, 1]. They are composable (several per
sensor), and support sudden or gradual onset (`ramp_s`) and optional duration. *Delay* and
*stuck* deliver a stale reading, which with probability 0.5 describes a *different* earlier
machine state; staleness is visible via acquisition timestamps. Every injection, removal and
recovery is recorded in SQLite.

---

## 5. Sensor health vs. reliability (`backend/app/reliability`)

**Quality indicators** (`quality.py`) are measured from the delivered raw signal, before
imputation: present, missing fraction, longest gap, saturation (pinned extremes), stuck
fraction, noise floor in a signal-free band (vibration > 1.95 kHz, audio > 6.5 kHz, image
via Immerkær), offset (DC or radiometric reference rows), trend, staleness, and
Mahalanobis OOD distance (Ledoit–Wolf) of engineered features against clean training data.
None of them reads the fault-injection metadata.

Two learned, calibrated estimators per modality:

* **Health** = P(signal nominal | quality). It answers "is the sensor OK?"
* **Reliability** = P(this modality's own prediction is correct | quality, ensemble entropy,
  mutual information, max-p, health). It answers "should fusion trust it *for this sample*?"
  A healthy vibration sensor is still unreliable for pure overheating.

Both are evaluated on held-out data (AUROC for detecting degradation and for predicting
correctness, compared against the max-softmax baseline). See BENCHMARK_REPORT.md.

**Cross-fitting (no stacking leakage).** The fusion networks are trained on `fusion_train`,
which is also where the health and reliability GBMs are fit. In-sample GBM outputs are much
sharper than test-time outputs. A gate trained on them would learn to over-trust them. The
training readout therefore receives **5-fold out-of-fold** health and reliability estimates.
Folds are grouped by `sample_id`, so the two degraded copies of a sample never straddle a
fold. Val, calib and test use the final models fit on all of `fusion_train`. A unit test
(`test_training_readout_gets_out_of_fold_estimates`) checks this. An in-sample GBM on pure
noise scores AUROC > 0.8, while the out-of-fold estimates stay at chance.

---

## 6. Encoders & uncertainty (`backend/app/encoders`, `backend/app/uncertainty`)

* Vibration: MLP over 18 standardized DSP features. Audio: CNN over the log-mel
  spectrogram (absolute dB reference; frequency resolution kept). Vision: CNN with a 4×4
  spatial pool (heat *location* matters).
* Each modality is a **deep ensemble of 5** with multi-task heads: class logits, and a
  heteroscedastic Gaussian over the 5 latent variables. We report total entropy, expected
  entropy (aleatoric) and mutual information (epistemic).
* Softmax outputs are **not** treated as calibrated. Fused logits are temperature-scaled on
  val, and ECE, NLL and Brier are reported before and after.
* **Mondrian split-conformal (LAC)** sets at α = 0.10 are fit on the separate calib split,
  conditioned on the evidence regime (# present sensors).
* **Decision policy**:
  * `CONFIDENT`: singleton set and p ≥ τ, where τ is chosen on val for selective risk ≤ 5%.
  * `AMBIGUOUS`: a 2–3 class set, or a singleton set whose calibrated probability is below τ. Reported as a candidate set, never as a confident call.
  * `INSUFFICIENT_EVIDENCE`: a larger set.
  * `NO_EVIDENCE`: no usable sensors.

---

## 7. Fusion (`backend/app/fusion/methods.py`)

All methods consume identical readouts, so comparisons isolate the fusion rule.

| id | method | absent modality handling |
|---|---|---|
| A | single-modality ensembles | n/a |
| B | static product of experts (fixed weight 1) | dropped |
| C | early-fusion MLP trained on clean complete data | **imputed with training-mean embedding** (naive) |
| D | log-linear pooling with weight = estimated reliability | dropped |
| E | early-fusion MLP over [emb·mask, mask, quality, scalars], modality dropout | masked |
| G | **reliability-gated PoE**: shared gate MLP over a modality-agnostic descriptor (log-probs, entropy, MI, max-p, health, reliability, quality) + learned modality bias → softplus weights | weight exactly 0 |
| H | G + joint head over gate-weighted projected embeddings (MoE + cross-modal interaction) | weight 0, joint head off if none present |

E, G and H are trained on degraded fusion_train with **modality dropout** (p = 0.3 per
present modality; 2% all-dropped, so the models learn that "no evidence ⇒ uniform"). The
production method is chosen by **validation NLL after temperature scaling**, not assumed.
Unit tests verify that garbage in an absent slot cannot change G/H outputs and that zero
evidence yields exactly uniform probabilities.

**Extensibility.** The gate is shared across modalities and sees only modality-agnostic
quantities. Adding a fourth sensor requires an encoder, a quality adapter (same 10-indicator
layout) and a reliability model; the fusion network gains one bias parameter.

---

## 8. Latent state, observation vs. inference (`backend/app/inference/latent.py`)

Per variable *l*, modality estimates are fused by precision weighting scaled by health
(π = h/σ²), plus a broad population prior. Intervals are **split-conformal** on normalized
residuals (calib split), so 90% coverage does not rest on the Gaussian assumption.

* `OBSERVED`: a present, healthy (h ≥ 0.5) modality that is *directly informative* for *l*
  (clean validation R² ≥ 0.6) supports it.
* `INFERRED`: no direct healthy sensor, but the calibrated half-width is ≤ 0.22. The
  constraint comes from indirect modalities or, at runtime, temporal context.
* `UNAVAILABLE`: otherwise. The UI greys these out and shows no value.

The system never displays inferred quantities as sensor readings, and never renders
"reconstructed" images or audio for an offline sensor. The Monitor shows NO SIGNAL.

---

## 9. Runtime, recovery & recalibration (`backend/app/runtime`, `backend/app/recovery`)

A tick is 0.5 s. The machine state evolves smoothly toward operator-set or random
conditions.

**Lifecycle** per sensor: HEALTHY, DEGRADED, UNAVAILABLE, RECOVERING, RECALIBRATED. On
reconnection, trust starts at 0. Each tick in RECOVERING checks four things:

1. Signal quality: health ≥ 0.5.
2. Distribution: OOD ≤ the 97.5th percentile on clean validation data.
3. Reference: offset versus the sensor's own pre-outage reference (thermal background
   rows, accelerometer DC). On deviation an **operational re-zeroing** correction is applied;
   no model retraining.
4. Cross-modal agreement: JS divergence ≤ 0.35 against the posterior from the *other*
   evidence, or against the temporal belief if the sensor is alone.

The standardized discrepancy between what the sensor now reports and what was *inferred*
while it was missing is recorded. Trust ramps 0 → 1 in 0.25 steps after 2 consecutive
passing ticks, and halves on any failure. A persistent reference deviation during normal
operation also triggers re-validation.

Reintegration is model-agnostic: `log p = t·log p_with + (1−t)·log p_without`.

**Temporal context.** A sticky-HMM class belief and a Kalman filter on the latent
variables, driven by health × trust weighted measurements, let variables stay `INFERRED`
from history for a while after their sensor drops. They become `UNAVAILABLE` as uncertainty
grows. The *decision* uses the calibrated per-frame output (with its conformal guarantee).
The HMM belief is shown as context.

---

## 10. API (FastAPI, `backend/app/api/server.py`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/system` | classes, fusion selection, temperature, conformal q̂, τ, R² informativeness, scenarios |
| GET | `/api/state` | latest frame |
| WS | `/ws/stream` | live frames (2 Hz × speed) |
| POST | `/api/sim/control` | run/pause, speed, true machine condition, reset, validated vs blind recovery |
| GET/POST | `/api/faults` | list / inject `{modality,type,severity,ramp_s,duration_s}` |
| DELETE | `/api/faults/{id}` | remove a fault |
| POST | `/api/sensors/{m}/restore`, `/api/sensors/restore_all` | clear faults |
| POST | `/api/sensors/{m}/recalibrate` | force validation + re-zeroing cycle |
| POST | `/api/scenarios/{name}` | demo presets |
| GET | `/api/events`, `/api/recoveries` | persisted logs |
| GET/POST | `/api/experiments` | battlefield snapshots |
| GET | `/api/benchmarks`, `/api/benchmarks/recovery` | real benchmark JSON (404 until run) |

Each frame carries, per sensor: presence, lifecycle, health, reliability, fusion weight,
LOO influence, trust, staleness, quality, uncertainty, the modality's own prediction,
faults and visualization payloads. It also carries the fused calibrated posterior, the
conformal set, the decision, latent estimates with status and basis, and the missing
information. Ground truth sits under `evaluation_oracle`, which is display/scoring only.

## 11. Frontend (`frontend/`)

React 18 + TypeScript + Vite + Tailwind + Recharts + React Flow. The six screens are
Operations, Sensor Monitor, **Failure Battlefield**, Inference & Uncertainty, Recovery Lab
and Benchmark Lab. Every number comes from the live WebSocket or from result JSON written
by the benchmark scripts. The Benchmark Lab shows an explicit "run the benchmark" state
instead of placeholder numbers.

## 12. Key decisions & alternatives considered

| Decision | Alternatives | Why |
|---|---|---|
| Regenerate raw signals from seeds | store raw arrays | 11.5k × 3 raw signals would be ~1 GB; regeneration is exact and fast |
| Degrade raw signals, not features | perturb features | real failures act on signals; quality must be measurable |
| Deep ensembles (5) | MC-dropout, single model + TS | best-established epistemic estimate; cheap at this size |
| Gated PoE family | attention transformer | small data; gates are interpretable as contributions; benchmarked against early fusion rather than assumed |
| Conformal sets + selective τ | entropy threshold | finite-sample coverage guarantee (marginal, per regime) |
| Separate health and reliability | single "quality" score | a healthy sensor can still be uninformative for a sample |
| Operational re-zeroing, no retraining | online fine-tuning | safe, auditable, instant; retraining is a separate offline process |
