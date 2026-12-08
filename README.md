# SenseFusion — Resilient Multimodal Intelligence Engine

**Hackathon track SNH-AI-04 · AI for Missing-Sensor Intelligence**

> When perception fails, intelligence should adapt rather than blindly guess.

SenseFusion monitors an industrial motor–pump train with a **thermal camera**, a
**microphone** and an **accelerometer**. When sensors disconnect, get noisy, drift,
freeze, clip, lag or flicker, it:

* measures each sensor's **health** and **reliability** with learned, calibrated estimators;
* re-weights evidence through a **reliability-gated fusion** network trained with modality dropout;
* separates **OBSERVED / INFERRED / UNAVAILABLE** information explicitly;
* reports **calibrated** probabilities, **conformal prediction sets** and **abstains** when evidence is insufficient;
* re-admits returning sensors only after **validation and recalibration**, ramping trust gradually.

All claims are backed by the reproducible benchmark in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).
The design is described in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Quick start (Windows / macOS / Linux, CPU only, offline)

```bash
# 1. backend environment
python -m venv .venv
.venv/Scripts/activate            # macOS/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt

# 2. reproduce the models (≈ 15 min per seed on a laptop CPU)
python scripts/train_encoders.py --seed 0     # independent modality ensembles
python scripts/build_degraded.py              # cached degraded datasets (model-independent)
python scripts/fit_system.py --seed 0         # health/reliability, fusion selection, calibration, conformal

# 3. benchmarks (optional for the demo; required for the Benchmark Lab screen)
python scripts/run_benchmark.py --seeds 0 1 2   # needs seeds 1 and 2 trained the same way
python scripts/run_recovery_benchmark.py --runs 8

# 4. run
python backend/main.py                         # API + live stream on http://127.0.0.1:8000
cd frontend && npm install && npm run dev      # UI on http://localhost:5173
```

Tests: `cd backend && python -m pytest -q`. This runs unit tests plus integration tests
against the trained seed-0 system.

## Screens

| Screen | What it proves |
|---|---|
| **Operations** | overall state, decision (trustworthy / ambiguous / abstaining), sensor availability, live signal-flow graph, alerts |
| **Sensor Monitor** | raw thermal frames, spectrograms, waveforms, spectra, extracted features, measured quality indicators |
| **Failure Battlefield** | inject any of 9 failure types per sensor (sudden or gradual), presets, live impact on weights, reliability, decision, latent state; snapshot experiments |
| **Inference & Uncertainty** | observed vs inferred vs unavailable, calibrated intervals vs ground truth, gate weights vs leave-one-out influence, uncertainty decomposition, abstention warnings |
| **Recovery Lab** | reconnection validation checklist, trust ramp, re-zeroing, inferred-vs-observed discrepancy, persisted recovery records, validated vs blind A/B |
| **Benchmark Lab** | baselines A–D vs SenseFusion across 44 failure scenarios × 3 seeds, calibration, risk–coverage, estimator AUROCs, recovery benchmark |

## Demo script (5 minutes)

1. **Operations**: the machine runs normally; three healthy sensors, `CONFIDENT normal`.
2. **Battlefield → set condition "overheating"**. Within seconds the thermal camera drives
   a confident *overheating* call.
3. **Disconnect the camera.** Its weight drops to 0. The call stays *overheating*, and
   thermal stress stays OBSERVED, now supported by **audio alone** (cooling-fan noise,
   R² ≈ 0.73). Vibration cannot see heat (R² ≈ 0.17).
   **Then also disconnect the microphone.** Only the heat-blind accelerometer is left.
   Thermal stress moves to INFERRED (temporal context), and the decision drops to
   `AMBIGUOUS`, a candidate set instead of a confident guess. This behaviour was verified
   on the live engine over 3 runs (PROJECT_STATUS, demo verification).
4. **Thermal drift trap** preset: drift makes a cold machine *look* overheated. The
   reference-region check catches it, the sensor is quarantined, re-zeroed and only
   reintegrated once it agrees with the other evidence.
5. **Total blackout**: `NO_EVIDENCE`, uniform posterior, and variables fade from INFERRED
   to UNAVAILABLE as the history goes stale.
6. **Recovery Lab — the unseen fault.** Disconnect the microphone, add **Cross-wired** on it
   (it now carries a neighbouring machine's clean signal, a fault never seen in training),
   then restore the connection. Under validated recovery the agreement check keeps failing
   and the sensor stays quarantined. Switch to *blind trust* and repeat: the system becomes
   confidently wrong. In the pre-registered benchmark, blind trust is confidently wrong on
   22–50% of ticks vs 0–2.5% validated. Be upfront that for *familiar* faults (drift, noise)
   validation only costs a few seconds (BENCHMARK_REPORT, weakness 1). Then open the
   **Benchmark Lab** for the multi-seed numbers.

## Repository layout

```
backend/app/
  simulation/   latent state, physics-inspired generators, reproducible manifest
  sensors/      fault-injection engine (9 types, ramps, durations)
  encoders/     DSP / log-mel / thermal features, deep-ensemble encoders, caching
  reliability/  quality indicators, OOD, health + reliability estimators
  fusion/       baselines B–D, early fusion E, gated PoE G, gated MoE H
  uncertainty/  metrics, temperature scaling, Mondrian conformal, abstention policy
  inference/    end-to-end system, latent fusion & observed/inferred status
  recovery/     sensor lifecycle manager (validation, re-zeroing, trust ramp)
  runtime/      live streaming engine (HMM belief, Kalman latent filter)
  evaluation/   degraded datasets, scenarios, benchmark
  api/          FastAPI REST + WebSocket
  storage/      SQLite (events, faults, recoveries, experiments)
frontend/src/   React + TS screens, charts, React Flow graph
scripts/        train / fit / benchmark entry points
datasets/       manifest (Parquet) + regenerable feature caches
experiments/    artifacts (models), results (JSON + logs)
```

## Honest scope statement

* The data are **simulated**. The generators are physics-inspired, not measured plant
  data. Numbers show the method works under controlled, known degradations. They are not a
  claim of field accuracy.
* Conformal coverage is guaranteed only under exchangeability with the calibration
  distribution (random degradations). Specific benchmark scenarios are a distribution
  shift, and their measured coverage is reported, not assumed.
* Encoders are small and trained from scratch; real deployment needs retraining on
  site data.
