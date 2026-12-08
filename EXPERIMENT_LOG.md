# Experiment Log

Every run is reproducible from the command shown. Dataset seed `DATASET_SEED = 20261207`
(`backend/app/core/config.py`). Degradation seeds: fusion_train 1000, val 2000, calib 3000,
test scenarios 7000, test random_mixed 9000.

## 2026-12-07 — initial session (incomplete)

* Built the manifest (11,550 rows) and the clean feature caches.
* Trained encoders for seed 0: vibration (val acc 0.975, macro-F1 0.975, ECE 0.019) and
  vision. Audio was never trained, and the vision report was not persisted.
* `build_degraded.py` cached splits and scenarios up to `stuck:vision`, then stopped.

## 2026-12-08 — resumed session

* Fix: out-of-fold health/reliability for the fusion training readout (see PROJECT_STATUS
  finding 2). This changes the inputs to fusion training, so every `fit_system` output from
  here on uses the fixed pipeline. No fitted system existed before the fix.
* `python scripts/train_encoders.py --seed {0,1,2}` (5-member ensembles, full epochs).
* `python scripts/build_degraded.py`: complete (44 scenarios + random splits).
* Verified caches are bit-identical to the current generator code (40 regenerated samples per
  split and modality; audio differs by ≤ 6e-6 float rounding).

### Seed 0 encoders (clean val, n = 1050, 7 classes, chance = 0.143)

| modality | acc | macro-F1 | NLL | ECE | latent R² [wear, imbalance, lubrication, thermal, load] |
|---|---|---|---|---|---|
| vision | 0.814 | 0.807 | 0.655 | 0.154 | 0.46, 0.91, 0.89, 0.93, 0.86 |
| audio | 0.901 | 0.899 | 0.288 | 0.056 | 0.94, 0.95, 0.95, 0.74, 0.86 |
| vibration | 0.826 | 0.823 | 0.367 | 0.036 | 0.98, 0.99, 0.98, **0.18**, 0.99 |

### Seed 0 system fit (first fit, before the no-evidence fix)

Selection by val NLL after temperature scaling: **early_masked 0.314**, gated_moe_joint
0.326, gated_poe 0.371, reliability_poe 0.574, static_poe 1.547, naive_impute 3.777. Learned
gating did *not* beat masked early fusion here; the measured winner is used. T = 1.281,
τ = 0.630, conformal q̂ by #sensors {0: 0.883, 1: 0.865, 2: 0.691, 3: 0.379}.

The integration tests then exposed the non-uniform blackout and reconnection off-by-one bugs
(PROJECT_STATUS 11–12). After the fixes, seed 0 was refit; see below.

## 2026-12-08 — PRE-REGISTRATION: out-of-distribution reconnection faults

Written **before** implementing or running anything. The in-distribution recovery benchmark
found no benefit of validated reintegration over blind trust (BENCHMARK_REPORT weakness 1).
Hypothesis: validation pays off only for faults the fusion network never saw in training.

**New fault types.** They are never sampled for training; the training sampler's list is
frozen explicitly, and a test asserts this.

* `crossed`: miswired / cross-connected channel after maintenance. The sensor delivers fresh,
  clean-looking readings of a *neighbouring machine* in a different condition. Staleness 0,
  no missing samples or clipping, so per-sensor quality indicators have nothing to flag.
  Only cross-modal disagreement can expose it.
* `attenuation`: loose mount, blocked mic or obscured lens. The signal is scaled down by
  (1 − 0.8·severity). Training contains gain *increases* (drift) but never gain loss.

**Protocol.** Identical to `run_recovery_benchmark.py`: seed-0 system, 8 paired runs per
scenario (validated vs blind, same trajectories and noise), 20 warm-up ticks, 30 outage
ticks, 30 evaluation ticks after reconnection; the residual fault persists during evaluation.
For `crossed`, the neighbour machine's condition is CLASSES[(k + 3) % 7], where k is the
monitored condition's index, so it always differs.

Scenarios (fixed now, not changed after seeing results):
1. camera returns cross-wired (`crossed` 1.0)
2. microphone returns cross-wired (`crossed` 1.0)
3. accelerometer returns cross-wired (`crossed` 1.0)
4. camera returns attenuated (`attenuation` 0.8)
5. accelerometer returns attenuated (`attenuation` 0.8)

**Primary metric:** confident-error rate (CONFIDENT but wrong). Secondary: accuracy,
false-alarm rate, time to full trust.

**Decision rule.** Validation is supported if its confident-error rate is lower than blind
trust's in a majority (≥ 3/5) of scenarios, with no scenario where it is worse by more than
0.02. Otherwise the claim is softened in README/pitch. Results are reported whatever they are.

### Outcome (recorded after the run; `recovery_benchmark_ood.json`)

`python scripts/run_recovery_benchmark.py --runs 8 --seed 0 --suite ood` (17 min).

| scenario | confident-error validated | confident-error blind | accuracy validated / blind |
|---|---|---|---|
| camera cross-wired | 0.025 | 0.221 | 0.938 / 0.750 |
| microphone cross-wired | 0.000 | 0.496 | 1.000 / 0.463 |
| accelerometer cross-wired | 0.000 | 0.408 | 0.996 / 0.525 |
| camera attenuated 0.8 | 0.025 | 0.054 | 0.933 / 0.933 |
| accelerometer attenuated 0.8 | 0.000 | 0.000 | 0.996 / 1.000 |

**Decision rule: met.** Lower in 4/5, equal in 1/5, never worse. Mechanism check (4 live runs
per case, 120 ticks): cross-wired → the `agreement` check fails on 89–112/120 ticks;
camera attenuation → the `distribution` check fails on 120/120 ticks. The scenarios were not
modified after seeing results.
