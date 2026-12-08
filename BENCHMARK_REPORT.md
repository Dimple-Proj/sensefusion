# Benchmark Report

All numbers below the AUTO marker are generated from `experiments/results/*.json` by
`scripts/make_report.py`. This analysis section is hand-written and cites those tables.
Reproduce: see "How to reproduce" at the end.

## Setup

* **Data:** simulated motor–pump train (see ARCHITECTURE §3). Held-out test split of 2,100
  samples, 7 balanced classes (chance = 0.143).
* **Scenarios:** 44, all applied to the *raw* signals: clean, 7 missing-sensor combinations,
  21 single-sensor degradations (7 fault types × 3 sensors), 4 compound, 10 graded
  severities, and 1 random mix.
* **Seeds:** 3 (0, 1, 2). Each seed retrains every encoder, estimator and fusion model.
  The dataset and degradations are fixed, so seed variance measures training variance only.
* **Methods:** A single-modality, B static fusion, C naive imputation, D reliability-weighted
  fusion, plus three learned candidates (E, G, H). **SenseFusion** = the candidate chosen on
  validation, plus temperature scaling, Mondrian conformal sets and the abstention policy.
  E (masked early fusion) was selected on all 3 seeds, so SenseFusion and E have identical
  accuracy by construction. Temperature scaling does not change the argmax. SenseFusion's
  added value over E is in calibration, conformal sets and selective prediction.

## Main findings

1. **Robust under degradation.** Over the 21 single-sensor degradations, SenseFusion averages
   0.969 vs 0.806 (static fusion) and 0.925 (reliability-weighted fusion). The gap is largest
   when a sensor is corrupted but still present (e.g. audio noise 0.980 vs 0.410, stuck
   vibration 0.969 vs 0.461). The baselines keep trusting the broken sensor.
2. **Random mixed failures:** 0.887 ± 0.004 vs 0.732 ± 0.009 (static fusion). Seed-0
   bootstrap 95% CI for the gain: +0.146 to +0.182.
3. **Naive imputation is dangerous.** It is the best method on clean data (0.996), but
   collapses when sensors drop (camera + vibration missing: 0.510; audio + vibration: 0.271).
   This is the failure mode SenseFusion is designed to avoid.
4. **Calibration:** on random mixed failures, ECE is 0.018 and NLL 0.292, vs static fusion's
   ECE 0.161 and NLL 1.419. Raw encoder softmax is not calibrated; for example, vision's
   clean-val ECE is 0.135–0.159 before fusion and temperature scaling.
5. **Sensor-health estimation works.** Detecting a degraded signal reaches AUROC ≥ 0.993 for
   every sensor. Predicting whether a sensor's own call is correct reaches 0.80–0.88, vs
   0.60–0.77 for the naive max-softmax score.
6. **Honest abstention under total loss.** With every sensor missing, output is exactly
   uniform, the decision is `NO_EVIDENCE`, and the conformal set holds all 7 classes. When
   camera and microphone are both lost, thermal stress is reported UNAVAILABLE (100%)
   instead of a guessed value.
7. **Conformal coverage holds in distribution.** On random mixed failures (the calibration
   distribution) coverage is 0.93 at the 0.90 target. Under single-sensor scenarios it is
   0.94–0.99.

## Weaknesses and negative results (not hidden)

1. **Validated recovery has a cost on known faults; its benefit is on unknown ones.**
   * *Known fault types (table H):* in all 5 reconnection scenarios, blind trust was as
     accurate or more accurate. For a returning camera, validation caused 3–4% false alarms
     (blind: none) and delayed full trust by 2–15 s. The fusion network was trained on drifted
     and noisy sensors, so it already discounts them.
   * *Pre-registered out-of-distribution faults (table H2, EXPERIMENT_LOG 2026-12-08),* never
     seen in training. Validation lowered the confident-error rate in **4 of 5** scenarios
     and was never worse, which meets the decision rule fixed in advance. A cross-wired
     channel (clean readings of a neighbouring machine) made blind trust confidently wrong on
     22–50% of ticks (accuracy 0.46–0.75). Validation kept it at 0–2.5% (accuracy
     0.94–1.00). On an attenuated camera it was 0.025 vs 0.054 at equal accuracy. On an
     attenuated accelerometer both were 0.
   * *Mechanism (checked on the live engine):* cross-wiring was caught by the cross-sensor
     **agreement** check on 74–93% of evaluation ticks; per-sensor quality checks barely fire
     because the signal is genuinely clean. Attenuation was caught by the **distribution-shift**
     (OOD) check on 100% of ticks.
   * *Honest framing:* validation trades a few seconds of reduced information (and a small
     false-alarm cost) on familiar faults for protection against unfamiliar ones. It is a
     safety net, not an accuracy booster. Evidence is from one seed and 8 paired runs per
     scenario. For persistent OOD faults, "time to full trust" is censored at 15 s because the
     sensor is (correctly) never fully re-admitted.
2. **Learned gating did not win.** Masked early fusion beat both gated variants on
   validation NLL in all 3 seeds (table F). On test, gated MoE is marginally better only
   for double-missing (0.866 vs 0.863, within seed noise). The interpretable gate weights
   are therefore not what drives the production model. Contributions shown in the UI are
   leave-one-sensor-out influence instead.
3. **Two sensors lost:** with camera + microphone lost, SenseFusion is level with static
   fusion (0.812 vs 0.817). The remaining accelerometer is blind to heat, so no fusion rule
   can recover that information. SenseFusion's honest response is lower coverage (0.63)
   with larger conformal sets.
4. **Guarantees break under strong shift.** With noise on all three sensors at once,
   SenseFusion still scores 0.747 ± 0.087 where every baseline is at chance. But
   conformal coverage falls to **0.75** (target 0.90), and the error rate among confident
   calls is **0.122 ± 0.061** (target ≤ 0.05). Missing camera + audio noise also exceeds
   the target (0.067). Coverage is guaranteed only under exchangeability with the
   calibration data.
5. **Not seen-fault-free.** The fusion network trains on the same fault types the benchmark
   tests (at different seeds and samples). The degradation results show robustness to
   *known* fault types, not to novel ones. `intermittent` is tested only live, not in the
   batch benchmark.
6. **Simulated data.** Generators are physics-inspired, not plant measurements. Absolute
   accuracies are not field claims.
7. **Small residual imperfections:** latent-interval coverage is 0.85 for thermal stress on
   clean data (slightly under target). Health and reliability models are fit on one
   degradation plan per seed.

## Live runtime

Measured on the development laptop (Intel Core Ultra 5 125H, CPU only), idle machine, seed 0,
60 ticks: **median 134 ms, p95 178 ms, max 222 ms per tick**. The budget is 500 ms. About 64%
of the time is the 15 ensemble-member forward passes. Under heavy concurrent CPU load,
ticks rose to 1.2–3.8 s. Run the demo on an otherwise idle machine.

## How to reproduce

```bash
python scripts/train_encoders.py --seed S        # S = 0, 1, 2
python scripts/build_degraded.py
python scripts/fit_system.py --seed S
python scripts/run_benchmark.py --seeds S --only-seed
python scripts/run_benchmark.py --seeds 0 1 2 --reuse
python scripts/run_recovery_benchmark.py --runs 8 --seed 0
python scripts/make_report.py
```

<!-- AUTO:BEGIN (scripts/make_report.py) -->
_Generated from `experiments/results/benchmark_summary.json` (2026-12-08 11:48:21); seeds [0, 1, 2]; 2100 held-out test samples per scenario; values are mean ± std over seeds._

### A. Accuracy by failure group (mean over the group's scenarios)

| method | reference | single_missing | double_missing | total_loss | degradation | compound | gradual_noise_audio | gradual_drift_vision | random |
|---|---|---|---|---|---|---|---|---|---|
| A·vision | 0.808 ± 0.010 | – | – | – | 0.666 ± 0.010 | – | 0.808 ± 0.010 | 0.479 ± 0.014 | 0.529 ± 0.008 |
| A·audio | 0.903 ± 0.006 | – | – | – | 0.762 ± 0.009 | – | 0.290 ± 0.004 | 0.903 ± 0.006 | 0.593 ± 0.010 |
| A·vibration | 0.817 ± 0.002 | – | – | – | 0.689 ± 0.002 | – | 0.817 ± 0.002 | 0.817 ± 0.002 | 0.575 ± 0.003 |
| B·static | 0.964 ± 0.003 | 0.946 ± 0.002 | 0.843 ± 0.002 | 0.143 | 0.806 ± 0.005 | 0.561 ± 0.007 | 0.582 ± 0.032 | 0.912 ± 0.018 | 0.732 ± 0.009 |
| C·naive imp. | **0.996 ± 0.001** | 0.843 ± 0.012 | 0.443 ± 0.047 | 0.143 | 0.740 ± 0.002 | 0.389 ± 0.012 | 0.547 ± 0.077 | 0.621 ± 0.043 | 0.626 ± 0.007 |
| D·rel.-weighted | 0.961 ± 0.003 | 0.943 ± 0.001 | 0.843 ± 0.002 | 0.143 | 0.925 ± 0.002 | 0.670 ± 0.002 | 0.923 ± 0.007 | 0.939 ± 0.005 | 0.818 ± 0.005 |
| E·early+masks | 0.989 ± 0.002 | **0.967 ± 0.001** | 0.863 ± 0.008 | 0.143 | **0.969 ± 0.003** | **0.876 ± 0.021** | **0.980 ± 0.003** | **0.975 ± 0.004** | **0.887 ± 0.004** |
| G·gated PoE | 0.979 ± 0.002 | 0.956 ± 0.001 | 0.843 ± 0.002 | 0.143 | 0.961 ± 0.000 | 0.708 ± 0.002 | 0.977 ± 0.002 | 0.959 ± 0.002 | 0.865 ± 0.002 |
| H·gated MoE | 0.981 ± 0.002 | 0.958 ± 0.002 | **0.866 ± 0.003** | 0.143 | 0.964 ± 0.001 | 0.772 ± 0.012 | 0.978 ± 0.002 | 0.961 ± 0.002 | 0.882 ± 0.000 |
| **SenseFusion** | 0.989 ± 0.002 | **0.967 ± 0.001** | 0.863 ± 0.008 | 0.143 | **0.969 ± 0.003** | **0.876 ± 0.021** | **0.980 ± 0.003** | **0.975 ± 0.004** | **0.887 ± 0.004** |

Bold = best in column. `–` = not applicable (e.g. a single-modality model whose sensor is absent).

### B. Every scenario: accuracy (B, C, D, SenseFusion) and SenseFusion's uncertainty behaviour

| scenario | B acc | C acc | D acc | SF acc | SF F1 | coverage | sel. risk | conf. cov. | set size | SF ECE | SF NLL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `clean` | 0.964 ± 0.003 | 0.996 ± 0.001 | 0.961 ± 0.003 | 0.989 ± 0.002 | 0.989 ± 0.002 | 0.99 ± 0.00 | 0.008 ± 0.002 | 0.99 ± 0.00 | 1.00 | 0.005 ± 0.002 | 0.03 ± 0.00 |
| `missing:vision` | 0.932 ± 0.003 | 0.723 ± 0.009 | 0.930 ± 0.002 | 0.942 ± 0.004 | 0.942 ± 0.004 | 0.95 ± 0.00 | 0.037 ± 0.000 | 0.96 ± 0.00 | 1.05 ± 0.00 | 0.011 ± 0.002 | 0.15 ± 0.00 |
| `missing:audio` | 0.961 ± 0.002 | 0.951 ± 0.009 | 0.957 ± 0.001 | 0.987 ± 0.001 | 0.986 ± 0.001 | 0.98 ± 0.00 | 0.008 ± 0.001 | 0.99 ± 0.00 | 1.02 ± 0.00 | 0.013 ± 0.003 | 0.04 ± 0.00 |
| `missing:vibration` | 0.946 ± 0.002 | 0.856 ± 0.039 | 0.942 ± 0.002 | 0.973 ± 0.001 | 0.973 ± 0.002 | 0.97 ± 0.01 | 0.017 ± 0.001 | 0.98 ± 0.00 | 1.02 ± 0.01 | 0.010 ± 0.004 | 0.08 ± 0.01 |
| `missing:vision+audio` | 0.817 ± 0.002 | 0.550 ± 0.079 | 0.817 ± 0.002 | 0.812 ± 0.004 | 0.800 ± 0.005 | 0.63 ± 0.08 | 0.051 ± 0.002 | 0.97 ± 0.01 | 1.37 ± 0.08 | 0.039 ± 0.009 | 0.37 ± 0.01 |
| `missing:vision+vibration` | 0.903 ± 0.006 | 0.510 ± 0.085 | 0.903 ± 0.006 | 0.913 ± 0.005 | 0.912 ± 0.005 | 0.79 ± 0.03 | 0.034 ± 0.005 | 0.97 ± 0.00 | 1.22 ± 0.03 | 0.016 ± 0.005 | 0.24 ± 0.01 |
| `missing:audio+vibration` | 0.808 ± 0.010 | 0.271 ± 0.068 | 0.808 ± 0.010 | 0.863 ± 0.028 | 0.860 ± 0.027 | 0.63 ± 0.13 | 0.047 ± 0.010 | 0.96 ± 0.01 | 1.41 ± 0.14 | 0.035 ± 0.013 | 0.38 ± 0.07 |
| `missing:all` | 0.143 | 0.143 | 0.143 | 0.143 | 0.036 | 0.00 | – | 1.00 | 7.00 | 0.000 | 1.95 |
| `noise:vision` | 0.863 ± 0.036 | 0.764 ± 0.043 | 0.932 ± 0.003 | 0.960 ± 0.001 | 0.959 ± 0.001 | 0.98 ± 0.00 | 0.030 ± 0.000 | 0.96 ± 0.00 | 1.00 | 0.010 ± 0.003 | 0.10 ± 0.00 |
| `noise:audio` | 0.410 ± 0.016 | 0.405 ± 0.082 | 0.908 ± 0.011 | 0.980 ± 0.002 | 0.980 ± 0.002 | 0.99 ± 0.00 | 0.014 ± 0.002 | 0.98 ± 0.00 | 1.00 | 0.013 ± 0.005 | 0.06 ± 0.00 |
| `noise:vibration` | 0.338 ± 0.024 | 0.187 ± 0.026 | 0.917 ± 0.006 | 0.976 ± 0.002 | 0.976 ± 0.002 | 0.98 ± 0.00 | 0.017 ± 0.003 | 0.98 ± 0.00 | 1.00 | 0.011 ± 0.002 | 0.07 ± 0.00 |
| `drift:vision` | 0.909 ± 0.020 | 0.447 ± 0.090 | 0.934 ± 0.006 | 0.973 ± 0.005 | 0.973 ± 0.005 | 0.98 ± 0.00 | 0.019 ± 0.002 | 0.97 ± 0.00 | 1.00 | 0.010 ± 0.002 | 0.07 ± 0.01 |
| `drift:audio` | 0.958 ± 0.004 | 0.979 ± 0.014 | 0.955 ± 0.003 | 0.986 ± 0.002 | 0.986 ± 0.002 | 0.99 ± 0.00 | 0.011 ± 0.003 | 0.99 ± 0.00 | 1.00 | 0.006 ± 0.001 | 0.04 ± 0.01 |
| `drift:vibration` | 0.967 ± 0.001 | 0.991 ± 0.001 | 0.963 ± 0.001 | 0.988 ± 0.002 | 0.988 ± 0.002 | 0.99 ± 0.00 | 0.010 ± 0.003 | 0.99 ± 0.00 | 1.00 | 0.007 ± 0.003 | 0.04 ± 0.01 |
| `stuck:vision` | 0.900 ± 0.013 | 0.833 ± 0.009 | 0.923 ± 0.006 | 0.937 ± 0.008 | 0.935 ± 0.009 | 0.95 ± 0.00 | 0.043 ± 0.007 | 0.94 ± 0.01 | 1.00 | 0.015 ± 0.004 | 0.16 ± 0.01 |
| `stuck:audio` | 0.674 ± 0.057 | 0.677 ± 0.113 | 0.898 ± 0.024 | 0.973 ± 0.009 | 0.973 ± 0.009 | 0.98 ± 0.00 | 0.019 ± 0.008 | 0.97 ± 0.01 | 1.00 | 0.018 ± 0.009 | 0.09 ± 0.01 |
| `stuck:vibration` | 0.461 ± 0.012 | 0.186 ± 0.032 | 0.900 ± 0.004 | 0.969 ± 0.004 | 0.969 ± 0.004 | 0.98 ± 0.01 | 0.024 ± 0.002 | 0.97 ± 0.00 | 1.00 | 0.010 ± 0.005 | 0.09 ± 0.01 |
| `saturation:vision` | 0.859 ± 0.009 | 0.735 ± 0.039 | 0.922 ± 0.002 | 0.936 ± 0.014 | 0.935 ± 0.015 | 0.96 ± 0.00 | 0.047 ± 0.010 | 0.94 ± 0.01 | 1.00 | 0.016 ± 0.006 | 0.16 ± 0.03 |
| `saturation:audio` | 0.959 ± 0.001 | 0.991 ± 0.001 | 0.954 ± 0.003 | 0.988 ± 0.002 | 0.988 ± 0.002 | 0.99 ± 0.00 | 0.008 ± 0.001 | 0.99 ± 0.00 | 1.00 | 0.009 ± 0.002 | 0.04 ± 0.00 |
| `saturation:vibration` | 0.914 ± 0.002 | 0.914 ± 0.004 | 0.936 ± 0.003 | 0.972 ± 0.004 | 0.972 ± 0.004 | 0.98 ± 0.00 | 0.020 ± 0.005 | 0.97 ± 0.00 | 1.00 | 0.007 ± 0.002 | 0.08 ± 0.01 |
| `burst_missing:vision` | 0.922 ± 0.011 | 0.812 ± 0.026 | 0.936 ± 0.004 | 0.959 ± 0.004 | 0.959 ± 0.004 | 0.98 ± 0.01 | 0.032 ± 0.004 | 0.96 ± 0.00 | 1.00 | 0.009 ± 0.001 | 0.11 ± 0.01 |
| `burst_missing:audio` | 0.761 ± 0.006 | 0.796 ± 0.053 | 0.912 ± 0.024 | 0.978 ± 0.003 | 0.978 ± 0.003 | 0.98 ± 0.01 | 0.013 ± 0.005 | 0.98 ± 0.00 | 1.00 | 0.015 ± 0.007 | 0.06 ± 0.01 |
| `burst_missing:vibration` | 0.669 ± 0.028 | 0.446 ± 0.018 | 0.880 ± 0.010 | 0.972 ± 0.001 | 0.972 ± 0.001 | 0.99 ± 0.00 | 0.021 ± 0.000 | 0.97 ± 0.00 | 1.00 | 0.007 ± 0.001 | 0.08 ± 0.00 |
| `random_missing:vision` | 0.964 ± 0.002 | 0.985 ± 0.001 | 0.959 ± 0.003 | 0.982 ± 0.006 | 0.982 ± 0.006 | 0.99 ± 0.00 | 0.014 ± 0.004 | 0.98 ± 0.01 | 1.00 | 0.008 ± 0.001 | 0.05 ± 0.01 |
| `random_missing:audio` | 0.967 ± 0.002 | 0.993 ± 0.001 | 0.963 ± 0.003 | 0.990 ± 0.004 | 0.990 ± 0.004 | 0.99 ± 0.00 | 0.008 ± 0.002 | 0.99 ± 0.00 | 1.00 | 0.006 ± 0.001 | 0.03 ± 0.01 |
| `random_missing:vibration` | 0.938 ± 0.003 | 0.975 ± 0.007 | 0.950 ± 0.001 | 0.981 ± 0.005 | 0.981 ± 0.005 | 0.99 ± 0.00 | 0.014 ± 0.005 | 0.98 ± 0.00 | 1.00 | 0.006 ± 0.001 | 0.05 ± 0.01 |
| `delay:vision` | 0.900 ± 0.013 | 0.833 ± 0.009 | 0.923 ± 0.006 | 0.936 ± 0.007 | 0.935 ± 0.008 | 0.95 ± 0.00 | 0.043 ± 0.007 | 0.94 ± 0.01 | 1.00 | 0.016 ± 0.002 | 0.16 ± 0.01 |
| `delay:audio` | 0.848 ± 0.017 | 0.871 ± 0.028 | 0.906 ± 0.007 | 0.963 ± 0.004 | 0.963 ± 0.004 | 0.97 ± 0.00 | 0.025 ± 0.002 | 0.96 ± 0.00 | 1.00 | 0.020 ± 0.003 | 0.11 ± 0.00 |
| `delay:vibration` | 0.737 ± 0.002 | 0.710 ± 0.003 | 0.850 ± 0.007 | 0.946 ± 0.002 | 0.945 ± 0.003 | 0.95 ± 0.01 | 0.037 ± 0.006 | 0.95 ± 0.00 | 1.00 | 0.015 ± 0.009 | 0.16 ± 0.00 |
| `combo:missing_vision+noise_audio` | 0.355 ± 0.044 | 0.308 ± 0.034 | 0.702 ± 0.024 | 0.826 ± 0.008 | 0.799 ± 0.022 | 0.74 ± 0.02 | 0.067 ± 0.007 | 0.95 ± 0.01 | 1.25 ± 0.02 | 0.042 ± 0.016 | 0.36 ± 0.00 |
| `combo:missing_audio+drift_vibration` | 0.959 ± 0.002 | 0.900 ± 0.007 | 0.953 ± 0.001 | 0.980 ± 0.002 | 0.980 ± 0.002 | 0.98 ± 0.00 | 0.014 ± 0.002 | 0.99 ± 0.00 | 1.02 ± 0.00 | 0.009 ± 0.004 | 0.06 ± 0.01 |
| `combo:drift_vision+missing_vibration` | 0.789 ± 0.053 | 0.199 ± 0.027 | 0.881 ± 0.020 | 0.949 ± 0.002 | 0.948 ± 0.003 | 0.94 ± 0.01 | 0.031 ± 0.003 | 0.97 ± 0.00 | 1.05 ± 0.01 | 0.015 ± 0.009 | 0.15 ± 0.01 |
| `combo:noise_all` | 0.143 | 0.149 ± 0.008 | 0.143 ± 0.000 | 0.747 ± 0.087 | 0.736 ± 0.094 | 0.66 ± 0.07 | 0.122 ± 0.061 | 0.75 ± 0.09 | 1.00 | 0.060 ± 0.007 | 0.64 ± 0.17 |
| `gradual:noise_audio@0.2` | 0.953 ± 0.004 | 0.983 ± 0.005 | 0.956 ± 0.002 | 0.977 ± 0.007 | 0.976 ± 0.008 | 0.99 ± 0.00 | 0.018 ± 0.007 | 0.98 ± 0.01 | 1.00 | 0.009 ± 0.005 | 0.07 ± 0.02 |
| `gradual:drift_vision@0.2` | 0.965 ± 0.002 | 0.994 ± 0.002 | 0.961 ± 0.002 | 0.988 ± 0.003 | 0.988 ± 0.003 | 0.99 ± 0.00 | 0.009 ± 0.001 | 0.99 ± 0.00 | 1.00 | 0.006 ± 0.002 | 0.03 ± 0.00 |
| `gradual:noise_audio@0.4` | 0.762 ± 0.066 | 0.531 ± 0.120 | 0.928 ± 0.012 | 0.980 ± 0.001 | 0.980 ± 0.001 | 0.99 ± 0.00 | 0.016 ± 0.002 | 0.98 ± 0.00 | 1.00 | 0.006 ± 0.001 | 0.06 ± 0.00 |
| `gradual:drift_vision@0.4` | 0.954 ± 0.005 | 0.870 ± 0.053 | 0.951 ± 0.004 | 0.983 ± 0.003 | 0.983 ± 0.003 | 0.99 ± 0.00 | 0.011 ± 0.001 | 0.98 ± 0.00 | 1.00 | 0.007 ± 0.001 | 0.04 ± 0.00 |
| `gradual:noise_audio@0.6` | 0.442 ± 0.015 | 0.419 ± 0.083 | 0.930 ± 0.004 | 0.981 ± 0.002 | 0.981 ± 0.002 | 0.99 ± 0.00 | 0.014 ± 0.001 | 0.98 ± 0.00 | 1.00 | 0.010 ± 0.003 | 0.06 ± 0.00 |
| `gradual:drift_vision@0.6` | 0.927 ± 0.013 | 0.588 ± 0.089 | 0.938 ± 0.003 | 0.978 ± 0.003 | 0.978 ± 0.003 | 0.98 ± 0.00 | 0.016 ± 0.003 | 0.98 ± 0.00 | 1.00 | 0.009 ± 0.001 | 0.06 ± 0.01 |
| `gradual:noise_audio@0.8` | 0.391 ± 0.029 | 0.398 ± 0.084 | 0.924 ± 0.002 | 0.980 ± 0.002 | 0.980 ± 0.002 | 0.99 ± 0.00 | 0.014 ± 0.003 | 0.98 ± 0.00 | 1.00 | 0.013 ± 0.005 | 0.06 ± 0.00 |
| `gradual:drift_vision@0.8` | 0.883 ± 0.029 | 0.358 ± 0.065 | 0.927 ± 0.007 | 0.967 ± 0.005 | 0.966 ± 0.005 | 0.98 ± 0.00 | 0.023 ± 0.004 | 0.97 ± 0.01 | 1.00 | 0.011 ± 0.002 | 0.08 ± 0.01 |
| `gradual:noise_audio@1.0` | 0.362 ± 0.048 | 0.402 ± 0.097 | 0.878 ± 0.025 | 0.980 ± 0.003 | 0.980 ± 0.003 | 0.99 ± 0.00 | 0.015 ± 0.004 | 0.98 ± 0.00 | 1.00 | 0.014 ± 0.006 | 0.06 ± 0.01 |
| `gradual:drift_vision@1.0` | 0.832 ± 0.045 | 0.295 ± 0.014 | 0.917 ± 0.011 | 0.959 ± 0.007 | 0.959 ± 0.007 | 0.98 ± 0.00 | 0.032 ± 0.007 | 0.96 ± 0.01 | 1.00 | 0.011 ± 0.003 | 0.11 ± 0.01 |
| `random_mixed` | 0.732 ± 0.009 | 0.626 ± 0.007 | 0.818 ± 0.005 | 0.887 ± 0.004 | 0.887 ± 0.004 | 0.86 ± 0.00 | 0.043 ± 0.003 | 0.93 ± 0.00 | 1.18 ± 0.01 | 0.018 ± 0.005 | 0.29 ± 0.00 |

*Coverage* = share of samples with a CONFIDENT decision. *Sel. risk* = error rate among them (τ targets ≤ 0.05 on val). *Conf. cov.* = P(true class ∈ conformal set), target 0.90.

### C. Calibration and probabilistic quality (scenario `random_mixed`)

| method | accuracy | NLL | Brier | ECE | macro AUROC | AURC |
|---|---|---|---|---|---|---|
| A·vision | 0.529 ± 0.008 | 1.498 ± 0.047 | 0.616 ± 0.009 | 0.047 ± 0.013 | 0.827 ± 0.002 | 0.299 ± 0.011 |
| A·audio | 0.593 ± 0.010 | 1.563 ± 0.038 | 0.524 ± 0.010 | 0.069 ± 0.015 | 0.863 ± 0.003 | 0.187 ± 0.003 |
| A·vibration | 0.575 ± 0.003 | 1.767 ± 0.027 | 0.560 ± 0.003 | 0.116 ± 0.005 | 0.871 ± 0.001 | 0.343 ± 0.008 |
| B·static | 0.732 ± 0.009 | 1.419 ± 0.048 | 0.426 ± 0.013 | 0.161 ± 0.008 | 0.942 ± 0.001 | 0.163 ± 0.010 |
| C·naive imp. | 0.626 ± 0.007 | 3.656 ± 0.053 | 0.681 ± 0.014 | 0.320 ± 0.008 | 0.914 ± 0.003 | 0.351 ± 0.020 |
| D·rel.-weighted | 0.818 ± 0.005 | 0.541 ± 0.010 | 0.253 ± 0.004 | 0.027 ± 0.006 | 0.975 ± 0.001 | 0.049 ± 0.003 |
| E·early+masks | 0.887 ± 0.004 | 0.296 ± 0.004 | 0.149 ± 0.001 | 0.022 ± 0.001 | 0.991 ± 0.000 | 0.016 ± 0.001 |
| G·gated PoE | 0.865 ± 0.002 | 0.357 ± 0.003 | 0.179 ± 0.001 | 0.026 ± 0.004 | 0.987 ± 0.000 | 0.022 ± 0.001 |
| H·gated MoE | 0.882 ± 0.000 | 0.318 ± 0.006 | 0.161 ± 0.002 | 0.021 ± 0.003 | 0.989 ± 0.001 | 0.019 ± 0.001 |
| **SenseFusion** | 0.887 ± 0.004 | 0.292 ± 0.004 | 0.148 ± 0.002 | 0.018 ± 0.005 | 0.991 ± 0.000 | 0.016 ± 0.001 |

Seed-0 bootstrap 95% CI: SenseFusion accuracy 0.873–0.900; gain over static fusion +0.146 … +0.182.
Decision mix: CONFIDENT 86.2%, AMBIGUOUS 12.0%, INSUFFICIENT_EVIDENCE 0.5%, NO_EVIDENCE 1.3%.

### D. Sensor health and reliability estimators (held-out `random_mixed`)

| modality | health AUROC (detect degradation) | reliability AUROC (predict correctness) | max-softmax AUROC (baseline) | reliability Brier |
|---|---|---|---|---|
| vision | 0.993 | 0.796 ± 0.001 | 0.662 ± 0.018 | 0.176 ± 0.002 |
| audio | 1.000 ± 0.000 | 0.878 ± 0.010 | 0.774 ± 0.010 | 0.127 ± 0.004 |
| vibration | 0.999 | 0.865 ± 0.001 | 0.600 ± 0.005 | 0.137 ± 0.001 |

### E. Latent state estimation (seed 0)

| scenario | variable | MAE | 90% interval coverage | half-width | OBSERVED / INFERRED / UNAVAILABLE |
|---|---|---|---|---|---|
| `clean` | bearing_wear | 0.024 | 0.88 | 0.046 | 100% / 0% / 0% |
| `clean` | imbalance | 0.018 | 0.88 | 0.035 | 100% / 0% / 0% |
| `clean` | lubrication_loss | 0.020 | 0.91 | 0.041 | 100% / 0% / 0% |
| `clean` | thermal_stress | 0.060 | 0.85 | 0.096 | 100% / 0% / 0% |
| `clean` | load | 0.018 | 0.95 | 0.043 | 100% / 0% / 0% |
| `missing:vision` | bearing_wear | 0.024 | 0.89 | 0.047 | 100% / 0% / 0% |
| `missing:vision` | imbalance | 0.018 | 0.91 | 0.036 | 100% / 0% / 0% |
| `missing:vision` | lubrication_loss | 0.020 | 0.93 | 0.043 | 100% / 0% / 0% |
| `missing:vision` | thermal_stress | 0.113 | 0.83 | 0.172 | 99% / 0% / 1% |
| `missing:vision` | load | 0.017 | 0.97 | 0.045 | 100% / 0% / 0% |
| `missing:vision+audio` | bearing_wear | 0.026 | 0.94 | 0.060 | 100% / 0% / 0% |
| `missing:vision+audio` | imbalance | 0.020 | 0.93 | 0.042 | 100% / 0% / 0% |
| `missing:vision+audio` | lubrication_loss | 0.021 | 0.97 | 0.054 | 100% / 0% / 0% |
| `missing:vision+audio` | thermal_stress | 0.166 | 0.88 | 0.307 | 0% / 0% / 100% |
| `missing:vision+audio` | load | 0.017 | 0.98 | 0.050 | 100% / 0% / 0% |
| `missing:audio+vibration` | bearing_wear | 0.144 | 0.85 | 0.256 | 0% / 39% / 61% |
| `missing:audio+vibration` | imbalance | 0.073 | 0.88 | 0.129 | 100% / 0% / 0% |
| `missing:audio+vibration` | lubrication_loss | 0.071 | 0.90 | 0.133 | 100% / 0% / 0% |
| `missing:audio+vibration` | thermal_stress | 0.053 | 0.94 | 0.114 | 100% / 0% / 0% |
| `missing:audio+vibration` | load | 0.066 | 0.89 | 0.138 | 100% / 0% / 0% |
| `random_mixed` | bearing_wear | 0.072 | 0.90 | 0.170 | 67% / 6% / 28% |
| `random_mixed` | imbalance | 0.065 | 0.90 | 0.132 | 81% / 0% / 19% |
| `random_mixed` | lubrication_loss | 0.067 | 0.91 | 0.153 | 81% / 0% / 19% |
| `random_mixed` | thermal_stress | 0.106 | 0.90 | 0.235 | 67% / 0% / 33% |
| `random_mixed` | load | 0.089 | 0.91 | 0.164 | 81% / 0% / 19% |

### F. Fusion model selection (validation NLL after temperature scaling; lower is better)

| seed | E early+masks | G gated PoE | H gated MoE | selected | T | τ |
|---|---|---|---|---|---|---|
| 0 | 0.3145 | 0.3707 | 0.3260 | `early_masked` | 1.282 | 0.630 |
| 1 | 0.3090 | 0.3723 | 0.3335 | `early_masked` | 1.233 | 0.620 |
| 2 | 0.3002 | 0.3642 | 0.3176 | `early_masked` | 1.170 | 0.620 |

### G. Independent modality encoders (clean val split, 7 classes)

| seed | modality | acc | macro-F1 | ECE | latent R² (wear, imbalance, lubrication, thermal, load) |
|---|---|---|---|---|---|
| 0 | vibration | 0.826 | 0.823 | 0.036 | 0.98, 0.99, 0.98, 0.18, 0.99 |
| 0 | vision | 0.814 | 0.807 | 0.154 | 0.46, 0.91, 0.89, 0.93, 0.86 |
| 0 | audio | 0.901 | 0.899 | 0.056 | 0.94, 0.95, 0.95, 0.74, 0.86 |
| 1 | vision | 0.790 | 0.783 | 0.159 | 0.29, 0.89, 0.84, 0.93, 0.86 |
| 1 | audio | 0.904 | 0.902 | 0.044 | 0.95, 0.95, 0.95, 0.73, 0.86 |
| 1 | vibration | 0.826 | 0.824 | 0.037 | 0.98, 0.99, 0.99, 0.17, 0.99 |
| 2 | vision | 0.813 | 0.807 | 0.135 | 0.58, 0.92, 0.89, 0.93, 0.86 |
| 2 | audio | 0.895 | 0.893 | 0.078 | 0.95, 0.94, 0.95, 0.74, 0.86 |
| 2 | vibration | 0.810 | 0.807 | 0.050 | 0.98, 0.99, 0.99, 0.18, 0.99 |

### H. Recovery (in-distribution faults): validated reintegration vs blind trust (seed 0, 8 paired runs)

| sensor returns… | policy | accuracy after | confident-error rate | false-alarm rate | time to full trust (s) |
|---|---|---|---|---|---|
| camera returns clean | validated | 0.967 ± 0.094 | 0.017 ± 0.047 | 0.033 ± 0.067 | 6.1 ± 5.7 |
| camera returns clean | blind | 1.000 | 0.000 | 0.000 | 0.0 |
| camera returns mis-calibrated (drift 0.6) | validated | 0.950 ± 0.128 | 0.021 ± 0.059 | 0.042 ± 0.083 | 8.2 ± 6.3 |
| camera returns mis-calibrated (drift 0.6) | blind | 1.000 | 0.000 | 0.000 | 0.0 |
| accelerometer returns drifting (drift 0.7) | validated | 1.000 | 0.000 | 0.000 | 10.5 ± 5.1 |
| accelerometer returns drifting (drift 0.7) | blind | 1.000 | 0.000 | 0.000 | 0.0 |
| accelerometer returns noisy (noise 0.7) | validated | 0.996 ± 0.012 | 0.000 | 0.000 | 15.0 |
| accelerometer returns noisy (noise 0.7) | blind | 0.996 ± 0.012 | 0.000 | 0.000 | 0.0 |
| microphone returns clean | validated | 1.000 | 0.000 | 0.000 | 2.3 ± 0.9 |
| microphone returns clean | blind | 1.000 | 0.000 | 0.000 | 0.0 |

Paired runs (identical trajectories & sensor noise). Metrics over the 30 ticks (15 s) after reconnection. Confident-error rate = share of ticks with a CONFIDENT but wrong decision. False-alarm rate = confident abnormal call while the machine is normal (normal-condition runs only). Time to full trust is censored at the window.

### H2. Recovery (pre-registered OUT-OF-DISTRIBUTION faults, never seen in training): validated reintegration vs blind trust (seed 0, 8 paired runs)

| sensor returns… | policy | accuracy after | confident-error rate | false-alarm rate | time to full trust (s) |
|---|---|---|---|---|---|
| camera returns cross-wired | validated | 0.938 ± 0.151 | 0.025 ± 0.071 | 0.050 ± 0.100 | 15.0 |
| camera returns cross-wired | blind | 0.750 ± 0.301 | 0.221 ± 0.280 | 0.050 ± 0.064 | 0.0 |
| microphone returns cross-wired | validated | 1.000 | 0.000 | 0.000 | 15.0 |
| microphone returns cross-wired | blind | 0.463 ± 0.431 | 0.496 ± 0.445 | 0.650 ± 0.443 | 0.0 |
| accelerometer returns cross-wired | validated | 0.996 ± 0.012 | 0.000 | 0.000 | 13.4 ± 4.6 |
| accelerometer returns cross-wired | blind | 0.525 ± 0.390 | 0.408 ± 0.362 | 0.458 ± 0.274 | 0.0 |
| camera returns attenuated (0.8) | validated | 0.933 ± 0.150 | 0.025 ± 0.071 | 0.050 ± 0.100 | 15.0 |
| camera returns attenuated (0.8) | blind | 0.933 ± 0.189 | 0.054 ± 0.153 | 0.000 | 0.0 |
| accelerometer returns attenuated (0.8) | validated | 0.996 ± 0.012 | 0.000 | 0.000 | 15.0 |
| accelerometer returns attenuated (0.8) | blind | 1.000 | 0.000 | 0.000 | 0.0 |

Paired runs (identical trajectories & sensor noise). Metrics over the 30 ticks (15 s) after reconnection. Confident-error rate = share of ticks with a CONFIDENT but wrong decision. False-alarm rate = confident abnormal call while the machine is normal (normal-condition runs only). Time to full trust is censored at the window.

### I. Runtime

Batch fusion + calibration + conformal + latent status: 0.060 ± 0.056 ms per sample (CPU, batched). Live single-sample tick latency is reported in the analysis section.
<!-- AUTO:END -->
