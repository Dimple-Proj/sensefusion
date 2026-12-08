# SenseFusion â€” Project Status

_Last updated: 2026-12-08_

## Current phase

**Phase 9 (competition readiness).** Benchmarking (phase 8) is complete. All phases
have been re-run end to end on the fixed code for 3 seeds; the full test suite passes.

## Audit of 2026-12-08 (resumed session)

The previous session wrote the code for every phase. It was interrupted during the training
pipeline, and no claim in the README had been backed by a run yet.

| # | Finding | Severity | Resolution |
|---|---|---|---|
| 1 | Audio encoder never trained; `encoders_seed0.json` held only vibration. `load_encoders()` reads every modality and would crash, so the system was never fitted (no `system.joblib`). | **Blocker** | Retraining all encoders for seeds 0, 1, 2 |
| 2 | Health/reliability GBMs were fit on `fusion_train`, and the fusion networks were then trained on the GBMs' *in-sample* outputs for the same rows (stacking leakage). The gate would learn to over-trust reliability values sharper than those seen at test time. | **Method** | 5-fold out-of-fold estimates, grouped by `sample_id` (`reliability/estimator.py`). New regression test. |
| 3 | 6 integration tests were silently skipped (no trained system) | High | Will run after `fit_system` |
| 4 | `BENCHMARK_REPORT.md` (linked from the README), `PROJECT_STATUS.md` and `EXPERIMENT_LOG.md` were missing | High | STATUS and LOG created; REPORT written from real results once the benchmark finishes |
| 5 | README claimed 40 benchmark scenarios; `build_scenarios()` defines 44 | Low | Fixed |
| 6 | ARCHITECTURE said `AMBIGUOUS` = 2â€“3 class set; code also labels low-confidence singletons `AMBIGUOUS` | Low | Doc fixed to match code |
| 7 | `quality.py` raised RuntimeWarning on frames with all-NaN reference rows | Low | Guarded; values unchanged |
| 8 | Degraded-dataset cache incomplete (stopped at `stuck:vision`) | Medium | `build_degraded.py` re-run |
| 9 | Frontend production bundle is 852 kB (Vite warns at 500 kB) | Cosmetic | Fixed: vendor chunks (largest 422 kB) |
| 10 | Workspace is not a git repository | Info | **Fixed**: git repository created and pushed to a private GitHub repo (Dimple-Proj/sensefusion) |
| 11 | **Total blackout was not uniform.** The selected method (early fusion) returned p âˆˆ [0.117, 0.162] with zero sensors, which is fabricated evidence. Exposed by an integration test that had never run. | **High** | No-evidence rows forced to exactly uniform for every SenseFusion candidate (`system.raw_logits`). Baseline C keeps its failure mode on purpose. Regression test added. Seed 0 refit. |
| 12 | **Reconnection off-by-one.** The engine read trust *before* the lifecycle manager saw the reconnection, so on that tick even the *blind* baseline ignored the returning sensor. This biased the validated-vs-blind recovery A/B. | **Medium** | New `LifecycleManager.presence()` runs before fusion. Regression test added. |
| 13 | API test raced the WebSocket snapshot (the frame sent on connect predates the fault injection) | Low (test bug) | Test waits for a post-injection frame and checks the exact fault id |
| 14 | The old `encoders_seed0.json` vibration entry (acc 0.975, thermal RÂ² 0.87) came from an earlier generator version. Current-code vibration cannot separate normal from overheating (GBM probe: 0.48). | Info | Superseded by retraining. Caches verified bit-identical to the current generators. |
| 15 | Docs: vision bearing-wear RÂ² is 0.46 (doc said â‰ˆ0.05). Audio thermal-stress RÂ² is 0.74 (â‰¥ 0.6 direct threshold), so thermal stays **OBSERVED via audio** when only the camera is lost. The README demo step 3 is wrong about that. | Medium (claims) | Fixed (README demo step 3, ARCHITECTURE table), verified on the live engine |

Checked and **not** a problem: the frontend has no hardcoded metrics (all numbers come from
the WebSocket or the benchmark JSON). Benchmark Lab JSON keys match `run_benchmark.py`. The
test split is used only in `evaluation/`. Ground truth reaches the frame only under
`evaluation_oracle`. `tsc` and `vite build` succeed.

## Test results

* Full suite: **35 passed** (29 unit + 6 integration; re-run after the OOD-fault change, 2026-12-08). The integration tests first
  ran against the fitted system and exposed findings 11â€“13.
* Frontend: `tsc -b` clean; `vite build` succeeds with no warnings.

## Pipeline state

Complete for seeds 0, 1, 2: encoders, `fit_system`, per-seed benchmark, 3-seed aggregation,
and the recovery benchmark (seed 0). BENCHMARK_REPORT.md contains the generated tables for
all 3 seeds plus a hand-written analysis that states the weaknesses.

The 2026-12-08 memory-pressure interruption (seed-2 job killed at start) was resolved by
re-running it on a freer machine. Seed-2 fit took 120 s uncontended.

Live tick latency on an idle machine: median 134 ms, p95 178 ms (budget 500 ms).

## Open items / next actions

1. ~~Validated recovery showed no benefit~~ **Resolved 2026-12-08.** A pre-registered
   out-of-distribution experiment (new fault types `crossed`, `attenuation`, never used in
   training) met its decision rule: validation lowered confident errors in 4/5 scenarios and
   was never worse. Report, README demo step 6 and Battlefield buttons updated. The cost on
   familiar faults remains documented.
2. ~~`git init` and a first commit~~ (done: private repo Dimple-Proj/sensefusion).
3. Optional: add `intermittent` to the batch benchmark.

## Live-engine demo verification (seed 0, 3 runs)

Camera lost â†’ stays CONFIDENT, thermal OBSERVED via audio. Camera + microphone lost â†’
AMBIGUOUS, thermal INFERRED. Thermal drift trap â†’ detected, re-zeroed and quarantined in
3/3 runs. README demo script updated to match.

## How to resume

Read this file, then EXPERIMENT_LOG.md. Every step is an idempotent script in `scripts/`.
Caches in `datasets/generated` and artifacts in `experiments/artifacts/seed_N` are reused.
