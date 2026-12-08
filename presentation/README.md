# SenseFusion pitch deck

`SenseFusion_Hackathon_Presentation.pptx` contains 16 widescreen (16:9) slides, built natively and editable in PowerPoint. A PDF export sits next to it.

| # | Slide | # | Slide |
|---|---|---|---|
| 1 | Cover | 9 | Adaptive multimodal fusion |
| 2 | The problem | 10 | Missing-modality intelligence |
| 3 | Why existing approaches fall short | 11 | Uncertainty and abstention |
| 4 | Our solution | 12 | Sensor Failure Battlefield demo |
| 5 | Use case: motor–pump train | 13 | Recovery and recalibration (OOD result) |
| 6 | Three modalities | 14 | Benchmark results |
| 7 | System architecture | 15 | Impact and future scope |
| 8 | Sensor reliability | 16 | Thank you |

Each slide has speaker notes.

## Regenerating

```bash
cd presentation/build
npm install                     # pptxgenjs, sharp, react-icons
PPTX_SKILL=<path to the pptx skill> node build_deck.js
```

The build reads every metric from `experiments/results/benchmark_summary.json`, `recovery_benchmark.json` and `recovery_benchmark_ood.json`. No number on a slide is typed by hand, so rerunning the benchmarks and rebuilding updates the deck.

## Placeholders and illustrative content

* **Placeholder:** the team line on slide 1 (`Team: [Team name] · [Member names]`). Replace it before presenting.
* **Real screenshots** of the running app (`assets/screens/`): slide 9 (live signal-flow graph) and slide 12 (Failure Battlefield). They were captured with the camera disconnected and the microphone noisy.
* **Illustrative (not data):**
  * the sensor/fusion-core diagrams (slides 1, 2, 4, 16);
  * the machine drawing (slide 5);
  * the thermal frame, spectrogram and vibration trace on slide 6, which are stylised renderings;
  * the architecture and timeline diagrams;
  * the application map on slide 15.
* **Charts:** the slide 13 and 14 charts are native PowerPoint charts built from the benchmark JSON.

## Deliberately left out

* Accuracy claims on real plant data: all data are simulated, and the deck says so.
* Gated fusion as the deployed model: it was built but lost model selection on all seeds. Slide 9 says so.
* A recovery-time headline: time-to-full-trust is censored at 15 s in the recovery benchmark.
* Slide 14 includes a "where it does not win" box: clean data, camera + mic lost, and total loss.

The repository link on slide 16 points to a **private** repo. Make it public or grant access before showing it.
