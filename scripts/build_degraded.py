"""Pre-compute (and cache) all degraded processed datasets. Model-independent."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.evaluation.benchmark import scenario_batches
from app.evaluation.data import degraded_batches
from app.evaluation.scenarios import build_scenarios

t0 = time.time()
for split, seed in [("fusion_train", 1000), ("val", 2000), ("calib", 3000)]:
    degraded_batches(split, 2, seed)
    print(split, f"{time.time() - t0:.0f}s", flush=True)
for name, spec in build_scenarios().items():
    scenario_batches(name, spec)
    print(name, f"{time.time() - t0:.0f}s", flush=True)
