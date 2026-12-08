"""FastAPI application: REST control + WebSocket live stream."""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.config import CLASSES, LATENT_VARS, MODALITIES, RESULTS_DIR
from app.inference.system import SenseFusionSystem
from app.runtime.engine import DT, Engine
from app.sensors.degradation import FAULT_TYPES
from app.storage.db import Store

SEED = int(os.environ.get("SENSEFUSION_SEED", "0"))


class FaultIn(BaseModel):
    modality: str
    type: str
    severity: float = Field(0.7, ge=0, le=1)
    ramp_s: float = Field(0, ge=0, le=120)
    duration_s: Optional[float] = Field(None, gt=0, le=600)


class ControlIn(BaseModel):
    running: Optional[bool] = None
    speed: Optional[float] = Field(None, gt=0.1, le=8)
    condition: Optional[str] = None
    reset: Optional[bool] = None
    validated_recovery: Optional[bool] = None


class ExperimentIn(BaseModel):
    name: str
    notes: Optional[str] = None


# ---------------------------------------------------------------- demo scenarios
SCENARIOS = {
    "camera_loss": {"title": "Camera disconnect", "faults": [("vision", "disconnect", 1.0, 0)]},
    "mic_noise": {"title": "Microphone noise (gradual)", "faults": [("audio", "noise", 0.9, 20)]},
    "vibration_drift": {"title": "Accelerometer drift", "faults": [("vibration", "drift", 0.8, 15)]},
    "thermal_drift_trap": {"title": "Thermal calibration drift (mimics overheating)",
                           "faults": [("vision", "drift", 0.8, 0)]},
    "latency": {"title": "Audio latency", "faults": [("audio", "delay", 0.8, 0)]},
    "intermittent": {"title": "Intermittent vibration link", "faults": [("vibration", "intermittent", 0.6, 0)]},
    "double_failure": {"title": "Camera + accelerometer lost",
                       "faults": [("vision", "disconnect", 1.0, 0), ("vibration", "disconnect", 1.0, 0)]},
    "total_blackout": {"title": "All sensors lost",
                       "faults": [(m, "disconnect", 1.0, 0) for m in MODALITIES]},
    "degraded_everything": {"title": "Everything degraded",
                            "faults": [("vision", "random_missing", 0.6, 0), ("audio", "noise", 0.6, 0),
                                       ("vibration", "saturation", 0.6, 0)]},
}


class Runtime:
    def __init__(self):
        self.store = Store()
        self.system = SenseFusionSystem.load(SEED)
        self.engine = Engine(self.system, self.store)
        self.clients: set[WebSocket] = set()
        self.loop_task = None

    async def loop(self):
        while True:
            t0 = time.perf_counter()
            if self.engine.running:
                frame = await asyncio.to_thread(self.engine.step)
                if self.clients:
                    msg = json.dumps({"type": "frame", "data": frame})
                    dead = []
                    for ws in list(self.clients):
                        try:
                            await ws.send_text(msg)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        self.clients.discard(ws)
            el = time.perf_counter() - t0
            await asyncio.sleep(max(0.02, DT / self.engine.speed - el))


RT: Runtime | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global RT
    RT = Runtime()
    RT.loop_task = asyncio.create_task(RT.loop())
    yield
    RT.loop_task.cancel()


app = FastAPI(title="SenseFusion API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _rt() -> Runtime:
    if RT is None:
        raise HTTPException(503, "runtime not ready")
    return RT


@app.get("/api/health")
def health():
    return {"status": "ok", "tick": RT.engine.tick if RT else None}


@app.get("/api/system")
def system_info():
    rt = _rt()
    s = rt.system
    def _load(name):
        p = RESULTS_DIR / name
        return json.loads(p.read_text()) if p.exists() else None
    return {
        "classes": CLASSES, "modalities": MODALITIES, "latent_vars": LATENT_VARS, "fault_types": FAULT_TYPES,
        "seed": SEED, "selected_fusion": s.selected, "temperature": s.temp.T,
        "conformal_alpha": s.conformal.alpha, "conformal_qhat": s.conformal.qhat,
        "abstention_tau": s.policy.tau, "latent_r2": s.r2, "ood_threshold": s.ood_threshold,
        "selection": s.selection_report, "encoders": _load(f"encoders_seed{SEED}.json"),
        "scenarios": {k: v["title"] for k, v in SCENARIOS.items()}, "tick_seconds": DT,
    }


@app.get("/api/state")
def state():
    return _rt().engine.last_frame


@app.post("/api/sim/control")
def control(c: ControlIn):
    e = _rt().engine
    if c.reset:
        e.reset(validated_recovery=True if c.validated_recovery is None else c.validated_recovery)
    elif c.validated_recovery is not None:
        e.life.validated = c.validated_recovery
    if c.running is not None:
        e.running = c.running
    if c.speed is not None:
        e.speed = c.speed
    if c.condition is not None:
        if c.condition != "auto" and c.condition not in CLASSES:
            raise HTTPException(400, "unknown condition")
        e.proc.set_condition(c.condition)
        e._event("condition_change", None, f"operator set machine condition: {c.condition}")
    return {"running": e.running, "speed": e.speed, "mode": e.proc.mode, "condition": e.proc.condition,
            "validated_recovery": e.life.validated}


@app.get("/api/faults")
def list_faults():
    e = _rt().engine
    return {"active": [f.to_dict(e.tick) for f in e.faults.values()], "history": _rt().store.faults()}


@app.post("/api/faults")
def add_fault(f: FaultIn):
    try:
        return _rt().engine.add_fault(f.modality, f.type, f.severity, f.ramp_s, f.duration_s)
    except ValueError as ex:
        raise HTTPException(400, str(ex))


@app.delete("/api/faults/{fid}")
def remove_fault(fid: str):
    if not _rt().engine.remove_fault(fid):
        raise HTTPException(404, "no such fault")
    return {"removed": fid}


@app.post("/api/sensors/{modality}/restore")
def restore(modality: str):
    if modality not in MODALITIES:
        raise HTTPException(404)
    _rt().engine.restore(modality)
    return {"restored": modality}


@app.post("/api/sensors/restore_all")
def restore_all():
    for m in MODALITIES:
        _rt().engine.restore(m)
    return {"restored": MODALITIES}


@app.post("/api/sensors/{modality}/recalibrate")
def recalibrate(modality: str):
    if modality not in MODALITIES:
        raise HTTPException(404)
    _rt().engine.recalibrate(modality)
    return {"revalidating": modality}


@app.post("/api/scenarios/{name}")
def run_scenario(name: str):
    if name not in SCENARIOS:
        raise HTTPException(404)
    e = _rt().engine
    out = []
    for (m, t, s, ramp) in SCENARIOS[name]["faults"]:
        out.append(e.add_fault(m, t, s, ramp))
    return {"scenario": name, "faults": out}


@app.get("/api/events")
def events(limit: int = 100):
    return _rt().store.events(limit)


@app.get("/api/recoveries")
def recoveries(limit: int = 50):
    rt = _rt()
    live = [L.to_dict() for L in rt.engine.life.s.values()]
    return {"records": rt.store.recoveries(limit), "lifecycle": live}


@app.post("/api/experiments")
def snapshot(x: ExperimentIn):
    rt = _rt()
    f = rt.engine.last_frame
    if f is None:
        raise HTTPException(409, "no frame yet")
    cfg = {"faults": f["faults"], "condition": f["control"]}
    summary = {"fusion": f["fusion"], "latent": f["latent"],
               "sensors": {m: {k: f["sensors"][m][k] for k in ("present", "health", "reliability",
                                                              "contribution", "trust")}
                           | {"state": f["sensors"][m]["lifecycle"]["state"]} for m in MODALITIES},
               "oracle": f["evaluation_oracle"], "tick": f["tick"], "notes": x.notes}
    return {"id": rt.store.add_experiment(x.name, cfg, summary)}


@app.get("/api/experiments")
def experiments():
    return _rt().store.experiments()


@app.get("/api/benchmarks")
def benchmarks():
    p = RESULTS_DIR / "benchmark_summary.json"
    if not p.exists():
        raise HTTPException(404, "benchmark not run yet: python scripts/run_benchmark.py")
    return json.loads(p.read_text())


@app.get("/api/benchmarks/recovery")
def recovery_bench():
    p = RESULTS_DIR / "recovery_benchmark.json"
    if not p.exists():
        raise HTTPException(404, "recovery benchmark not run yet: python scripts/run_recovery_benchmark.py")
    return json.loads(p.read_text())


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    rt = _rt()
    rt.clients.add(ws)
    try:
        if rt.engine.last_frame:
            await ws.send_text(json.dumps({"type": "frame", "data": rt.engine.last_frame}))
        while True:
            await ws.receive_text()          # keepalive; control goes through REST
    except WebSocketDisconnect:
        pass
    finally:
        rt.clients.discard(ws)
