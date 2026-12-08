"""Integration tests against the trained seed-0 system (skipped if not trained yet).

These check behaviour, not just shapes:
  * the runtime produces calibrated outputs and explicit statuses,
  * a disconnected sensor gets zero weight and its directly-observed variables stop
    being OBSERVED,
  * losing every sensor yields NO_EVIDENCE (abstention), never a confident guess,
  * a reconnected sensor is not trusted immediately under validated recovery,
  * the REST API + WebSocket work end-to-end.
"""
import os
import tempfile

import numpy as np
import pytest

from app.core.config import ARTIFACTS_DIR, MODALITIES

pytestmark = pytest.mark.skipif(not (ARTIFACTS_DIR / "seed_0" / "system.joblib").exists(),
                                reason="seed 0 system not trained")


@pytest.fixture(scope="module")
def system():
    from app.inference.system import SenseFusionSystem
    return SenseFusionSystem.load(0)


def _engine(system, validated=True):
    from app.runtime.engine import Engine
    e = Engine(system, store=None, validated_recovery=validated, seed=11)
    e.proc.set_condition("normal")
    return e


def test_frame_contract(system):
    e = _engine(system)
    f = e.step()
    assert abs(sum(f["fusion"]["probs"].values()) - 1) < 1e-3
    assert f["fusion"]["decision"] in ("CONFIDENT", "AMBIGUOUS", "INSUFFICIENT_EVIDENCE", "NO_EVIDENCE")
    for l in f["latent"]:
        assert l["status"] in ("OBSERVED", "INFERRED", "UNAVAILABLE")
        assert l["interval"][0] <= l["estimate"] <= l["interval"][1]
    assert "never a model input" in f["evaluation_oracle"]["note"]


def test_disconnect_zeroes_contribution_and_changes_status(system):
    e = _engine(system)
    for _ in range(12):
        e.step()
    e.add_fault("vision", "disconnect", 1.0)
    for _ in range(3):
        f = e.step()
    v = f["sensors"]["vision"]
    assert not v["present"] and v["contribution"] == 0 and v["lifecycle"]["state"] == "UNAVAILABLE"
    thermal = next(l for l in f["latent"] if l["name"] == "thermal_stress")
    # vibration is blind to thermal stress and audio is only indirect => no direct observation
    assert "vision" not in thermal["supporting"]
    assert thermal["status"] in ("INFERRED", "UNAVAILABLE") or thermal["supporting"] == ["audio"]


def test_total_blackout_abstains(system):
    e = _engine(system)
    for _ in range(5):
        e.step()
    for m in MODALITIES:
        e.add_fault(m, "disconnect", 1.0)
    f = e.step()
    assert f["fusion"]["decision"] == "NO_EVIDENCE"
    assert not f["fusion"]["trustworthy"]
    p = np.array(list(f["fusion"]["probs"].values()))
    assert p.max() - p.min() < 1e-6          # exactly uniform: no fabricated evidence
    for _ in range(80):                       # history fades: variables eventually unavailable
        f = e.step()
    assert all(l["status"] == "UNAVAILABLE" for l in f["latent"])


def test_validated_reintegration_is_gradual(system):
    e = _engine(system, validated=True)
    for _ in range(10):
        e.step()
    fid = e.add_fault("audio", "disconnect", 1.0)["id"]
    for _ in range(5):
        e.step()
    e.remove_fault(fid)
    f = e.step()
    assert f["sensors"]["audio"]["lifecycle"]["state"] == "RECOVERING"
    assert f["sensors"]["audio"]["trust"] < 1.0
    trusts = [e.step()["sensors"]["audio"]["trust"] for _ in range(20)]
    assert trusts[-1] == 1.0 and len(e.life.records) == 1
    assert e.life.records[0]["recovery_ticks"] >= 2


def test_blind_policy_trusts_immediately(system):
    e = _engine(system, validated=False)
    for _ in range(5):
        e.step()
    fid = e.add_fault("audio", "disconnect", 1.0)["id"]
    e.step()
    e.remove_fault(fid)
    f = e.step()
    assert f["sensors"]["audio"]["trust"] == 1.0


def test_api_end_to_end(monkeypatch):
    monkeypatch.setenv("SENSEFUSION_DB", os.path.join(tempfile.mkdtemp(), "t.sqlite3"))
    import importlib
    import app.core.config as cfg
    importlib.reload(cfg)
    import app.storage.db as db
    importlib.reload(db)
    import app.api.server as srv
    importlib.reload(srv)
    from fastapi.testclient import TestClient
    with TestClient(srv.app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        info = c.get("/api/system").json()
        assert info["selected_fusion"] in ("early_masked", "gated_poe", "gated_moe_joint")
        r = c.post("/api/faults", json={"modality": "vision", "type": "noise", "severity": 0.5})
        assert r.status_code == 200
        fid, injected_at = r.json()["id"], r.json()["start_tick"]
        assert c.post("/api/faults", json={"modality": "nose", "type": "noise"}).status_code == 400
        with c.websocket_connect("/ws/stream") as ws:
            # the first message is the last frame computed (possibly before the injection);
            # every frame computed after the injection must carry the fault
            for _ in range(20):
                msg = ws.receive_json()
                assert msg["type"] == "frame"
                if msg["data"]["tick"] > injected_at:
                    break
            assert msg["data"]["tick"] > injected_at
            assert [f["id"] for f in msg["data"]["sensors"]["vision"]["faults"]] == [fid]
        assert c.delete(f"/api/faults/{fid}").status_code == 200
        assert c.post("/api/scenarios/camera_loss").status_code == 200
        assert c.post("/api/experiments", json={"name": "t"}).status_code == 200
        assert len(c.get("/api/experiments").json()) == 1
        assert any(e["kind"] == "fault_injected" for e in c.get("/api/events").json())
