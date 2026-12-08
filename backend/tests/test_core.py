"""Fast unit tests for simulation, degradation, quality, fusion masking and calibration."""
import numpy as np
import pytest
import torch

from app.core.config import CLASSES, MODALITIES, N_CLASSES, rng_for
from app.encoders.features import extract, inpaint_nan_2d, interp_nan_1d
from app.fusion.methods import GatedFusion, _t, static_poe
from app.reliability.quality import N_QUALITY, QUALITY_NAMES, quality_vector
from app.sensors.degradation import FAULT_TYPES, FaultSpec, apply_faults
from app.simulation.generators import GENERATORS
from app.simulation.latent import MachineState, label_from_state, sample_state
from app.uncertainty.calibration import AbstentionPolicy, MondrianConformal, TemperatureScaler
from app.uncertainty.metrics import ece, ensemble_decomposition, softmax

Q = {n: i for i, n in enumerate(QUALITY_NAMES)}


# ------------------------------------------------------------------ simulation
@pytest.mark.parametrize("cls", range(N_CLASSES))
def test_sampled_state_has_requested_label(cls):
    rng = np.random.default_rng(cls)
    for _ in range(50):
        assert label_from_state(sample_state(rng, cls)) == cls


def test_generators_deterministic_and_finite():
    s = MachineState()
    for m, g in GENERATORS.items():
        a, b = g(s, rng_for(1, 2, 3)), g(s, rng_for(1, 2, 3))
        assert np.array_equal(a, b), m
        assert np.isfinite(a).all(), m


def test_latent_drives_observations():
    """Physically meaningful couplings: imbalance raises 1x vibration, overheating
    raises thermal frame temperature, bearing wear raises vibration kurtosis."""
    base = MachineState(rpm=1500)
    f_base = extract("vibration", GENERATORS["vibration"](base, rng_for(5)))[1]
    imb = MachineState(rpm=1500, imbalance=0.9)
    f_imb = extract("vibration", GENERATORS["vibration"](imb, rng_for(5)))[1]
    assert f_imb[6] > f_base[6] + 0.5          # amp_1x (log)
    hot = MachineState(thermal_stress=0.9)
    assert GENERATORS["vision"](hot, rng_for(5)).mean() > GENERATORS["vision"](base, rng_for(5)).mean() + 0.05
    brg = MachineState(rpm=1500, bearing_wear=0.9)
    f_brg = extract("vibration", GENERATORS["vibration"](brg, rng_for(5)))[1]
    assert f_brg[3] > f_base[3]                 # kurtosis


# ------------------------------------------------------------------ degradation + quality
@pytest.mark.parametrize("mod", MODALITIES)
def test_every_fault_type_applies(mod):
    x = GENERATORS[mod](MachineState(), rng_for(9))
    for t in FAULT_TYPES:
        obs = apply_faults(mod, x, [FaultSpec(t, 0.8)], rng_for(1), stale_fn=lambda: x * 0.9)
        if t == "disconnect":
            assert obs.data is None
        elif obs.data is not None:
            assert obs.data.shape == x.shape
    assert np.array_equal(x, GENERATORS[mod](MachineState(), rng_for(9))), "raw input mutated"


@pytest.mark.parametrize("mod", MODALITIES)
def test_quality_indicators_detect_faults(mod):
    x = GENERATORS[mod](MachineState(), rng_for(3))
    clean = quality_vector(mod, x)
    assert clean[Q["present"]] == 1 and clean[Q["missing_frac"]] == 0
    q_abs = quality_vector(mod, None)
    assert q_abs[Q["present"]] == 0
    miss = apply_faults(mod, x, [FaultSpec("random_missing", 0.8)], rng_for(1)).data
    assert quality_vector(mod, miss)[Q["missing_frac"]] > 0.2
    noisy = apply_faults(mod, x, [FaultSpec("noise", 0.8)], rng_for(1)).data
    assert quality_vector(mod, noisy)[Q["noise_level"]] > clean[Q["noise_level"]] + 0.5
    sat = apply_faults(mod, x, [FaultSpec("saturation", 0.8)], rng_for(1)).data
    assert quality_vector(mod, sat)[Q["saturation_frac"]] > 0.1
    drift = apply_faults(mod, x, [FaultSpec("drift", 0.8)], rng_for(1)).data
    assert quality_vector(mod, drift)[Q["offset_level"]] > clean[Q["offset_level"]] + 0.05
    burst = apply_faults(mod, x, [FaultSpec("burst_missing", 0.8)], rng_for(1)).data
    assert quality_vector(mod, burst)[Q["max_gap_frac"]] > 0.3
    assert len(clean) == N_QUALITY


def test_imputation_fills_nans():
    x = np.arange(10, dtype=float)
    x[3:6] = np.nan
    assert np.allclose(interp_nan_1d(x), np.arange(10))
    img = np.ones((16, 16), np.float32)
    img[4:8, 4:8] = np.nan
    assert np.allclose(inpaint_nan_2d(img), 1.0, atol=1e-4)


# ------------------------------------------------------------------ fusion masking
def _fake_inputs(n=4, present=(1, 1, 1)):
    rng = np.random.default_rng(0)
    pres = np.tile(np.array(present, np.float32), (n, 1))
    logp = np.log(softmax(rng.normal(size=(n, 3, N_CLASSES)) * 3)).astype(np.float32)
    logp[:, pres[0] == 0] = -np.log(N_CLASSES)
    return {"present": pres, "logp": logp, "emb": rng.normal(size=(n, 3, 32)).astype(np.float32) * pres[..., None],
            "q": np.zeros((n, 3, N_QUALITY), np.float32), "scal": np.zeros((n, 3, 5), np.float32)}


def test_static_poe_no_evidence_is_uniform():
    p = np.exp(static_poe(_fake_inputs(present=(0, 0, 0))))
    assert np.allclose(p, 1.0 / N_CLASSES)


def test_gated_fusion_ignores_absent_modalities():
    torch.manual_seed(0)
    model = GatedFusion(N_QUALITY, joint=True).eval()
    d = _fake_inputs(present=(1, 0, 1))
    with torch.no_grad():
        z, g = model(_t(d))
        assert torch.all(g[:, 1] == 0)
        d2 = dict(d)
        d2["emb"] = d["emb"].copy()
        d2["emb"][:, 1] = 123.0            # garbage in an absent slot must not matter
        d2["logp"] = d["logp"].copy()
        d2["logp"][:, 1] = -50.0
        z2, _ = model(_t(d2))
    assert torch.allclose(z, z2)


def test_gated_fusion_no_evidence_uniform():
    model = GatedFusion(N_QUALITY, joint=True).eval()
    with torch.no_grad():
        z, _ = model(_t(_fake_inputs(present=(0, 0, 0))))
    p = torch.softmax(z, -1)
    assert torch.allclose(p, torch.full_like(p, 1.0 / N_CLASSES), atol=1e-6)


# ------------------------------------------------------------------ uncertainty
def test_ensemble_decomposition():
    agree = np.tile(np.array([[[0.9, 0.1]]]), (5, 1, 1))
    _, tot, alea, epi = ensemble_decomposition(agree)
    assert epi[0] < 1e-9
    disagree = np.array([[[0.99, 0.01]], [[0.01, 0.99]]])
    _, tot, alea, epi = ensemble_decomposition(disagree)
    assert epi[0] > 0.5


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 5, n)
    logits = rng.normal(0, 1, (n, 5))
    logits[np.arange(n), y] += 1.0
    logits *= 4                                   # overconfident
    before = ece(softmax(logits), y)
    ts = TemperatureScaler().fit(logits, y)
    assert ts.T > 1.5
    assert ece(ts(logits), y) < before * 0.5


def test_conformal_coverage_close_to_target():
    rng = np.random.default_rng(1)
    n = 6000
    y = rng.integers(0, 7, n)
    logits = rng.normal(0, 1, (n, 7))
    logits[np.arange(n), y] += 1.5
    p = softmax(logits)
    g = rng.integers(1, 4, n)
    cp = MondrianConformal(0.1).fit(p[:3000], y[:3000], g[:3000])
    S = cp.sets(p[3000:], g[3000:])
    cov = S[np.arange(3000), y[3000:]].mean()
    assert 0.87 <= cov <= 0.94
    pol = AbstentionPolicy(0.05).fit(p[:3000], y[:3000], cp.sets(p[:3000], g[:3000]), g[:3000])
    dec = pol.decide(p[3000:], S, np.zeros(3000))
    assert (dec == "NO_EVIDENCE").all()


# ------------------------------------------------------------------ reliability (stacking leakage)
def _fake_readout(n, rng):
    from app.reliability.estimator import Readout
    probs = softmax(rng.normal(size=(n, N_CLASSES)))
    return Readout(present=np.ones(n, bool), probs=probs, member_probs=probs[None],
                   entropy=rng.random(n), aleatoric=rng.random(n), epistemic=rng.random(n),
                   reg_mu=np.zeros((n, 5)), reg_var=np.ones((n, 5)), emb=np.zeros((n, 32)),
                   quality=rng.normal(size=(n, N_QUALITY)), summary=np.zeros((n, 4)))


def test_training_readout_gets_out_of_fold_estimates():
    """On pure-noise targets an in-sample GBM looks informative; the cross-fitted
    estimates left on the training readout (what fusion trains on) must not."""
    from sklearn.metrics import roc_auc_score
    from app.reliability.estimator import ModalityReliabilityModel, _health_X
    rng = np.random.default_rng(0)
    n = 1200
    r, rv = _fake_readout(n, rng), _fake_readout(400, rng)
    nominal, nominal_v = rng.random(n) < 0.5, rng.random(400) < 0.5
    y, yv = rng.integers(0, N_CLASSES, n), rng.integers(0, N_CLASSES, 400)
    model = ModalityReliabilityModel("vibration").fit(r, nominal, y, rv, nominal_v, yv,
                                                      groups=np.arange(n) % 600)
    in_sample = model.health.clf.predict_proba(_health_X(r))[:, 1]
    assert roc_auc_score(nominal, in_sample) > 0.8          # memorised noise
    assert abs(roc_auc_score(nominal, r.health) - 0.5) < 0.08   # OOF: no leakage
    assert r.reliability.shape == (n,) and rv.health.shape == (400,)


def test_learned_candidates_uniform_without_evidence():
    """Even an *untrained* early-fusion net must output exactly uniform when every sensor
    is absent: this is enforced structurally, not learned."""
    from app.fusion.methods import EarlyFusion, stack_inputs
    from app.inference.system import SenseFusionSystem
    rng = np.random.default_rng(1)
    rs = []
    for _ in MODALITIES:
        r = _fake_readout(8, rng)
        r.present[:4] = False                  # rows 0-3: no sensor at all
        r.health, r.reliability = rng.random(8), rng.random(8)
        rs.append(r)
    s = SenseFusionSystem()
    s.fusion["early_masked"] = EarlyFusion(N_QUALITY).eval()
    p = softmax(s.raw_logits("early_masked", stack_inputs(rs)))
    assert np.allclose(p[:4], 1.0 / N_CLASSES, atol=1e-7)
    assert not np.allclose(p[4:], 1.0 / N_CLASSES, atol=1e-4)


def test_lifecycle_presence_sets_policy_trust_on_reconnection_tick():
    from app.recovery.lifecycle import LifecycleManager
    for validated, expected in ((True, 0.0), (False, 1.0)):
        lm = LifecycleManager({m: 1.0 for m in MODALITIES}, validated=validated)
        ev = []
        lm.presence(1, "audio", False, ev)
        assert lm.trust()["audio"] == 0.0 and lm.s["audio"].state == "UNAVAILABLE"
        lm.presence(2, "audio", True, ev)
        assert lm.trust()["audio"] == expected
        lm.presence(2, "audio", True, ev)      # idempotent within a tick
        assert sum(e[0] == "sensor_reconnected" for e in ev) == 1


# ------------------------------------------------------------------ out-of-distribution faults
def test_ood_fault_types_never_used_for_training():
    from app.sensors.degradation import OOD_FAULT_TYPES, TRAINING_FAULT_TYPES, sample_random_faults
    assert not set(OOD_FAULT_TYPES) & set(TRAINING_FAULT_TYPES)
    # the training list is frozen: same types and order as before the OOD types existed
    assert TRAINING_FAULT_TYPES == ["random_missing", "burst_missing", "noise", "drift", "stuck",
                                    "saturation", "delay"]
    rng = np.random.default_rng(0)
    seen = {f.type for _ in range(5000) for f in sample_random_faults(rng)}
    assert not seen & set(OOD_FAULT_TYPES)


@pytest.mark.parametrize("mod", MODALITIES)
def test_crossed_and_attenuation_semantics(mod):
    x = GENERATORS[mod](MachineState(), rng_for(9))
    other = GENERATORS[mod](MachineState(imbalance=0.9, thermal_stress=0.9), rng_for(10))
    obs = apply_faults(mod, x, [FaultSpec("crossed", 1.0)], rng_for(1), stale_fn=lambda: other)
    assert np.array_equal(obs.data, other) and obs.staleness_s == 0.0      # fresh, clean-looking
    with pytest.raises(ValueError):
        apply_faults(mod, x, [FaultSpec("crossed", 1.0)], rng_for(1))
    att = apply_faults(mod, x, [FaultSpec("attenuation", 1.0)], rng_for(1)).data
    assert np.allclose(att, x * 0.2, atol=1e-6)
