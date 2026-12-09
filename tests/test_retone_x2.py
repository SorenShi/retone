"""ReTone on the AgiBot X2: the robot's own build of the run-time (vendor/retone_x2) and the adapter's wiring.

The adapter under MorphMimic X2 was trained in the X2 benchmark, which builds its controller on the "hardware API":
the trained plant's MJCF with its 31 motors in X2 order, the 29 canonical joints located by NAME, the sidecar's
gains and effort limits in canonical order, OnboardSensing.update fed canonical arrays, ReflexController.step.  The
package instead goes through HardwareEstimator (a 29-motor nominal model in adapter order) and Impedance (robot
order in, robot order out).  test_x2_adapter_matches_the_benchmark_recipe feeds both the same packets: same numbers.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from retone_deploy.paths import ASSETS, RUNTIMES, use_runtime

NEEDED = ("x2/morphmimic/policy_motion.onnx", "x2/morphmimic/x2.json", "x2/ultra/morphmimic_x2.xml",
          "x2/ultra_n/x2_ultra_n.xml", "retone/morphmimic_x2/selected.json")
needs_adapter = pytest.mark.skipif(not all((ASSETS / f).exists() for f in NEEDED),
                                   reason="X2 assets / the X2 ReTone adapter are not installed")


def test_vendored_builds_are_unmodified():
    for root in set(RUNTIMES.values()):
        lines = (root / "VENDOR_SHA256.txt").read_text().splitlines()
        assert lines, root
        for line in lines:
            digest, name = line.split(maxsplit=1)
            data = (root / name.lstrip("*")).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, f"{root.name}/{name} was edited"


def test_each_robot_imports_its_own_build():
    try:
        use_runtime("x2")
        import tone.features
        import tone.spec
        assert Path(tone.features.__file__).resolve().parent.parent == RUNTIMES["x2"].resolve()
        assert tone.features.ROBOT_MASS_KG == pytest.approx(43.477)
        x2_spec_module = tone.spec
        use_runtime("g1")
        import tone.features
        import tone.spec
        assert Path(tone.features.__file__).resolve().parent.parent == RUNTIMES["g1"].resolve()
        assert tone.features.ROBOT_MASS_KG == 35.0
        assert tone.spec is not x2_spec_module                     # really re-imported, not the cached X2 module
        assert str(RUNTIMES["x2"]) not in sys.path
        use_runtime("x2")
        import tone.features
        assert tone.features.ROBOT_MASS_KG == pytest.approx(43.477)
        with pytest.raises(ValueError, match="no build"):
            use_runtime("nao")
    finally:
        use_runtime("g1")


def test_an_incomplete_build_is_refused_not_replaced_by_the_g1_one(tmp_path, monkeypatch):
    from retone_deploy import paths
    (tmp_path / "tone").mkdir()
    (tmp_path / "tone" / "__init__.py").write_text("")
    monkeypatch.setitem(paths.RUNTIMES, "x2", tmp_path)               # impedance/ missing
    with pytest.raises(RuntimeError, match="incomplete"):
        paths.use_runtime("x2")
    use_runtime("g1")
    import tone  # noqa: F401
    with pytest.raises(RuntimeError, match="not from the x2 build"):
        paths.check_runtime("x2")


def _packets(tracker, frames: int = 60):
    """Packets of the simulated X2 standing on plain PD (it sags: non-trivial joint motion, torques and tilt)."""
    import mujoco
    from retone_deploy.reference import stand_height_of
    from retone_deploy.robots.base import Command
    from retone_deploy.robots.sim import SimRobot
    height = stand_height_of(mujoco, tracker.nominal.model, tracker.default_q, tracker.robot.joints, tracker.robot.feet)
    robot = SimRobot(tracker, noise="none", seed=0, stand_height=height)
    robot.start()
    out = []
    for i in range(frames):
        pkt = robot.read_frame()
        target = tracker.default_q + 0.05 * np.sin(0.3 * i + np.arange(tracker.robot.nj))
        out.append((pkt, target))
        robot.write(Command(tracker.default_q, tracker.kp, tracker.kd, np.zeros(tracker.robot.nj)))
    return out


@needs_adapter
@pytest.mark.parametrize("model_xml", ["ultra", "ultra_n"])
def test_x2_adapter_matches_the_benchmark_recipe(model_xml):
    pytest.importorskip("torch")
    import json

    import mujoco

    from retone_deploy import catalog
    from retone_deploy.estimator import HardwareEstimator
    from retone_deploy.impedance import Impedance

    tracker = catalog.make_tracker("morphmimic_x2", model_xml=model_xml)
    robot = tracker.robot
    imp = Impedance(tracker, retone=True)
    assert imp.info["runtime"] == "vendor/retone_x2" and imp.info["trained_under_this_policy"] is True
    assert imp.info["plant_spec_as_trained"] is True                     # the released sidecar = the training spec
    est = HardwareEstimator(tracker.nominal, tracker.adapter_tau_max(), robot, tracker.control_dt)

    # ---- the benchmark's recipe, from the sidecar and the MJCF directly (verify_x2_deploy.py step 3)
    from tone.effort import EffortFeatures
    from tone.features import Calibration
    from tone.forward_model import load_forward_model
    from tone.onboard import LEVELS, OnboardSensing
    from tone.reflex import ReflexActor, ReflexController
    from tone.spec import CANONICAL_JOINTS, PlantSpec
    import torch
    doc = json.loads((ASSETS / "x2/morphmimic/x2.json").read_text())["robot"]
    native = list(doc["native_joint_names"])
    mu = np.array([native.index(n) for n in CANONICAL_JOINTS])
    pd = doc["pd"]
    spec = PlantSpec("morphmimic_x2", np.asarray(pd["kp"], float)[mu], np.asarray(pd["kd"], float)[mu],
                     np.asarray(pd["effort_limit"], float)[mu], control_dt=0.02)
    model = mujoco.MjModel.from_xml_path(str(tracker.scene_xml))          # 31 motors in X2 order
    assert model.nu == 31
    body_vi = np.array([model.joint(n).dofadr[0] for n in CANONICAL_JOINTS])
    sn = OnboardSensing(mujoco, model, model.nq, model.nv, body_vi, np.arange(29), 0.02, LEVELS["D1"], 0,
                        spec.tau_max, gain=10.0, mdot=True, odom=True, pos="kin")
    base = ASSETS / "retone/morphmimic_x2"
    actor = ReflexActor.from_state(torch.load(base / "retone_s1.pt", map_location="cpu", weights_only=True))
    actor.eval()
    calib = Calibration.from_dict(json.loads((base / "calib.json").read_text()))
    ctl = ReflexController(actor, spec, calib, EffortFeatures(load_forward_model(str(base / "fm.pt")), spec,
                                                              gate_tau=0.15, torque_channel=True),
                           explore=False, record=False, obs_gain=10.0)

    # the adapter's plant spec is the TRAINED one, whatever model the tracker runs on
    assert np.array_equal(imp.ctl.spec.tau_max, spec.tau_max) and np.array_equal(imp.ctl.spec.kp0, spec.kp0)
    assert np.array_equal(imp.ctl.spec.kd0, spec.kd0)
    if model_xml == "ultra_n":
        assert not np.allclose(tracker.tau_max, tracker.adapter_tau_max())

    idx = np.array([robot.joints.index(n) for n in CANONICAL_JOINTS])     # robot order -> canonical, by name
    head = [robot.joints.index(n) for n in ("head_yaw_joint", "head_pitch_joint")]
    est.reset()
    sn.obsv.reset(); sn.hist = []; sn.prev_meas = None; sn.v_prev_true = None
    sn.init_velocity(np.zeros(3)); sn.p = np.array([0.0, 0.0, 0.8]); sn.read = None
    imp.reset(None)
    ctl.reset({"ref_qpos": None, "spec": spec})
    moved = 0.0
    for i, (pkt, target) in enumerate(_packets(tracker)):
        reading = est.update(pkt)
        out = imp.step(i, {**reading, "q_target": target})
        sn.update(pkt.q[idx], pkt.dq[idx], pkt.quat, pkt.gyro, pkt.tau[idx], pkt.dv_world)
        s, d = ctl.step(i, {**sn.read, "q_target": target[idx]})
        np.testing.assert_allclose(out.s[idx], s, rtol=0, atol=1e-9)
        np.testing.assert_allclose(out.d[idx], d, rtol=0, atol=1e-9)
        np.testing.assert_allclose(out.tau_ff[idx], ctl.tau_ff, rtol=0, atol=1e-9)
        np.testing.assert_allclose(out.kp[idx], spec.kp0 * s, rtol=1e-12)
        np.testing.assert_allclose(out.kd[idx], spec.kd0 * np.sqrt(s) * d, rtol=1e-12)
        assert np.array_equal(out.kp[head], tracker.kp[head]) and np.array_equal(out.tau_ff[head], [0.0, 0.0])
        moved = max(moved, float(np.max(np.abs(s - 1.0))))
    assert moved > 0.01                       # the adapter did act on these packets


@needs_adapter
def test_x2_adapter_warns_under_other_weights(capsys):
    pytest.importorskip("torch")
    from retone_deploy import catalog
    from retone_deploy.impedance import Impedance
    tracker = catalog.make_tracker("morphmimic_x2")
    assert Impedance(tracker, retone=True).info["trained_under_this_policy"] is True
    capsys.readouterr()
    tracker.model_path = ASSETS / "x2/morphmimic/SHA256SUMS"     # stands for retrained weights: another file's digest
    imp = Impedance(tracker, retone=True)
    assert imp.info["trained_under_this_policy"] is False and imp.retone
    assert "never run under" in capsys.readouterr().out
    trained = imp.ctl.spec
    tracker.trained_tau_max = tracker.trained_tau_max * 1.5            # a sidecar with other limits
    tracker.kp_adapter = tracker.kp_adapter * 2.0
    imp = Impedance(tracker, retone=True)
    assert imp.info["plant_spec_as_trained"] is False and "not those the ReTone" in capsys.readouterr().out
    assert np.array_equal(imp.ctl.spec.tau_max, trained.tau_max) and np.array_equal(imp.ctl.spec.kp0, trained.kp0)
