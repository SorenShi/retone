"""End-to-end self-test on the simulated back-end (needs the asset bundle; skipped without it).

Runs the complete trial flow (stand, policy take-over, timeline, estimator, shift injection, safety) for
every tracker with the released gains and with ReTone on a short synthetic reference, and checks the
physics of the hidden shifts on the way.
"""
import json

import numpy as np
import pytest

from retone_deploy.paths import ASSETS

_NEEDED = ("sonic/model_decoder.onnx", "scalebfm/model_22200.pt", "supermimic/policy.pt",
           "supermimic/g1_scene.xml", "sonic/scene/scene_29dof_mujoco.xml", "scalebfm/g1_29dof/g1_29dof.xml")
pytestmark = pytest.mark.skipif(not all((ASSETS / f).exists() for f in _NEEDED),
                                reason="asset bundle not (completely) installed: bash scripts/fetch_assets.sh")
_TRACKERS: dict = {}


def _tracker(name):
    from retone_deploy import catalog
    if name not in _TRACKERS:
        _TRACKERS[name] = catalog.make_tracker(name)
    return _TRACKERS[name]


def _trial(tracker_name, retone, cond, frames=150, seed=0, command_latency_s=None, **sim):
    from retone_deploy.impedance import Impedance
    from retone_deploy.logger import TrialLog
    from retone_deploy.reference import Timeline, build_trial_reference, stand_height_of, stand_pose
    from retone_deploy.robots.sim import SimRobot
    from retone_deploy.runner import Operator, RunOptions, TrialRunner
    from retone_deploy.safety import Safety
    from retone_deploy.shift import ShiftInjector, make_condition
    tracker = _tracker(tracker_name)
    robot = tracker.robot
    height = stand_height_of(tracker.nominal.mujoco, tracker.nominal.model, tracker.default_q, robot.joints, robot.feet)
    window = np.repeat(stand_pose(tracker.default_q, height)[None], frames, axis=0)
    window[:, 7 + robot.index("left_shoulder_pitch_joint")] += 0.5 * np.sin(np.linspace(0, 4 * np.pi, frames))
    for knee in ("left_knee_joint", "right_knee_joint"):                           # shallow knee bends
        window[:, 7 + robot.index(knee)] += 0.15 * (1 - np.cos(np.linspace(0, 4 * np.pi, frames)))
    ref = build_trial_reference(window, tracker.default_q, height, Timeline(window=frames, stand=100, tail=25))
    spec = make_condition(cond, robot)
    log = TrialLog(None, "selftest")
    log.meta.update(tracker=tracker.describe(), robot=robot.name)
    runner = TrialRunner(SimRobot(tracker, seed=seed, stand_height=height, loads=spec.plant_loads(), **sim), tracker,
                         Impedance(tracker, retone), ShiftInjector(spec), ref, Safety(tracker), log,
                         RunOptions(auto_go=True, print_every=0, command_latency_s=command_latency_s),
                         Operator(False, quiet=True))
    outcome = runner.run()
    return outcome, {k: np.stack(v) for k, v in log.rows.items()}, tracker, log


@pytest.mark.parametrize("tracker", ["sonic", "scalebfm", "supermimic"])
@pytest.mark.parametrize("retone", [False, True])
def test_nominal_trial_completes(tracker, retone):
    outcome, z, t, log = _trial(tracker, retone, "nominal")
    assert outcome["status"] == "completed", outcome
    assert np.max(z["tilt_err"]) < 0.35
    assert outcome["target_reversals_max"] <= 2                  # the oscillation guard stays far from tripping
    assert log.meta["command_latency_s"] == t.command_latency_s == (0.02 if tracker == "scalebfm" else 0.0)
    assert log.meta["backend_info"]["kind"] == "sim"
    if not retone:                              # the released table is sent untouched, no feed-forward
        assert np.allclose(z["kp_sent"], t.kp, rtol=1e-6) and np.allclose(z["kd_sent"], t.kd, rtol=1e-6)
        assert not np.any(z["tau_sent"])
    else:                                       # ReTone stays inside its command box
        assert z["s"].min() >= 1 / 3 - 1e-6 and z["s"].max() <= 3 + 1e-6
        assert np.all(np.abs(z["tau_ff"]) <= 0.5 * t.tau_max + 1e-6)


def test_hidden_shifts_reach_the_drivers_as_specified():
    outcome, z, t, _ = _trial("supermimic", False, "weak:legs:0.5+lat:20")
    last = -1
    assert abs(z["shift"][last] - 1.0) < 1e-9 and abs(z["latency"][last] - 0.020) < 1e-9
    assert np.allclose(z["kp_sent"][last, :12], 0.5 * t.kp[:12], rtol=1e-6)        # legs weakened
    assert np.allclose(z["kp_sent"][last, 12:], t.kp[12:], rtol=1e-6)              # the rest untouched
    assert np.allclose(z["kp_cmd"][last], t.kp, rtol=1e-6)                         # the controller's own view is unchanged
    assert z["shift"][0] == 0.0                                                    # nominal when the policy takes over


def test_retone_stiffens_weak_legs():
    _, z_nom, _, _ = _trial("supermimic", True, "nominal", frames=250)
    _, z_weak, _, _ = _trial("supermimic", True, "weak:legs:0.4", frames=250)
    legs = lambda z: float(np.exp(np.mean(np.log(z["s"][-100:, :12]))))
    assert legs(z_weak) > 1.3 * legs(z_nom), (legs(z_weak), legs(z_nom))


def test_command_timing_override_changes_the_trajectory_only_where_it_should():
    """ScaleBFM with its official timing (one period) is a different closed loop from the same policy with commands
    applied at once; for a tracker whose official timing is 0, an override of 0 changes nothing."""
    _, official, _, log = _trial("scalebfm", False, "nominal", frames=60, loop_delay_ms=8.0)
    _, at_once, _, log0 = _trial("scalebfm", False, "nominal", frames=60, loop_delay_ms=8.0, command_latency_s=0.0)
    assert log.meta["command_latency_s"] == 0.02 and log0.meta["command_latency_s"] == 0.0
    assert not np.allclose(official["q"], at_once["q"], atol=1e-6)
    _, a, _, _ = _trial("supermimic", False, "nominal", frames=60, loop_delay_ms=8.0)
    _, b, _, _ = _trial("supermimic", False, "nominal", frames=60, loop_delay_ms=8.0, command_latency_s=0.0)
    assert np.array_equal(a["q"], b["q"]) and np.array_equal(a["q_target"], b["q_target"])


@pytest.mark.skipif(not (ASSETS / "motions").is_dir(), reason="no motions in the asset bundle")
def test_deployment_facade_runs_a_registered_motion(tmp_path):
    from retone_deploy import Deployment
    from retone_deploy.paths import is_real_robot
    dep = Deployment(tracker="supermimic", retone=True, backend="sim", log_root=tmp_path, quiet=True)
    outcome = dep.run(motion="M01", frames=100)
    assert outcome["status"] == "completed" and outcome["success"] is True
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2 and files[0].startswith("supermimic__retone__nominal__M01__r1__") and files[1].endswith(".npz")
    meta = json.loads((tmp_path / files[0]).read_text())
    assert meta["arm"]["arm"] == "retone" and meta["robot"] == "g1" and meta["backend"] == "sim"
    assert meta["real_robot"] is False and not is_real_robot(meta) and meta["backend_info"]["kind"] == "sim"
    again = dep.run(motion="M01", frames=100, retone=False, cond="weak:legs:0.4", save=False)     # same tracker object
    assert dep.last_log.meta["arm"]["arm"] == "original" and again["status"] in ("completed", "fell")
    assert len(list(tmp_path.iterdir())) == 2
