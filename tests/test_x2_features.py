"""Unit tests of the X2 run-time features:
  - robot-aware load sites (forearm, wrist, ankle), mid-motion step loads, timed soft / lat, limit / weaklim / faultlim
  - 500 Hz bridge torque-ceiling saturation (apply_torque_cap) with hysteresis and stop-command bypass
  - event markers (keyboard and gamepad) that never trigger GO or an abort
  - the return to the stand pose after a trial
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from retone_deploy.paths import ASSETS
from retone_deploy.robots.base import Remote
from retone_deploy.robots.g1 import G1
from retone_deploy.robots.x2 import X2, hal
from retone_deploy.robots.x2.bridge import apply_torque_cap
from retone_deploy.runner import Operator
from retone_deploy.shift import ShiftInjector, make_condition

NEEDED_X2 = ("x2/morphmimic/policy_motion.onnx", "x2/morphmimic/x2.json", "x2/ultra/morphmimic_x2.xml",
             "x2/ultra_n/x2_ultra_n.xml", "retone/morphmimic_x2/selected.json")
needs_x2 = pytest.mark.skipif(not all((ASSETS / f).exists() for f in NEEDED_X2), reason="X2 assets not installed")


def test_x2_load_sites_and_step_loads():
    # X2 uses wrist_roll_link for distal wrist and wrist_yaw_link for forearm (sparing 6 N m wrists)
    fa = make_condition("forearm:right:1.5+wrist:left:0.5+payload:4", X2)
    assert fa.is_nominal
    by_name = {n: (b, off, kg) for n, b, off, kg in fa.plant_loads()}
    assert by_name["retone_forearm_right"][0] == "right_wrist_yaw_link" and by_name["retone_forearm_right"][2] == 1.5
    assert by_name["retone_wrist_left"][0] == "left_wrist_roll_link" and by_name["retone_wrist_left"][2] == 0.5
    assert by_name["retone_payload"][0] == "torso_link" and by_name["retone_payload"][2] == 4.0

    # G1 still keeps its original wrist_yaw_link site
    g1w = make_condition("wrist:2", G1)
    assert {n: b for n, b, _, _ in g1w.plant_loads()}["retone_wrist_left"] == "left_wrist_yaw_link"

    # Timed / step physical loads do NOT weld statically from boot; they live in scheduled_loads
    step = make_condition("payload:4@2.0-9.0+forearm:right:1.5@3.0", X2)
    assert step.is_nominal and step.plant_loads() == [] and step.payload_kg == 4.0 and not step.payload_static
    assert len(step.scheduled_loads) == 2
    assert step.scheduled_loads[0]["start_s"] == 2.0 and step.scheduled_loads[0]["end_s"] == 9.0
    assert step.scheduled_loads[1]["body"] == "right_wrist_yaw_link" and step.scheduled_loads[1]["start_s"] == 3.0
    assert "apply at t=2s, remove at t=9s" in step.operator_loads()
    assert "1.5 kg on the right forearm (apply at t=3s)" in step.operator_loads()


def test_timed_soft_lat_limit_and_weaklim():
    # Linear soft ramp without misusing fade
    sr = make_condition("soft:legs:0.4@1-11", X2)
    inj = ShiftInjector(sr)
    inj.tick(0.5)
    assert np.allclose(inj.kp_effective_scale, 1.0)
    inj.tick(6.0)
    assert np.allclose(inj.kp_effective_scale[:12], 0.7) and np.allclose(inj.kp_effective_scale[12:], 1.0)
    inj.tick(12.0)
    assert np.allclose(inj.kp_effective_scale[:12], 0.4)

    # Independent timing: soft from start + mid-motion latency onset at t = 3.0 s
    comp = make_condition("soft:right_leg:0.5+lat:20@3.0", X2)
    inj_c = ShiftInjector(comp)
    inj_c.tick(1.0)
    assert np.allclose(inj_c.kp_effective_scale[6:12], 0.5) and inj_c.latency_s == 0.0
    inj_c.tick(3.5)
    assert np.allclose(inj_c.kp_effective_scale[6:12], 0.5) and abs(inj_c.latency_s - 0.020) < 1e-9

    # Pure torque-limit derating (P5): rho = 1, kp = 1, only tau_limit_scale changes
    lim = make_condition("limit:legs:0.7@2.0", X2)
    assert not lim.is_nominal
    inj_l = ShiftInjector(lim)
    inj_l.tick(1.0)
    assert np.allclose(inj_l.tau_limit_scale, 1.0) and np.allclose(inj_l.rho, 1.0)
    inj_l.tick(2.5)
    assert np.allclose(inj_l.tau_limit_scale[:12], 0.7) and np.allclose(inj_l.tau_limit_scale[12:], 1.0)
    assert np.allclose(inj_l.rho, 1.0)

    # faultlim: both strength loss AND faithful rho * tau_max torque ceiling
    fl = make_condition("faultlim:legs:0.6@4.0", X2)
    inj_f = ShiftInjector(fl)
    inj_f.tick(3.0)
    assert np.allclose(inj_f.rho, 1.0) and np.allclose(inj_f.tau_limit_scale, 1.0)
    inj_f.tick(4.5)
    assert np.allclose(inj_f.rho[:12], 0.6) and np.allclose(inj_f.tau_limit_scale[:12], 0.6)


def test_bridge_500hz_torque_cap_and_hysteresis():
    nj = hal.NJ
    q_cmd = np.zeros(nj); q_cur = np.zeros(nj); dq_cur = np.zeros(nj)
    kp = np.full(nj, 100.0); kd = np.full(nj, 4.0); tau = np.zeros(nj)
    tau_cap = hal.TAU_LIMIT.copy()
    sat_mask = np.zeros(nj, dtype=bool)

    # Uncapped: passthrough unchanged
    qc, kpc, kdc, tauc, m0 = apply_torque_cap(q_cmd, kp, kd, tau, q_cur, dq_cur, tau_cap, sat_mask)
    assert not m0.any() and np.array_equal(kpc, kp) and np.array_equal(tauc, tau)

    # Cap left knee (joint 3) to 50 N m (below 120 N m)
    tau_cap[3] = 50.0
    q_cmd[3] = 0.6                                        # predicted torque = 60 N m > 50 N m -> saturate!
    qc, kpc, kdc, tauc, m1 = apply_torque_cap(q_cmd, kp, kd, tau, q_cur, dq_cur, tau_cap, m0)
    assert m1[3] and not np.delete(m1, 3).any()
    assert kpc[3] == 0.0 and kdc[3] == 0.0 and tauc[3] == pytest.approx(50.0) and qc[3] == q_cur[3]
    assert kpc[0] == 100.0                                # uncapped joints untouched

    # Hysteresis: predicted torque drops to 48 N m (96% of 50 N m >= 95%) -> stays saturated
    q_cmd[3] = 0.48
    qc, kpc, kdc, tauc, m2 = apply_torque_cap(q_cmd, kp, kd, tau, q_cur, dq_cur, tau_cap, m1)
    assert m2[3] and kpc[3] == 0.0 and tauc[3] == pytest.approx(50.0)

    # Drops below 95% (45 N m) -> exits saturation cleanly
    q_cmd[3] = 0.45
    qc, kpc, kdc, tauc, m3 = apply_torque_cap(q_cmd, kp, kd, tau, q_cur, dq_cur, tau_cap, m2)
    assert not m3[3] and kpc[3] == 100.0 and tauc[3] == 0.0


def test_operator_marks_do_not_trigger_go_or_abort():
    op = Operator(interactive=False)
    op.lines.put("m load_on")
    assert op.poll(Remote()) is None
    assert op.poll_mark(Remote()) == "m load_on"
    assert op.poll_mark(Remote()) is None
    # Gamepad triangle button (bit 2) fires on rising edge only
    r_on = Remote(buttons=1 << 2)
    assert op.poll_mark(r_on) == "gamepad_mark"
    assert op.poll_mark(r_on) is None
    assert op.poll_mark(Remote(buttons=0)) is None
    assert op.poll_mark(r_on) == "gamepad_mark"


def test_return_to_stand_reference_and_isolation():
    from retone_deploy.mathx import qmul, tilt_error, yaw_of, yaw_quat
    from retone_deploy.reference import RETURN_PAD, Timeline, build_trial_reference

    T, nj = 200, 31
    window = np.zeros((T, 7 + nj))
    window[:, 0] = np.linspace(1.0, 2.2, T)
    window[:, 1] = np.linspace(0.5, -0.3, T)
    window[:, 2] = np.linspace(0.68, 0.55, T)
    # End in a tilted, yawed pose with non-default joints
    q_end = qmul(yaw_quat(1.1), np.array([math.cos(0.15), 0.0, math.sin(0.15), 0.0]))
    window[:, 3:7] = yaw_quat(0.4)
    window[-1, 3:7] = q_end
    window[-1, 7:] = np.linspace(-0.4, 0.4, nj)
    default = np.zeros(nj); default[3] = 0.35

    tl = Timeline(window=T, return_blend=75)
    assert tl.return_pad == RETURN_PAD
    assert tl.total == 75 + 150 + T + 50
    assert tl.ref_total == tl.total + RETURN_PAD + 75
    assert tl.return_start == tl.total + RETURN_PAD
    assert tl.return_end == tl.ref_total - 1
    assert tl.phase(tl.total - 1) == "tail" and tl.phase(tl.return_start) == "return"

    ref = build_trial_reference(window, default, 0.72, tl)
    assert len(ref.qpos) == tl.ref_total
    last_ref = ref.qpos[tl.window_end - 1]
    # Entire tail + return_pad repeats `last` identically (isolates all trackers' look-ahead during scored timeline)
    assert np.allclose(ref.qpos[tl.window_end:tl.return_start], last_ref)
    # Final row is neutral stand pose at the ending horizontal position and heading
    end_row = ref.qpos[tl.return_end]
    assert np.allclose(end_row[:2], last_ref[:2])
    assert abs(end_row[2] - 0.72) < 1e-12
    assert abs(yaw_of(end_row[3:7]) - yaw_of(last_ref[3:7])) < 1e-9
    assert tilt_error(end_row[3:7], [1.0, 0.0, 0.0, 0.0]) < 1e-9
    assert np.allclose(end_row[7:], default)
    # Smooth step transition with no sign-flip jump
    assert np.max(np.abs(np.diff(ref.qpos[tl.return_start - 1:, 7:], axis=0))) < 0.03
    assert np.all(np.sum(ref.qpos[tl.return_start - 1:-1, 3:7] * ref.qpos[tl.return_start:, 3:7], axis=1) > 0.99)
    # Rigid alignment keeps ending xy and heading matched between last motion frame and end stand
    aligned = ref.aligned(0.8, np.array([-0.5, 0.3]))
    assert np.allclose(aligned[tl.return_end, :2], aligned[tl.window_end - 1, :2], atol=1e-9)
    assert abs(yaw_of(aligned[tl.return_end, 3:7]) - yaw_of(aligned[tl.window_end - 1, 3:7])) < 1e-9


@needs_x2
def test_x2_smooth_return_to_stand_is_bit_exact_during_trial_and_stands_upright(tmp_path):
    from retone_deploy.deployment import Deployment
    from retone_deploy.mathx import tilt_error

    dep0 = Deployment("morphmimic_x2", "retone", "sim", noise="none", seed=0,
                      tracker_options={"model_xml": "ultra_n"}, return_blend_s=0.0, quiet=True)
    dep1 = Deployment("morphmimic_x2", "retone", "sim", noise="none", seed=0,
                      tracker_options={"model_xml": "ultra_n"}, return_blend_s=1.5, quiet=True)
    out0 = dep0.run("X24", "soft:legs:0.6", mode="retone", frames=150, save=False)
    out1 = dep1.run("X24", "soft:legs:0.6", mode="retone", frames=150, save=False)
    assert out0["success"] and out1["success"]
    assert not out1.get("end_stand_reason")
    # Scored trial arrays are bit-for-bit identical whether return_blend is enabled or not
    for key in ("q", "q_target", "kp_sent", "s"):
        np.testing.assert_array_equal(np.stack(dep0.last_log.rows[key]), np.stack(dep1.last_log.rows[key]))
    # 75 extra stand_* frames recorded during the 1.5 s smooth return to neutral stand pose
    sq0 = np.stack(dep0.last_log.rows["stand_q"])
    sq1 = np.stack(dep1.last_log.rows["stand_q"])
    assert len(sq1) == len(sq0) + 75
    quat_end = np.stack(dep1.last_log.rows["stand_quat"])[-1]
    assert np.degrees(tilt_error(quat_end, [1.0, 0.0, 0.0, 0.0])) < 10.0
    assert float(np.mean(np.abs(sq1[-1] - dep1.tracker.default_q))) < 0.15


@needs_x2
def test_x2_hardware_end_stand_runs_return_blend_then_holds_stand_pose():
    from retone_deploy import catalog
    from retone_deploy.impedance import Impedance
    from retone_deploy.logger import TrialLog
    from retone_deploy.reference import Timeline, build_trial_reference, load_window, motion_entry, stand_height_of
    from retone_deploy.robots.sim import SimRobot
    from retone_deploy.runner import Operator, RunOptions, TrialRunner
    from retone_deploy.safety import Safety
    from retone_deploy.shift import ShiftInjector, make_condition

    tracker = catalog.make_tracker("morphmimic_x2", model_xml="ultra_n")
    height = stand_height_of(tracker.nominal.mujoco, tracker.nominal.model, tracker.default_q,
                             tracker.robot.joints, tracker.robot.feet)
    entry = motion_entry("X24", catalog.motion_registry("x2"))
    window = load_window(entry["path"], X2.nj, entry["start_frame"], 100)
    tl = Timeline(lead=25, stand=25, window=100, tail=25, return_blend=75)
    ref = build_trial_reference(window, tracker.default_q, height, tl, motion="X24")
    spec = make_condition("faultlim:legs:0.6@0.5", X2)
    sim = SimRobot(tracker, noise="none", seed=0, stand_height=height, sat_500hz=True)

    # Proxy SimRobot with lockstep=False so TrialRunner executes the full hardware END STAND path.
    class HardwareLikeProxy:
        lockstep = False
        real = False

        def __init__(self, inner):
            self._inner = inner
            self.cap_calls = []
            self.stopped = 0

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def set_torque_limit_scale(self, scale):
            self.cap_calls.append(None if scale is None else np.asarray(scale, dtype=np.float64).copy())
            self._inner.set_torque_limit_scale(scale)

        def stop(self, damping: bool = True):
            self.stopped += 1
            self._inner.stop(damping=damping)

    frames_seen = []
    orig_act = tracker.act
    def _spy_act(frame, reading):
        frames_seen.append(int(frame))
        return orig_act(frame, reading)
    tracker.act = _spy_act
    try:
        proxy = HardwareLikeProxy(sim)
        inj = ShiftInjector(spec)
        log = TrialLog(None, "hw_return_test")
        runner = TrialRunner(
            proxy, tracker, Impedance(tracker, mode="retone"), inj, ref, Safety(tracker), log,
            RunOptions(rise_s=0.04, settle_s=0.04, policy_stand_s=0.04, end_hold_s=0.2,
                       auto_go=True, auto_handover=True, calibrate_accel=False, print_every=0),
            Operator(interactive=False, quiet=True),
        )
        # Simulate lowering from the hoist (0% load) onto both feet (100% load) so auto_handover triggers cleanly
        load_calls = [0]
        def _fake_legs_load(_pkt):
            load_calls[0] += 1
            return 0.0 if load_calls[0] == 1 else 1.0
        runner._legs_load = _fake_legs_load
        out = runner.run()
    finally:
        tracker.act = orig_act

    assert out["status"] == "completed" and out["success"] is True
    assert not out.get("end_stand_reason")
    assert inj.enabled is False
    assert proxy.cap_calls[-1] is None
    assert proxy.stopped >= 1
    # After the last tail frame, RETURNING plays return_start..return_end (75 frames),
    # then END STAND holds return_end (10 frames = 0.2 s) in the neutral stand pose.
    tail_end_idx = len(frames_seen) - 1 - frames_seen[::-1].index(tl.total - 1)
    post = frames_seen[tail_end_idx + 1:]
    assert post[:75] == list(range(tl.return_start, tl.return_end + 1))
    assert post[75:] == [tl.return_end] * 10
