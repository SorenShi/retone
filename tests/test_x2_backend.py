"""The AgiBot X2 back-end without ROS: wire formats, control-period framing, the bridge's decisions (exit, the gamepads,
command checks) and the HAL tables.  The end-to-end behaviour against the fake robot is scripts/rehearse_x2.py.

Nothing here imports rclpy.  In a shell where ROS 2 is sourced (RoboStack or /opt/ros/humble), pytest auto-loads the ROS
pytest plugins (launch_testing, ...), which can fail before any test runs; run these tests there as
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_x2_backend.py
"""
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from retone_deploy.robots.x2 import hal, wire
from retone_deploy.robots.x2.bridge import (CMD_HEAD, EXIT_STOP_S, PKT_HEAD, STREAM_ALIVE_S, TARGET_MARGIN, Bridge, ExitPhase,
                                            PeriodClock, classify_mc_action, sanitize)

RNG = np.random.default_rng(3)


# ------------------------------------------------------------------------------------------------ wire formats
@pytest.mark.parametrize("group", hal.GROUPS)
def test_joint_state_round_trip(group):
    names = list(hal.GROUP_JOINTS[group])
    n = len(names)
    q, dq, tau = (RNG.uniform(-3, 3, n).tolist() for _ in range(3))
    buf = wire.JointStateWriter(names, "base").pack(123_456_789_012, 77, 123_456_789_000, 2, q, dq, tau, 0x21)
    stamp, seq, meas, state, q2, dq2, tau2, err, names2, frame = wire.decode_joint_state(buf, names=True)
    assert (stamp, seq, meas, state, err, frame) == (123_456_789_012, 77, 123_456_789_000, 2, 0x21, b"base")
    assert (q2, dq2, tau2, names2) == (q, dq, tau, names)


def test_joint_command_and_imu_round_trip():
    names = list(hal.GROUP_JOINTS["arm"])
    q, kp, kd, tau = (RNG.uniform(0, 9, 14).tolist() for _ in range(4))
    _, seq, meas, pos, vel, eff, kp2, kd2, names2 = wire.decode_joint_command(wire.JointCommandWriter(names).pack(q, kp, kd, tau, 5, 99), names=True)
    assert (seq, meas, pos, vel, eff, kp2, kd2, names2) == (5, 99, q, [0.0] * 14, tau, kp, kd, names)
    stamp, quat, gyro, acc, frame = wire.decode_imu(wire.ImuWriter("base_link").pack(42, (0.1, 0.2, 0.3, 0.9), (1, 2, 3), (4, 5, 6)))
    assert (stamp, tuple(quat), tuple(gyro), tuple(acc), frame) == (42, (0.1, 0.2, 0.3, 0.9), (1, 2, 3), (4, 5, 6), b"base_link")


def test_a_joint_array_of_absurd_length_is_refused():
    buf = bytearray(wire.JointStateWriter(["a"]).pack(0, 0, 0, 0, [0.0], [0.0], [0.0]))
    at = buf.index(b"\x01\x00\x00\x00\x02\x00\x00\x00a\x00")   # sequence length 1, then the name "a"
    buf[at] = 200
    with pytest.raises(ValueError):
        wire.decode_joint_state(bytes(buf))


def test_socket_message_layouts():
    assert CMD_HEAD.size == 32 and CMD_HEAD.size % 8 == 0
    head = PKT_HEAD.pack(19, True, False, 10, 5, 1.0, 2.0, 7, 0.0, 0.0, 0.0, 0.0, 0, 1, 2, 3, 0.5, b"x")
    assert PKT_HEAD.unpack(head)[:5] == (19, True, False, 10, 5)


def test_json_status_parsing_tolerates_garbage():
    assert wire.parse_json('{"state": "idle"}') == {"state": "idle"}
    for junk in ("", "tripped", "{", "[1, 2]", None, "3"):
        assert wire.parse_json(junk) is None


def test_qos_reach():
    assert wire.reaches(False, False, False) and wire.reaches(True, False, False) and wire.reaches(True, True, False)
    assert not wire.reaches(False, True, False)            # best-effort publisher, reliable subscription
    assert not wire.reaches(True, False, True)             # volatile publisher, transient-local subscription


# ------------------------------------------------------------------------------------------------ control periods
@pytest.mark.parametrize("jitter_us", [0.0, 1.0, 20.0, 100.0, 200.0])
def test_period_clock_gives_constant_packets_with_jittered_stamps(jitter_us):
    """Boundaries half a sample period (1 ms) away from every sample time: jitter up to a fifth of that never moves a
    sample into the wrong period (a bare grid on the sample times did, with 1 us of jitter)."""
    clock = PeriodClock(20_000_000, 2_000_000)
    t0, counts, n = 1_700_000_000_000_000_000, [], 0
    for k in range(5000):
        n += 1
        if clock.closes(t0 + k * 2_000_000 + int(RNG.normal(0.0, jitter_us * 1e3))):
            counts.append(n)
            n = 0
    assert set(counts[1:]) == {10}, f"jitter {jitter_us} us: samples per packet {sorted(set(counts[1:]))}"


def test_period_clock_keeps_its_grid_through_lost_samples_and_restarts_after_silence():
    clock = PeriodClock(20_000_000, 2_000_000)
    times = [k * 2_000_000 for k in range(100) if k not in (13, 14, 15, 37)]          # four lost samples
    closes = [t for t in times if clock.closes(t)]
    assert closes == [k * 2_000_000 for k in (10, 20, 30, 40, 50, 60, 70, 80, 90)]
    # 200 ms of silence: the first sample after it closes the open period, the grid restarts at that sample
    assert clock.closes(400_000_000) and not clock.closes(410_000_000) and clock.closes(420_000_000)


# ------------------------------------------------------------------------------------------------ the bridge's exit
def test_exit_releases_only_after_the_stop_command_with_a_live_stream():
    phase = ExitPhase(100.0, "close", EXIT_STOP_S)
    for k in range(1, 301):
        phase.leg(100.0 + 0.002 * k)
    assert phase.done(100.0 + EXIT_STOP_S)
    assert phase.release(100.6, last_was_stop=True) == (True, "")
    assert not phase.release(100.6, last_was_stop=False)[0]


def test_exit_does_not_release_when_the_stream_paused_or_ended():
    paused = ExitPhase(0.0, "close", EXIT_STOP_S)
    for t in (0.002, 0.004, 0.25, 0.252, 0.6):
        paused.leg(t)
    assert not paused.release(0.6, True)[0]
    dead = ExitPhase(0.0, "SIGTERM", EXIT_STOP_S)                  # cable out: no sample during the stop phase
    ok, why = dead.release(0.6, True)
    assert not ok and "paused" in why and STREAM_ALIVE_S < 0.6


def test_exit_after_an_internal_error_never_releases():
    phase = ExitPhase(0.0, "internal error", EXIT_STOP_S, may_release=False)
    for k in range(1, 301):
        phase.leg(0.002 * k)
    assert not phase.release(0.6, True)[0]


# ------------------------------------------------------------------------------------------------ the robot's gamepad
@pytest.mark.parametrize("value,desc,expect", [
    (3, "", "stop"), (1, "", "stop"), (0, "DAMPING_DEFAULT", "stop"), (0, "passive_default", "stop"),
    (0, "ZERO_TORQUE_DEFAULT", "stop"), (0, "SOFT_EMERGENCY_STOP", "stop"), (0, "LOCOMOTION_DEFAULT", "stop"),
    (0, "", "stop"), (300, "", "stop"), (0, "JOINT_DEFAULT", "ignore"), (200, "", "ignore"), (3, "JOINT_DEFAULT", "stop")])
def test_robot_gamepad_requests(value, desc, expect):
    assert classify_mc_action(value, desc, go_allowed=False) == expect


def test_robot_gamepad_stand_is_go_only_when_allowed():
    assert classify_mc_action(0, "STAND_DEFAULT", go_allowed=True) == "go"
    assert classify_mc_action(100, "", go_allowed=True) == "go"


# ------------------------------------------------------------------------------------------------ command checks
def _cmd():
    return hal.STAND_Q.copy(), hal.HOLD_KP.copy(), hal.HOLD_KD.copy(), np.zeros(hal.NJ)


def test_a_plausible_command_passes_unchanged():
    q, kp, kd, tau = _cmd()
    q2, tau2, notes, fatal = sanitize(q, kp, kd, tau)
    assert fatal is None and not notes and np.array_equal(q2, q) and np.array_equal(tau2, tau)


def test_targets_past_the_range_pass_as_the_runner_and_simulator_pass_them():
    q, kp, kd, tau = _cmd()
    q[5] = hal.Q_UPPER[5] + 0.58                                   # an ankle asked for torque past its stop
    q[18] = hal.Q_LOWER[18] - 2.0
    q2, _, notes, fatal = sanitize(q, kp, kd, tau)
    assert fatal is None and not notes and np.array_equal(q2, q)


def test_only_a_diverging_target_and_excess_torque_are_clamped_and_named():
    q, kp, kd, tau = _cmd()
    q[3] = hal.Q_UPPER[3] + TARGET_MARGIN + 4.0                    # left knee: a diverging policy
    tau[0] = 1e3
    q2, tau2, notes, fatal = sanitize(q, kp, kd, tau)
    assert fatal is None and q2[3] == hal.Q_UPPER[3] + TARGET_MARGIN and tau2[0] == hal.TAU_LIMIT[0]
    assert notes == ["left_hip_pitch_joint", "left_knee_joint"] and TARGET_MARGIN == 3.0


@pytest.mark.parametrize("field,index,value,word", [("kp", 3, 1e4, "cap"), ("kd", 20, 50.0, "cap"), ("kp", 0, -1.0, "negative"),
                                                    ("q", 5, np.nan, "non-finite"), ("tau", 1, np.inf, "non-finite")])
def test_implausible_commands_are_fatal(field, index, value, word):
    q, kp, kd, tau = _cmd()
    dict(q=q, kp=kp, kd=kd, tau=tau)[field][index] = value
    assert word in sanitize(q, kp, kd, tau)[3]


def test_the_stop_command_and_the_tools_gains_are_below_the_caps():
    for kp, kd in ((np.zeros(hal.NJ), np.full(hal.NJ, hal.STOP_KD)), (hal.HOLD_KP, hal.HOLD_KD), (hal.JOG_KP, hal.HOLD_KD)):
        assert sanitize(hal.STAND_Q, kp, kd, np.zeros(hal.NJ))[3] is None


# ------------------------------------------------------------------------------------------------ HAL tables
def test_hal_order_and_tables():
    assert len(hal.JOINTS) == 31 and len(set(hal.JOINTS)) == 31
    assert hal.JOINTS[:3] == ("left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint")
    assert hal.JOINTS[12:15] == ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")
    assert hal.JOINTS[19:22] == ("left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint")
    assert hal.JOINTS[-2:] == ("head_yaw_joint", "head_pitch_joint")
    for table in (hal.Q_LOWER, hal.Q_UPPER, hal.TAU_LIMIT, hal.HOLD_KP, hal.HOLD_KD, hal.JOG_KP, hal.KP_CAP, hal.KD_CAP, hal.STAND_Q):
        assert table.shape == (31,)
    assert (hal.Q_LOWER < hal.Q_UPPER).all() and (hal.STAND_Q >= hal.Q_LOWER).all() and (hal.STAND_Q <= hal.Q_UPPER).all()
    assert all(hal.describe_positive(j) for j in hal.JOINTS)
    assert hal.is_bridge_node(hal.bridge_node_name(1234)) and not hal.is_bridge_node(hal.NODE_GUARD)


def test_imu_rotations_are_rotations_and_quaternions_match():
    from retone_deploy.mathx import qmat
    for name in hal.IMU_ROTATIONS:
        R = hal.imu_rotation_matrix(name)
        assert np.allclose(qmat(hal.quat_from_matrix(R)), R) and hal.rotation_name(R) == name
    with pytest.raises(ValueError):
        hal.imu_rotation_matrix("1 0 0 0 1 0 0 0 -1")                # a reflection


# ------------------------------------------------------------------------------------------------ the PC gamepad
POSIX = pytest.mark.skipif(not hasattr(socket, "MSG_DONTWAIT"), reason="the bridge runs on POSIX systems only")


def _bridge():
    """A bridge without ROS and without its control process: only what the gamepad handling and a trip touch."""
    sent = []
    br = Bridge(SimpleNamespace(send=lambda data, flags=0: sent.append(data)))
    br.last_rx = {"leg": 0.0}
    br.stop_payload = ()                                           # nothing is published: the bridge has no publishers yet
    return br, sent


def _joy(buttons):
    msg = [0] * 12
    for i in buttons:
        msg[i] = 1
    return SimpleNamespace(buttons=msg, axes=[0.0] * 6)


def _edges(br, script, period=0.02, joy_dt=0.05):
    """Run `script` = [(t_press, t_release, button)] through joy_node's behaviour (a message on every change and every
    joy_dt while unchanged) and the packet cadence; count GO edges the way runner.Operator does."""
    events = []
    for t0, t1, button in script:
        events += [(t0, (button,)), (t1, ())]
        t = t0 + joy_dt
        while t < t1:
            events.append((t, (button,)))
            t += joy_dt
    events.sort()
    edges, prev, stops, k = 0, False, 0, 0
    end = max(t1 for _, t1, _ in script) + 0.2
    t_pkt = period
    while t_pkt < end:
        while k < len(events) and events[k][0] <= t_pkt:
            br._joy(_joy(events[k][1]))
            k += 1
        remote = br._take_remote()
        edges += remote.go and not prev
        prev = remote.go
        stops += remote.stop
        t_pkt += period
    return edges, stops


@POSIX
@pytest.mark.parametrize("hold_s", [0.005, 0.03, 0.15, 1.0])
def test_one_go_press_is_one_edge_however_long_it_is_held(hold_s):
    br, _ = _bridge()
    go = hal.JOY_GO_BUTTONS[0]
    assert _edges(br, [(0.101, 0.101 + hold_s, go)]) == (1, 0)


@POSIX
def test_two_go_presses_are_two_edges():
    br, _ = _bridge()
    go = hal.JOY_GO_BUTTONS[0]
    assert _edges(br, [(0.1, 0.25, go), (0.6, 0.605, go)])[0] == 2


@POSIX
def test_stop_press_stops_and_stays_stopped():
    br, _ = _bridge()
    edges, stops = _edges(br, [(0.1, 0.11, hal.JOY_STOP_BUTTONS[0])])
    assert br.estop == "gamepad_stop" and stops > 5            # the trip keeps remote.stop set from then on


# ------------------------------------------------------------------------------------------------ robot gamepad GO and per-joint stop damping
def test_the_stop_command_is_the_native_per_joint_damping():
    """DAMPING_DEFAULT of mc_ros2_node on the X2 Ultra -N (firmware v1.1.1); a uniform 5.0 made the head and wrist
    motors vibrate hard."""
    from retone_deploy.robots.x2 import X2
    kd = hal.STOP_KD_JOINTS
    assert kd.shape == (hal.NJ,) and np.all(kd > 0.0) and np.all(kd <= hal.KD_CAP)
    by_name = dict(zip(hal.JOINTS, kd))
    assert by_name["head_yaw_joint"] == 0.01 and by_name["head_pitch_joint"] == 0.5
    assert by_name["left_wrist_pitch_joint"] == by_name["right_wrist_roll_joint"] == 1.0
    assert by_name["left_hip_pitch_joint"] == 9.0 and by_name["right_ankle_roll_joint"] == 3.0
    stop = X2.damping()
    assert np.array_equal(stop.kd, kd) and not stop.kp.any() and not stop.tau.any()
    assert sanitize(hal.STAND_Q, stop.kp, stop.kd, stop.tau)[3] is None


def _mc_request(desc, value=0):
    return SimpleNamespace(command=SimpleNamespace(action=SimpleNamespace(value=value), action_desc=desc), source="rc")


def _mc_response():
    return SimpleNamespace(response=SimpleNamespace(header=SimpleNamespace(code=None), status=SimpleNamespace(value=None),
                                                    message=""))


@POSIX
def test_a_robot_gamepad_go_burst_is_one_go_and_a_stop_is_never_debounced(monkeypatch):
    import retone_deploy.robots.x2.bridge as bridge_module
    br, _ = _bridge()
    br.cfg = {"rc_go": True}
    clock = [100.0]
    monkeypatch.setattr(bridge_module.time, "monotonic", lambda: clock[0])
    gos = 0
    for dt in (0.0, 0.2, 0.5, 0.9, 2.5):          # one press = a burst within 1 s; 2.5 s later: the next press
        clock[0] = 100.0 + dt
        br.go_latch = False
        br._set_mc_action(_mc_request("JOINT_DEFAULT"), _mc_response())
        gos += br.go_latch
    assert gos == 2
    clock[0] += 0.05                                # a stop right after a GO is obeyed at once
    br._set_mc_action(_mc_request("DAMPING_DEFAULT"), _mc_response())
    assert br.stop_latch and br.estop is not None and "robot_gamepad_stop" in br.estop
