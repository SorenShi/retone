"""The two back-ends without their outside world: G1Dds fed with synthetic LowState samples (no DDS, no SDK) and
SimRobot on a toy model (needs only mujoco).  What is checked is timing: control periods by the robot clock, and
when a command written with the tracker's official command timing reaches the drives."""
import math
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from retone_deploy.robots.base import Command, CommsError, RobotSpec
from retone_deploy.robots.g1 import G1
from retone_deploy.robots.g1 import crc
from retone_deploy.robots.g1 import dds as g1dds
from retone_deploy.robots.g1.dds import (CDR_LITTLE_ENDIAN, KEYS, LOWSTATE, G1Dds, PeriodClock, decode_remote, key_mask,
                                         layout_mismatch)

NJ = G1.nj


def ticks_of(rate_hz: float, seconds: float, start_ms: int = 1000):
    """Millisecond ticks of a stream at rate_hz, as the robot stamps them (whole milliseconds)."""
    return [start_ms + int(k * 1000.0 / rate_hz + 1e-6) for k in range(int(seconds * rate_hz))]


def test_remote_keys_map_to_go_and_stop():
    def raw(*keys):
        mask = sum(1 << KEYS[k] for k in keys)
        return [0, 0, mask & 0xFF, mask >> 8] + [0] * 36
    assert decode_remote(raw()).go is False and decode_remote(raw()).stop is False
    r = decode_remote(raw("start"))
    assert r.go and not r.stop and r.buttons == 1 << KEYS["start"]
    for key in ("B", "select"):
        r = decode_remote(raw(key))
        assert r.stop and not r.go
    for keys in (("A",), ("L1", "A"), ("X", "up", "L1")):            # L1 + A is the damping combination of older firmware:
        r = decode_remote(raw(*keys))                                   # it must never advance a phase
        assert not r.go and not r.stop
    assert key_mask(raw("B", "start")) == (1 << KEYS["B"]) | (1 << KEYS["start"])


@pytest.mark.parametrize("rate, per_period", [(500.0, (10,)), (1042.0, (20, 21)), (1000.0, (20,))])
def test_control_periods_follow_the_robot_clock(rate, per_period):
    clock = PeriodClock(period_ticks=20, every=int(round(rate / 50.0)))
    ticks = ticks_of(rate, 4.0)
    if rate == 1042.0:
        assert any(a == b for a, b in zip(ticks, ticks[1:]))        # some consecutive samples share a tick
    closing, n, counts = [], 0, []
    for tick in ticks:
        n += 1
        if clock.closes(tick):
            closing.append(tick); counts.append(n); n = 0
    assert len(closing) >= 190
    assert set(np.diff(closing)) == {20}                            # exactly 20 ms of robot clock, every period
    assert set(counts[1:]) <= set(per_period)
    if rate == 1042.0:
        assert abs(np.mean(counts[1:]) - 20.84) < 0.05              # counting 21 samples would give 20.16 ms periods


def test_period_clock_survives_lost_samples_and_falls_back_to_counting():
    clock = PeriodClock(period_ticks=20, every=21)
    ticks = [t for t in ticks_of(1042.0, 2.0) if not 1195 <= t <= 1262]      # the stream drops out for 68 ms
    closing = [t for t in ticks if clock.closes(t)]
    gaps = np.diff(closing)
    assert gaps.max() >= 60 and set(gaps[gaps < 60]) == {20}                 # one long period, then the 20 ms grid again
    counting = PeriodClock(period_ticks=0, every=4)                          # a tick that is not a millisecond clock
    assert [counting.closes(7 * k) for k in range(8)] == [False, False, False, True] * 2


# ---------------------------------------------------------------------------------------------------------------------
class FakeTime:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Wire:
    """Stands in for the DDS publisher: keeps what was written."""

    def __init__(self, clock):
        self.clock, self.sent = clock, []

    def Write(self, msg):
        self.sent.append((self.clock.now, msg.motor_cmd[0].q, msg.motor_cmd[0].kp, msg.motor_cmd[0].kd))
        return True


def low_cmd():
    return SimpleNamespace(mode_pr=0, mode_machine=0, reserve=[0, 0, 0, 0], crc=0,
                           motor_cmd=[SimpleNamespace(mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0) for _ in range(35)])


def low_state(tick: int, keys: int = 0, acc=(0.0, 0.0, 9.81), tau=0.0):
    """One LowState sample as the DDS back-end receives it: the bytes on the wire."""
    s = np.zeros(1, dtype=LOWSTATE)
    s["tick"], s["mode_machine"] = tick, 5
    s["quaternion"], s["accelerometer"] = [1.0, 0.0, 0.0, 0.0], acc
    s["motor_state"]["q"] = 0.01 * np.arange(35)
    s["motor_state"]["tau_est"] = tau
    s["motor_state"]["temperature"] = [30, 31]
    s["wireless_remote"][0, 2:4] = [keys & 0xFF, keys >> 8]
    return SimpleNamespace(data=CDR_LITTLE_ENDIAN + s.tobytes()[4:])


def test_lowstate_byte_layout_is_the_cdr_encoding_of_the_message():
    """LOWSTATE against an independent statement of the CDR rules: members in declaration order, each aligned to
    its own size (so one pad byte after the first motor's mode, three after every later one)."""
    motor = "4f2hf2II4I"                                                 # q dq ddq tau_est | temperature[2] | vol | sensor[2] | motorstate | reserve[4]
    fmt = "<4x" + "2I2B2xI13fh" + "Bx" + motor + ("B3x" + motor) * 34 + "40s4II"
    assert struct.calcsize(fmt) == LOWSTATE.itemsize == 2092
    rng = np.random.default_rng(0)
    values = [1, 2, 0, 5, 123456]                                        # version[2], mode_pr, mode_machine, tick
    imu = rng.normal(size=13).astype(np.float32).tolist()
    values += imu + [37]
    motors = []
    for k in range(35):
        m = [1] + rng.normal(size=4).astype(np.float32).tolist() + [30 + k, 31 + k, 48.0, 7, 8, k % 3, 0, 0, 0, 0]
        motors.append(m); values += m
    remote = bytes(range(40))
    data = struct.pack(fmt, *values, remote, 0, 0, 0, 0, 0xDEADBEEF)
    s = np.frombuffer(data, dtype=LOWSTATE)[0]
    assert s["tick"] == 123456 and s["mode_machine"] == 5 and s["mode_pr"] == 0
    assert s["quaternion"].tolist() == imu[0:4] and s["gyroscope"].tolist() == imu[4:7] and s["accelerometer"].tolist() == imu[7:10]
    for k, m in enumerate(motors):
        got = s["motor_state"][k]
        assert [got["q"], got["dq"], got["ddq"], got["tau_est"]] == m[1:5] and got["temperature"].tolist() == m[5:7]
        assert got["motorstate"] == k % 3
    assert s["wireless_remote"].tobytes() == remote


@pytest.fixture
def robot(monkeypatch):
    """A G1Dds as it is after start() on a 1042 Hz stream with a millisecond tick, wired to a recording publisher."""
    clock = FakeTime()
    monkeypatch.setattr(g1dds, "time", clock)
    r = G1Dds(iface=None, domain=1)
    r.mode_machine = 5
    r._msg = low_cmd()
    r._pub = Wire(clock)
    r.state_rate, r._tick_seconds, r._tick_step = 1042.0, 1e-3, 1
    r.period_ticks, r.frame_div, r.republish_div = 20, 21, 10
    r._fresh_stream()
    r._started = True
    r._cleared = True
    r.clock = clock
    return r


def feed(robot, ticks, **state):
    """Deliver LowState samples at their robot-clock times; returns the packets the control loop would have read."""
    packets = []
    for tick in ticks:
        robot.clock.now = 100.0 + tick * 1e-3
        robot._on_state(low_state(tick, **state))
        if robot._handover is not None:
            packets.append(robot.read_frame())
    return packets


def command(value: float) -> Command:
    return Command(np.full(NJ, value), np.full(NJ, 40.0), np.full(NJ, 2.0), np.zeros(NJ))


def test_dds_packets_cover_20_ms_of_robot_clock_at_1042_hz(robot):
    packets = feed(robot, ticks_of(1042.0, 1.0), acc=(0.3, 0.0, 9.81), tau=2.0)
    assert len(packets) >= 48
    assert np.allclose(np.diff([p.t for p in packets]), 0.020, atol=1e-12)
    assert {p.n_samples for p in packets[1:]} <= {20, 21} and robot.missed_frames == 0 and robot.lost_samples == 0
    for p in packets[1:]:                                           # 0.3 m/s^2 for 20 ms, however many samples it took
        assert np.allclose(p.dv_world, [0.3 * 0.020, 0.0, 0.0], atol=1e-7)             # the wire carries float32
        assert np.allclose(p.tau, 2.0) and p.temperature == 31.0 and np.allclose(p.q, 0.01 * np.arange(NJ))
    assert robot.estop is None and callable(robot.describe) and robot.describe()["tick_ms"] is True


def test_dds_command_timing_follows_not_before_and_delay(robot):
    ticks = ticks_of(1042.0, 0.4)
    wire = robot._pub
    closes = []                                                     # wall-clock arrival of each period's last sample
    for tick in ticks:
        robot.clock.now = 100.0 + tick * 1e-3
        robot._on_state(low_state(tick))
        if robot._handover is None:
            continue
        robot.read_frame()
        closes.append(robot.clock.now)
        robot.clock.now += 0.004                                    # the policy takes 4 ms
        k = len(closes)
        if k <= 5:
            robot.write(command(float(k)), 0.0, 0.0)                # as soon as it is computed
        elif k <= 10:
            robot.write(command(float(k)), 0.0, 0.020)              # official ScaleBFM timing: one period after the sample
        else:
            robot.write(command(float(k)), 0.010, 0.020)            # the same plus 10 ms of injected latency
    first = {}
    for t, q, kp, kd in wire.sent:
        first.setdefault(round(q), t)
    for k in range(1, len(closes)):
        if k not in first:
            continue
        lag = first[k] - closes[k - 1]
        if k <= 5:
            assert abs(lag - 0.004) < 1e-9, (k, lag)
        elif k <= 10:
            assert 0.020 - 1e-9 <= lag < 0.0215, (k, lag)           # released by the first state sample at / after 20 ms
        else:
            assert 0.030 - 1e-9 <= lag < 0.0315, (k, lag)
    assert {1, 5, 6, 10, 11, 15} <= set(first)
    times = [t for t, *_ in wire.sent]                              # between commands the active one is re-published
    assert max(np.diff(times)) < 0.012


def test_dds_stop_button_trips_from_the_state_thread_and_only_damping_leaves(robot):
    ticks = ticks_of(1042.0, 0.3)
    feed(robot, ticks[:60])
    robot.write(command(0.5), 0.0, 0.020)                           # still waiting in the delay line ...
    robot._on_state(low_state(ticks[60], keys=1 << KEYS["B"]))      # ... when B is pressed
    assert robot.estop == "remote"
    sent_at_trip = len(robot._pub.sent)
    assert robot._pub.sent[-1][2] == 0.0 and robot._pub.sent[-1][3] == G1.damping_kd
    robot.write(command(0.7), 0.0, 0.0)                             # the control loop has not noticed yet
    packets = feed(robot, ticks[61:200])
    assert all(p.remote.stop for p in packets)                      # it is told through the packet
    after = robot._pub.sent[sent_at_trip:]
    assert after and all(kp == 0.0 and kd == G1.damping_kd for _, _, kp, kd in after)


def test_dds_watchdog_and_halt(robot):
    ticks = ticks_of(1042.0, 1.0)
    feed(robot, ticks[:30])
    robot.write(command(0.2), 0.0, 0.0)
    feed(robot, ticks[30:140])                                      # 100 ms without a command: still fine
    assert robot.estop is None
    feed(robot, ticks[140:260])                                     # more than 150 ms: the watchdog damps the robot
    assert robot.estop == "control_loop_watchdog" and robot._pub.sent[-1][2] == 0.0
    robot.start()                                                   # next trial of the session
    assert robot.estop is None
    feed(robot, ticks[260:300])
    robot.write(command(0.3), 0.0, 0.020)
    robot.stop(damping=True)                                        # end of trial with a command still queued
    n = len(robot._pub.sent)
    feed(robot, ticks[300:400])
    assert all(kp == 0.0 for _, _, kp, _ in robot._pub.sent[n:]) and len(robot._pub.sent) > n


def test_dds_malformed_sample_ends_in_damping(robot):
    feed(robot, ticks_of(1042.0, 0.1))
    robot.write(command(0.4), 0.0, 0.0)
    robot._on_state(SimpleNamespace(data=b"\x00\x01\x00\x00" + bytes(100)))     # not a LowState of the layout we read
    assert robot.estop == "dds_callback_error" and "unexpected LowState" in robot.callback_error
    assert robot._pub.sent[-1][2] == 0.0 and robot._pub.sent[-1][3] == G1.damping_kd


def test_dds_merges_periods_the_control_loop_missed_and_bounds_what_it_keeps(robot):
    ticks = ticks_of(1042.0, 2.0)
    for tick in ticks[:70]:                                         # three periods arrive, nobody reads
        robot.clock.now = 100.0 + tick * 1e-3
        robot._on_state(low_state(tick, acc=(0.3, 0.0, 9.81)))
    pkt = robot.read_frame()
    assert robot.missed_frames == 2 and pkt.n_samples > 40
    for tick in ticks[70:]:                                         # between trials: nothing is read for a long time
        robot.clock.now = 100.0 + tick * 1e-3
        robot._on_state(low_state(tick))
    assert len(robot._handover[0]) <= g1dds.MAX_UNREAD_PERIODS * 21


class StubLowState:
    """Stands in for the SDK's LowState_: deserialize() gives an object with the SDK's attribute names."""

    @staticmethod
    def deserialize(data):
        s = np.frombuffer(data, dtype=LOWSTATE)[0]
        motors = [SimpleNamespace(q=float(m["q"]), dq=float(m["dq"]), tau_est=float(m["tau_est"]),
                                  temperature=m["temperature"].tolist(), motorstate=int(m["motorstate"]))
                  for m in s["motor_state"]]
        return SimpleNamespace(tick=int(s["tick"]), mode_machine=int(s["mode_machine"]), mode_pr=int(s["mode_pr"]),
                               imu_state=SimpleNamespace(quaternion=s["quaternion"].tolist(), gyroscope=s["gyroscope"].tolist(),
                                                         accelerometer=s["accelerometer"].tolist()),
                               motor_state=motors, wireless_remote=s["wireless_remote"].tolist())


def test_lowstate_offsets_come_from_the_layout():
    assert g1dds.TICK_AT == LOWSTATE.fields["tick"][1] == 16
    assert g1dds.MODE_MACHINE_AT == LOWSTATE.fields["mode_machine"][1] == 13
    assert g1dds.KEYS_AT == LOWSTATE.fields["wireless_remote"][1] + 2 == 2034
    data = low_state(4242, keys=1 << KEYS["B"]).data
    assert g1dds._TICK.unpack_from(data, g1dds.TICK_AT)[0] == 4242 and data[g1dds.MODE_MACHINE_AT] == 5
    assert key_mask(data[g1dds.KEYS_AT - 2:]) == 1 << KEYS["B"]


def test_layout_mismatch_reports_what_differs():
    data = low_state(77, keys=5, tau=1.5).data
    assert layout_mismatch(data, StubLowState.deserialize(data)) is None
    other = StubLowState.deserialize(data)
    other.motor_state[3].tau_est += 1.0
    assert "motor q/dq/tau_est" in layout_mismatch(data, other)
    longer = data + bytes(8)                                            # e.g. another encoding of the same message
    assert "2100 bytes" in layout_mismatch(longer, other)


def test_lowstate_layout_against_the_sdk_serializer():
    """The raw decoder against unitree_sdk2py's own encoding of a LowState with a distinct value in every field."""
    pytest.importorskip("unitree_sdk2py")
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    m = unitree_hg_msg_dds__LowState_()
    rng = np.random.default_rng(0)
    m.version = [0xAABBCCDD, 0x11223344]; m.mode_pr = 7; m.mode_machine = 15; m.tick = 0x01020304
    for name, n in (("quaternion", 4), ("gyroscope", 3), ("accelerometer", 3), ("rpy", 3)):
        setattr(m.imu_state, name, [float(np.float32(x)) for x in rng.normal(size=n)])
    m.imu_state.temperature = -123
    for i, ms in enumerate(m.motor_state):
        ms.mode = i + 1; ms.q = float(np.float32(i + 0.1)); ms.dq = float(np.float32(-i - 0.2)); ms.ddq = float(np.float32(3.0 * i))
        ms.tau_est = float(np.float32(0.5 * i - 7)); ms.temperature = [40 + i, -i]; ms.vol = float(np.float32(48.5 + i))
        ms.sensor = [7 * i, 11 * i]; ms.motorstate = 1000 + i; ms.reserve = [i, i + 1, i + 2, i + 3]
    m.wireless_remote = list(range(100, 140)); m.reserve = [9, 8, 7, 6]; m.crc = 0xDEADBEEF
    data = m.serialize()
    assert layout_mismatch(data, LowState_.deserialize(data)) is None
    assert data[g1dds.MODE_MACHINE_AT] == 15 and g1dds._TICK.unpack_from(data, g1dds.TICK_AT)[0] == 0x01020304
    assert (data[g1dds.KEYS_AT], data[g1dds.KEYS_AT + 1]) == (102, 103)
    try:
        v2 = m.serialize(use_version_2=True)
    except Exception:                                                   # this cyclonedds cannot write XCDR2 for the type
        return
    if v2 != data:                                                      # another encoding is reported, not misread
        assert layout_mismatch(v2, LowState_.deserialize(v2)) is not None


def test_dds_sends_nothing_before_start_has_cleared_the_link(monkeypatch):
    clock = FakeTime()
    monkeypatch.setattr(g1dds, "time", clock)
    r = G1Dds(iface=None, domain=1)
    r._msg, r._pub = low_cmd(), Wire(clock)
    with pytest.raises(CommsError, match="no rt/lowstate within"):
        r._wait_first_sample(timeout=0.5)                               # nothing arrives at all: the cable
    r._on_state(SimpleNamespace(data=b"\x00\x07\x00\x00" + bytes(2096)))     # samples arrive in another encoding
    assert r.mode_machine is None and r.estop == "dds_callback_error" and not r._pub.sent
    with pytest.raises(CommsError, match="cannot be read.*decode=sdk"):
        r._wait_first_sample(timeout=0.5)                               # ... says so, not "check the cable"
    r.write(G1.damping(), 0.0)                                          # the runner's stop after a failed start
    r.stop(damping=True)
    r.stop(damping=True)                                                # twice, as an exit hook would
    assert not r._pub.sent                                              # nothing, not even damping with mode_machine 0
    G1Dds(domain=1).stop()                                              # before start() created anything


def test_dds_stop_survives_a_dead_publisher(robot):
    feed(robot, ticks_of(1042.0, 0.05))
    robot.write(command(0.1), 0.0, 0.0)

    def dead(msg):
        raise RuntimeError("DDS entity deleted")
    robot._pub.Write = dead
    robot.stop(damping=True)                                            # e.g. from an exit hook during interpreter teardown
    assert any("could not be sent" in e for e in robot.events)


def test_dds_queued_command_never_follows_damping():
    """The receive thread takes a due policy command from the delay line; the control loop writes damping at that
    very moment.  Whatever the thread switches, the damping command is the last one on the wire."""
    r = G1Dds(iface=None, domain=1)
    r.mode_machine, r._msg = 5, low_cmd()
    sent = []
    r._pub = SimpleNamespace(Write=lambda msg: sent.append(msg.motor_cmd[0].kp) or True)
    r._tick_seconds, r._tick_step, r.period_ticks, r.frame_div, r.republish_div = 1e-3, 1, 20, 21, 1000
    r._fresh_stream()
    r._started = r._cleared = True
    popped, written = threading.Event(), threading.Event()
    due = r.delay.due

    def slow_due(now):
        cmd = due(now)
        if cmd is not None:
            popped.set()
            written.wait(0.05)                                          # the control loop gets its chance right here
        return cmd
    r.delay.due = slow_due
    r._packet_rx = time.monotonic()
    r.write(command(0.3), 0.0, 0.002)                                   # queued for 2 ms
    time.sleep(0.004)
    dds = threading.Thread(target=r._on_state, args=(low_state(1000),))
    dds.start()
    assert popped.wait(1.0)
    r.write(G1.damping(), 0.0)
    written.set()
    dds.join()
    assert sent == [40.0, 0.0]                                          # policy first, damping last, nothing after


def test_dds_reports_its_own_trips_in_estop_not_as_the_operator(robot):
    ticks = ticks_of(1042.0, 1.0)
    feed(robot, ticks[:30])
    robot.write(command(0.2), 0.0, 0.0)
    packets = feed(robot, ticks[30:300])                                # no command for 270 ms: the watchdog trips
    assert robot.estop == "control_loop_watchdog"
    assert not any(p.remote.stop for p in packets)                      # the operator pressed nothing


def test_dds_backlog_after_a_gap_covers_only_what_it_keeps(robot):
    """Nobody reads for 1 s, the stream pauses 100 ms, and the first sample after the pause closes a period of one
    sample.  The backlog keeps MAX_UNREAD_PERIODS periods and its delta-velocity covers just their time."""
    ticks = ticks_of(1042.0, 1.0)
    ticks += [ticks[-1] + 100]
    for tick in ticks:
        robot.clock.now = 100.0 + tick * 1e-3
        robot._on_state(low_state(tick, acc=(0.3, 0.0, 9.81)))
    pkt = robot.read_frame()
    keep = g1dds.MAX_UNREAD_PERIODS * robot.frame_div
    assert pkt.n_samples == keep and pkt.tick == ticks[-1]
    covered = (ticks[-1] - ticks[-keep - 1]) * 1e-3                     # from the newest dropped sample to the last one
    assert abs(pkt.dv_world[0] - np.float32(0.3) * covered) < 1e-6


def deliver(robot, ticks, gap_s=0.0, **state):
    """Deliver samples without reading packets (the control loop is busy elsewhere)."""
    robot.clock.now += gap_s
    for tick in ticks:
        robot.clock.now += 1.0 / 1042.0
        robot._on_state(low_state(tick, **state))


def test_dds_one_late_sample_blocks_nothing(robot):
    """The reviewer's case: during a trial one sample arrives 1 ms 'back in time'.  It is a reordered sample, not a
    restart: it is counted and left out, the operator's B still damps the robot, and so does the control loop."""
    ticks = ticks_of(1042.0, 0.5)
    feed(robot, ticks[:200])
    robot.write(command(0.2), 0.0, 0.0)
    feed(robot, ticks[200:300])
    robot.write(command(0.25), 0.0, 0.0)
    packets = feed(robot, [ticks[299] - 1] + ticks[300:330])
    assert robot._cleared and robot._block_reason is None and robot.late_samples == 1
    assert all(p.tick > ticks[299] for p in packets)                    # the late sample is in no packet
    n = len(robot._pub.sent)
    feed(robot, ticks[330:340], keys=1 << KEYS["B"])                     # the operator presses B
    assert robot.estop == "remote" and robot._pub.sent[-1][2] == 0.0 and len(robot._pub.sent) > n
    robot.write(G1.damping(), 0.0)                                       # the runner's stop
    robot.stop(damping=True)
    assert robot._pub.sent[-1][2] == 0.0 and robot._pub.sent[-1][3] == G1.damping_kd


def test_dds_steps_back_below_a_second_are_late_samples_not_restarts(robot):
    ticks = ticks_of(1042.0, 1.0)
    deliver(robot, ticks)
    deliver(robot, [ticks[-1] - 900])                                   # 0.9 s back, no silence: late
    assert robot._cleared and robot.late_samples == 1
    deliver(robot, [ticks[-1] - 300], gap_s=0.8)                        # back after 0.8 s of silence: still late
    assert robot._cleared and robot.late_samples == 2


def test_dds_robot_restart_blocks_sending_and_says_so(robot, monkeypatch):
    ticks = ticks_of(1042.0, 1.5)                                       # robot clock at 2.5 s
    feed(robot, ticks)
    robot.write(command(0.2), 0.0, 0.0)
    n = len(robot._pub.sent)
    deliver(robot, [5 + k for k in range(60)])                          # the clock jumps back 2.5 s: switched off and on
    assert not robot._cleared and any("robot restarted" in e for e in robot.events)
    with pytest.raises(CommsError, match="robot restarted"):
        robot.read_frame()                                              # the control loop is told at once ...
    with pytest.raises(CommsError, match="robot restarted"):
        robot.write(G1.damping(), 0.0)                                  # ... also when it tries to stop the robot
    deliver(robot, [65 + k for k in range(20)], keys=1 << KEYS["B"])
    robot.stop(damping=True)
    assert len(robot._pub.sent) == n                                    # nothing reaches a robot that may run its own mode
    assert any("no damping sent" in e for e in robot.events)
    calls = []

    def check():
        calls.append(True)
        if len(calls) == 1:
            raise CommsError("rate outside the expected range")
    monkeypatch.setattr(robot, "_check_stream", check)
    deliver(robot, [85 + k for k in range(20)])
    with pytest.raises(CommsError):
        robot.start()                                                   # the check fails: the restart stays pending
    with pytest.raises(CommsError, match="robot restarted"):
        robot.write(command(0.3), 0.0, 0.0)
    robot.start()                                                       # checked again, now it passes
    assert calls == [True, True] and robot._cleared and robot._block_reason is None
    feed(robot, [105 + k for k in range(30)])
    robot.write(command(0.4), 0.0, 0.0)
    assert robot._pub.sent[-1][1] == pytest.approx(0.4)


def test_dds_restart_during_start_is_not_cleared(robot, monkeypatch):
    """The robot restarts while start() is checking it for the next trial: start() must not allow commands."""
    deliver(robot, ticks_of(1042.0, 1.5))

    def listening():
        deliver(robot, [5 + k for k in range(30)])                      # it restarts while start() listens on rt/lowcmd
    monkeypatch.setattr(robot, "_check_no_other_commander", listening)
    with pytest.raises(CommsError, match="robot restarted"):
        robot.start()
    assert not robot._cleared and robot._restarted


def test_dds_a_step_back_after_a_silence_is_a_restart(robot):
    ticks = ticks_of(1042.0, 0.5)
    deliver(robot, ticks)
    deliver(robot, [ticks[-1] - 200], gap_s=1.5)                        # silent 1.5 s, then the clock is 0.2 s back
    assert not robot._cleared and "after 1.5 s without LowState" in robot._block_reason


def lowcmd_bytes(kp: float) -> bytes:
    motors = [(1, 0.1, 0.0, 0.0, kp if k == 3 else 0.0, 1.0, 0) for k in range(35)]
    return CDR_LITTLE_ENDIAN + crc.pack_hg_lowcmd(0, 5, motors)


def test_dds_start_refuses_when_another_program_commands_the_robot(robot):
    robot._lowcmd_sub = object()                                        # (the DDS subscriber of start())
    robot._on_lowcmd(SimpleNamespace(data=lowcmd_bytes(55.5)))          # not listening: ignored
    assert robot._lowcmd_seen == []
    others = []
    clock_sleep = robot.clock.sleep

    def sleep(seconds):                                                 # somebody publishes while start() listens
        if robot._listening:
            assert not robot._cleared                                   # ... and this process sends nothing meanwhile
            for kp in others:
                robot._on_lowcmd(SimpleNamespace(data=lowcmd_bytes(kp)))
            deliver(robot, [robot._state_tick + 1 + k for k in range(int(seconds * 1042))])   # the stream goes on
        clock_sleep(seconds)
    robot.clock.sleep = sleep
    deliver(robot, ticks_of(1042.0, 0.05))
    robot.start()                                                       # quiet: fine
    assert robot._cleared and robot.missed_frames == 0 and robot._handover is None   # listening is not a missed period
    others[:] = [55.5, 0.0]
    deliver(robot, ticks_of(1042.0, 0.05, start_ms=2000))
    with pytest.raises(CommsError, match=r"another program is publishing rt/lowcmd \(2 messages in 0.3 s, 1 with non-zero"):
        robot.start()
    n = len(robot._pub.sent)
    robot.write(G1.damping(), 0.0)
    robot.stop(damping=True)
    assert len(robot._pub.sent) == n                                    # two command sources must not fight
    assert max(g1dds._KP.unpack_from(lowcmd_bytes(55.5), at)[0] for at in g1dds.LOWCMD_KP_AT) == pytest.approx(55.5)


def test_dds_motion_mode_is_checked_on_every_start_on_the_robot(robot, monkeypatch):
    robot.domain = 0
    feed(robot, ticks_of(1042.0, 0.05))
    calls = []

    def check(release=True):
        calls.append(release)
        n = len(robot._pub.sent)
        feed(robot, [robot._state_tick + 1 + k for k in range(20)])     # while it is checked nothing leaves
        assert len(robot._pub.sent) == n and not robot._cleared
        if len(calls) == 3:
            raise CommsError("the built-in motion mode 'ai' is active")
    monkeypatch.setattr(robot, "_release_motion_mode", check)
    robot.start()
    robot.start()
    assert calls == [True, True] and robot._cleared
    with pytest.raises(CommsError):
        robot.start()
    n = len(robot._pub.sent)
    robot.write(G1.damping(), 0.0)                                      # the runner's stop after the failed start
    robot.stop(damping=True)
    feed(robot, [robot._state_tick + 1 + k for k in range(20)])
    assert len(robot._pub.sent) == n                                    # never a second command source


def test_dds_sdk_decoder_gives_the_same_packets(monkeypatch):
    clock = FakeTime()
    monkeypatch.setattr(g1dds, "time", clock)
    packets = {}
    for decode in ("raw", "sdk"):
        r = G1Dds(iface=None, domain=1, decode=decode)
        r._state_type = StubLowState
        r.mode_machine, r._msg, r._pub = 5, low_cmd(), Wire(clock)
        r.state_rate, r._tick_seconds, r._tick_step = 1042.0, 1e-3, 1
        r.period_ticks, r.frame_div, r.republish_div = 20, 21, 10
        r._fresh_stream()
        r._started = r._cleared = True
        r.clock = clock
        packets[decode] = feed(r, ticks_of(1042.0, 0.3), acc=(0.3, 0.1, 9.81), tau=1.25, keys=1 << KEYS["start"])
    assert len(packets["raw"]) == len(packets["sdk"]) >= 14
    for a, b in zip(packets["raw"], packets["sdk"]):
        assert a.t == b.t and a.n_samples == b.n_samples and a.remote.go and b.remote.go
        for key in ("q", "dq", "quat", "gyro", "tau", "dv_world", "acc_body"):
            assert np.array_equal(getattr(a, key), getattr(b, key)), key
    with pytest.raises(ValueError):
        G1Dds(decode="fast")


# ---------------------------------------------------------------------------------------------------------------------
TOY_XML = """
<mujoco>
  <option timestep="0.001" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="5"/>
      <body name="link1" pos="0 0.15 0">
        <joint name="swing" type="hinge" axis="0 1 0" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/>
      </body>
      <body name="link2" pos="0 -0.15 0">
        <joint name="twist" type="hinge" axis="1 0 0" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="twist" ctrlrange="-20 20"/>
    <motor joint="swing" ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"""


@pytest.fixture
def toy(tmp_path):
    """A two-joint robot that is not a G1: joint order differs from the model's, own root body, own IMU position.
    It floats without gravity, so that only the joint drives move it."""
    pytest.importorskip("mujoco")
    xml = tmp_path / "toy.xml"
    xml.write_text(TOY_XML)
    spec = RobotSpec(name="toy", label="two-joint toy", joints=("swing", "twist"), imu_pos=(0.0, 0.0, 0.05),
                     root_body="base", feet=(), groups={"all": (0, 1)})
    return SimpleNamespace(robot=spec, scene_xml=xml, sim_dt=0.001, control_dt=0.02, tau_max=np.array([20.0, 20.0]),
                           kp=np.array([30.0, 30.0]), kd=np.array([1.0, 1.0]), default_q=np.array([0.2, -0.1]))


def test_sim_robot_runs_any_robot_spec(toy):
    from retone_deploy.robots.sim import SimRobot
    robot = SimRobot(toy, noise="none", stand_height=1.0)
    robot.start()
    pkt = robot.read_frame()
    assert pkt.q.shape == (2,) and pkt.n_samples == 10 and abs(pkt.t - 0.02) < 1e-9
    assert np.allclose(pkt.q, toy.default_q, atol=0.05)                 # held at the stand pose, in the spec's order
    robot.write(Command(np.array([0.6, -0.1]), toy.kp, toy.kd, np.zeros(2)))
    for _ in range(25):
        pkt = robot.read_frame()
    assert abs(pkt.q[0] - 0.6) < 0.1 and abs(pkt.q[1] + 0.1) < 0.1      # "swing" moved, "twist" did not
    assert robot.describe()["kind"] == "sim" and robot.spec.name == "toy" and robot.lockstep and not robot.real
    assert robot.truth()["q"].shape == (2,)


@pytest.mark.parametrize("loop_ms, not_before, delay, expect_ms", [
    (0.0, 0.0, 0.0, 0.0),          # the benchmark's zero-delay command
    (8.0, 0.0, 0.0, 8.0),          # the loop needs 8 ms
    (8.0, 0.020, 0.0, 20.0),       # official timing of one control period: the loop time disappears in it
    (12.0, 0.020, 0.010, 30.0),    # ... plus 10 ms of injected latency
    (25.0, 0.020, 0.0, 25.0),      # a loop slower than the official timing is not held back further
    (8.0, 0.0, 0.030, 38.0),       # injected latency on a tracker without a timing of its own
])
def test_sim_command_becomes_active_at_the_documented_time(toy, loop_ms, not_before, delay, expect_ms):
    from retone_deploy.robots.sim import SimRobot
    robot = SimRobot(toy, noise="none", stand_height=1.0, loop_delay_ms=loop_ms)
    robot.start()
    robot.read_frame()
    t_write = robot.t
    marker = Command(np.array([0.123, 0.0]), toy.kp, toy.kd, np.zeros(2))
    robot.write(marker, delay, not_before)
    active_at = None
    robot.substeps = robot.sample_every = 1                              # from here on: single physics steps
    for _ in range(60):
        robot.read_frame()
        if robot.cmd.q[0] == 0.123 and active_at is None:
            active_at = robot.t - robot.dt - t_write                     # start of the step that first used it
    assert active_at is not None and abs(1e3 * active_at - expect_ms) < 1e-6, active_at


def test_sim_loose_joint_is_selected_by_name_and_reads_the_motor_side(toy):
    from retone_deploy.robots.sim import LooseJoint, SimRobot
    assert LooseJoint.parse("swing:2000:1:0.02") == LooseJoint("swing", 2000.0, 1.0, 0.02)
    with pytest.raises(ValueError):
        LooseJoint.parse("13:2000:1")
    with pytest.raises(ValueError):
        SimRobot(toy, loose_joints=["no_such_joint:2000:1:0.02"])
    tight = SimRobot(toy, noise="none", stand_height=1.0)
    loose = SimRobot(toy, noise="none", stand_height=1.0, loose_joints=["swing:2000:1:0.02"])
    assert loose.describe()["loose_joints"] == [{"joint": "swing", "k": 2000.0, "c": 1.0, "backlash": 0.02}]
    out = {}
    for name, robot in (("tight", tight), ("loose", loose)):
        robot.start()
        robot.write(Command(np.array([0.5, -0.1]), toy.kp, toy.kd, np.zeros(2)))
        for _ in range(40):
            pkt = robot.read_frame()
        out[name] = (pkt.q.copy(), robot.truth()["q"].copy())
    assert np.allclose(out["tight"][0], out["tight"][1], atol=1e-9)      # tight drive: the encoder is the joint
    gap = abs(out["loose"][0][0] - out["loose"][1][0])                   # loose drive: motor and link differ ...
    assert 1e-4 < gap <= 0.02 + 0.01                                     # ... by at most the free play (plus wind-up)
    assert abs(out["loose"][0][1] - out["loose"][1][1]) < 1e-9           # the other joint is untouched
    assert math.isfinite(gap)
