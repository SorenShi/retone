"""The X2 bridge: the one process that talks ROS 2 to the robot on behalf of the control loop.

Why a separate process.  The X2 streams five topics at 333-1000 Hz and holds a command only as long as
somebody keeps sending it (the HAL has no time-out).  Handling that inside the control process would put
some 2500 message receptions and 2000 publications per second on the interpreter lock that policy
inference needs (on the G1 a 1 kHz state handler in the control process doubled the inference time).  So
the control process never imports rclpy.  `X2Ros2` (ros2.py) starts this bridge as a child in its own
session (a closed terminal or a dropped SSH link hangs up the control process, not the bridge) and talks to it
over a Unix socket pair (SOCK_SEQPACKET: message boundaries, and each side sees at once when the other dies):

    control process                          bridge (this file)                      robot / fake robot
    read_frame()  -- REQ ------------------>  merges leg + waist + arm + head + IMU   <-- state topics, IMU
                  <------------- PKT -------  into samples on the leg topic's clock,
    write(cmd)    -- CMD ------------------>  closes a period every 20 ms of robot    --> command topics, 500 Hz
    stop()        -- STOP -->  <-- ACK ----   time, aggregates it (FrameAggregator)   --> heartbeat (for the guard)

One thread, one loop.  The loop sleeps in a wait on the leg-state subscription (at most 0.5 ms), then
(1) takes the new state messages, (2) takes the control process's messages, (3) every 2 ms does the periodic
work.  Nothing here can block: subscriptions and the socket are polled, publications are best-effort.  A pass
that raises is caught: the robot gets the stop command and the bridge leaves without telling the guard that
it released the robot, so that the guard takes over.

What the bridge guarantees on its own, whatever the control process does:
  * zero-order hold: the active command is re-published to all four command topics every 2 ms; a command
    with a release time (`not_before_s` after the sample that closed the packet it answers, plus `delay_s`)
    leaves when that time has come;
  * every command is checked: non-finite values, negative or excessive gains (hal.KP_CAP / KD_CAP) stop the
    robot; torques are clamped to the drive limits, position targets to the joint ranges +- 3 rad (the runner's
    SafetyLimits.target_margin: trackers legitimately command past the range to ask for torque from a weak or
    delayed drive, as the vendor's controller and the simulator allow; only a diverging policy goes further);
  * control-loop watchdog: once a command was written, 150 ms without a new one => the stop command
    (stiffness 0, damping `spec.damping_kd`, everything else 0), kept up at 500 Hz;
  * operator stop without the control loop: a STOP button on /joy (also during the start-up examination, which
    then refuses), the robot's own gamepad asking the (stopped) motion controller for anything but a stand (the
    bridge answers that service, as the vendor's mc-rl deployment does), the guard reporting that it tripped or quit;
  * the gamepad's GO / STOP reach the control loop as button LEVELS (held = True), plus a latch for a press shorter
    than one control period: the runner counts rising edges, so one press is one edge however long it is held;
  * the stop command also on: a state stream silent for 100 ms, a joint group in a protective state, a second
    publisher on the command topics, a required gamepad going silent, a required guard no longer heard for 1 s,
    the system state leaving the one the trial began in (an e-stop, a migration), the control process disappearing;
  * start() during a trial without stop() first sends the stop command;
  * after stop() only the stop command leaves until the next write(); a command still waiting for its
    release time is dropped;
  * at exit (close, SIGTERM, SIGHUP, the control process gone) everything the control process still sends is
    ignored and the stop command is published for 0.6 s.  The bridge then tells the guard "released" only when
    the stop command was the last thing it published AND the robot's state stream stayed alive through those
    0.6 s; otherwise it lets its heartbeat lapse, and the guard trips and keeps sending the stop command;
  * when somebody else starts publishing on the command topics (the native controller was restarted), the bridge
    stops the robot for 0.5 s if it was commanding, then goes silent ("yielded") instead of fighting it; the guard
    stands down too.
What it cannot do: act when this PC hangs or the cable is out.  Then the robot keeps its last command; see
guard.py and the operator procedure.

Start-up (every `start()`): the read-only examination of check.py, with this bridge and the guard allowed on the
command topics; any problem is returned to the control process as a CommsError text and nothing is published.  The
command publishers are created only when the first examination has passed (and must then be matched by the robot's
subscriptions within a second): a second program of ours started meanwhile (a `jog` during a `run`) finds the first
one's publishers in ITS examination and refuses, instead of making the running one see a foreign commander.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import struct
import sys
import time

import numpy as np

from retone_deploy.mathx import qmul
from retone_deploy.robots.base import Remote
from retone_deploy.robots.x2 import hal, wire

# ---- messages on the socket pair: one kind byte, then the payload
K_CONFIG, K_START, K_REQ, K_CMD, K_STOP, K_BIAS, K_CLOSE, K_TAU_CAP = 1, 2, 3, 4, 5, 6, 7, 8   # control -> bridge
K_HELLO, K_READY, K_FAIL, K_PKT, K_EVENT, K_ACK, K_FAULT = 16, 17, 18, 19, 20, 21, 22          # bridge -> control
REPUBLISH_S = 0.002           # zero-order hold: 500 Hz, the rate of the vendor's own controller
HEARTBEAT_S = 0.01
EXIT_STOP_S = 0.6             # the stop command is published this long before the bridge leaves
STREAM_ALIVE_S = 0.1          # ... and the leg stream must not pause longer than this meanwhile ("released")
YIELD_STOP_S = 0.5            # stop command this long after a second commander appeared, before going silent
JOY_TIMEOUT_S = 0.5           # joy_node repeats its state at 20 Hz: a required gamepad silent this long is lost
GUARD_LOST_S = 1.0            # the guard publishes its status at 5 Hz: a required guard silent this long is gone
TARGET_MARGIN = 3.0           # rad beyond the joint range a position target may go (runner SafetyLimits.target_margin)
MATCH_WAIT_S = 1.0            # the robot's subscriptions must match our new command publishers within this
SETTLE_WAIT_S = 6.0           # start-up examination: how long a robot still swinging on the hoist is waited for
MAX_UNREAD_PERIODS = 8        # samples kept while the control loop is not reading (between trials)
SLOW_PASS_S = 0.05            # a loop pass longer than this is reported (diagnostics)
RC_GO_DEBOUNCE_S = 2.0        # robot gamepad bursts SetMcAction several times per press; count one GO per press
HB_IDLE, HB_ACTIVE, HB_YIELDED, HB_RELEASED = "idle", "active", "yielded", "released"

# A command: header, then q, kp, kd, tau as 4 nj little-endian doubles (robot order).
CMD_HEAD = struct.Struct("<B7xqdd")                    # kind, tick of the answered packet, delay_s, not_before_s
# A sensor packet: header, then q, dq, tau (3 nj), quat (4), gyro, dv_world, acc_body (3 each) as doubles.  One flat
# block, so that the control process takes it with a single copy (field access on a numpy record costs microseconds each).
PKT_HEAD = struct.Struct("<B??xiqddI4fIIIId64s")      # kind, go, stop, n_samples, tick, t, t_rx, buttons, axes,
                                                        # motor_error, missed, lost, gaps, max_gap, stop reason


class PeriodClock:
    """Which sample closes a control period: the first one whose time has reached the next boundary of a grid with
    `period_ns` spacing (so lost samples never shift the following periods).  The boundaries lie half a sample period
    BEFORE a sample time: stamps that carry a little jitter (a receive-time stamp always does) then never decide by
    a microsecond whether a sample closes this period or the next.  A clock that jumps back, or a silence longer than
    a period, restarts the grid."""

    def __init__(self, period_ns: int, sample_ns: int):
        self.period_ns = int(period_ns)
        self.lead_ns = int(sample_ns) // 2
        self._boundary = self._last = None

    def closes(self, t_ns: int) -> bool:
        if self._boundary is None or t_ns < self._last:
            self._boundary, self._last = t_ns + self.period_ns - self.lead_ns, t_ns
            return False
        self._last = t_ns
        if t_ns < self._boundary:
            return False
        self._boundary += self.period_ns
        if t_ns >= self._boundary:
            self._boundary = t_ns + self.period_ns - self.lead_ns
        return True


class ExitPhase:
    """The bridge's last EXIT_STOP_S: the stop command at 500 Hz, then "released" (the guard stands down) or silence
    (the guard's time-out trips it and the guard keeps the stop command going).  "released" needs evidence: the stop
    command was the last thing published, and the robot's leg stream kept arriving without a pause longer than
    STREAM_ALIVE_S - with the cable out, the robot switched off or the HAL restarted, nobody can tell what the drives
    last received, so the guard takes over."""

    def __init__(self, now: float, reason: str, duration: float, may_release: bool = True):
        self.reason, self.may_release = reason, may_release
        self.start, self.end = now, now + duration
        self.last_leg, self.max_gap = now, 0.0

    def leg(self, now: float) -> None:
        self.max_gap = max(self.max_gap, now - self.last_leg)
        self.last_leg = now

    def done(self, now: float) -> bool:
        return now >= self.end

    def release(self, now: float, last_was_stop: bool) -> tuple:
        """(release?, why not)."""
        if not self.may_release:
            return False, f"the bridge failed ({self.reason})"
        if not last_was_stop:
            return False, "the last command published was not the stop command"
        gap = max(self.max_gap, now - self.last_leg)
        if gap > STREAM_ALIVE_S:
            return False, f"the robot's state stream paused for {1e3 * gap:.0f} ms during the stop phase (cable? robot off?)"
        return True, ""


def classify_mc_action(value: int, desc: str, go_allowed: bool) -> str:
    """What a SetMcAction request of the robot's gamepad means here: "stop", "go" or "ignore".  The mode is read by
    name (action_desc, AimDK >= v0.8.2) and by number (older firmware).  A stand (JOINT_DEFAULT / STAND_DEFAULT) is GO
    when go_allowed, else ignored; every other request, recognised or not, stops the robot: the operator pressed a
    mode combination, and the only mode this program offers in place of the motion controller is "stopped"."""
    name = (desc or "").strip().upper()
    if value in hal.MC_ACTION_STOP or name in hal.MC_STOP_NAMES:
        return "stop"
    if value in hal.MC_ACTION_GO or name in hal.MC_GO_NAMES:
        return "go" if go_allowed else "ignore"
    return "stop"


def sanitize(q: np.ndarray, kp: np.ndarray, kd: np.ndarray, tau: np.ndarray):
    """(q, tau, notes, fatal): torques clamped to the drive limits, position targets to the joint ranges +- TARGET_MARGIN
    (targets past the range itself are legitimate: under a weak or delayed drive a tracker asks for torque that way; the
    runner, the simulator and the vendor's controller pass them on too); notes name the joints that were clamped;
    fatal names what makes the command unusable (non-finite, negative or above the cap)."""
    if not (np.isfinite(q).all() and np.isfinite(kp).all() and np.isfinite(kd).all() and np.isfinite(tau).all()):
        return q, tau, [], "non-finite value"
    if kp.min() < 0.0 or kd.min() < 0.0:
        return q, tau, [], "negative gain"
    over = np.nonzero((kp > hal.KP_CAP) | (kd > hal.KD_CAP))[0]
    if len(over):
        j = int(over[0])
        return q, tau, [], f"gain above the cap at {hal.JOINTS[j]} (kp {kp[j]:.0f} / {hal.KP_CAP[j]:.0f}, kd {kd[j]:.1f} / {hal.KD_CAP[j]:.0f})"
    qc = np.clip(q, hal.Q_LOWER - TARGET_MARGIN, hal.Q_UPPER + TARGET_MARGIN)
    tc = np.clip(tau, -hal.TAU_LIMIT, hal.TAU_LIMIT)
    notes = [hal.JOINTS[j] for j in np.nonzero((qc != q) | (tc != tau))[0]]
    return qc, tc, notes, None


def apply_torque_cap(q_cmd: np.ndarray, kp: np.ndarray, kd: np.ndarray, tau: np.ndarray,
                     q_cur: np.ndarray, dq_cur: np.ndarray, tau_cap: np.ndarray,
                     sat_mask: np.ndarray, hyst: float = 0.95):
    """500 Hz software torque-ceiling emulation with hysteresis (for weaklim / faultlim / limit conditions).

    When the predicted drive torque |kp (q* - q) - kd dq + tau_ff| exceeds tau_cap[j] on a capped joint,
    the joint is commanded with kp = 0, kd = 0, tau_ff = +-tau_cap[j], faithfully reproducing a saturated
    actuator at 500 Hz.  Hysteresis (`hyst`) prevents boundary chattering.  Never applied to the stop command."""
    capped = tau_cap < (hal.TAU_LIMIT - 1e-6)
    if not np.any(capped):
        return q_cmd, kp, kd, tau, np.zeros(hal.NJ, dtype=bool)
    tau_pred = kp * (q_cmd - q_cur) - kd * dq_cur + tau
    enter = np.abs(tau_pred) > tau_cap
    stay = sat_mask & (np.abs(tau_pred) >= hyst * tau_cap)
    new_mask = (enter | stay) & capped
    if not np.any(new_mask):
        return q_cmd, kp, kd, tau, new_mask
    q_out = np.where(new_mask, q_cur, q_cmd)
    kp_out = np.where(new_mask, 0.0, kp)
    kd_out = np.where(new_mask, 0.0, kd)
    tau_out = np.where(new_mask, np.copysign(tau_cap, tau_pred), tau)
    return q_out, kp_out, kd_out, tau_out, new_mask


class Bridge:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.cfg = None
        self.node = None
        self.session = f"{os.getpid()}-{int(time.time()) % 100000}"
        self.node_name = hal.bridge_node_name(os.getpid())
        self.estop: str | None = None
        self.halted = False               # stop() was called: only the stop command leaves until the next write
        self.damp_on_halt = True
        self.armed = False                # a command was written: the control-loop watchdog is live
        self.published = False            # anything left this bridge in this connection
        self.last_payload = None          # the payloads published last
        self.yielded = False              # somebody else commands: say nothing
        self.yield_at = None
        self.running = False              # start() succeeded: packets are produced
        self.exit: ExitPhase | None = None
        self.active = None                # payloads of the active command, per group
        self.active_raw = None            # (q, kp, kd, tau, seq, meas_ns) of the active command (for 500 Hz torque cap)
        self.queue = []                   # (release time, payloads, raw) of commands waiting for their time
        self.tau_cap = hal.TAU_LIMIT.copy()
        self._cap_active = False
        self._sat_mask = np.zeros(hal.NJ, dtype=bool)
        self._sat_ticks = 0
        self._cur_q = np.zeros(hal.NJ, dtype=np.float64)
        self._cur_dq = np.zeros(hal.NJ, dtype=np.float64)
        self.last_cmd = 0.0
        self.next_pub = self.next_hb = self.next_graph = 0.0
        self.hb_count = 0
        self.events = []
        self.fault_sent = False
        self.request_pending = False
        self.guard_seen = 0.0
        self.go_level = self.stop_level = False          # the PC gamepad's buttons as held right now
        self.go_latch = self.stop_latch = False          # a press since the last packet (also one shorter than a period)
        self._last_rc_go = 0.0                           # debounce robot gamepad SetMcAction GO bursts
        self.buttons, self.axes = 0, (0.0, 0.0, 0.0, 0.0)
        self.pub = None                                  # command publishers: created when the first examination passed
        self.errors = 0
        self.joy_last = 0.0
        self.sm_ref = None                # system state (name, status) the trial began in
        self.signal = None                # name of a terminating signal received
        self.sections, self.graph_s = (0.0, 0.0, 0.0), 0.0
        self.slow_passes, self.slow_reported, self.started_in_pass = 0, 0.0, False

    # ------------------------------------------------------------------ socket
    def _send(self, kind: int, payload: bytes = b"") -> None:
        try:
            self.sock.send(bytes([kind]) + payload, socket.MSG_DONTWAIT)
        except OSError:
            pass                                              # a control process that is gone or not reading: see _requests

    def _event(self, text: str) -> None:
        self.events.append(text)
        wire.say(f"   [x2 bridge] {text}")
        self._send(K_EVENT, text.encode())

    # ------------------------------------------------------------------ ROS set-up
    def _setup(self, cfg: dict) -> None:
        from aimdk_msgs.msg import JointCommandArray
        from std_msgs.msg import String

        from retone_deploy.robots.x2.check import Probe
        from retone_deploy.sensing import FrameAggregator
        self.cfg = cfg
        self.nj = hal.NJ
        self.allowed = (self.node_name, hal.NODE_GUARD) + tuple(cfg["quiet_publishers"])
        raw_kd = cfg["damping_kd"]
        self.kd_stop = [float(raw_kd)] * self.nj if isinstance(raw_kd, (int, float)) else [float(x) for x in raw_kd]
        self.R_bs = hal.imu_rotation_matrix(cfg["imu_rotation"])
        self.q_sb = hal.quat_from_matrix(self.R_bs) * np.array([1.0, -1.0, -1.0, -1.0])     # body -> sensor
        self.rclpy = wire.ros_init()
        wire.self_test()
        self.node = self.rclpy.create_node(self.node_name)
        self.String = String
        self.probe = Probe(self.node)
        self.probe.on_joy = self._joy                    # a STOP pressed during an examination must not get lost
        self.sub = self.probe.sub
        self.waiter = self.probe.waiter
        self.JointCommandArray = JointCommandArray
        self.hb_pub = self.node.create_publisher(String, hal.HEARTBEAT_TOPIC, wire.qos(reliable=False, depth=1))
        self.writer = {g: wire.JointCommandWriter(hal.GROUP_JOINTS[g]) for g in hal.GROUPS}
        z = [0.0] * self.nj
        self.stop_payload = self._encode(z, z, self.kd_stop, z, 0, 0)
        self.agg = FrameAggregator(self.nj, cfg["imu_pos"], torque_scale=cfg["torque_scale"])
        self.services = []                # the stand-in for the motion controller's mode services, see _take_over_services
        self._fresh()

    def _create_publishers(self) -> list:
        """The four command publishers; returns the topics the robot did not match within MATCH_WAIT_S."""
        qos = wire.command_qos(self.cfg["reliable_commands"])
        self.pub = {g: self.node.create_publisher(self.JointCommandArray, hal.command_topic(g), qos) for g in hal.GROUPS}
        end = time.monotonic() + MATCH_WAIT_S
        while True:
            unmatched = [hal.command_topic(g) for g in hal.GROUPS if self.pub[g].get_subscription_count() < 1]
            if not unmatched or time.monotonic() > end:
                return unmatched
            self.probe.listen(0.02, each=self._housekeeping)

    def _servers(self, service: str) -> list:
        """Names of the other nodes that serve `service`."""
        out = []
        for name, ns in self.node.get_node_names_and_namespaces():
            if name == self.node_name:
                continue
            try:
                if any(s == service for s, _ in self.node.get_service_names_and_types_by_node(name, ns)):
                    out.append(name)
            except Exception:                              # the node left meanwhile
                continue
        return out

    def _take_over_services(self) -> None:
        """Answer the motion controller's mode services in its place, so that the robot's own gamepad still stops
        the robot (its remote-control process keeps calling SetMcAction after the controller was stopped; the vendor's
        mc-rl deployment answers them the same way).  Only once the examination has shown that the controller no
        longer commands: two servers of one service name would split the gamepad's requests between them."""
        if self.services or not self.cfg["rc_shim"]:
            return
        from aimdk_msgs.srv import GetMcAction, SetMcAction
        self.services = [(self.node.create_service(SetMcAction, hal.SRV_SET_MC_ACTION, self._never), SetMcAction, self._set_mc_action),
                         (self.node.create_service(GetMcAction, hal.SRV_GET_MC_ACTION, self._never), GetMcAction, self._get_mc_action)]

    def _drop_services(self) -> None:
        for service, _, _ in self.services:
            self.node.destroy_service(service)
        self.services = []

    @staticmethod
    def _never(_request, response):
        raise RuntimeError("the bridge's services are polled, not spun")

    def _fresh(self) -> None:
        """Per-trial state (also the per-stream state that depends on the measured stream)."""
        self.estop = None
        self.fault_sent = False
        self.queue.clear()
        self.active = None
        self.active_raw = None
        self.tau_cap = hal.TAU_LIMIT.copy()
        self._cap_active = False
        self._sat_mask[:] = False
        self._sat_ticks = 0
        self.armed = False
        self.events = []
        self.foreign_seen = 0
        self.clamped = set()
        self.joy_warned = False
        self.missed = self.lost = self.gaps = 0
        self.max_gap = 0.0
        self.rows_t, self.rows_quat, self.rows_gyro, self.rows_acc, self.rows_tau = [], [], [], [], []
        self.closed_n = 0                 # rows[:closed_n] belong to finished periods
        self.closed = None                # (tick ns, leg sequence, arrival time, q, dq, motor error) of the newest finished period
        self.prev_tick = None
        self.tick_rx = {}                 # tick of a handed-over packet -> (arrival time of its closing sample, leg sequence)
        self.cur = {g: None for g in ("waist", "arm", "head")}
        self.cur_imu = None
        self.last_rx = dict.fromkeys(self.sub, 0.0)
        self.last_seq = None
        self.t0_ns = None
        self.go_latch = self.stop_latch = False
        self._last_rc_go = 0.0
        self.request_pending = False

    def _encode(self, q, kp, kd, tau, seq: int, meas_ns: int) -> tuple:
        return tuple(self.writer[g].pack(q[sl], kp[sl], kd[sl], tau[sl], seq, meas_ns) for g, sl in hal.GROUP_SLICE.items())

    # ------------------------------------------------------------------ start-up examination
    def _start(self) -> None:
        from retone_deploy.robots.x2.check import evaluate
        cfg, first = self.cfg, not self.published and not self.running
        if self.published and not self.halted:
            # start() in the middle of a trial (no stop() before): the robot gets the stop command first
            self.halted, self.armed = True, False
            self.queue.clear()
            self.active = None
            self.active_raw = None
            self._cap_active = False
            self._sat_mask[:] = False
            self._publish(self.stop_payload)
        self.running = False
        # A bridge that yielded stays silent through the examination; it takes the topics back only if that passes.
        self._fresh()
        seconds = cfg["check_s"] if first else min(cfg["check_s"], 0.6)
        if first:
            self.probe.settle(each=self._housekeeping)
        else:
            self.probe.reset()
        self.probe.listen(seconds, each=self._housekeeping)
        v = evaluate(self.probe, cfg["imu_rotation"], allowed_nodes=(self.node_name, hal.NODE_GUARD),
                     quiet_nodes=cfg["quiet_publishers"], expect_fake=not cfg["real"], reliable_commands=cfg["reliable_commands"])
        settle_until, told = time.monotonic() + SETTLE_WAIT_S, False
        while v.moving and len(v.problems) == 1 and self.estop is None and time.monotonic() < settle_until:
            # just lifted back onto the hoist and still swinging: wait for it rather than refuse the trial
            if not told:
                wire.say("   [x2 bridge] the robot is still swinging on the hoist: waiting for it to hang still")
                told = True
            self.probe.reset()
            self.probe.listen(min(cfg["check_s"], 0.6), each=self._housekeeping)
            v = evaluate(self.probe, cfg["imu_rotation"], allowed_nodes=(self.node_name, hal.NODE_GUARD),
                         quiet_nodes=cfg["quiet_publishers"], expect_fake=not cfg["real"], reliable_commands=cfg["reliable_commands"])
        if first:
            for line in v.lines:
                wire.say(f"   [x2 bridge] {line}")
        overrides = set(cfg["override"])
        problems = [text for kind, text in v.problems if kind not in overrides]
        warnings = list(v.warnings) + [f"OVERRIDDEN ({kind}): {text}" for kind, text in v.problems if kind in overrides]
        guard = wire.parse_json(self.probe.guard)           # only what this examination heard: a dead guard says nothing
        if cfg["require_guard"]:
            if guard is None:
                problems.append("the guard is not running: start `python -m retone_deploy.robots.x2.guard` in its own terminal first "
                                "(it stops the robot when this program dies); require_guard=False / --no-guard overrides")
            elif guard.get("state") == "tripped":
                problems.append("the guard is tripped and holds the stop command: press r in the guard's terminal to release it, "
                                "then start again" if guard.get("session") == self.session else
                                "the guard is still holding the stop command for an earlier session; it hands over when it hears "
                                "this one - start again")
            elif bool(guard.get("reliable")) != bool(cfg["reliable_commands"]):
                problems.append(f"the guard publishes {'RELIABLE' if guard.get('reliable') else 'BEST_EFFORT'} commands, this back-end "
                                f"{'RELIABLE' if cfg['reliable_commands'] else 'BEST_EFFORT'}: restart the guard with the same "
                                "--reliable-commands setting, else its stop command may not reach the robot")
            elif any(n < 1 for n in (guard.get("reach") or {}).values()) and v.rates:
                problems.append(f"the guard reports that its stop command reaches no robot-side subscription on "
                                f"{[t for t, n in guard['reach'].items() if n < 1]}")
        if cfg["require_joy"] and not self.probe.joy_msgs:
            problems.append(f"no gamepad on {hal.JOY_TOPIC} (require_joy): `ros2 run joy joy_node` with the pad plugged into this PC")
        if self.estop is not None:
            problems.append(f"a stop came in during the start-up examination ({self.estop}): start again when the robot is ready")
        others = sorted({n for t in hal.COMMAND_TOPICS for n in wire.publishers_on(self.node, t) if hal.is_bridge_node(n) and n != self.node_name})
        if others:
            problems.append(f"another program of ours already commands the robot ({others}): end it first; one program at a time")
        if cfg["rc_shim"]:
            native = [n for n in self._servers(hal.SRV_SET_MC_ACTION) if "mc" in n.lower()]
            if native:
                problems.append(f"the native motion controller still serves SetMcAction ({native}) although it does not publish commands: "
                                "it would answer the robot's gamepad, and may take the robot back. Stop it completely (`mode --take` or "
                                "`aima em stop-app mc`), or start with rc_shim=False (the robot's gamepad then does not stop this program)")
        if problems:
            self._send(K_FAIL, "\n".join(f"- {p}" for p in problems).encode())
            return
        for sub in self.probe.cmd_sub.values():               # from here on we publish there ourselves
            self.node.destroy_subscription(sub.sub)
        self.probe.cmd_sub = {}
        if self.pub is None:
            unmatched = self._create_publishers()
            if unmatched:
                self._send(K_FAIL, (f"- our command publishers on {unmatched} were not matched by the robot's subscriptions within "
                                    f"{MATCH_WAIT_S:.0f} s (QoS? discovery?)").encode())
                return
        self._take_over_services()
        self.yielded, self.yield_at = False, None
        self.clock_source = v.clock if cfg["sample_clock"] == "auto" else cfg["sample_clock"]
        self.use_sequence = bool(v.sequence_step)
        self.rate = float(v.rates["leg"])
        self.clock = PeriodClock(int(round(cfg["control_dt"] * 1e9)), int(round(1e9 / self.rate)))
        self.sm_ref = self.probe.system_state
        now = time.monotonic()
        self.guard_seen = now if guard is not None else 0.0  # the examination's poll took most of its messages
        self.last_rx = dict.fromkeys(self.sub, now)
        self.joy_last = now if self.probe.joy_msgs else 0.0
        for s in self.sub:                                    # start the trial with fresh samples only
            self.sub[s].take_newest()
        self.running = True
        info = {"session": self.session, "node": self.node_name, "state_hz": {k: round(x, 2) for k, x in v.rates.items()},
                "sample_clock": self.clock_source, "lost_by_sequence": self.use_sequence,
                "samples_per_period": round(self.rate * cfg["control_dt"], 2), "warnings": warnings, "guard": guard,
                "gamepad": bool(self.probe.joy_msgs), "system_state": self.sm_ref,
                "rmw": os.environ.get("RMW_IMPLEMENTATION", "default"), "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0")}
        wire.say(f"   [x2 bridge] ready: leg state {self.rate:.0f} Hz -> control period {cfg['control_dt'] * 1e3:.0f} ms of the "
                 f"{self.clock_source} clock (about {self.rate * cfg['control_dt']:.1f} samples); guard: "
                 f"{None if guard is None else guard.get('state')}")
        self._send(K_READY, json.dumps(info).encode())

    # ------------------------------------------------------------------ state stream
    def _state(self, now: float) -> None:
        sub, cur = self.sub, self.cur
        for g in ("waist", "arm", "head"):
            buf, _ = sub[g].take_newest()
            if buf is not None:
                _, _, _, state, q, dq, tau, err, _, _ = wire.decode_joint_state(buf)
                if len(q) != len(hal.GROUP_JOINTS[g]):
                    raise ValueError(f"{g} state with {len(q)} joints")
                cur[g] = (q, dq, tau, state, err)
                sl = hal.GROUP_SLICE[g]
                self._cur_q[sl] = q
                self._cur_dq[sl] = dq
                self.last_rx[g] = now
        buf, _ = sub["imu"].take_newest()
        if buf is not None:
            _, quat, gyro, acc, _ = wire.decode_imu(buf)
            self.cur_imu = (quat, gyro, acc)
            self.last_rx["imu"] = now
        leg = sub["leg"]
        while True:
            buf = leg.take()
            if buf is None:
                return
            stamp, seq, meas, state, q, dq, tau, err, _, _ = wire.decode_joint_state(buf)
            if len(q) != 12:
                raise ValueError(f"leg state with {len(q)} joints")
            self._cur_q[:12] = q
            self._cur_dq[:12] = dq
            gap = now - self.last_rx["leg"] if self.last_rx["leg"] else 0.0      # 0: the first message of this connection
            if gap > 0.02:
                self.gaps += 1
                self.max_gap = max(self.max_gap, gap)
                if gap > 0.05:
                    since = f"{1e3 * (now - self.last_cmd):.0f} ms ago" if self.last_cmd else "never"
                    self._event(f"leg state gap {1e3 * gap:.0f} ms (last command {since})")
            self.last_rx["leg"] = now
            if self.exit is not None:
                self.exit.leg(now)
            if not self.running or cur["waist"] is None or cur["arm"] is None or cur["head"] is None or self.cur_imu is None:
                continue
            t_ns = meas if self.clock_source == "meas_stamp" else stamp if self.clock_source == "stamp" else int(now * 1e9)
            if self.use_sequence and self.last_seq is not None:
                step = (seq - self.last_seq) & 0xFFFFFFFF
                if 1 < step < 100000:
                    self.lost += step - 1
            self.last_seq = seq
            w, a, h, imu = cur["waist"], cur["arm"], cur["head"], self.cur_imu
            self.rows_t.append(t_ns)
            self.rows_quat.append(imu[0]); self.rows_gyro.append(imu[1]); self.rows_acc.append(imu[2])
            self.rows_tau.append(tau + w[2] + a[2] + h[2])
            # DomainErrorState 1-4 (damping, power down, disabled, disconnected) is a fault; other values mean "no state"
            trouble = next((g for g, x in (("leg", state), ("waist", w[3]), ("arm", a[3]), ("head", h[3])) if 1 <= x <= 4), None)
            if trouble and self.estop is None:
                self._trip(f"domain_error:{trouble}", now)
            if self.clock.closes(t_ns):
                if self.closed is not None and self.closed_n:
                    self.missed += 1                          # the control loop did not take the previous period
                error = (err | w[4] | a[4] | h[4]) | (0x10000 if trouble else 0)
                self.closed = (t_ns, seq, now, q + w[0] + a[0] + h[0], dq + w[1] + a[1] + h[1], error)
                self.closed_n = len(self.rows_t)
                keep = int(MAX_UNREAD_PERIODS * self.rate * self.cfg["control_dt"]) + 8
                if self.closed_n > keep:
                    drop = self.closed_n - keep
                    for rows in (self.rows_t, self.rows_quat, self.rows_gyro, self.rows_acc, self.rows_tau):
                        del rows[:drop]
                    self.closed_n -= drop
                    self.prev_tick = None                      # the kept samples no longer reach back to the last packet
                if self.request_pending:
                    self._handover()

    def _handover(self) -> None:
        """One packet from the samples of the finished period(s), as the G1 back-end builds it."""
        tick, seq, t_rx, q, dq, error = self.closed
        n = self.closed_n
        if self.t0_ns is None:
            self.t0_ns = self.rows_t[0]
        t = (np.asarray(self.rows_t[:n], dtype=np.int64) - self.t0_ns) * 1e-9
        xyzw = np.asarray(self.rows_quat[:n])
        quat = qmul(xyzw[:, [3, 0, 1, 2]], self.q_sb)                # sensor to world, then the sensor's mounting
        gyro = np.asarray(self.rows_gyro[:n]) @ self.R_bs.T
        acc = np.asarray(self.rows_acc[:n]) @ self.R_bs.T
        tau = np.asarray(self.rows_tau[:n])
        for rows in (self.rows_t, self.rows_quat, self.rows_gyro, self.rows_acc, self.rows_tau):
            del rows[:n]
        self.closed_n, self.closed = 0, None
        # Time the packet covers on the sample clock; the first packet has no predecessor (nominal sample period).
        span = None if self.prev_tick is None or tick <= self.prev_tick else (tick - self.prev_tick) * 1e-9
        self.prev_tick = tick
        remote = self._take_remote()
        self.agg.push_block(t, q, dq, quat, gyro, acc, tau, remote, 0.0, error, nominal_dt=1.0 / self.rate, span=span)
        p = self.agg.pop()
        head = PKT_HEAD.pack(K_PKT, remote.go, remote.stop, p.n_samples, tick, p.t, t_rx, self.buttons & 0xFFFFFFFF, *self.axes,
                             error, self.missed, self.lost, self.gaps, self.max_gap, (self.estop or "").encode()[:64])
        body = np.concatenate([p.q, p.dq, p.tau, p.quat, p.gyro, p.dv_world, p.acc_body]).astype("<f8").tobytes()
        self.tick_rx[tick] = (t_rx, seq)
        if len(self.tick_rx) > 64:
            del self.tick_rx[next(iter(self.tick_rx))]
        self.request_pending = False
        try:
            self.sock.send(head + body, socket.MSG_DONTWAIT)
        except OSError:
            pass

    # ------------------------------------------------------------------ control process
    def _requests(self, now: float) -> None:
        while True:
            try:
                data = self.sock.recv(65536, socket.MSG_DONTWAIT)
            except BlockingIOError:
                return
            except OSError:
                data = b""
            if not data:
                if self.exit is None:
                    self._trip("control_process_gone", now)
                    self._begin_exit(now, "the control process is gone")
                return
            kind = data[0]
            if self.exit is not None:
                # Leaving: nothing the control process sends may re-arm or re-command the robot.  stop() is answered at
                # once (the stop command is going out anyway), every request for data or a new trial is refused.
                if kind == K_STOP:
                    self._send(K_ACK)
                elif kind == K_START:
                    self._send(K_FAIL, f"- the bridge is shutting down ({self.exit.reason})".encode())
                elif kind == K_REQ:
                    self._fault(f"the bridge is shutting down ({self.exit.reason}); the robot gets the stop command")
                continue
            if kind == K_CMD:
                self._command(data, now)
            elif kind == K_REQ:
                self.request_pending = True
                if self.closed is not None and self.running and not self.fault_sent:
                    self._handover()
            elif kind == K_STOP:
                self.halted, self.armed, self.damp_on_halt = True, False, bool(data[1])
                self.queue.clear()
                self.active = None
                self.active_raw = None
                self.tau_cap = hal.TAU_LIMIT.copy()
                self._cap_active = False
                self._sat_mask[:] = False
                if self.damp_on_halt and self.published:
                    self._publish(self.stop_payload)
                self._send(K_ACK)
            elif kind == K_START:
                self._start()
                self.started_in_pass = True                   # the examination takes seconds by design: not a slow pass
            elif kind == K_BIAS:
                self.agg.acc_bias = self.agg.acc_bias + np.frombuffer(data[8:32], dtype="<f8")
            elif kind == K_TAU_CAP:
                cap = np.frombuffer(data[8:], dtype="<f8")
                if len(cap) == self.nj and np.isfinite(cap).all():
                    self.tau_cap = np.clip(cap, 0.05, hal.TAU_LIMIT)
                    self._cap_active = bool(np.any(self.tau_cap < hal.TAU_LIMIT - 1e-6))
                    if not self._cap_active:
                        self._sat_mask[:] = False
            elif kind == K_CLOSE:
                self._begin_exit(now, "close() by the control process")
                return

    def _command(self, data: bytes, now: float) -> None:
        self.last_cmd = now
        self.armed, self.halted = True, False
        if self.estop is not None or not self.running:
            return
        _, tick, delay_s, not_before_s = CMD_HEAD.unpack_from(data)
        v = np.frombuffer(data, dtype="<f8", offset=CMD_HEAD.size)
        nj = self.nj
        if len(v) != 4 * nj:
            self._trip("bad_command: wrong length", now)
            return
        q, kp, kd, tau = v[:nj], v[nj:2 * nj], v[2 * nj:3 * nj], v[3 * nj:4 * nj]
        q, tau, notes, fatal = sanitize(q, kp, kd, tau)
        if fatal:
            self._trip(f"bad_command: {fatal}", now)
            return
        new = [j for j in notes if j not in self.clamped]
        if new:
            self.clamped.update(new)
            self._event(f"command clamped to the joint range / torque limit at {new} (reported once per joint and trial)")
        t_rx, seq = self.tick_rx.get(tick, (now, 0))
        echo = self.cfg["echo_tick"]
        seq_e, tick_e = (seq if echo else 0), (tick if echo else 0)
        raw = (q.copy(), kp.copy(), kd.copy(), tau.copy(), seq_e, tick_e)
        payload = self._encode(q.tolist(), kp.tolist(), kd.tolist(), tau.tolist(), seq_e, tick_e)
        release = max(now, t_rx + not_before_s) + delay_s
        if release > now:
            self.queue.append((release, payload, raw))
        else:
            self.queue.clear()                                # an immediate command supersedes anything still waiting
            self.active = payload
            self.active_raw = raw
            self._publish_active()

    def _publish_active(self) -> None:
        if self.active is None:
            return
        if not self._cap_active or self.active_raw is None:
            self._publish(self.active)
            return
        q, kp, kd, tau, seq_e, tick_e = self.active_raw
        qc, kpc, kdc, tauc, self._sat_mask = apply_torque_cap(
            q, kp, kd, tau, self._cur_q, self._cur_dq, self.tau_cap, self._sat_mask
        )
        if np.any(self._sat_mask):
            self._sat_ticks += 1
            self._publish(self._encode(qc.tolist(), kpc.tolist(), kdc.tolist(), tauc.tolist(), seq_e, tick_e))
        else:
            self._publish(self.active)

    # ------------------------------------------------------------------ publishing and safety
    def _publish(self, payload) -> None:
        """The only way anything reaches the command topics.  Nothing leaves before a start-up examination has passed
        in this connection, unless this bridge has commanded already (an operator's STOP during a failed examination
        must not put a second commander next to the native controller), and nothing after it left the topics to
        somebody else.  The guard learns that we command BEFORE the first command leaves."""
        if self.yielded or self.pub is None or not (self.running or self.published):
            return
        if not self.published:
            self.published = True
            self._heartbeat(time.monotonic())
        pub = self.pub
        pub["leg"].publish(payload[0]); pub["waist"].publish(payload[1]); pub["arm"].publish(payload[2]); pub["head"].publish(payload[3])
        self.last_payload = payload

    def _heartbeat(self, now: float, state: str | None = None) -> None:
        self.next_hb = now + HEARTBEAT_S
        self.hb_count += 1
        if state is None:
            state = HB_YIELDED if self.yielded else HB_ACTIVE if self.published else HB_IDLE
        self.hb_pub.publish(self.String(data=json.dumps({
            "session": self.session, "state": state, "n": self.hb_count, "node": self.node_name,
            "allow": list(self.cfg["quiet_publishers"]), "reliable": bool(self.cfg["reliable_commands"])})))

    def _trip(self, reason: str, now: float) -> None:
        if self.estop is not None:
            return
        self.estop = reason
        self.queue.clear()
        self.active = None
        self.active_raw = None
        self._cap_active = False
        self._sat_mask[:] = False
        ago = lambda t: f"{1e3 * (now - t):.0f} ms ago" if t else "never"      # noqa: E731
        self._event(f"STOP: {reason} (last command {ago(self.last_cmd)}, last leg state {ago(self.last_rx['leg'])})")
        self._publish(self.stop_payload)
        self.next_pub = now + REPUBLISH_S

    def _fault(self, text: str) -> None:
        """The state stream is no longer usable: the control loop's read_frame() must raise."""
        if not self.fault_sent:
            self.fault_sent = True
            self._send(K_FAULT, text.encode())

    def _begin_exit(self, now: float, reason: str, may_release: bool = True) -> None:
        if self.exit is None:
            commanding = self.published and not self.yielded
            self.exit = ExitPhase(now, reason, EXIT_STOP_S if commanding else 0.0, may_release)
            self.halted, self.damp_on_halt, self.armed = True, True, False
            self.queue.clear()
            self.active = None
            self.active_raw = None
            self._cap_active = False
            self._sat_mask[:] = False
            if commanding:
                self._publish(self.stop_payload)
                self.next_pub = now + REPUBLISH_S
        elif not may_release:
            self.exit.may_release = False

    def _set_mc_action(self, request, response):
        value, desc = int(request.command.action.value), str(request.command.action_desc)
        meaning = classify_mc_action(value, desc, self.cfg["rc_go"])
        self._event(f"robot gamepad: SetMcAction {desc or '-'} / {value} from {request.source or '?'} -> {meaning}")
        if meaning == "stop":
            self.stop_latch = True
            self._trip(f"robot_gamepad_stop ({desc or value})", time.monotonic())
        elif meaning == "go":
            now = time.monotonic()
            if now - self._last_rc_go >= RC_GO_DEBOUNCE_S:
                self._last_rc_go = now
                self.go_latch = True                      # one GO per press (ignore the rc burst repeats)
        response.response.header.code = 0
        response.response.status.value = 1
        response.response.message = "ok"
        return response

    def _get_mc_action(self, _request, response):
        holding = self.armed and self.estop is None and not self.halted
        response.info.current_action.value = 100 if holding else hal.MC_ACTION_DAMPING
        response.info.action_desc = "JOINT_DEFAULT" if holding else "DAMPING_DEFAULT"
        response.info.status.value = 100
        response.header.code = 0
        return response

    def _joy(self, msg) -> None:
        """One message of the PC gamepad (joy_node repeats its state at 20 Hz while nothing changes)."""
        now = time.monotonic()
        self.joy_last = now
        pressed = [i for i, b in enumerate(msg.buttons) if b]
        mask = 0
        for i in pressed:
            mask |= 1 << i
        self.buttons = mask
        self.axes = tuple(float(x) for x in (list(msg.axes) + [0.0] * 4)[:4])
        go, stop = any(i in pressed for i in hal.JOY_GO_BUTTONS), any(i in pressed for i in hal.JOY_STOP_BUTTONS)
        self.go_latch = self.go_latch or (go and not self.go_level)
        self.stop_latch = self.stop_latch or (stop and not self.stop_level)
        self.go_level, self.stop_level = go, stop
        if stop:
            self._trip("gamepad_stop", now)

    def _take_remote(self) -> Remote:
        """The gamepad as one packet reports it: the buttons as held now, or pressed since the last packet (a press
        shorter than a period).  The runner acts on rising edges, so a held button is one GO however long it is held."""
        remote = Remote(go=self.go_level or self.go_latch, stop=self.stop_level or self.stop_latch or self.estop is not None,
                        buttons=self.buttons, axes=self.axes)
        self.go_latch = self.stop_latch = False
        return remote

    def _housekeeping(self) -> None:
        """Every pass of every loop: operator inputs, guard, system state, heartbeat."""
        now = time.monotonic()
        while True:
            msg = self.probe.joy_sub.take()
            if msg is None:
                break
            self.probe.joy_msgs += 1
            self._joy(msg)
        msg, _ = self.probe.guard_sub.take_newest()
        if msg is not None:
            self.probe.guard = msg.data                       # the examination reads it there, whoever took the message
            self._guard_status(wire.parse_json(msg.data), now)
        msg, _ = self.probe.sm_sub.take_newest()
        if msg is not None:
            self.probe.system_state = (msg.cur_state, int(msg.cur_status.value))
            if self.running and self.sm_ref is not None and self.probe.system_state != (self.sm_ref[0], 1):
                self._trip(f"system_state:{msg.cur_state}/{int(msg.cur_status.value)}", now)
        for service, srv_type, handler in self.services:
            request, header = service.handle.service_take_request(srv_type.Request)
            if request is not None:
                service.send_response(handler(request, srv_type.Response()), header)
        if now >= self.next_hb:
            self._heartbeat(now)

    def _guard_status(self, status, now: float) -> None:
        if status is None:
            return
        self.guard_seen = now
        if status.get("state") == "tripped" and status.get("session") == self.session:
            reason = str(status.get("reason", ""))
            self._trip(f"guard_tripped ({reason})", now)
            if reason.startswith("quit"):
                self._fault("the guard quit: no independent safety layer any more; the robot gets the stop command")

    def _tick(self, now: float) -> None:
        self._housekeeping()
        cfg = self.cfg
        if self.running and self.estop is None and self.armed and not self.halted and now - self.last_cmd > cfg["watchdog_s"]:
            self._trip("control_loop_watchdog", now)
        if self.running:
            for s, t in self.last_rx.items():
                if now - t > cfg["stream_timeout_s"]:
                    self._trip(f"state_stream_stopped:{s}", now)
                    self._fault(f"the robot's state stream stopped: nothing on {self.sub[s].topic} for {1e3 * (now - t):.0f} ms "
                                "(cable? robot switched off? HAL restarted?)")
                    break
            if self.estop is not None and self.estop.split(":")[0] in ("domain_error", "decode_error"):
                self._fault(f"the robot's state is not usable: {self.estop}")
            if self.joy_last and now - self.joy_last > JOY_TIMEOUT_S:
                if cfg["require_joy"] and self.armed and not self.halted:
                    self._trip("gamepad_silent", now)
                elif not self.joy_warned:
                    self.joy_warned = True
                    self._event(f"the gamepad on {hal.JOY_TOPIC} went silent: its STOP button no longer works")
        if now >= self.next_graph:
            self.next_graph = now + 0.5
            g0 = time.perf_counter()
            foreign = wire.foreign_command_publishers(self.node, self.allowed) if self.published or self.running else {}
            self.graph_s = time.perf_counter() - g0
            # twice in a row: a node that has just joined is nameless for a moment, and ours must not count as foreign
            self.foreign_seen = self.foreign_seen + 1 if foreign else 0
            if self.foreign_seen >= 2 and not self.yielded and self.yield_at is None:
                who = "; ".join(f"{t}: {names}" for t, names in foreign.items())
                if self.estop is None and self.armed and not self.halted:
                    self._trip("foreign_publisher", now)
                    self.yield_at = now + YIELD_STOP_S
                    self._event(f"another node started publishing commands ({who}): stopping, then leaving the topics to it")
                else:
                    self.yield_at = now
                    self._event(f"another node started publishing commands ({who}): this bridge goes silent")
            if cfg["require_guard"] and self.running and self.guard_seen and now - self.guard_seen > GUARD_LOST_S:
                self.guard_seen = 0.0
                self._trip("guard_lost", now)
                self._fault(f"the guard's status has not been heard for {GUARD_LOST_S:.0f} s: one safety layer is gone; the robot "
                            "gets the stop command (start the guard again, then start the trial again)")
        if self.yield_at is not None and now >= self.yield_at and not self.yielded:
            self.yielded = True
            self._drop_services()                             # the services belong to whoever commands now
            self._heartbeat(now)                              # the guard stands down with us
        if now < self.next_pub:
            due = None
            while self.queue and self.queue[0][0] <= now:
                due = self.queue.pop(0)
            if due is not None and self.estop is None and not self.halted and not self.yielded:
                self.active, self.active_raw = due[1], due[2]
                self._publish_active()
            return
        self.next_pub = now + REPUBLISH_S if now - self.next_pub > REPUBLISH_S else self.next_pub + REPUBLISH_S
        if self.yielded:
            return
        if self.estop is not None or (self.halted and self.damp_on_halt and self.published):
            self._publish(self.stop_payload)
        elif not self.halted:
            while self.queue and self.queue[0][0] <= now:
                item = self.queue.pop(0)
                self.active, self.active_raw = item[1], item[2]
            if self.active is not None and self.armed:
                self._publish_active()

    def _pass(self, now: float) -> None:
        t0 = time.perf_counter()
        try:
            self._state(now)
        except Exception as exc:                               # a message that cannot be read
            if self.estop is None:
                self._event(f"state message not readable: {type(exc).__name__}: {exc}")
                self._trip("decode_error", now)
        t1 = time.perf_counter()
        self._requests(now)
        if self.signal and self.exit is None:
            self._event(f"{self.signal}: stopping the robot and leaving")
            self._fault(f"the bridge received {self.signal}; the robot gets the stop command")
            self._begin_exit(now, self.signal)
        t2 = time.perf_counter()
        self._tick(now)
        self.sections = (t1 - t0, t2 - t1, time.perf_counter() - t2)

    def _timing(self, wait_s: float, pass_s: float) -> None:
        """A loop pass that took long is reported with where the time went (at most once a second): every
        millisecond of it delays the 500 Hz hold, the watchdog and the stop buttons."""
        started, self.started_in_pass = self.started_in_pass, False
        if wait_s + pass_s < SLOW_PASS_S or started:
            return
        self.slow_passes += 1
        now = time.monotonic()
        if now - self.slow_reported > 1.0:
            self.slow_reported = now
            st, rq, tk = (1e3 * x for x in self.sections)
            self._event(f"slow bridge loop pass: {1e3 * (wait_s + pass_s):.0f} ms (wait {1e3 * wait_s:.0f}, state {st:.0f}, "
                        f"control socket {rq:.0f}, periodic work {tk:.0f} of which graph queries {1e3 * self.graph_s:.0f}); "
                        f"{self.slow_passes} slow passes so far")

    def _failed(self, exc: BaseException) -> None:
        """Anything a pass raised: stop the robot, leave without "released" so that the guard takes over."""
        now = time.monotonic()
        text = f"{type(exc).__name__}: {exc}"
        self.errors += 1
        try:
            if self.estop is None:
                self._trip(f"internal_error: {text}"[:60], now)
            if self.errors == 1:                          # a persistent fault repeats in every pass: say it once
                self._event(f"internal error, leaving: {text}")
        except Exception:
            pass
        self._begin_exit(now, f"internal error {text}", may_release=False)
        try:
            self._publish(self.stop_payload)
        except Exception:
            pass

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        data = self.sock.recv(65536)                           # the configuration, or EOF
        if not data or data[0] != K_CONFIG:
            return 1
        try:
            self._setup(json.loads(data[1:].decode()))
        except Exception as exc:
            self._send(K_FAIL, f"- the bridge could not start: {type(exc).__name__}: {exc}".encode())
            return 1
        self._send(K_HELLO, self.session.encode())
        while True:
            try:
                t0 = time.perf_counter()
                self.waiter.wait(0.0005)
                t1 = time.perf_counter()
                self._pass(time.monotonic())
                self._timing(t1 - t0, time.perf_counter() - t1)
            except Exception as exc:
                self._failed(exc)
            now = time.monotonic()
            if self.exit is not None and self.exit.done(now):
                return self._leave(now)

    def _leave(self, now: float) -> int:
        commanded = self.published and not self.yielded
        release, why = self.exit.release(now, self.last_payload is self.stop_payload) if commanded else (False, "")
        try:
            if commanded and release:
                for _ in range(5):                             # tell the guard that the robot was released on purpose
                    self._heartbeat(time.monotonic(), HB_RELEASED)
                    time.sleep(0.004)
                wire.say(f"   [x2 bridge] left: the stop command was sent for {EXIT_STOP_S:.1f} s and the robot's state stream "
                         "stayed alive; the guard stands down")
            elif commanded:
                repeats = f" ({self.errors} internal errors in total)" if self.errors > 1 else ""
                wire.say(f"   [x2 bridge] left WITHOUT releasing the robot: {why}{repeats}. The guard's time-out trips it and it keeps "
                         "sending the stop command")
            elif self.yielded:
                self._heartbeat(time.monotonic(), HB_YIELDED)
                wire.say("   [x2 bridge] left; another node commands the robot")
            else:
                wire.say("   [x2 bridge] left (nothing was ever commanded)")
        except Exception:
            pass
        return 0 if release or not commanded else 3


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] != "--fd":
        print("the bridge is started by retone_deploy.robots.x2.ros2.X2Ros2 (python -m retone_deploy.robots.x2.bridge --fd N)")
        return 2
    sock = socket.socket(fileno=int(args[1]))
    bridge = Bridge(sock)
    # The bridge runs in its own session (ros2.py), so a Ctrl-C or a hang-up of the operator's terminal reaches only the
    # control process, which then stops and closes; if it dies instead, the socket tells us.  A SIGINT / SIGTERM / SIGHUP
    # sent to the bridge itself ends it the same orderly way: stop command for 0.6 s, then leave.
    def on_signal(signum, _frame):
        bridge.signal = signal.Signals(signum).name

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)
    try:
        return bridge.run()
    finally:
        if bridge.node is not None:
            wire.ros_shutdown(bridge.rclpy, bridge.node)


if __name__ == "__main__":
    raise SystemExit(main())
