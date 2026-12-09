"""Read-only check of the link to an AgiBot X2: listens, publishes NOTHING on any robot topic.  The first thing
to run on the robot, and the same examination the bridge repeats before it accepts a command.

    python -m retone_deploy.robots.x2.check                  # 5 s of listening, then the verdict
    python -m retone_deploy.robots.x2.check --tilt           # ... then the IMU frame test (robot on the hoist)
    python -m retone_deploy.robots.x2.check --imu-rotation rx180

It reports, and judges against what low-level control needs:
  * the four joint state topics and the pelvis IMU: rate, arrival jitter, which time stamps are filled, array
    lengths, joint names (when the robot fills them they must be in the index order this package assumes: a
    difference is a hard error, nothing is remapped silently), DomainErrorState, joint error codes, positions
    against the joint ranges of the URDF;
  * who publishes on the command topics (nobody may: the native motion controller must be stopped) and whether
    the HAL subscribes to them; the motion controller's state topic and the system state when they are there;
  * the IMU: quaternion length, |specific force| near 9.81 m/s^2, quaternion and accelerometer agreeing about
    "up" (the quaternion is body-to-world with z up), and gravity along +z of the pelvis frame after
    `imu_rotation` (the robot must hang upright).  The mounting rotation of the pelvis IMU is NOT documented:
    the URDF v1.4.0 mounts it rotated by 180 degrees about x, the topic says frame "base_link".  --tilt settles
    it: the operator tilts the hanging robot FORWARD by hand; the measured rotation axis must be +y of the
    pelvis frame, and gyro, accelerometer and quaternion must tell the same story;
  * battery (/aima/hal/pmu/state), a gamepad on /joy, our guard, the fake-robot marker.

Every problem has a kind.  Those that do not concern safety can be accepted explicitly with --override KIND (the
jog tool and the back-end take the same list): rate (a stream off its documented rate), gap (silences of 100 ms or
more), range (a joint resting more than --range-margin beyond its URDF range), imu (the IMU checks: frame, units,
attitude).  Everything else (missing or malformed streams, joint names, protective states, other commanders, QoS,
the guard) cannot be overridden.

Exit code 0 only when everything control needs is as expected; 2 with a list of problems otherwise; 1 when
nothing at all was heard.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field

import numpy as np

from retone_deploy.mathx import qmat
from retone_deploy.robots.x2 import hal, wire

STREAMS = hal.GROUPS + ("imu",)
DOMAIN_ERROR = {1: "DAMPING", 2: "POWERDOWN", 3: "DISABLE", 4: "DISCONNECT"}
RANGE_WARN = 0.02             # rad beyond a joint limit that is worth a warning
RANGE_MARGIN = 0.10           # ... and that is a problem (a limp joint rests on its stop; the URDF ranges are nominal)
GAP_WARN_S = 0.02             # a silence this long in a 500 Hz stream is worth a warning (one control period)
GAP_PROBLEM_S = 0.10          # ... and this long a problem: the bridge itself stops the robot after 100 ms
OVERRIDABLE = ("rate", "gap", "range", "imu")
UPRIGHT_DEG = 35.0            # the hanging / standing robot is within this of upright; a wrong frame is off by 90 or 180
SWAY_MAX = 0.5                # m/s^2: spread of the 50 ms means of |specific force| above which the robot is not at rest
HOW_TO_TAKE_CONTROL = (
    "The robot's own motion controller must be stopped before low-level control. With the robot on the hoist and "
    "switched to damping or zero torque with its gamepad (L2+R2+Create, then L1+R1+Create), EITHER run "
    "`python -m retone_deploy.robots.x2.mode --take` (system state Develop_MC) OR on the robot's motion-control "
    "computer `ssh <user>@10.0.1.40 'aima em stop-app mc'`. Undo with `mode --release` / `aima em start-app mc` or a reboot.")
HOW_TO_CONNECT = (
    "Check: Ethernet cable in the robot's development port; this PC at 10.0.1.2/24 (`ping 10.0.1.41`); the same "
    "ROS_DOMAIN_ID and RMW_IMPLEMENTATION (and FASTRTPS_DEFAULT_PROFILES_FILE, if the robot uses one) as the robot's "
    "development computer: `ssh agi@10.0.1.41 'cat /home/agi/.aima/env/bashrc'`; ROS_LOCALHOST_ONLY must not be 1.")


@dataclass
class StreamLog:
    topic: str
    rx: list = field(default_factory=list)          # arrival, ns of the system clock (middleware time stamp)
    stamp: list = field(default_factory=list)
    meas: list = field(default_factory=list)
    seq: list = field(default_factory=list)
    data: list = field(default_factory=list)        # joints: (state, q, dq, tau, err); imu: (quat xyzw, gyro, acc)
    names: list | None = None
    frame: bytes = b""
    lengths: set = field(default_factory=set)
    decode_error: str | None = None


class Probe:
    """Listens to everything the checks look at.  Its subscriptions are polled; the bridge keeps using them."""

    def __init__(self, node, command_topics: bool = True):
        from aimdk_msgs.msg import JointCommandArray, JointStateArray, PmuState, SmSystemState
        from sensor_msgs.msg import Imu, Joy
        from std_msgs.msg import String
        self.node = node
        self.sub = {g: wire.Polled(node, JointStateArray, hal.state_topic(g), wire.state_qos()) for g in hal.GROUPS}
        self.sub["imu"] = wire.Polled(node, Imu, hal.IMU_TOPIC, wire.state_qos())
        self.cmd_sub = ({g: wire.Polled(node, JointCommandArray, hal.command_topic(g), wire.qos(reliable=False, depth=10))
                         for g in hal.GROUPS} if command_topics else {})
        slow = wire.qos(reliable=False, depth=5)
        self.joy_sub = wire.Polled(node, Joy, hal.JOY_TOPIC, wire.qos(reliable=False, depth=10), raw=False)
        self.sm_sub = wire.Polled(node, SmSystemState, hal.SYSTEM_STATE_TOPIC, slow, raw=False)
        self.pmu_sub = wire.Polled(node, PmuState, hal.PMU_TOPIC, slow, raw=False)
        latched = wire.qos(reliable=True, depth=1, latched=True)
        self.guard_sub = wire.Polled(node, String, hal.GUARD_TOPIC, latched, raw=False)
        self.fake_sub = wire.Polled(node, String, hal.FAKE_TOPIC, latched, raw=False)
        self.waiter = wire.Waiter(node, self.sub["leg"])
        self.on_joy = None                                     # the bridge's handler of gamepad messages (STOP during an examination)
        self.system_state = self.pmu = self.fake = None
        self.reset()

    def reset(self) -> None:
        """Start a new measurement.  What arrives once (the fake robot's latched marker) or at 1 Hz (system state,
        battery) is kept from before; the guard's status (5 Hz) must be heard again: it proves the guard is alive."""
        self.log = {s: StreamLog(self.sub[s].topic) for s in STREAMS}
        self.cmd_seen = {g: [0, 0.0] for g in self.cmd_sub}          # messages, largest stiffness
        self.joy_buttons, self.joy_msgs = set(), 0
        self.guard = None
        self.t0 = self.t1 = time.monotonic()
        self.t0_wall = time.time()                              # the arrival stamps are system-clock times

    def poll(self) -> None:
        for s in STREAMS:
            sub, log = self.sub[s], self.log[s]
            while True:
                got = sub.take_stamped()
                if got is None:
                    break
                buf, rx = got
                try:
                    if s == "imu":
                        stamp, quat, gyro, acc, frame = wire.decode_imu(buf)
                        seq = meas = 0
                        row = (quat, gyro, acc)
                    else:
                        first = log.names is None
                        stamp, seq, meas, state, q, dq, tau, err, names, frame = wire.decode_joint_state(buf, names=first)
                        if first:
                            log.names = names
                        log.lengths.add(len(q))
                        row = (state, q, dq, tau, err)
                    if not log.rx:
                        log.frame = frame
                        bad = wire.cross_check("imu" if s == "imu" else "state", buf)
                        if bad:
                            raise ValueError(bad)
                except Exception as exc:
                    log.decode_error = log.decode_error or f"{type(exc).__name__}: {exc}"
                    continue
                log.rx.append(rx if rx else time.time_ns())
                log.stamp.append(stamp); log.meas.append(meas); log.seq.append(seq); log.data.append(row)
        for g, sub in self.cmd_sub.items():
            while True:
                buf = sub.take()
                if buf is None:
                    break
                self.cmd_seen[g][0] += 1
                try:
                    self.cmd_seen[g][1] = max(self.cmd_seen[g][1], max(wire.decode_joint_command(buf)[6], default=0.0))
                except Exception:
                    pass
        while True:
            msg = self.joy_sub.take()
            if msg is None:
                break
            self.joy_msgs += 1
            self.joy_buttons.update(i for i, b in enumerate(msg.buttons) if b)
            if self.on_joy is not None:
                self.on_joy(msg)
        msg, _ = self.sm_sub.take_newest()
        if msg is not None:
            self.system_state = (msg.cur_state, int(msg.cur_status.value))
        msg, _ = self.pmu_sub.take_newest()
        if msg is not None:
            self.pmu = msg
        msg, _ = self.guard_sub.take_newest()
        if msg is not None:
            self.guard = msg.data
        msg, _ = self.fake_sub.take_newest()
        if msg is not None:
            self.fake = msg.data

    def listen(self, seconds: float, each=None) -> None:
        """Collect for `seconds`; `each()` is called once per pass (the bridge keeps its heartbeat alive there)."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.waiter.wait(0.002)
            self.poll()
            if each is not None:
                each()
        self.t1 = time.monotonic()

    def settle(self, max_s: float = 2.5, after_s: float = 0.5, each=None) -> None:
        """Wait until every state stream has delivered (discovery has matched them), then `after_s` longer, and start
        afresh.  A node joining the graph makes every participant match readers and writers; on the test server that
        stalled all streams for tens of ms (the vendor warns about the same on the robot), and it belongs to joining,
        not to the link."""
        end = time.monotonic() + max_s
        self.reset()
        while time.monotonic() < end and not all(self.log[s].rx for s in STREAMS):
            self.listen(0.05, each)
        self.listen(after_s, each)
        self.reset()


def clock_of(log: StreamLog, rate: float):
    """Which time stamp of a joint stream is a usable sample clock: "meas_stamp", "stamp" or "receive".
    A usable stamp is filled and advances by one sample period per message."""
    if rate <= 0 or len(log.rx) < 20:
        return "receive"
    for name, values in (("meas_stamp", log.meas), ("stamp", log.stamp)):
        v = np.asarray(values, dtype=np.int64)
        if v[0] == 0 or v[-1] == 0:
            continue
        step = np.median(np.diff(v)) * 1e-9
        if abs(step * rate - 1.0) < 0.25:
            return name
    return "receive"


@dataclass
class Verdict:
    lines: list = field(default_factory=list)       # the report, in reading order
    problems: list = field(default_factory=list)    # (kind, text): what must be fixed before commanding
    warnings: list = field(default_factory=list)
    rates: dict = field(default_factory=dict)
    clock: str = "receive"
    sequence_step: int = 0                          # increment of the leg sequence number per message (0: not usable)
    q: np.ndarray | None = None                     # newest joint positions, robot order
    silent: bool = False                            # nothing at all was heard
    moving: bool = False                            # the robot swung or bounced while listening: IMU checks skipped

    def say(self, text: str) -> None:
        self.lines.append(text)

    def problem(self, kind: str, text: str) -> None:
        self.problems.append((kind, text))

    def split(self, overrides=()) -> tuple:
        """(problems that stand, warnings including the overridden problems)."""
        stand = [text for kind, text in self.problems if kind not in overrides]
        return stand, self.warnings + [f"OVERRIDDEN ({kind}): {text}" for kind, text in self.problems if kind in overrides]


def _angle(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))))


def evaluate(probe: Probe, imu_rotation=None, *, allowed_nodes=(), quiet_nodes=(), expect_fake=None,
             reliable_commands: bool = False, range_margin: float = RANGE_MARGIN) -> Verdict:
    """Judge what `probe` collected.  allowed_nodes: publishers on the command topics that are ours.
    quiet_nodes: other nodes the operator allows to HOLD a publisher on a command topic (a vendor node found on the
    robot that never sends); they pass only when no command at all arrives while the probe listens.
    expect_fake: True = the peer must be the fake robot, False = it must not be, None = just report.
    reliable_commands: the QoS our command publishers will use (judged against the robot's subscriptions)."""
    v = Verdict()
    node, span = probe.node, max(probe.t1 - probe.t0, 1e-3)
    R_bs = hal.imu_rotation_matrix(imu_rotation)
    counts = {s: len(probe.log[s].rx) for s in STREAMS}
    if not any(counts.values()):
        v.silent = True
        v.problem("connect", f"nothing received on any HAL state topic in {span:.1f} s. {HOW_TO_CONNECT}")
        return v

    # ---- streams
    q_all = np.full(hal.NJ, np.nan)
    for s in STREAMS:
        log = probe.log[s]
        n = counts[s]
        if log.decode_error:
            v.problem("decode", f"{log.topic}: a message could not be read as the expected type ({log.decode_error}): the "
                              "aimdk_msgs build does not match the robot's firmware (build the message package from the SDK of the robot's version)")
        if n < 10:
            hint = (" (after `aima em stop-app mc` the waist is known not to publish sometimes: `aima em start-app mc && "
                    "sleep 2 && aima em stop-app mc` on the robot)" if s == "waist" else "")
            v.problem("stream", f"{log.topic}: {'no' if n == 0 else 'only ' + str(n)} messages in {span:.1f} s{hint}")
            v.say(f"{s:5s} {log.topic}: {n} messages")
            continue
        rx = np.asarray(log.rx, dtype=np.int64) * 1e-9
        dt = np.diff(rx)
        rate = (n - 1) / (rx[-1] - rx[0])
        v.rates[s] = rate
        clock = clock_of(log, rate) if s != "imu" else ("stamp" if log.stamp[0] else "receive")
        seq = np.diff(np.asarray(log.seq, dtype=np.int64)) if s != "imu" else np.zeros(1)
        seq_step = int(np.median(seq)) if s != "imu" and len(seq) else 0
        lost = int(np.sum(seq[seq > seq_step] // max(seq_step, 1) - 1)) if seq_step > 0 else 0
        v.say(f"{s:5s} {log.topic}: {rate:6.1f} Hz, arrival dt mean/p99/max {dt.mean() * 1e3:.2f}/{np.percentile(dt, 99) * 1e3:.2f}/"
              f"{dt.max() * 1e3:.2f} ms, frame_id {log.frame.decode(errors='replace')!r}"
              + (f", sample clock: {clock}, sequence +{seq_step}/msg, {lost} lost" if s != "imu" else f", stamp {'filled' if log.stamp[0] else 'empty'}"))
        if s == "leg":
            v.clock, v.sequence_step = clock, seq_step if seq_step == 1 else 0
        if not any(abs(rate / hz - 1.0) < hal.RATE_TOLERANCE for hz in hal.DOCUMENTED_HZ[s]):
            v.problem("rate", f"{log.topic}: {rate:.0f} Hz, expected about {' or '.join(f'{hz:.0f}' for hz in hal.DOCUMENTED_HZ[s])} Hz")
        if dt.max() > GAP_WARN_S:
            at = rx[int(np.argmax(dt))] - probe.t0_wall
            text = (f"{log.topic}: gaps of up to {dt.max() * 1e3:.0f} ms between messages ({at:.2f} s into the listening; Wi-Fi "
                    "instead of the cable? a busy PC? DDS discovery traffic?)")
            if dt.max() > GAP_PROBLEM_S:
                v.problem("gap", text)
            else:
                v.warnings.append(text)
        if s == "imu":
            continue
        want = hal.GROUP_JOINTS[s]
        if log.lengths != {len(want)}:
            v.problem("length", f"{log.topic}: arrays of {sorted(log.lengths)} joints, expected {len(want)} ({', '.join(want)}): "
                              "another robot variant or firmware - do not command")
            continue
        names = log.names or []
        if any(names):
            if tuple(names) != want:
                diff = [f"[{i}] robot says {a!r}, expected {b!r}" for i, (a, b) in enumerate(zip(names, want)) if a != b]
                v.problem("names", f"{log.topic}: the joint names disagree with the index order this package uses: {'; '.join(diff)}. "
                                  "Commands would go to the wrong joints - do not command; fix hal.GROUP_JOINTS only after `jog` has "
                                  "confirmed the real order joint by joint")
            else:
                v.say(f"      names filled and in the expected order ({names[0]} ... {names[-1]})")
        else:
            v.say("      joint names are not filled: the index order of the documentation is assumed (verify with `jog`)")
        states = {row[0] for row in log.data}
        faults = sorted(x for x in states if x in DOMAIN_ERROR)
        if faults:
            v.problem("domain", f"{log.topic}: DomainErrorState {', '.join(DOMAIN_ERROR[x] for x in faults)} (the joint group is in a "
                                "protective state; see the robot's diagnostics, power-cycle if needed)")
        if states - set(DOMAIN_ERROR) - {0}:
            v.warnings.append(f"{log.topic}: DomainErrorState {sorted(states - set(DOMAIN_ERROR) - {0})} (the message definition says "
                              "values other than 1-4 mean 'no state')")
        codes = 0
        for row in log.data:
            codes |= row[4]
        if codes:
            v.problem("joint_error", f"{log.topic}: joint error_code {codes:#06x} reported")
        q = np.asarray([row[1] for row in log.data])
        sl = hal.GROUP_SLICE[s]
        q_all[sl] = q[-1]
        lo, hi = hal.Q_LOWER[sl], hal.Q_UPPER[sl]
        if not np.isfinite(q).all():
            v.problem("stream", f"{log.topic}: non-finite joint positions")
        else:
            beyond = np.maximum(lo - q.min(axis=0), q.max(axis=0) - hi)
            for margin, report in ((range_margin, lambda t: v.problem("range", t)), (RANGE_WARN, v.warnings.append)):
                out = [f"{want[i]} {q[-1, i]:+.3f} (range {lo[i]:+.3f} .. {hi[i]:+.3f})" for i in range(len(want)) if beyond[i] > margin]
                if out:
                    report(f"{log.topic}: positions more than {margin:.2f} rad outside the joint ranges of the URDF: {'; '.join(out)} "
                           "(wrong joint order, an uncalibrated encoder zero, or another robot variant)")
                    break
    if not np.isnan(q_all).any():
        v.q = q_all

    # ---- who commands
    foreign = wire.foreign_command_publishers(node, tuple(allowed_nodes) + tuple(quiet_nodes))
    mc_state = node.count_publishers(hal.MC_STATE_TOPIC)
    seen = {g: c for g, c in probe.cmd_seen.items() if c[0]}
    ours = {t: [n for n in wire.publishers_on(node, t) if n in allowed_nodes] for t in hal.COMMAND_TOPICS}
    quiet = sorted({n for t in hal.COMMAND_TOPICS for n in wire.publishers_on(node, t) if n in quiet_nodes})
    guard = wire.parse_json(probe.guard)
    guard_sends = guard is not None and guard.get("state") == "tripped"      # the only one of ours that may send now
    if foreign:
        rate = "; ".join(f"{g}: {c[0] / span:.0f} msgs/s, largest stiffness {c[1]:.0f}" for g, c in seen.items()) or "silent so far"
        v.problem("commander", "another node is commanding the motors: " + "; ".join(f"{t} is published by {names}" for t, names in foreign.items())
                          + f" ({rate}){'; the motion controller state topic is alive' if mc_state else ''}. Two command sources fight. "
                          + HOW_TO_TAKE_CONTROL)
    elif seen and not guard_sends:
        v.problem("commander", f"commands are arriving on the command topics ({', '.join(seen)}) although none of the visible publishers "
                          f"may send now{f' (allowed quiet publishers: {quiet})' if quiet else ''}. " + HOW_TO_TAKE_CONTROL)
    else:
        v.say("command topics: nobody else publishes" + (f" (ours: {sorted({n for names in ours.values() for n in names})})"
                                                         if any(ours.values()) else "")
              + (f"; quiet publishers allowed by the operator: {quiet}, nothing received from them" if quiet else ""))
    if mc_state and not foreign:
        v.warnings.append(f"{hal.MC_STATE_TOPIC} has a publisher: the native motion controller seems to be alive although it does "
                          "not publish commands")
    listeners = {t: wire.robot_listener_qos(node, t) for t in hal.COMMAND_TOPICS}
    deaf = [t for t, subs in listeners.items() if not subs]
    if deaf:
        v.problem("listeners", "nobody subscribes to " + ", ".join(deaf) + ": the robot's HAL is not listening for commands (or is "
                               "not visible from this PC)")
    else:
        qos_of = sorted({f"{'RELIABLE' if rel else 'BEST_EFFORT'}{' + TRANSIENT_LOCAL' if lat else ''}"
                         for subs in listeners.values() for _, rel, lat in subs})
        v.say(f"the robot subscribes to the command topics with {', '.join(qos_of)} "
              f"({sorted({n for subs in listeners.values() for n, _, _ in subs})})")
        unreached = [t for t, subs in listeners.items() if not any(wire.reaches(reliable_commands, rel, lat) for _, rel, lat in subs)]
        if unreached:
            v.problem("qos", f"a {'RELIABLE' if reliable_commands else 'BEST_EFFORT'} command publisher would reach no subscription on "
                             f"{', '.join(unreached)} ({', '.join(qos_of)}): "
                             + ("use reliable_commands=True / --reliable-commands (bridge, guard, check)" if not reliable_commands
                                else "a TRANSIENT_LOCAL subscription needs a publisher this package does not offer"))
    if probe.system_state is not None:
        state, status = probe.system_state
        v.say(f"system state: {state} (status {status}{'' if status == 1 else ', NOT ready'})"
              + (": low-level development mode" if state == "Develop_MC" else ""))
        if status != 1:
            v.problem("system_state", f"system state {state} is in transition / fallback (status {status}); wait until it is ready")
    else:
        v.say(f"system state: {hal.SYSTEM_STATE_TOPIC} not heard")

    # ---- IMU
    imu = probe.log["imu"]
    if counts["imu"] >= 10:
        quat = np.asarray([row[0] for row in imu.data])               # x y z w, sensor to world
        gyro = np.asarray([row[1] for row in imu.data])
        acc = np.asarray([row[2] for row in imu.data])
        qn = np.linalg.norm(quat, axis=1)
        # A robot bouncing on the hoist rope turns little (low gyro) but its specific force swings by metres per
        # second squared; compare means over about 50 ms (500 Hz), which average the sensor noise away.
        f_norm = np.linalg.norm(acc, axis=1)
        k = max(1, min(25, len(f_norm) // 4))
        f_means = f_norm[:len(f_norm) // k * k].reshape(-1, k).mean(axis=1)
        sway = float(f_means.max() - f_means.min())
        still = float(np.abs(gyro).max()) < 0.3 and sway < SWAY_MAX
        g = float(np.linalg.norm(acc.mean(0)))
        Rws = qmat(np.array([quat[-1, 3], quat[-1, 0], quat[-1, 1], quat[-1, 2]])) if abs(qn[-1] - 1) < 0.1 else np.eye(3)
        up_world = Rws @ acc[-50:].mean(0)
        up_body = R_bs @ acc.mean(0)
        tilt = _angle(up_body, [0, 0, 1])
        v.say(f"IMU: |quat| {qn.mean():.4f}, gyro mean {np.round(gyro.mean(0), 3)} rad/s (|max| {np.abs(gyro).max():.2f}), "
              f"|specific force| {g:.3f} m/s^2, raw {np.round(acc.mean(0), 2)}")
        v.say(f"     quaternion * accelerometer = {np.round(up_world, 2)} (expect about [0, 0, 9.81]); with imu_rotation "
              f"{hal.rotation_name(R_bs)}: specific force in the pelvis frame {np.round(up_body, 2)}, {tilt:.0f} deg from +z")
        if abs(qn.mean() - 1.0) > 0.02:
            v.problem("imu", f"IMU quaternion has length {qn.mean():.3f}: not an attitude (IMU not initialised? different field layout?)")
        elif not still:
            v.moving = True
            v.problem("imu", f"the robot is moving (gyro up to {np.abs(gyro).max():.2f} rad/s, |specific force| varies by "
                             f"{sway:.1f} m/s^2): the IMU checks could not run. Let it hang still on the hoist and repeat")
        else:
            if abs(g - 9.81) > 0.6:
                v.problem("imu", f"IMU |specific force| is {g:.2f} m/s^2 at rest, expected 9.81"
                                  + (" (the unit looks like g, not m/s^2)" if abs(g - 1.0) < 0.1 else ""))
            elif _angle(up_world, [0, 0, 1]) > 10.0:
                v.problem("imu", f"IMU quaternion and accelerometer disagree about 'up' by {_angle(up_world, [0, 0, 1]):.0f} deg "
                                  f"(quaternion * specific force = {np.round(up_world, 2)}): the quaternion is not body-to-world with "
                                  "z up as assumed - do not command")
            elif tilt > UPRIGHT_DEG:
                fits = [name for name in hal.IMU_ROTATIONS if _angle(np.array(hal.IMU_ROTATIONS[name]) @ acc.mean(0), [0, 0, 1]) < 20.0]
                v.problem("imu", f"with imu_rotation = {hal.rotation_name(R_bs)} gravity is not along +z of the pelvis frame (specific "
                                  f"force {np.round(up_body, 2)}, {tilt:.0f} deg off). Either the robot is not upright (it must hang or "
                                  f"stand upright) or the IMU data is in a rotated sensor frame. Rotations that would fit an upright "
                                  f"robot: {fits or 'none of the named ones'}; `check --tilt` identifies the right one")

    # ---- the rest
    if probe.fake is not None:
        v.say(f"peer: {probe.fake} (a simulation announces itself on {hal.FAKE_TOPIC})")
    if expect_fake is True and probe.fake is None:
        v.problem("fake", "the fake robot was asked for, but the robot on this ROS domain does not announce itself as fake: "
                          "refusing to treat a possibly real robot as a simulation")
    if expect_fake is False and probe.fake is not None:
        v.problem("fake", "the real robot was asked for, but the peer is the fake robot (start with real=False / --fake, or stop the fake)")
    v.say("guard: " + (f"{guard.get('state')} (session {guard.get('session')}, {'RELIABLE' if guard.get('reliable') else 'BEST_EFFORT'}, "
                       f"its stop command reaches {guard.get('reach')})" if guard is not None
                       else "not heard (start `python -m retone_deploy.robots.x2.guard` first)"))
    if probe.pmu is not None:
        pct = int(probe.pmu.battery_remaining_capacity_percentage)
        v.say(f"battery: {pct} %, {probe.pmu.battery_voltage:.1f} V, {probe.pmu.battery_temperature:.0f} C")
        if pct < 30:
            v.warnings.append(f"battery at {pct} %")
    else:
        v.say(f"battery: {hal.PMU_TOPIC} not heard")
    v.say(f"gamepad on {hal.JOY_TOPIC}: " + (f"{probe.joy_msgs} messages, buttons pressed {sorted(probe.joy_buttons)} "
                                             f"(STOP = {hal.JOY_STOP_BUTTONS}, GO = {hal.JOY_GO_BUTTONS})"
                                             if probe.joy_msgs else "not heard (optional: `ros2 run joy joy_node` with a pad on this PC)"))
    return v


def joint_table(probe: Probe) -> list:
    out = ["joint                           q [rad]   range                dq std   effort mean [N m]"]
    for g in hal.GROUPS:
        log = probe.log[g]
        if len(log.rx) < 2 or log.lengths != {len(hal.GROUP_JOINTS[g])}:
            continue
        q = np.asarray([r[1] for r in log.data]); dq = np.asarray([r[2] for r in log.data]); tau = np.asarray([r[3] for r in log.data])
        for i, name in enumerate(hal.GROUP_JOINTS[g]):
            k = hal.JOINTS.index(name)
            out.append(f"  {k:2d} {name[:-6]:26s} {q[-1, i]:+8.3f}   {hal.Q_LOWER[k]:+6.2f} .. {hal.Q_UPPER[k]:+5.2f}   "
                       f"{dq[:, i].std():7.4f}   {tau[:, i].mean():+7.2f}")
    return out


def tilt_test(probe: Probe, imu_rotation, seconds: float, each=None) -> Verdict:
    """The operator tilts the hanging robot FORWARD (chest forward and down, hips back) by 10 degrees or more
    and lets it come back.  From the IMU alone this gives the pelvis axes in the sensor frame: 'up' is the
    accelerometer at rest, +y is the rotation axis of a forward tilt.  It also verifies that gyro,
    accelerometer and quaternion describe the same motion."""
    v = Verdict()
    R_bs = hal.imu_rotation_matrix(imu_rotation)
    probe.reset()
    probe.listen(seconds, each)
    imu = probe.log["imu"]
    if len(imu.rx) < 100:
        v.problem("imu", "tilt test: no IMU data")
        return v
    t = np.asarray(imu.rx, dtype=np.int64) * 1e-9
    quat = np.asarray([r[0] for r in imu.data]); gyro = np.asarray([r[1] for r in imu.data]); acc = np.asarray([r[2] for r in imu.data])
    n0 = max(10, int(0.3 / max(np.median(np.diff(t)), 1e-4)))
    up0 = acc[:n0].mean(0)
    up0 /= np.linalg.norm(up0)
    smooth = np.stack([np.convolve(acc[:, k], np.ones(n0) / n0, mode="same") for k in range(3)], axis=1)
    ang = np.degrees(np.arccos(np.clip(smooth @ up0 / np.linalg.norm(smooth, axis=1), -1.0, 1.0)))
    k = int(np.argmax(ang[n0:-n0])) + n0
    if ang[k] < 8.0:
        v.problem("imu", f"tilt test: the robot was tilted by {ang[k]:.1f} deg only (need 8 or more); repeat and tilt further")
        return v
    dt = np.diff(t[:k + 1])
    rot = (gyro[:k] * dt[:, None]).sum(0)                               # rotation vector of the tilt, sensor frame
    axis = rot / (np.linalg.norm(rot) + 1e-12)
    z_s = up0
    y_s = axis - (axis @ z_s) * z_s
    y_s /= np.linalg.norm(y_s) + 1e-12
    R_meas = np.stack([np.cross(y_s, z_s), y_s, z_s], axis=0)           # rows: pelvis x, y, z in sensor axes = R_body_sensor
    snapped, residual = hal.nearest_axis_rotation(R_meas)
    off = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_bs.T @ R_meas) - 1.0) / 2.0))))
    v.say(f"tilt test: tilted by {ang[k]:.1f} deg; gyro integral {math.degrees(np.linalg.norm(rot)):.1f} deg about sensor axis {np.round(axis, 2)}")
    v.say(f"           in the pelvis frame (imu_rotation {hal.rotation_name(R_bs)}): rotation axis {np.round(R_bs @ axis, 2)} "
          f"(a forward tilt is +y = [0, 1, 0]), specific force went from {np.round(R_bs @ up0, 2)} to "
          f"{np.round(R_bs @ smooth[k] / np.linalg.norm(smooth[k]), 2)} (forward tilt: x becomes negative)")
    v.say(f"           measured mounting: imu_rotation = {hal.rotation_name(snapped)} (nearest axis rotation, {math.degrees(residual):.0f} deg "
          f"from the raw measurement); configured: {hal.rotation_name(R_bs)}, {off:.0f} deg away")
    # gyro against accelerometer: rotating the initial 'up' by the integrated gyro must give the measured 'up'
    th = float(np.linalg.norm(rot))
    pred = up0 * math.cos(th) - np.cross(axis, up0) * math.sin(th) + axis * (axis @ up0) * (1.0 - math.cos(th))
    disagree = _angle(pred, smooth[k])
    # quaternion against accelerometer at the tilted pose
    Rws = qmat(np.array([quat[k, 3], quat[k, 0], quat[k, 1], quat[k, 2]]))
    up_w = _angle(Rws @ smooth[k], [0, 0, 1])
    v.say(f"           gyro vs accelerometer: {disagree:.1f} deg apart at the tilted pose; quaternion vs accelerometer: {up_w:.1f} deg")
    if disagree > 12.0:
        v.problem("imu", f"tilt test: integrating the gyro does not reproduce the accelerometer's change of 'up' ({disagree:.0f} deg apart): "
                          "gyro and accelerometer are not in the same frame, or the gyro unit is not rad/s")
    if up_w > 12.0:
        v.problem("imu", f"tilt test: at the tilted pose quaternion * accelerometer is {up_w:.0f} deg from 'up': the quaternion is not "
                          "body-to-world (an inverse / world-to-body quaternion shows exactly this) - do not command")
    if off > 25.0:
        v.problem("imu", f"tilt test: the IMU data is not in the frame imu_rotation = {hal.rotation_name(R_bs)} describes; the measurement "
                          f"says imu_rotation = {hal.rotation_name(snapped)}. If the robot WAS tilted forward (chest forward and down), use that "
                          "value for check / jog / the back-end (--imu-rotation) and repeat this test with it")
    elif not v.problems:
        v.say(f"           OK: imu_rotation = {hal.rotation_name(R_bs)} is right")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=5.0, help="how long to listen")
    ap.add_argument("--imu-rotation", default="identity",
                    help=f"R_body_sensor of the pelvis IMU: one of {', '.join(hal.IMU_ROTATIONS)} or nine numbers (row-major)")
    ap.add_argument("--tilt", action="store_true", help="afterwards run the IMU frame test: tilt the hanging robot forward by hand")
    ap.add_argument("--tilt-seconds", type=float, default=10.0)
    ap.add_argument("--no-prompt", action="store_true", help="--tilt without waiting for Enter (rehearsals)")
    ap.add_argument("--allow-quiet-publisher", action="append", default=[], metavar="NODE",
                    help="a vendor node that holds a publisher on a command topic but never sends (it then passes only if no "
                         "command at all arrives); repeatable")
    ap.add_argument("--reliable-commands", action="store_true", help="judge the QoS for RELIABLE command publishers")
    ap.add_argument("--range-margin", type=float, default=RANGE_MARGIN, help="rad beyond a joint's URDF range that is a problem")
    ap.add_argument("--override", action="append", default=[], choices=OVERRIDABLE,
                    help="accept problems of this kind as warnings (repeatable; see above)")
    ap.add_argument("--fake", action="store_true", help="the peer must be the fake robot")
    ap.add_argument("--real", action="store_true", help="the peer must NOT be the fake robot")
    a = ap.parse_args(argv)
    rclpy = wire.ros_init()
    try:
        wire.self_test()
    except Exception as exc:
        print(f"FAIL: {exc}")
        return 2
    node = rclpy.create_node("retone_x2_check")
    probe = Probe(node)
    print(f"listening for {a.seconds:.0f} s (this tool publishes nothing) ...", flush=True)
    probe.settle()
    probe.listen(a.seconds)
    v = evaluate(probe, a.imu_rotation, allowed_nodes=(hal.NODE_GUARD,), quiet_nodes=a.allow_quiet_publisher,
                 expect_fake=True if a.fake else False if a.real else None, reliable_commands=a.reliable_commands,
                 range_margin=a.range_margin)
    print("\n".join(v.lines))
    if not v.silent:
        print("\n".join(joint_table(probe)))
    problems, warnings = v.split(a.override)
    if a.tilt and not v.silent:
        if not a.no_prompt:
            input(f"\nIMU frame test. The robot hangs upright on the hoist and is at rest. Press Enter, then within {a.tilt_seconds:.0f} s "
                  "tilt it FORWARD by hand (chest forward and down, hips back) by 10-20 degrees and let it come back ... ")
        print(f"recording the IMU for {a.tilt_seconds:.0f} s: tilt the robot forward now", flush=True)
        tv = tilt_test(probe, a.imu_rotation, a.tilt_seconds)
        print("\n".join(tv.lines))
        tilt_problems, tilt_warnings = tv.split(a.override)
        problems, warnings = problems + tilt_problems, warnings + tilt_warnings
    wire.ros_shutdown(rclpy, node)
    for w in warnings:
        print("warning: " + w)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  - " + p)
        return 1 if v.silent else 2
    print("\nOK: everything low-level control needs is as expected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
