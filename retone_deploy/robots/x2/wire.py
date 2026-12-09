"""ROS 2 plumbing shared by the X2 bridge, guard, fake robot and check: the three high-rate message types as
raw CDR, subscriptions that are polled instead of spun, and the QoS profiles.

Why raw CDR.  The robot streams five topics at 333-1000 Hz and wants four command topics at 500 Hz.  With
rclpy's message classes every JointStateArray costs one Python object per joint, and rclpy's executor adds
its own per-callback cost; together they would fill a core (and the fake robot, which sits on the other end
of the same nine topics, could not keep real time).  rclpy can hand over and accept a message as serialized
bytes (`create_subscription(raw=True)`, `publish(bytes)`), and the three types involved are flat enough to
read and write with `struct`.  The layouts are not taken on trust: `self_test()` round-trips random
messages through rclpy's own serializer in both directions and every process calls it before it starts,
and the bridge compares its decoding of the first message of every topic with rclpy's (`cross_check`).

Why polling.  The processes here are loops with their own clock (a wait on the leg-state topic, or a
physics step); `Polled.take()` asks a subscription for the next message without an executor, the way
rclpy's own executor does internally (Subscription.handle.take_message, rclpy 3.3 = ROS 2 Humble).

CDR as used by ROS 2 (XCDR1, little endian): 4 bytes of encapsulation header, then the fields in order, each
aligned to its own size relative to the end of that header; a string is a uint32 length (including the
terminating NUL) followed by the bytes; a sequence is a uint32 count followed by the elements.
"""
from __future__ import annotations

import struct

ENCAPSULATION = b"\x00\x01\x00\x00"
_HEAD = struct.Struct("<iII")            # stamp.sec, stamp.nanosec, len(frame_id) + 1
_SEQ = struct.Struct("<IiI")             # sequence, meas_stamp.sec, meas_stamp.nanosec
_U32 = struct.Struct("<I")
_JSTATE = struct.Struct("<3dH")          # position, velocity, effort, error_code
_JCMD = struct.Struct("<5d")             # position, velocity, effort, stiffness, damping
_IMU = struct.Struct("<37d")             # orientation xyzw, cov[9], angular velocity, cov[9], acceleration, cov[9]
MAX_JOINTS = 64                          # a larger count in a joint array means a corrupt or foreign message
NS = 1_000_000_000


def _pad(off: int, n: int) -> int:
    """Next offset >= off that is aligned to n bytes, counted from the end of the encapsulation header."""
    return off + (-(off - 4)) % n


def _string(text: str) -> bytes:
    raw = text.encode()
    return _U32.pack(len(raw) + 1) + raw + b"\x00"


def _message_header(buf, off: int = 4):
    """aimdk MessageHeader at `off` -> (stamp ns, frame_id bytes, sequence, meas_stamp ns, offset behind it)."""
    sec, nsec, flen = _HEAD.unpack_from(buf, off)
    frame = bytes(buf[off + 12: off + 12 + max(flen - 1, 0)])
    off = _pad(off + 12 + flen, 4)
    seq, msec, mnsec = _SEQ.unpack_from(buf, off)
    return sec * NS + nsec, frame, seq, msec * NS + mnsec, off + 12


def decode_joint_state(buf, names: bool = False):
    """aimdk_msgs/JointStateArray (serialized) ->
    (stamp_ns, sequence, meas_ns, domain_error_state, q, dq, tau, OR of error codes, names or None, frame_id)."""
    stamp, frame, seq, meas, off = _message_header(buf)
    state = buf[off]
    off = _pad(off + 1, 4)
    (n,) = _U32.unpack_from(buf, off)
    off += 4
    if n > MAX_JOINTS:
        raise ValueError(f"joint state array with {n} joints")
    q, dq, tau, err = [0.0] * n, [0.0] * n, [0.0] * n, 0
    nm = [] if names else None
    unpack_len, unpack_joint = _U32.unpack_from, _JSTATE.unpack_from
    for i in range(n):
        off = _pad(off, 4)
        (ln,) = unpack_len(buf, off)
        if names:
            nm.append(bytes(buf[off + 4: off + 4 + max(ln - 1, 0)]).decode(errors="replace"))
        off = _pad(off + 4 + ln, 8)
        q[i], dq[i], tau[i], e = unpack_joint(buf, off)
        err |= e
        off += 26
    return stamp, seq, meas, state, q, dq, tau, err, nm, frame


def decode_joint_command(buf, names: bool = False):
    """aimdk_msgs/JointCommandArray (serialized) ->
    (stamp_ns, sequence, meas_ns, position, velocity, effort, stiffness, damping, names or None)."""
    stamp, _, seq, meas, off = _message_header(buf)
    off = _pad(off, 4)
    (n,) = _U32.unpack_from(buf, off)
    off += 4
    if n > MAX_JOINTS:
        raise ValueError(f"joint command array with {n} joints")
    pos, vel, eff, kp, kd = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    nm = [] if names else None
    unpack_len, unpack_joint = _U32.unpack_from, _JCMD.unpack_from
    for i in range(n):
        off = _pad(off, 4)
        (ln,) = unpack_len(buf, off)
        if names:
            nm.append(bytes(buf[off + 4: off + 4 + max(ln - 1, 0)]).decode(errors="replace"))
        off = _pad(off + 4 + ln, 8)
        pos[i], vel[i], eff[i], kp[i], kd[i] = unpack_joint(buf, off)
        off += 40
    return stamp, seq, meas, pos, vel, eff, kp, kd, nm


def decode_imu(buf):
    """sensor_msgs/Imu (serialized) -> (stamp_ns, [qx, qy, qz, qw], [gyro xyz], [acceleration xyz], frame_id)."""
    sec, nsec, flen = _HEAD.unpack_from(buf, 4)
    frame = bytes(buf[16: 16 + max(flen - 1, 0)])
    v = _IMU.unpack_from(buf, _pad(16 + flen, 8))
    return sec * NS + nsec, v[0:4], v[13:16], v[25:28], frame


class _Template:
    """A serialized message with fixed strings: the numbers are overwritten in place for every publication."""

    def __init__(self):
        self.buf = bytearray(ENCAPSULATION)

    def _align(self, n: int) -> None:
        self.buf += bytes(_pad(len(self.buf), n) - len(self.buf))

    def _message_header(self, frame_id: str) -> None:
        self.buf += _HEAD.pack(0, 0, len(frame_id.encode()) + 1) + frame_id.encode() + b"\x00"
        self._align(4)
        self._seq_at = len(self.buf)
        self.buf += _SEQ.pack(0, 0, 0)

    def _stamps(self, stamp_ns: int, seq: int, meas_ns: int) -> None:
        struct.pack_into("<iI", self.buf, 4, stamp_ns // NS, stamp_ns % NS)
        _SEQ.pack_into(self.buf, self._seq_at, seq & 0xFFFFFFFF, meas_ns // NS, meas_ns % NS)


class JointStateWriter(_Template):
    """aimdk_msgs/JointStateArray for a fixed list of joint names (the fake robot's side)."""

    def __init__(self, names, frame_id: str = ""):
        super().__init__()
        self._message_header(frame_id)
        self._state_at = len(self.buf)
        self.buf += b"\x00"
        self._align(4)
        self.buf += _U32.pack(len(names))
        self._at = []
        for name in names:
            self._align(4)
            self.buf += _string(name)
            self._align(8)
            self._at.append(len(self.buf))
            self.buf += bytes(26)

    def pack(self, stamp_ns: int, seq: int, meas_ns: int, state: int, q, dq, tau, error_code: int = 0) -> bytes:
        self._stamps(stamp_ns, seq, meas_ns)
        self.buf[self._state_at] = state
        pack = _JSTATE.pack_into
        for i, at in enumerate(self._at):
            pack(self.buf, at, q[i], dq[i], tau[i], error_code)
        return bytes(self.buf)


class JointCommandWriter(_Template):
    """aimdk_msgs/JointCommandArray for a fixed list of joint names.  Per joint: position, velocity (always 0:
    the drive damps towards rest), effort, stiffness, damping."""

    def __init__(self, names):
        super().__init__()
        self._message_header("")
        self._align(4)
        self.buf += _U32.pack(len(names))
        self._at = []
        for name in names:
            self._align(4)
            self.buf += _string(name)
            self._align(8)
            self._at.append(len(self.buf))
            self.buf += bytes(40)

    def pack(self, q, kp, kd, tau, seq: int = 0, meas_ns: int = 0) -> bytes:
        """seq / meas_ns travel in the header: zero on the real robot (as in the vendor's examples), the tick
        of the answered sensor packet towards the fake robot (which measures the loop latency with it)."""
        self._stamps(0, seq, meas_ns)
        pack = _JCMD.pack_into
        for i, at in enumerate(self._at):
            pack(self.buf, at, q[i], 0.0, tau[i], kp[i], kd[i])
        return bytes(self.buf)


class ImuWriter(_Template):
    """sensor_msgs/Imu with a fixed frame_id and zero covariances (as the robot sends it)."""

    def __init__(self, frame_id: str = "base_link"):
        super().__init__()
        self.buf += _HEAD.pack(0, 0, len(frame_id.encode()) + 1) + frame_id.encode() + b"\x00"
        self._align(8)
        self._at = len(self.buf)
        self.buf += bytes(_IMU.size)

    def pack(self, stamp_ns: int, quat_xyzw, gyro, acc) -> bytes:
        struct.pack_into("<iI", self.buf, 4, stamp_ns // NS, stamp_ns % NS)
        struct.pack_into("<4d", self.buf, self._at, *quat_xyzw)
        struct.pack_into("<3d", self.buf, self._at + 13 * 8, *gyro)
        struct.pack_into("<3d", self.buf, self._at + 25 * 8, *acc)
        return bytes(self.buf)


# ---------------------------------------------------------------------------------------------- self checks
def cross_check(kind: str, buf) -> str | None:
    """Decode `buf` here and with rclpy; return a description of the first difference, None when they agree.
    kind: "state" | "command" | "imu"."""
    from rclpy.serialization import deserialize_message
    if kind == "imu":
        from sensor_msgs.msg import Imu
        m = deserialize_message(bytes(buf), Imu)
        stamp, quat, gyro, acc, frame = decode_imu(buf)
        ref = (m.header.stamp.sec * NS + m.header.stamp.nanosec,
               (m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w),
               (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z),
               (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z), m.header.frame_id.encode())
        got = (stamp, tuple(quat), tuple(gyro), tuple(acc), frame)
    elif kind == "state":
        from aimdk_msgs.msg import JointStateArray
        m = deserialize_message(bytes(buf), JointStateArray)
        stamp, seq, meas, state, q, dq, tau, err, names, frame = decode_joint_state(buf, names=True)
        ref_err = 0
        for j in m.joints:
            ref_err |= int(j.error_code)
        ref = (m.header.stamp.sec * NS + m.header.stamp.nanosec, m.header.sequence,
               m.header.meas_stamp.sec * NS + m.header.meas_stamp.nanosec, m.state.value,
               [j.position for j in m.joints], [j.velocity for j in m.joints], [j.effort for j in m.joints],
               ref_err, [j.name for j in m.joints], m.header.frame_id.encode())
        got = (stamp, seq, meas, state, q, dq, tau, err, names, frame)
    else:
        from aimdk_msgs.msg import JointCommandArray
        m = deserialize_message(bytes(buf), JointCommandArray)
        ref = (m.header.stamp.sec * NS + m.header.stamp.nanosec, m.header.sequence,
               m.header.meas_stamp.sec * NS + m.header.meas_stamp.nanosec,
               [j.position for j in m.joints], [j.velocity for j in m.joints], [j.effort for j in m.joints],
               [j.stiffness for j in m.joints], [j.damping for j in m.joints], [j.name for j in m.joints])
        got = decode_joint_command(buf, names=True)
    for i, (a, b) in enumerate(zip(got, ref)):
        if a != b and not (a != a and b != b):          # NaN compares unequal to itself
            return f"{kind} field {i}: raw decoder {a!r} != rclpy {b!r}"
    return None


def self_test() -> None:
    """Round-trip random messages between the struct codecs above and rclpy's serializer, both ways.
    Raises RuntimeError on the first disagreement (a message definition that is not the one assumed here)."""
    import random

    from aimdk_msgs.msg import JointCommand, JointCommandArray, JointState, JointStateArray
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Imu
    rnd = random.Random(7)
    val = lambda: rnd.uniform(-9.0, 9.0)                # noqa: E731
    for trial in range(6):
        n = (12, 3, 14, 2, 0, 31)[trial]
        names = ["", "a", "left_hip_pitch_joint", "abcdefg"]
        names = [names[rnd.randrange(4)] if trial % 2 else f"joint_{i}_{'x' * rnd.randrange(9)}" for i in range(n)]
        frame = ("", "base_link", "f")[trial % 3]
        stamp, meas, seq, state = rnd.randrange(2 ** 40), rnd.randrange(2 ** 40), rnd.randrange(2 ** 32), rnd.randrange(5)
        q, dq, tau, kp, kd = ([val() for _ in range(n)] for _ in range(5))
        # state: rclpy -> raw decoder, raw writer -> rclpy
        m = JointStateArray()
        m.header.stamp.sec, m.header.stamp.nanosec = stamp // NS, stamp % NS
        m.header.meas_stamp.sec, m.header.meas_stamp.nanosec = meas // NS, meas % NS
        m.header.frame_id, m.header.sequence, m.state.value = frame, seq, state
        for i in range(n):
            m.joints.append(JointState(name=names[i], position=q[i], velocity=dq[i], effort=tau[i], error_code=3 if i == 1 else 0))
        for label, buf, code in (("rclpy-serialized state", serialize_message(m), 3 if n > 1 else 0),
                                 ("written state", JointStateWriter(names, frame).pack(stamp, seq, meas, state, q, dq, tau, 5), 5 if n else 0)):
            bad = cross_check("state", buf)
            got = decode_joint_state(buf, names=True)
            if bad or got[:9] != (stamp, seq, meas, state, q, dq, tau, code, names) or got[9] != frame.encode():
                raise RuntimeError(f"CDR self-test failed ({label}, {n} joints): {bad or 'wrong values'}")
        # command
        c = JointCommandArray()
        c.header.sequence = seq
        c.header.meas_stamp.sec, c.header.meas_stamp.nanosec = meas // NS, meas % NS
        for i in range(n):
            c.joints.append(JointCommand(name=names[i], position=q[i], velocity=0.0, effort=tau[i], stiffness=kp[i], damping=kd[i]))
        for label, buf in (("rclpy-serialized command", serialize_message(c)),
                           ("written command", JointCommandWriter(names).pack(q, kp, kd, tau, seq, meas))):
            bad = cross_check("command", buf)
            got = decode_joint_command(buf, names=True)
            if bad or got[1:] != (seq, meas, q, [0.0] * n, tau, kp, kd, names):
                raise RuntimeError(f"CDR self-test failed ({label}, {n} joints): {bad or 'wrong values'}")
        # imu
        u = Imu()
        u.header.stamp.sec, u.header.stamp.nanosec, u.header.frame_id = stamp // NS, stamp % NS, frame
        quat, gyro, acc = [val() for _ in range(4)], [val() for _ in range(3)], [val() for _ in range(3)]
        u.orientation.x, u.orientation.y, u.orientation.z, u.orientation.w = quat
        u.angular_velocity.x, u.angular_velocity.y, u.angular_velocity.z = gyro
        u.linear_acceleration.x, u.linear_acceleration.y, u.linear_acceleration.z = acc
        for label, buf in (("rclpy-serialized imu", serialize_message(u)), ("written imu", ImuWriter(frame).pack(stamp, quat, gyro, acc))):
            bad = cross_check("imu", buf)
            got = decode_imu(buf)
            if bad or (got[0], list(got[1]), list(got[2]), list(got[3])) != (stamp, quat, gyro, acc):
                raise RuntimeError(f"CDR self-test failed ({label}): {bad or 'wrong values'}")


# ---------------------------------------------------------------------------------------------- rclpy helpers
def ros_init():
    """rclpy.init() without rclpy's signal handlers: every process here decides itself what SIGINT / SIGTERM
    mean (the bridge must outlive a Ctrl-C long enough to send the stop command)."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    return rclpy


def interrupt_on_signals() -> None:
    """Ctrl-C, SIGTERM and SIGHUP (the terminal closed, the SSH link dropped) all end the program through
    KeyboardInterrupt, so that its clean-up runs (the stop command, the guard's hand-over, DDS entities destroyed).
    After a hang-up the terminal is gone: output is sent to /dev/null first, so that no print in the clean-up fails.
    SIGINT is set explicitly because a process started in the background of a non-interactive shell inherits it as
    ignored."""
    import signal

    def raise_interrupt(*_):
        raise KeyboardInterrupt

    def hang_up(*_):
        mute_output()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, raise_interrupt)
    signal.signal(signal.SIGHUP, hang_up)


def mute_output(path: str | None = None) -> None:
    """Point stdout and stderr at `path` (appended) or /dev/null: the terminal they wrote to is gone."""
    import os
    import sys
    sink = open(path or os.devnull, "a", buffering=1)
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
    sys.stdout = sys.stderr = sink


def say(text: str) -> None:
    """print() that cannot end a safety loop: a closed terminal (EIO) or a dead pipe (EPIPE) mutes the output instead."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        try:
            mute_output()
        except OSError:
            pass


def parse_json(text):
    """A dict from a JSON status string of our own topics, or None for anything else (an empty or foreign message)."""
    import json
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def ros_shutdown(rclpy, *nodes) -> None:
    """Destroy the nodes and the context: Fast DDS removes its shared-memory segments only then."""
    for node in nodes:
        try:
            node.destroy_node()
        except Exception:
            pass
    try:
        rclpy.shutdown()
    except Exception:
        pass


def qos(reliable: bool = False, depth: int = 10, latched: bool = False):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
                      history=HistoryPolicy.KEEP_LAST, depth=depth,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL if latched else DurabilityPolicy.VOLATILE)


def state_qos():
    """Subscriptions to the HAL state / IMU topics: BEST_EFFORT + VOLATILE (matches the robot's BEST_EFFORT +
    TRANSIENT_LOCAL publishers; depth 10 as in the vendor's examples)."""
    return qos(reliable=False, depth=10)


def command_qos(reliable: bool = False):
    """Publishers on the HAL command topics.  Default BEST_EFFORT + VOLATILE: the QoS the documentation gives
    for these topics and the vendor's C++ controller uses (SensorDataQoS); a best-effort publication can never
    block the 500 Hz loop.  Depth 1: an old command must not queue behind a newer one.  reliable=True is the
    alternative of the vendor's Python controller, for a HAL whose subscription should turn out RELIABLE (`check`
    and the bridge refuse when the robot's subscriptions cannot be reached with the chosen QoS, see `reaches`)."""
    return qos(reliable=reliable, depth=1)


class Polled:
    """A subscription that is polled.  raw=True returns the serialized bytes, else the message object."""

    def __init__(self, node, msg_type, topic: str, profile, raw: bool = True):
        self.topic, self.msg_type, self.raw = topic, msg_type, raw
        self.sub = node.create_subscription(msg_type, topic, self._never, profile, raw=raw)
        self.handle = self.sub.handle

    @staticmethod
    def _never(_msg) -> None:
        raise RuntimeError("a polled subscription was spun by an executor")

    def take(self):
        """The oldest unread message, or None."""
        got = self.handle.take_message(self.msg_type, self.raw)
        return None if got is None else got[0]

    def take_stamped(self):
        """(oldest unread message, time the middleware received it in ns of the system clock), or None."""
        got = self.handle.take_message(self.msg_type, self.raw)
        return None if got is None else (got[0], int(got[1].get("received_timestamp", 0)))

    def take_newest(self):
        """Drain the queue; (newest message or None, number of messages taken)."""
        newest, n = None, 0
        take, msg_type, raw = self.handle.take_message, self.msg_type, self.raw
        while True:
            got = take(msg_type, raw)
            if got is None:
                return newest, n
            newest, n = got[0], n + 1


class Waiter:
    """Blocks until one subscription has a message or a time-out passes (rcl wait set, re-armed per call;
    the wait releases the interpreter lock)."""

    def __init__(self, node, polled: Polled):
        from rclpy.impl.implementation_singleton import rclpy_implementation as impl
        self._handle = polled.handle
        self._set = impl.WaitSet(1, 0, 0, 0, 0, 0, node.context.handle)

    def wait(self, timeout_s: float) -> None:
        self._set.clear_entities()
        self._set.add_subscription(self._handle)
        self._set.wait(max(0, int(timeout_s * 1e9)))


def publishers_on(node, topic: str) -> list:
    """Names of the nodes that publish on `topic` (as far as discovery knows)."""
    return [info.node_name for info in node.get_publishers_info_by_topic(topic)]


def robot_listeners(node, topic: str) -> list:
    """Names of the nodes subscribed to `topic` that are not ours: on a command topic, the robot's HAL."""
    return [name for name, _, _ in robot_listener_qos(node, topic)]


def robot_listener_qos(node, topic: str) -> list:
    """(node name, reliable?, transient_local?) of every subscription to `topic` that is not ours."""
    from rclpy.qos import DurabilityPolicy, ReliabilityPolicy

    from retone_deploy.robots.x2.hal import OUR_PREFIX
    return [(info.node_name, info.qos_profile.reliability == ReliabilityPolicy.RELIABLE,
             info.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL)
            for info in node.get_subscriptions_info_by_topic(topic) if not info.node_name.startswith(OUR_PREFIX)]


def reaches(publisher_reliable: bool, subscriber_reliable: bool, subscriber_latched: bool) -> bool:
    """Whether DDS matches our VOLATILE command publisher with a subscription of that QoS: a RELIABLE subscription
    needs a RELIABLE publisher, a TRANSIENT_LOCAL one a TRANSIENT_LOCAL publisher.  Decided from the graph, because a
    publisher's matched-subscription count also counts subscriptions of its own node."""
    return (publisher_reliable or not subscriber_reliable) and not subscriber_latched


def command_reach(node, publisher_reliable: bool) -> dict:
    """{command topic: number of robot-side subscriptions our publisher with that reliability reaches}."""
    from retone_deploy.robots.x2.hal import COMMAND_TOPICS
    return {t: sum(reaches(publisher_reliable, rel, lat) for _, rel, lat in robot_listener_qos(node, t)) for t in COMMAND_TOPICS}


def foreign_command_publishers(node, allowed) -> dict:
    """{command topic: [names of publishing nodes that are not in `allowed`]} for topics that have any."""
    from retone_deploy.robots.x2.hal import COMMAND_TOPICS
    out = {}
    for topic in COMMAND_TOPICS:
        names = [n for n in publishers_on(node, topic) if n not in allowed]
        if names:
            out[topic] = names
    return out
