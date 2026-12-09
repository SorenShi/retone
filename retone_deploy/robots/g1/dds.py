"""Unitree G1 (29 DoF, unitree_hg messages) low-level interface over DDS (unitree_sdk2py / CycloneDDS).

Mirrors the official SONIC deployment's use of the interface: topics rt/lowstate and rt/lowcmd,
mode_pr = 0 (PR: ankle and waist commanded as pitch/roll joints), mode_machine echoed from LowState,
per motor mode = 1, dq = 0, kp, kd, tau; the newest command is re-published between policy steps
(zero-order hold) and the CRC is the Unitree word-wise CRC-32.  The same class talks to the fake robot
(robots/g1/fake.py) on any DDS domain other than 0.

Control periods follow the ROBOT clock.  LowState carries a `tick`; on the G1 it counts milliseconds, and the
stream runs at about 500 Hz (older firmware) or about 1042 Hz (newer).  A control period is closed by the first
sample whose tick reaches the next multiple of 20 ms on a grid anchored at the start, so the policy runs at
exactly 50 Hz of robot time whatever the stream rate (counting 21 samples of a 1042 Hz stream gives 20.16 ms).
If the tick does not count milliseconds, periods are closed by counting samples.

Threads:
  * the DDS reader thread calls _on_state for every LowState.  It shares the interpreter lock with the policy
    inference, so per sample it only does what cannot wait: remember the sample, check the remote e-stop and
    the control-loop watchdog, release commands whose time has come, re-publish the active command, and hand
    the samples of a finished period to the control loop;
  * the control loop (main thread) blocks in read_frame(), turns the samples of the period into one packet
    there (one vectorised pass), then calls write().
Whatever happens in the main thread, B or Select on the remote puts the robot in damping from the DDS thread.
Every command leaves under one lock (`pub_lock`), and a delayed command is taken from the delay line and sent
under that same lock: once write(damping) or stop() has returned, no older command can reach the wire.

When nothing may be sent at all.  Until start() has checked the link, NOTHING is published, not even damping: a
robot under another command source must not get a second one.  start() checks, every time, that no built-in motion
service is running (on the robot) and that nobody else publishes rt/lowcmd (LOWCMD_CHECK_S of listening, on every
domain: a built-in controller, a second program left at a prompt).  The same holds again, until the next start(),
when the robot has restarted: its clock jumps back by more than RESTART_BACK_S, or back at all after a silence of more
than RESTART_GAP_S (a G1 that was switched off and on boots into its built-in controller).  Then read_frame() and
write() raise CommsError saying so, and the trial ends.  Smaller steps back are late, reordered samples: they are
counted (`late_samples`), kept out of the control period, and never block anything.  A stream that only stops and
comes back (cable, USB-Ethernet adapter) keeps its clock; then the watchdog's damping goes out as soon as the samples
return.

Decoding LowState (`decode`).
  "raw" (default): the samples are taken from DDS as BYTES.  The SDK would turn every sample into Python objects
        (35 motor states) in about 135 us under the interpreter lock: at 1042 Hz that is 14 % of all time, taken
        from the policy in slices.  (Measured against the fake robot at 1042 Hz with SDK objects: ScaleBFM's
        inference 7.6 ms median with 40 ms outliers instead of 4.3 ms, 50 control periods missed in one trial, one
        watchdog stop; with bytes none.)  The subscriber registers a topic type that is LowState_ on the wire but
        whose deserialize() keeps the bytes (`raw_topic_type`); the few fields needed per sample are read at fixed
        offsets, the rest per period with one numpy view (`LOWSTATE`).  This assumes the XCDR1 little-endian
        encoding of 2092 bytes that unitree_sdk2py and the fake robot produce; start() checks it against the SDK's
        own decoding of live samples, and `retone-deploy check --robot g1` reports it, before anything is sent.
  "sdk": every sample is decoded by the SDK's LowState_.deserialize.  Slower; the
        fall-back when the robot's encoding differs (`--robot-option decode=sdk`).

Command timing: write(cmd, delay_s, not_before_s) releases the command at
    max(now, arrival of the sample that closed the packet being answered + not_before_s) + delay_s
immediately when that is now, else from the DDS thread through the delay line (resolution: one state sample).

Trips (`estop`): "remote" (the operator's B / Select; the packets then also carry remote.stop), and the back-end's
own "control_loop_watchdog", "dds_callback_error", "dds_write_failed" (the packets do not carry remote.stop: the
control loop reads the cause from `estop`).  After a trip only damping leaves until the next start().
"""
from __future__ import annotations

import struct
import threading
import time

import numpy as np

from retone_deploy.robots.base import Command, CommsError, FramePacket, Remote, RobotSpec
from retone_deploy.robots.g1 import G1, crc as fastcrc
from retone_deploy.sensing import FrameAggregator
from retone_deploy.shift import DelayLine

MODE_PR = 0
TOPIC_CMD, TOPIC_STATE = "rt/lowcmd", "rt/lowstate"
DECODERS = ("raw", "sdk")
# Bits of the key mask of the Unitree wireless controller (LowState.wireless_remote, bytes 2-3).
KEYS = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "F1": 6, "F2": 7,
        "A": 8, "B": 9, "X": 10, "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15}
# GO is Start only: on older firmware the damping combination of the remote is L1 + A, and a panic L1 + A must never
# advance a phase of the trial.
GO_KEYS = 1 << KEYS["start"]
STOP_KEYS = (1 << KEYS["B"]) | (1 << KEYS["select"])
MAX_UNREAD_PERIODS = 8        # control periods of samples kept while the control loop is not reading (between trials)
TICK_WRAP_MARGIN = 100_000    # ms: a tick falling back from near 2^32 to near 0 is the 49.7-day wrap, not a restart
RESTART_BACK_S = 1.0          # the robot clock jumping back further than this: the robot restarted (a reboot takes
RESTART_GAP_S = 1.0           # tens of seconds); after a silence longer than this, any step back is a restart
LOWCMD_CHECK_S = 0.3          # start() listens this long on rt/lowcmd for another command source
LOWCMD_KP_AT = tuple(24 + 28 * k for k in range(35))     # motor k's kp in a LowCmd sample (header, 2 B + 2 pad, 28 B/motor)

# unitree_hg LowState_ as it travels (CDR, little-endian, after the 4-byte encapsulation header):
#   version u32[2] | mode_pr u8 | mode_machine u8 | tick u32 | IMU: quaternion f32[4], gyroscope f32[3], accelerometer
#   f32[3], rpy f32[3], temperature i16 | 35 x motor (mode u8, q, dq, ddq, tau_est f32, temperature i16[2], vol f32,
#   sensor u32[2], motorstate u32, reserve u32[4]) | wireless_remote u8[40] | reserve u32[4] | crc u32
# Every member is aligned to its own size, which puts the first float of motor k at byte 76 + 56 k of the sample.
CDR_LITTLE_ENDIAN = b"\x00\x01\x00\x00"
LOWSTATE_SIZE = 2092
MOTOR_STATE = np.dtype({"names": ["q", "dq", "ddq", "tau_est", "temperature", "vol", "sensor", "motorstate", "reserve"],
                        "formats": ["<f4", "<f4", "<f4", "<f4", ("<i2", 2), "<f4", ("<u4", 2), "<u4", ("<u4", 4)],
                        "offsets": [0, 4, 8, 12, 16, 20, 24, 32, 36], "itemsize": 56})
LOWSTATE = np.dtype({"names": ["mode_pr", "mode_machine", "tick", "quaternion", "gyroscope", "accelerometer", "motor_state",
                               "wireless_remote"],
                     "formats": ["u1", "u1", "<u4", ("<f4", 4), ("<f4", 3), ("<f4", 3), (MOTOR_STATE, 35), ("u1", 40)],
                     "offsets": [12, 13, 16, 20, 36, 48, 76, 2032], "itemsize": LOWSTATE_SIZE})
# The fields read from every single sample, at their offsets in LOWSTATE (one layout, one place).
TICK_AT = LOWSTATE.fields["tick"][1]
MODE_MACHINE_AT = LOWSTATE.fields["mode_machine"][1]
KEYS_AT = LOWSTATE.fields["wireless_remote"][1] + 2          # the key mask is bytes 2-3 of wireless_remote
_TICK = struct.Struct("<I")
_KP = struct.Struct("<f")


def raw_topic_type(idl_type):
    """A DDS topic type that is `idl_type` on the wire but hands every sample over as its bytes (`.data`)."""
    class Raw:
        __idl__ = idl_type.__idl__
        __slots__ = ("data", "sample_info")

        def __init__(self, data):
            self.data = data

        @classmethod
        def deserialize(cls, data, **_):
            return cls(data)

    return Raw


def layout_mismatch(data: bytes, msg) -> str | None:
    """None when the bytes of a LowState sample, read with LOWSTATE, give the same values as `msg` (the SDK's
    decoding of the same sample); otherwise what differs, in words."""
    if len(data) != LOWSTATE_SIZE or bytes(data[:4]) != CDR_LITTLE_ENDIAN:
        return (f"a sample is {len(data)} bytes with encapsulation header {bytes(data[:4]).hex()}; the raw decoder reads "
                f"{LOWSTATE_SIZE} bytes with header {CDR_LITTLE_ENDIAN.hex()} (XCDR1, little-endian)")
    s = np.frombuffer(data, dtype=LOWSTATE)[0]
    m, imu = s["motor_state"], msg.imu_state
    checks = {
        "tick": int(s["tick"]) == int(msg.tick),
        "mode_machine": int(s["mode_machine"]) == int(msg.mode_machine),
        "mode_pr": int(s["mode_pr"]) == int(msg.mode_pr),
        "imu": (np.array_equal(s["quaternion"], np.float32(imu.quaternion), equal_nan=True)
                and np.array_equal(s["gyroscope"], np.float32(imu.gyroscope), equal_nan=True)
                and np.array_equal(s["accelerometer"], np.float32(imu.accelerometer), equal_nan=True)),
        "motor q/dq/tau_est": np.array_equal(np.stack([m["q"], m["dq"], m["tau_est"]], axis=1),
                                             np.float32([[r.q, r.dq, r.tau_est] for r in msg.motor_state]), equal_nan=True),
        "motor temperature / state": (m["temperature"].tolist() == [list(r.temperature) for r in msg.motor_state]
                                      and m["motorstate"].tolist() == [int(r.motorstate) for r in msg.motor_state]),
        "wireless_remote": s["wireless_remote"].tolist() == [int(b) & 0xFF for b in msg.wireless_remote],
    }
    bad = [name for name, ok in checks.items() if not ok]
    return f"the raw decoder reads these fields differently from the SDK: {', '.join(bad)}" if bad else None


def key_mask(raw) -> int:
    """Key mask of LowState.wireless_remote (40 bytes: keys at bytes 2-3)."""
    return ((int(raw[2]) & 0xFF) | ((int(raw[3]) & 0xFF) << 8)) if len(raw) >= 4 else 0


def decode_remote(raw) -> Remote:
    """LowState.wireless_remote: keys at bytes 2-3, sticks as float32 at 4 (lx), 8 (rx), 12 (ry), 20 (ly).
    Start = go, B or Select = stop."""
    data = raw if isinstance(raw, bytes) else bytes(bytearray(int(b) & 0xFF for b in raw))
    if len(data) < 24:
        return Remote()
    buttons = data[2] | (data[3] << 8)
    lx, rx, ry = struct.unpack_from("<f", data, 4)[0], struct.unpack_from("<f", data, 8)[0], struct.unpack_from("<f", data, 12)[0]
    ly = struct.unpack_from("<f", data, 20)[0]
    return Remote(go=bool(buttons & GO_KEYS), stop=bool(buttons & STOP_KEYS), buttons=buttons, axes=(lx, ly, rx, ry))


def states_from_messages(msgs, nj: int) -> np.ndarray:
    """SDK LowState_ objects of one control period -> a LOWSTATE array holding what a packet reads: tick, IMU and
    tau_est of every sample; q, dq, temperature, motor state, mode_machine and the remote of the newest one."""
    s = np.zeros(len(msgs), dtype=LOWSTATE)
    tau = np.empty((len(msgs), nj))
    for k, m in enumerate(msgs):
        s["tick"][k] = m.tick
        imu = m.imu_state
        s["quaternion"][k], s["gyroscope"][k], s["accelerometer"][k] = imu.quaternion, imu.gyroscope, imu.accelerometer
        tau[k] = [r.tau_est for r in m.motor_state[:nj]]
    s["motor_state"]["tau_est"][:, :nj] = tau
    last = msgs[-1]
    newest = s["motor_state"][-1]               # a view: writing it writes s
    motors = last.motor_state[:nj]
    newest["q"][:nj] = [r.q for r in motors]
    newest["dq"][:nj] = [r.dq for r in motors]
    newest["temperature"][:nj] = [list(r.temperature) for r in motors]
    newest["motorstate"][:nj] = [int(r.motorstate) for r in motors]
    s["mode_machine"][-1] = last.mode_machine
    s["wireless_remote"][-1] = [int(b) & 0xFF for b in last.wireless_remote]
    return s


class PeriodClock:
    """Which state sample closes a control period.

    period_ticks > 0: by the robot clock.  The period ends with the first sample whose tick has reached the next
    boundary; boundaries lie `period_ticks` apart on a fixed grid, so lost samples or two samples sharing a tick
    never shift the following periods.  period_ticks = 0: every `every` samples (a tick that is not a clock)."""

    def __init__(self, period_ticks: int, every: int):
        self.period_ticks, self.every = int(period_ticks), max(1, int(every))
        self._boundary = None
        self._last = None
        self._n = 0

    def closes(self, tick: int) -> bool:
        if not self.period_ticks:
            self._n += 1
            if self._n < self.every:
                return False
            self._n = 0
            return True
        if self._boundary is None or (self._last is not None and tick < self._last):     # first sample / clock restarted
            self._boundary = tick + self.period_ticks
            self._last = tick
            return False
        self._last = tick
        if tick < self._boundary:
            return False
        self._boundary += self.period_ticks
        if tick >= self._boundary:               # the stream was silent for a period or more: restart the grid here
            self._boundary = tick + self.period_ticks
        return True


class G1Dds:
    lockstep = False

    def __init__(self, iface: str | None = None, domain: int = 0, release_mode: bool = True, republish_hz: float = 100.0,
                 torque_scale: np.ndarray | None = None, watchdog_s: float = 0.15, verify_crc: bool = True,
                 control_dt: float = 0.02, decode: str = "raw", lowcmd_check_s: float = LOWCMD_CHECK_S,
                 spec: RobotSpec = G1):
        """decode: "raw" (default) or "sdk" (the SDK's own decoding of every sample; see the module docstring).
        lowcmd_check_s: how long start() listens for another program commanding the robot (0: not at all)."""
        if decode not in DECODERS:
            raise ValueError(f"decode must be one of {DECODERS}, got {decode!r}")
        self.spec = spec
        self.iface, self.domain = iface, int(domain)
        self.real = self.domain == 0              # domain 0 is the robot's; anything else is a fake robot
        self.release_mode = bool(release_mode)
        self.republish_hz = float(republish_hz)
        self.control_dt = float(control_dt)
        self.decode = decode
        self.lowcmd_check_s = float(lowcmd_check_s)
        self.agg = FrameAggregator(spec.nj, spec.imu_pos, torque_scale=torque_scale)
        self.delay = DelayLine()
        self.cond = threading.Condition()
        self.pub_lock = threading.RLock()         # re-entrant: a stop issued while this thread holds it must not hang
        self._damping = spec.damping()
        self._clock: PeriodClock | None = None    # None until the stream has been measured: nothing is collected
        self._period: list = []                   # (arrival time, tick, sample) of the period being filled (DDS thread)
        self._close_tick = None                   # tick that closed the previous period (DDS thread)
        self._handover = None                     # (samples, tick, arrival time, start tick) of the finished period(s)
        self._count = 0
        self._active: Command | None = None
        self._wire: Command | None = None         # the command the outgoing message currently holds
        self._armed = False
        self._cleared = False                     # start() has checked link and motion mode: commands may leave
        self._restarted = False                   # the robot restarted: check it again before commanding
        self._block_reason: str | None = None     # why nothing may be sent although the control loop is running
        self.late_samples = 0                     # samples older than the newest one (reordered delivery), ignored
        self._lowcmd_sub = None                   # listens to rt/lowcmd for other command sources
        self._listening = False
        self._lowcmd_seen: list = []              # kp_max of every LowCmd seen while listening (None: not decodable)
        self._last_write = 0.0
        self._last_rx = 0.0
        self.estop: str | None = None
        self.mode_machine = None
        self.state_rate = float(spec.state_hz)
        self.frame_div = max(1, int(round(self.state_rate * self.control_dt)))      # until the stream is measured
        self.period_ticks = 0
        self.republish_div = 5
        self.watchdog_s = float(watchdog_s)
        self.verify_crc = bool(verify_crc)
        self.missed_frames = 0
        self.rx_gaps = 0
        self._started = False
        self.callback_error: str | None = None
        self._err_calls = 0
        self.max_rx_gap = 0.0
        self.events: list[str] = []
        self._state_tick = 0          # LowState.tick of the newest sample (robot clock, ms)
        self._tick_step = 0           # tick increment per sample, learnt while measuring the rate
        self.lost_samples = 0
        self._packet_tick = 0         # ... of the sample that closed the packet the control loop is working on
        self._packet_rx = 0.0         # when that sample arrived (wall clock)
        self._newest = None           # the newest LowState sample as received (bytes)
        self._state_type = None       # the SDK's LowState_ (decoding, self-test)
        self._msc = None              # the robot's motion switcher client (domain 0)
        self._msg = None
        self._pub = None              # created in start(); until then nothing can be published
        self._sub = None
        self._factory_ready = False
        self._halted = False          # set by stop(): nothing but damping leaves until the next write()
        self._tick_seconds = 0.0      # seconds per LowState.tick unit (0 = unknown: use arrival times)
        self._tick0 = None
        self.write_failures = 0
        self._write_fail_run = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Connect (first call) or prepare the next trial of a session on the same connection.  Every time: the motion
        mode (on the robot) and that nobody else publishes rt/lowcmd.  Raises CommsError, having sent nothing, when
        the link is not what the control loop needs."""
        with self.pub_lock:
            self._cleared = False                  # nothing leaves until this start() has checked everything again
            self._armed = False
        if self._started:
            self.delay.clear()
            self.estop = None
            self.callback_error = None
            self.missed_frames = self.rx_gaps = self.lost_samples = self.late_samples = 0
            self.max_rx_gap = 0.0
            self.events = []
            self.write_failures = self._write_fail_run = 0
            if time.monotonic() - self._last_rx > 0.5:
                raise CommsError("LowState stream stopped (cable? robot switched off?)")
            self._release_motion_mode(release=self.release_mode)
            with self.pub_lock:                    # taken here: a restart during the checks below is a new one
                restarted, self._restarted = self._restarted, False
            if restarted:                          # the robot was switched off and on: look at it afresh
                try:
                    self._check_stream()
                except BaseException:
                    with self.pub_lock:
                        self._restarted = True     # still to be checked by the next start()
                    raise
            self._check_no_other_commander()
            self._allow_commands()
            return
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        self._state_type = LowState_
        # Every DDS entity is created once: start() may be called again after it failed half-way (a session retries).
        if not self._factory_ready:
            if self.iface:
                ChannelFactoryInitialize(self.domain, self.iface)
            else:
                ChannelFactoryInitialize(self.domain)
            self._factory_ready = True
        if self._lowcmd_sub is None and self.lowcmd_check_s > 0:   # early: it must have discovered the others
            lowcmd_sub = ChannelSubscriber(TOPIC_CMD, raw_topic_type(LowCmd_))
            lowcmd_sub.Init(self._on_lowcmd, 10)
            self._lowcmd_sub = lowcmd_sub
        self._release_motion_mode(release=self.release_mode)
        if self._pub is None:
            self._msg = unitree_hg_msg_dds__LowCmd_()
            self._scratch = unitree_hg_msg_dds__LowCmd_()
            pub = ChannelPublisher(TOPIC_CMD, LowCmd_)
            pub.Init()
            self._pub = pub
        if self._sub is None:
            sub = ChannelSubscriber(TOPIC_STATE, raw_topic_type(LowState_))
            sub.Init(self._on_state, 10)
            self._sub = sub
        self.estop = None
        self.callback_error = None
        self._check_stream()
        if self.verify_crc:
            self._self_test_crc()
        self._check_no_other_commander()
        self._started = True
        self._allow_commands()

    def _allow_commands(self) -> None:
        """The end of a successful start(): commands may leave, unless the robot restarted while it was checked.  The
        stream starts afresh here, so that the first packet holds only samples taken after the checks."""
        self._fresh_stream()
        with self.pub_lock:
            if self._restarted:
                raise CommsError(self._block_reason or "the robot restarted while start() was checking it")
            self._block_reason = None
            self._cleared = True

    def _on_lowcmd(self, sample) -> None:
        """rt/lowcmd seen by this process (its own commands included; they are not sent while start() listens)."""
        if not self._listening:
            return
        data = sample.data
        try:
            kp = max(_KP.unpack_from(data, at)[0] for at in LOWCMD_KP_AT[:self.spec.nj])
        except struct.error:                       # another message layout: still somebody commanding
            kp = None
        self._lowcmd_seen.append(kp)

    def _check_no_other_commander(self) -> None:
        """Listen on rt/lowcmd while this process sends nothing; refuse when another program commands the robot."""
        if self.lowcmd_check_s <= 0 or self._lowcmd_sub is None:
            return
        time.sleep(0.05)                           # what this process sent before start() is delivered by now
        self._lowcmd_seen = []
        self._listening = True
        time.sleep(self.lowcmd_check_s)
        self._listening = False
        seen = list(self._lowcmd_seen)
        if seen:
            active = sum(1 for kp in seen if kp is None or kp > 0.0)
            raise CommsError(f"another program is publishing {TOPIC_CMD} ({len(seen)} messages in "
                             f"{self.lowcmd_check_s:.1f} s, {active} with non-zero gains): the robot's built-in "
                             "controller (debug mode L2+R2 not entered?) or a second retone-deploy left running. Two "
                             "command sources fight: nothing was sent. Stop the other one and start again")

    def _check_stream(self) -> None:
        """First valid sample, the raw layout against the SDK (decode "raw"), rate and clock of the stream."""
        self._wait_first_sample()
        if self.decode == "raw":
            self._self_test_layout()
        self._measure_rate()

    def _wait_first_sample(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self.mode_machine is None:
            if self.callback_error:
                raise CommsError(f"{TOPIC_STATE} arrives but cannot be read: {self.callback_error}. Nothing was sent. "
                                 "`retone-deploy check --robot g1` shows the details; to decode every sample with the SDK "
                                 "run again with --robot-option decode=sdk")
            if time.monotonic() > deadline:
                raise CommsError(f"no {TOPIC_STATE} within {timeout:.0f} s (interface {self.iface!r}, domain {self.domain}): "
                                 "check the cable, the interface name and the laptop's address (192.168.123.x)")
            time.sleep(0.01)

    def _release_motion_mode(self, release: bool = True) -> None:
        """Official examples: no built-in motion service may be active during low-level control (two sources on
        rt/lowcmd fight).  release=True asks the robot to release it; release=False (--no-release-mode, the operator
        has put the robot in debug mode with L2+R2) only verifies, and tolerates a switcher that does not answer.
        Runs on every start(): a robot that was switched off and on between trials boots into its built-in mode."""
        if self.domain != 0:
            return                                   # the fake robot has no motion switcher
        if self._msc is None:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            msc = MotionSwitcherClient()
            msc.SetTimeout(5.0)
            msc.Init()
            self._msc = msc
        msc = self._msc
        for attempt in range(11):
            status, result = msc.CheckMode()
            if status != 0 or result is None:
                if not release:
                    print(f"   !! the motion switcher did not answer (code {status}); continuing because of "
                          "--no-release-mode. Be sure the robot IS in debug mode (L2+R2).", flush=True)
                    return
                # No answer is NOT "nothing is running": the built-in controller may still be commanding the motors.
                raise CommsError(f"the robot's motion switcher did not answer (code {status}). Check the cable and the "
                                 "interface; or put the robot in debug mode by hand (L2+R2 on the remote) and run "
                                 "again with --no-release-mode")
            name = result.get("name")
            if not name:
                if not self._started:
                    print("   no built-in motion mode is active (debug mode): low-level control is ours", flush=True)
                return
            if not release:
                raise CommsError(f"the built-in motion mode {name!r} is active. Put the robot in debug mode "
                                 "(L2+R2 on the remote, robot on the hoist) or drop --no-release-mode")
            if attempt == 10:
                break
            print(f"   releasing motion mode {name!r}", flush=True)
            msc.ReleaseMode()
            time.sleep(1.0)
        raise CommsError("could not release the built-in motion mode; put the robot in debug mode (L2+R2) and retry")

    def _measure_rate(self, seconds: float = 1.0) -> None:
        c0, t0, k0 = self._count, time.monotonic(), self._state_tick
        time.sleep(seconds)
        rate = (self._count - c0) / (time.monotonic() - t0)
        if self._count > c0:
            self._tick_step = max(1, int(round((self._state_tick - k0) / (self._count - c0))))
            per_sample = (self._state_tick - k0) / (self._count - c0)        # tick units per sample
            # LowState.tick counts milliseconds on the G1 (robots/g1/check.py reports it).  When that holds, control
            # periods and sample times come from the robot clock, not from when the laptop happened to run the callback.
            self._tick_seconds = 1e-3 if abs(per_sample * rate / 1000.0 - 1.0) < 0.1 else 0.0
        lo, hi = (400.0, 1200.0) if self.domain == 0 else (60.0, 1200.0)    # real G1 streams at ~500 or ~1000 Hz; fake
        if not lo < rate < hi:                                               # robot on a busy computer may be slower
            raise CommsError(f"LowState rate {rate:.0f} Hz is outside the expected range ({lo:.0f}-{hi:.0f} Hz)")
        self.state_rate = rate
        self.frame_div = max(1, int(round(rate * self.control_dt)))
        self.period_ticks = int(round(self.control_dt / self._tick_seconds)) if self._tick_seconds else 0
        self.republish_div = max(1, int(round(rate / self.republish_hz)))
        framing = (f"control period = {self.period_ticks} ms of the robot clock (about {rate * self.control_dt:.1f} samples)"
                   if self.period_ticks else
                   f"tick is not in ms: control period = {self.frame_div} samples ({1e3 * self.frame_div / rate:.2f} ms)")
        print(f"   LowState {rate:.0f} Hz ({self.decode} decoding); {framing}; command re-published every "
              f"{self.republish_div} samples", flush=True)
        self._fresh_stream()

    def _fresh_stream(self) -> None:
        """Forget everything collected so far: the next packet starts with the next sample."""
        with self.cond:
            self._clock = PeriodClock(self.period_ticks, self.frame_div)
            self._period = []
            self._close_tick = None
            self._handover = None
            self.missed_frames = 0
            self.lost_samples = 0
        self.agg.restart()

    def _self_test_layout(self) -> None:
        """The byte layout the raw decoder reads against the SDK's own decoding of three live samples."""
        for _ in range(3):
            data = self._newest
            why = layout_mismatch(data, self._state_type.deserialize(data))
            if why is not None:
                raise CommsError(f"LowState: {why}. Nothing was sent. Run again with --robot-option decode=sdk "
                                 "(the SDK decodes every sample)")
            time.sleep(0.05)

    def _self_test_crc(self) -> None:
        m = self._scratch
        nj = self.spec.nj
        self._fill(Command(np.linspace(-1, 1, nj), np.linspace(10, 99, nj), np.linspace(1, 6, nj), np.linspace(-3, 3, nj)), m)
        fast = int(fastcrc.lowcmd_crc(m))
        try:
            from unitree_sdk2py.utils.crc import CRC
            sdk = int(CRC().Crc(m))
        except Exception as exc:               # e.g. the SDK's native CRC library is missing on this platform
            packed = fastcrc.pack_hg_lowcmd(m.mode_pr, m.mode_machine,
                                            [(c.mode, c.q, c.dq, c.tau, c.kp, c.kd, c.reserve) for c in m.motor_cmd], m.reserve)
            sdk = int(fastcrc.reference_crc(packed))
            print(f"   SDK CRC unavailable ({type(exc).__name__}); checked against the bit-serial reference instead", flush=True)
        if sdk != fast:
            raise CommsError(f"fast CRC {fast:#x} differs from the SDK CRC {sdk:#x}")

    def stop(self, damping: bool = True) -> None:
        """End of a trial.  From here on only damping leaves this process until the next write(): a command still
        waiting in the latency queue must never follow the damping command.  Safe at any time and any number of
        times (after a failed start(), from an exit hook); never raises.  Sends nothing when nothing may be sent
        (before start() succeeded, after a robot restart)."""
        with self.pub_lock:
            self._halted = True
            self._armed = False
            self.delay.clear()
            blocked = self._block_reason
        if not damping:
            return
        if blocked is not None:
            self.events.append(f"stop(): no damping sent: {blocked}")
            return
        for _ in range(5):
            try:
                self._publish(self._damping, safe=True)
            except Exception as exc:                 # e.g. DDS already torn down at interpreter exit
                self.events.append(f"stop(): the damping command could not be sent ({exc!r})")
                return
            time.sleep(0.004)

    def set_accel_bias(self, bias_body: np.ndarray) -> None:
        self.agg.acc_bias = self.agg.acc_bias + np.asarray(bias_body, dtype=np.float64)

    def describe(self) -> dict:
        return {"kind": "dds", "iface": self.iface, "domain": self.domain, "real": self.real, "decode": self.decode,
                "state_hz": self.state_rate, "tick_ms": bool(self._tick_seconds),
                "period": f"{self.period_ticks} ms of the robot clock" if self.period_ticks else f"{self.frame_div} samples",
                "republish_hz": self.republish_hz, "mode_machine": self.mode_machine, "release_mode": self.release_mode,
                "watchdog_s": self.watchdog_s, "lowcmd_check_s": self.lowcmd_check_s, "late_samples": self.late_samples}

    # ------------------------------------------------------------------ DDS thread
    def _on_state(self, sample) -> None:
        try:
            self._handle_state(sample)
        except Exception as exc:                  # never let the DDS thread die silently: fall back to damping
            self.callback_error = repr(exc)
            self._err_calls += 1
            try:
                if self.estop is None:
                    self._trip("dds_callback_error")
                elif self._err_calls % 5 == 0:    # keep sending damping even if every callback fails
                    self._publish(self._damping, safe=True)
            except Exception:
                self.estop = self.estop or "dds_callback_error"

    def _read_sample(self, data: bytes):
        """(tick, key mask, mode_machine, what the period keeps) of one received sample."""
        if self.decode == "raw":
            if len(data) != LOWSTATE_SIZE or data[:4] != CDR_LITTLE_ENDIAN:
                raise CommsError(f"unexpected LowState sample: {len(data)} bytes with encapsulation header "
                                 f"{bytes(data[:4]).hex()}; the raw decoder reads {LOWSTATE_SIZE} bytes with header "
                                 f"{CDR_LITTLE_ENDIAN.hex()} (XCDR1, little-endian)")
            return _TICK.unpack_from(data, TICK_AT)[0], data[KEYS_AT] | (data[KEYS_AT + 1] << 8), data[MODE_MACHINE_AT], data
        msg = self._state_type.deserialize(data)
        return int(msg.tick), key_mask(msg.wireless_remote), int(msg.mode_machine), msg

    def _handle_state(self, sample) -> None:
        now = time.monotonic()
        data = sample.data
        tick, keys, mode_machine, kept = self._read_sample(data)
        self._newest = data
        late = False
        if self._state_tick and tick < self._state_tick and not (
                self._state_tick > 0xFFFFFFFF - TICK_WRAP_MARGIN and tick < TICK_WRAP_MARGIN):
            back_s = (self._state_tick - tick) * (self._tick_seconds or 1.0 / (max(self._tick_step, 1) * self.state_rate))
            silent_s = now - self._last_rx if self._last_rx else 0.0
            if self._started and (back_s > RESTART_BACK_S or silent_s > RESTART_GAP_S):
                self._robot_restarted(back_s, silent_s)
            elif self._started:                    # a late (reordered) sample: count it, keep it out of the period
                late = True
                self.late_samples += 1
                if self.late_samples == 1:
                    self.events.append(f"LowState sample {1e3 * back_s:.0f} ms older than the newest one ignored "
                                       "(reordered delivery; counted in late_samples)")
        if self.mode_machine is None:
            self.mode_machine = int(mode_machine)
        if self._last_rx and now - self._last_rx > 0.02:
            self.rx_gaps += 1
            self.max_rx_gap = max(self.max_rx_gap, now - self._last_rx)
            if now - self._last_rx > 0.05:
                self.events.append(f"LowState gap {1e3 * (now - self._last_rx):.0f} ms (last command "
                                   f"{self._since_write(now)})")
        self._last_rx = now
        if not late:
            if self._state_tick and self._tick_step:
                step = tick - self._state_tick
                if step > self._tick_step:                   # robot clock advanced by more than one sample period:
                    self.lost_samples += int(round(step / self._tick_step)) - 1  # LowState samples never reached us
            self._state_tick = tick
        self._count += 1
        if self.estop is None and keys & STOP_KEYS:
            self._trip("remote")
        if self.estop is None and self._armed and now - self._last_write > self.watchdog_s:
            self._trip("control_loop_watchdog")
        clock = self._clock
        if clock is not None and not late:
            self._period.append((now, tick, kept))
            if clock.closes(tick):
                # Close the control period HERE, in the thread that receives the samples, so that a packet always
                # holds exactly the samples up to its tick.  If the control loop has not taken the previous period
                # yet (it is late by a whole period) the two are merged and the miss is counted; a backlog is kept
                # to MAX_UNREAD_PERIODS periods, and then starts after the newest sample it drops.
                with self.cond:
                    samples, begin = self._period, self._close_tick
                    if self._handover is not None:
                        self.missed_frames += 1
                        samples, begin = self._handover[0] + samples, self._handover[3]
                        keep = MAX_UNREAD_PERIODS * self.frame_div
                        if len(samples) > keep:
                            begin = samples[-keep - 1][1]
                            samples = samples[-keep:]
                    self._handover = (samples, tick, now, begin)
                    self._period = []
                    self._close_tick = tick
                    self.cond.notify_all()
        with self.pub_lock:                      # taking a due command and sending it is one step (see write())
            if self.estop is None and not self._halted:
                due = self.delay.due(now)
                if due is not None:
                    self._send(due)
                elif self._active is not None and self._count % self.republish_div == 0:
                    self._send(None)              # re-send whatever is the active command NOW
            elif self._count % self.republish_div == 0:
                self._send(self._damping, safe=True)

    def _robot_restarted(self, back_s: float, silent_s: float) -> None:
        """The robot was switched off and on: it may be under its built-in controller now.  Nothing is sent until a
        start() has checked it again, and the control loop is told (read_frame / write raise CommsError)."""
        reason = (f"the robot restarted (its clock went back {back_s:.1f} s"
                  + (f" after {silent_s:.1f} s without LowState" if silent_s > RESTART_GAP_S else "")
                  + "): nothing is sent to it, not even damping, until a new start() has checked it. Use the robot's "
                  "own stop if it moves")
        with self.pub_lock:
            first = self._block_reason is None
            self._cleared, self._restarted, self._block_reason = False, True, reason
            self.delay.clear()
        if first:
            self.events.append(reason)

    def _since_write(self, now: float) -> str:
        return f"{1e3 * (now - self._last_write):.0f} ms ago" if self._last_write else "none sent yet"

    def _trip(self, reason: str) -> None:
        with self.pub_lock:
            self.estop = reason
            self.events.append(f"e-stop: {reason} (last command {self._since_write(time.monotonic())}, "
                               f"last LowState {1e3 * (time.monotonic() - self._last_rx):.0f} ms ago)")
            self.delay.clear()
            self._send(self._damping, safe=True)

    # ------------------------------------------------------------------ control-loop side
    def read_frame(self, timeout: float = 0.2) -> FramePacket:
        """The next control period's packet.  remote.stop is set when the operator pressed B / Select (also between
        two packets); a trip of the back-end itself is in `estop`, and from then on only damping leaves."""
        with self.cond:
            if not self.cond.wait_for(lambda: self._handover is not None, timeout=timeout):
                if self.callback_error:
                    raise CommsError(f"the LowState handler keeps failing: {self.callback_error}")
                raise CommsError("LowState stream stopped (cable? robot switched off?)")
            (samples, tick, t_rx, begin), self._handover = self._handover, None
        if self._block_reason is not None:
            raise CommsError(self._block_reason)
        pkt = self._packet(samples, tick, begin)
        self._packet_tick, self._packet_rx = tick, t_rx
        pkt.age_s = time.monotonic() - t_rx
        if self.estop == "remote":
            pkt.remote.stop = True
        return pkt

    def _packet(self, samples: list, tick: int, begin) -> FramePacket:
        """One packet from the samples of a control period (several periods if the control loop missed one).
        begin: robot-clock tick at which the time these samples cover starts (None: unknown)."""
        nj = self.spec.nj
        if self.decode == "raw":
            states = np.frombuffer(b"".join([data for _, _, data in samples]), dtype=LOWSTATE)
        else:
            states = states_from_messages([msg for _, _, msg in samples], nj)
        motors = states["motor_state"][:, :nj]
        last = motors[-1]
        if self._tick_seconds:
            ticks = np.fromiter((k for _, k, _ in samples), dtype=np.int64, count=len(samples))
            if self._tick0 is None or tick < self._tick0:
                self._tick0 = int(ticks[0])
            t = (ticks - self._tick0) * self._tick_seconds
            # Robot-clock time this packet covers.  Unknown for the first packet after a (re)start: its samples then
            # count with the nominal sample period.
            span = None if begin is None or tick <= begin else (tick - begin) * self._tick_seconds
        else:
            t, span = [rx for rx, _, _ in samples], None
        self.agg.push_block(t, last["q"], last["dq"], states["quaternion"], states["gyroscope"], states["accelerometer"],
                            motors["tau_est"], decode_remote(states["wireless_remote"][-1].tobytes()),
                            float(last["temperature"].max()), int(np.bitwise_or.reduce(last["motorstate"])),
                            nominal_dt=1.0 / self.state_rate, span=span)
        pkt = self.agg.pop()
        pkt.tick = tick
        return pkt

    def write(self, cmd: Command, delay_s: float = 0.0, not_before_s: float = 0.0) -> None:
        now = time.monotonic()
        with self.pub_lock:                      # the DDS thread cannot send a queued command between our steps
            if self._block_reason is not None:
                raise CommsError(self._block_reason)
            if not self._cleared or self.estop is not None:
                return                           # nothing may leave; the watchdog is not fed either
            self._last_write = now
            self._armed = True
            self._halted = False
            cmd = cmd.copy()
            cmd.tick = self._packet_tick         # which sensor packet this command answers (rehearsal diagnostics)
            release = max(now, self._packet_rx + float(not_before_s)) + float(delay_s)
            if release > now:
                self.delay.push(release, cmd)
            else:
                self.delay.clear()               # an immediate command supersedes anything still waiting
                self._send(cmd)

    def _fill(self, cmd: Command, m=None) -> None:
        m = self._msg if m is None else m
        m.mode_pr = MODE_PR
        m.mode_machine = int(self.mode_machine or 0)
        mc = m.motor_cmd
        for i in range(self.spec.nj):
            mc[i].mode = 1
            mc[i].q = float(cmd.q[i])
            mc[i].dq = 0.0
            mc[i].kp = float(cmd.kp[i])
            mc[i].kd = float(cmd.kd[i])
            mc[i].tau = float(cmd.tau[i])

    def _publish(self, cmd: Command | None, safe: bool = False) -> None:
        with self.pub_lock:
            self._send(cmd, safe)

    def _send(self, cmd: Command | None, safe: bool = False) -> None:
        """Send `cmd` and make it the active command, or (cmd None) re-send the active one; pub_lock is held.  Once
        the e-stop has tripped or the trial was stopped only `safe` (damping) commands pass, and nothing at all
        passes while start() has not cleared the link or before the robot's mode_machine is known."""
        if self._pub is None or not self._cleared or self.mode_machine is None:
            return
        if not safe and (self.estop is not None or self._halted):
            return
        if cmd is None:
            cmd = self._active
            if cmd is None:
                return
        else:
            self._active = cmd
        if cmd is not self._wire:                # a re-publication sends the message as it stands
            self._fill(cmd)
            if self.domain != 0:                 # fake robot only: echo the packet tick so that it can measure the
                self._msg.reserve[0] = int(getattr(cmd, "tick", 0)) & 0xFFFFFFFF      # true sensor-to-driver latency
            self._msg.crc = fastcrc.lowcmd_crc(self._msg)
            self._wire = cmd
        if self._pub.Write(self._msg) is False:          # the SDK returns False when DDS refuses the sample
            self.write_failures += 1
            self._write_fail_run += 1
            if self._write_fail_run == 5 and self.estop is None:
                self.estop = "dds_write_failed"
                self.events.append("e-stop: 5 consecutive LowCmd writes failed")
        else:
            self._write_fail_run = 0
