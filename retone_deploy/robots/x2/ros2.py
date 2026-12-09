"""AgiBot X2 Ultra "-N" back-end over ROS 2 (Humble): the real robot, or the fake robot of fake.py.

`X2Ros2` implements the `Robot` protocol for the control loop and contains no ROS code at all.  It starts
the bridge (bridge.py) as a child process in a session of its own (Ctrl-C or a hang-up of the operator's terminal
reaches this process, which stops and closes in order; if it dies instead, the bridge sees the socket close) and
exchanges fixed-size binary messages with it over a Unix socket pair; all topic traffic, the 500 Hz command hold, the release times of `write(cmd, delay_s,
not_before_s)`, the watchdog and the operator's stop buttons live in the bridge (see its docstring for
what it guarantees by itself).  Per control period this class costs one small send and one receive of
about 1 kB for `read_frame()` and one send of about 1 kB for `write()`.

Layers that stop the robot, each independent of the ones before it:
  1. the control loop itself (runner / safety.py): stop() -> the stop command, and nothing else until the
     next write();
  2. the bridge: control-loop watchdog (150 ms without write), STOP on a gamepad (/joy on this PC, or the
     robot's own gamepad), loss of a state stream, a change of the robot's system state, an implausible command,
     the guard quitting or no longer heard, death of the control process;
  3. the guard (guard.py, its own process, started first): the bridge's heartbeat stops without the bridge having
     confirmed that it released the robot => the guard publishes the stop command at 500 Hz; also on a key in
     its terminal;
  4. NOT covered by any software here: this PC freezing as a whole, or the Ethernet cable coming out.  The
     HAL keeps the last command for ever ("发送端停止下发命令后，机器人不会自动清零或进入安全状态"), so the robot
     keeps tracking the last joint targets with the last gains.  Only the robot's own emergency stop (the
     wireless e-stop remote, which cuts the joint power) and the hoist help then: the operator holds the
     e-stop remote during every trial and the robot stays under the hoist.

The stop command is the native one: stiffness 0, per-joint damping `spec.damping_kd` (hal.STOP_KD_JOINTS),
position / velocity / effort 0.

Sensor mapping into `FramePacket`: `quat` (w, x, y, z) body-to-world of the pelvis and `gyro` / `acc_body` in
the pelvis frame, from /aima/hal/imu/torso/state (which is the pelvis IMU) through `imu_rotation`
(R_body_sensor, default identity: the topic claims frame "base_link"; `check --tilt` verifies it on the
robot); `dv_world` and the period-mean `tau` exactly as the G1 back-end computes them (FrameAggregator, lever
arm `spec.imu_pos`); `t` / `tick` from the leg state's meas_stamp when the robot fills it, else its header
stamp, else the arrival time (describe() says which).

    robot = X2Ros2(real=True)        # the fake robot: real=False (each refuses the other peer)
    robot.start()                    # raises CommsError with the list of what is wrong; publishes nothing before
    pkt = robot.read_frame(); robot.write(cmd, delay_s, not_before_s); ...; robot.stop(); robot.close()
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import weakref
from pathlib import Path

import numpy as np

from retone_deploy.robots.base import Command, CommsError, FramePacket, Remote, RobotSpec
from retone_deploy.robots.x2 import bridge as wirefmt
from retone_deploy.robots.x2 import hal

ROS_HINT = ("the bridge needs ROS 2 Humble and the aimdk_msgs package in the environment of this program: "
            "`source /opt/ros/humble/setup.bash` and `source <ros2_ws>/install/local_setup.bash` (scripts/setup_x2_ros2.sh "
            "builds the message package and prints both lines), with the same Python minor version as the ROS installation")


class X2Ros2:
    lockstep = False

    def __init__(self, spec: RobotSpec | None = None, *, real: bool = True, control_dt: float = 0.02, imu_rotation=None,
                 watchdog_s: float = 0.15, require_guard: bool = True, require_joy: bool = False, rc_shim: bool = True,
                 rc_go: bool = False, reliable_commands: bool = False, quiet_publishers=(), override=(),
                 torque_scale: np.ndarray | None = None, check_s: float = 1.5, stream_timeout_s: float = 0.1,
                 sample_clock: str = "auto", python: str | None = None):
        """real               True: the robot.  False: the fake robot (the bridge insists on its marker topic).
        imu_rotation       R_body_sensor of the pelvis IMU: None / "identity", a name of hal.IMU_ROTATIONS or a 3x3 matrix.
        watchdog_s         the bridge stops the robot when write() is silent for this long after the first write.
        require_guard      start() fails unless the guard process is alive (the default; False only for bench tests).
        require_joy        start() fails unless a gamepad is heard on /joy.
        rc_shim            answer the robot's own gamepad (SetMcAction damping / zero torque => stop), as the vendor's
                           mc-rl deployment does; rc_go: its "stand" combos (L2+X, R2+X) also count as GO.
        reliable_commands  publish commands RELIABLE instead of BEST_EFFORT (see wire.command_qos).
        quiet_publishers   names of vendor nodes that hold a publisher on a command topic but never send (found by `check`
                           on the robot); start() then still requires that no command arrives from anybody.  Once
                           running, the bridge no longer watches them: use only for a node known to be idle.
        override           kinds of start-up problems accepted as warnings (check.OVERRIDABLE: "rate", "gap", "range",
                           "imu"); for bring-up tools only, never for a policy run.
        torque_scale       per-joint factor on the reported effort (robot order), None = 1.
        check_s            how long start() listens before it judges the streams.
        sample_clock       "auto" (meas_stamp, else header stamp, else arrival), or force "meas_stamp" / "stamp" / "receive".
        python             interpreter of the bridge (default: this one)."""
        from retone_deploy.robots.x2.check import OVERRIDABLE
        self.spec = hal.resolve_spec(spec)
        bad = [k for k in override if k not in OVERRIDABLE]
        if bad:
            raise ValueError(f"override {bad}: only {OVERRIDABLE} can be overridden")
        self.real = bool(real)
        self.control_dt = float(control_dt)
        self.imu_rotation = hal.imu_rotation_matrix(imu_rotation)
        if sample_clock not in ("auto", "meas_stamp", "stamp", "receive"):
            raise ValueError(f"sample_clock {sample_clock!r}")
        self._config = {
            "real": self.real, "control_dt": self.control_dt, "imu_rotation": self.imu_rotation.ravel().tolist(),
            "imu_pos": [float(x) for x in self.spec.imu_pos], "damping_kd": [float(x) for x in self.spec.damping().kd],
            "watchdog_s": float(watchdog_s), "require_guard": bool(require_guard), "require_joy": bool(require_joy),
            "rc_shim": bool(rc_shim), "rc_go": bool(rc_go), "reliable_commands": bool(reliable_commands),
            "quiet_publishers": [str(n) for n in quiet_publishers], "override": [str(k) for k in override],
            "torque_scale": None if torque_scale is None else [float(x) for x in np.asarray(torque_scale).ravel()],
            "check_s": float(check_s), "stream_timeout_s": float(stream_timeout_s), "sample_clock": sample_clock,
            "echo_tick": not self.real,           # only the fake robot is told which sensor packet a command answers
        }
        self._python = python or sys.executable
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._cmd = np.zeros(4 * self.spec.nj)               # q, kp, kd, tau of the command being sent
        self._tau_cap = hal.TAU_LIMIT.copy()
        self._tick = 0
        self._info: dict = {}
        self.estop: str | None = None
        self.events: list[str] = []
        self.missed_frames = self.rx_gaps = self.lost_samples = 0
        self.max_rx_gap = 0.0
        self._finalizer = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Connect (first call) or begin the next trial on the same connection.  The bridge examines the robot's
        streams read-only first; whatever is not as low-level control needs comes back as one CommsError."""
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()
        self._drain()
        self.estop = None
        self.events = []
        self.missed_frames = self.rx_gaps = self.lost_samples = 0
        self.max_rx_gap = 0.0
        self._tau_cap = hal.TAU_LIMIT.copy()
        self._send(bytes([wirefmt.K_START]))
        kind, payload = self._wait((wirefmt.K_READY, wirefmt.K_FAIL), self._config["check_s"] + 15.0, "the start-up examination")
        if kind == wirefmt.K_FAIL:
            raise CommsError("the X2 link is not ready for low-level control:\n" + payload.decode(errors="replace"))
        self._info = json.loads(payload.decode())
        for w in self._info.get("warnings", ()):
            print(f"   !! {w}", flush=True)

    def _spawn(self) -> None:
        self._drop()
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        env = dict(os.environ)
        root = str(Path(__file__).resolve().parents[3])                 # so that `-m retone_deploy...` resolves in the child
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            self._proc = subprocess.Popen([self._python, "-u", "-m", "retone_deploy.robots.x2.bridge", "--fd", str(theirs.fileno())],
                                          pass_fds=(theirs.fileno(),), stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        finally:
            theirs.close()
        self._sock = ours
        # runs when this object is collected and at interpreter exit: the bridge is never left behind commanding
        self._finalizer = weakref.finalize(self, X2Ros2._shutdown, self._proc, self._sock)
        self._send(bytes([wirefmt.K_CONFIG]) + json.dumps(self._config).encode())
        kind, payload = self._wait((wirefmt.K_HELLO, wirefmt.K_FAIL), 30.0, "the bridge to come up")
        if kind == wirefmt.K_FAIL:
            text = payload.decode(errors="replace")
            self._drop()
            raise CommsError(f"{text}\n- {ROS_HINT}" if "ModuleNotFoundError" in text or "ImportError" in text else text)

    @staticmethod
    def _shutdown(proc: subprocess.Popen, sock: socket.socket) -> None:
        """Ask the bridge to leave (it publishes the stop command for 0.6 s first), wait for it."""
        if proc.poll() is None:
            try:
                sock.send(bytes([wirefmt.K_CLOSE]))
            except OSError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()                  # SIGTERM: the bridge still sends the stop command before it leaves
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()                   # a stuck bridge: the guard takes over when the heartbeat ends
        try:
            sock.close()
        except OSError:
            pass

    def _drop(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self._proc = self._sock = None

    def close(self) -> None:
        """End of the session: the bridge publishes the stop command for 0.6 s (when it ever commanded) and exits."""
        self._drop()

    def stop(self, damping: bool = True) -> None:
        """End of a trial.  When this returns, the bridge has dropped every command that was still waiting for its
        release time and only the stop command leaves it until the next write() (damping=False: nothing leaves;
        the drives then keep the last command they received - on this robot there is no time-out)."""
        if self._sock is None or self._proc is None or self._proc.poll() is not None:
            return
        try:
            self._tau_cap = hal.TAU_LIMIT.copy()
            self._send(bytes([wirefmt.K_STOP, 1 if damping else 0]))
            self._wait((wirefmt.K_ACK,), 0.5, "the bridge to acknowledge stop()")
        except CommsError as exc:
            self.events.append(f"stop() was not acknowledged: {exc}")

    def set_accel_bias(self, bias_body: np.ndarray) -> None:
        self._send(bytes([wirefmt.K_BIAS]) + bytes(7) + np.asarray(bias_body, dtype="<f8").reshape(3).tobytes())

    def set_torque_limit_scale(self, scale: np.ndarray | None) -> None:
        """Send per-joint 500 Hz torque ceiling (scale * hal.TAU_LIMIT) to the bridge when it changes."""
        cap = hal.TAU_LIMIT.copy() if scale is None else np.clip(
            hal.TAU_LIMIT * np.asarray(scale, dtype=np.float64), 0.05, hal.TAU_LIMIT
        )
        if np.allclose(cap, self._tau_cap, rtol=0.0, atol=1e-6):
            return
        self._tau_cap = cap
        self._send(bytes([wirefmt.K_TAU_CAP]) + bytes(7) + cap.astype("<f8").tobytes())

    def describe(self) -> dict:
        return {"kind": "ros2", "robot": self.spec.name, "real": self.real, "control_dt": self.control_dt,
                "imu_rotation": hal.rotation_name(self.imu_rotation), "watchdog_s": self._config["watchdog_s"],
                "command_qos": "reliable" if self._config["reliable_commands"] else "best_effort",
                "override": self._config["override"],
                "republish_hz": 1.0 / wirefmt.REPUBLISH_S, **self._info}

    # ------------------------------------------------------------------ socket
    def _send(self, data: bytes) -> None:
        if self._sock is None:
            raise CommsError("the X2 back-end is not started")
        try:
            self._sock.send(data)
        except OSError as exc:
            raise CommsError(f"the bridge process is gone ({exc}); the guard, if running, holds the stop command") from None

    def _drain(self) -> None:
        """Forget what the bridge sent for the previous trial (a late packet, a fault notice); keep its events."""
        self._sock.setblocking(False)
        try:
            while True:
                data = self._sock.recv(65536)
                if not data:
                    return
                if data[0] == wirefmt.K_EVENT:
                    self.events.append(data[1:].decode(errors="replace"))
        except OSError:
            return
        finally:
            self._sock.setblocking(True)

    def _wait(self, kinds: tuple, timeout: float, what: str):
        """Next message of one of `kinds`; events are collected on the way, a fault raises."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CommsError(f"timed out after {timeout:.1f} s waiting for {what}")
            self._sock.settimeout(remaining)
            try:
                data = self._sock.recv(65536)
            except socket.timeout:
                raise CommsError(f"timed out after {timeout:.1f} s waiting for {what}") from None
            except OSError as exc:
                raise CommsError(f"the bridge process is gone ({exc})") from None
            if not data:
                raise CommsError("the bridge process died (its end of the socket closed); the guard, if running, holds the stop command")
            kind = data[0]
            if kind == wirefmt.K_EVENT:
                self.events.append(data[1:].decode(errors="replace"))
            elif kind == wirefmt.K_FAULT and wirefmt.K_FAULT not in kinds:
                raise CommsError(data[1:].decode(errors="replace"))
            elif kind in kinds:
                return kind, data if kind == wirefmt.K_PKT else data[1:]

    # ------------------------------------------------------------------ control loop
    def read_frame(self, timeout: float = 0.2) -> FramePacket:
        self._send(bytes([wirefmt.K_REQ]))
        try:
            _, data = self._wait((wirefmt.K_PKT,), timeout, "a sensor packet")
        except CommsError as exc:
            if "timed out" in str(exc):
                raise CommsError("no sensor packet from the bridge: the robot's state stream stopped (cable? robot switched off?)") from None
            raise
        (_, go, stop, n_samples, tick, t, t_rx, buttons, a0, a1, a2, a3, error, self.missed_frames, self.lost_samples,
         self.rx_gaps, self.max_rx_gap, reason) = wirefmt.PKT_HEAD.unpack_from(data)
        v = np.frombuffer(data, dtype="<f8", offset=wirefmt.PKT_HEAD.size).copy()      # one copy; the fields are views of it
        nj = self.spec.nj
        self._tick = tick
        if reason[0]:
            self.estop = reason.rstrip(b"\x00").decode(errors="replace")
        return FramePacket(t=t, q=v[:nj], dq=v[nj:2 * nj], quat=v[3 * nj:3 * nj + 4], gyro=v[3 * nj + 4:3 * nj + 7],
                           tau=v[2 * nj:3 * nj], dv_world=v[3 * nj + 7:3 * nj + 10], acc_body=v[3 * nj + 10:3 * nj + 13],
                           n_samples=n_samples, remote=Remote(go=go, stop=stop, buttons=buttons, axes=(a0, a1, a2, a3)),
                           temperature=0.0, motor_error=error, age_s=time.monotonic() - t_rx, tick=tick)

    def write(self, cmd: Command, delay_s: float = 0.0, not_before_s: float = 0.0) -> None:
        """Hand a command to the bridge.  It leaves for the drives at
            max(now, arrival of the sample that closed the packet being answered + not_before_s) + delay_s
        and is then repeated at 500 Hz until the next one (or the stop command) replaces it."""
        nj, b = self.spec.nj, self._cmd
        b[:nj], b[nj:2 * nj], b[2 * nj:3 * nj], b[3 * nj:] = cmd.q, cmd.kp, cmd.kd, cmd.tau
        self._send(wirefmt.CMD_HEAD.pack(wirefmt.K_CMD, self._tick, delay_s, not_before_s) + b.tobytes())
