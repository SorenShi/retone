"""One trial: stand-up, policy take-over, the scored motion window, return to stand, damping.

The loop body is the benchmark's control frame with the simulator replaced by a robot back-end:

    packet   = robot.read_frame()                      20 ms of robot state (blocks until the next period)
    reading  = estimator.update(packet)                onboard estimator (shared by tracker and adapter)
    q*       = tracker.act(frame, reading)             frozen policy, official observation construction
    kp,kd,ff = impedance.step(frame, reading + q*)     official table | ReTone
    robot.write(shift.apply(command), delay, timing)   hidden hardware shift, then the motor drivers

Phases on hardware (what the operator does is in brackets; GO / STOP are the robot's buttons, RobotSpec.go_button /
stop_button, or Enter / q + Enter on the keyboard; STOP puts the motors in damping at any time):

  1 RISE          3 s interpolation to the stand pose at the official gains (the official SONIC INIT state);
                  the robot hangs on the hoist
  2 HOLD          pure PD at the stand pose.  It does not balance.                  [lower the robot onto its feet]
                  The policy takes over by itself once the legs carry part of the weight (or on GO)
  3 POLICY STAND  the tracker balances the robot in the neutral STAND POSE at the official gains, no adapter.
                  The robot does not move until told to.                    [slacken the hoist, step back, press GO]
  4 MOVE          1.5 s blend from the stand pose to the first frame of the motion (some motions start in a deep
                  lunge: the robot goes there only now, with the operator out of the way), official gains
  5 TRIAL         fixed timeline: 3 s hold of the first frame, the 12 s scored window, 1 s hold of the last frame.
                  ReTone (when enabled; reset exactly once here) is active for the whole timeline; the hidden shift
                  ramps in during the 3 s hold (or at its fault time)
  6 RETURN        1.5 s smooth blend from the last frame back to the neutral stand pose at the ending heading and
                  position, official gains, shift removed (when return_blend > 0)
  7 END STAND     the policy keeps balancing in the stand pose (or last frame if return_blend = 0), official gains
                                                                          [take up the hoist FIRST, then press GO]
  8 DAMPING       kp = 0, velocity damping only (the robot's stop command)

In phases 3 to 7 the policy commands: every command is written with the tracker's official command timing
(`Tracker.command_latency_s`, see Robot.write) and every position target passes the oscillation guard
(safety.py).  The simulated back-end runs the same phases without waiting for an operator.
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np

from retone_deploy.estimator import HardwareEstimator
from retone_deploy.impedance import Impedance
from retone_deploy.logger import TrialLog
from retone_deploy.mathx import angle_between, qmat, tilt_error, yaw_of
from retone_deploy.reference import DT, TrialReference
from retone_deploy.robots.base import G_W, Command, CommsError
from retone_deploy.safety import Safety
from retone_deploy.shift import ShiftInjector

PHASES = ("stand", "lead", "window", "tail")          # logged as indices; "window" must stay index 2


class Operator:
    """Keyboard (Enter = go, q + Enter = stop) and the robot's own buttons (Remote.go / Remote.stop as its back-end
    maps them: RobotSpec.go_button / stop_button)."""

    def __init__(self, interactive: bool, quiet: bool = False):
        self.interactive = bool(interactive)
        self.quiet = bool(quiet)
        self.lines: queue.Queue = queue.Queue()
        self.marks: list[str] = []
        self._prev_go = False
        self._prev_mark = False
        if self.interactive:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.lines.put(line.strip().lower())

    def poll(self, remote) -> str | None:
        """'go', 'abort' or None.  Mark lines ('m', 'mark', 'load', 'unload', ...) are queued into `self.marks`."""
        out = None
        try:
            while True:
                line = self.lines.get_nowait()
                if line in ("q", "quit", "abort", "s", "stop"):
                    out = "abort"                  # a stop typed together with Enter wins
                elif line in ("m", "mark", "load", "unload") or line.startswith(("m ", "mark ")):
                    self.marks.append(line)
                elif out is None:
                    out = "go"
        except queue.Empty:
            pass
        if out == "abort":
            return out
        if remote is not None:
            if remote.stop:
                return "abort"
            if remote.go and not self._prev_go:
                out = out or "go"
            self._prev_go = remote.go
        return out

    def poll_mark(self, remote, mark_mask: int = 1 << 2) -> str | None:
        """Return a mark tag if the operator typed 'm'/'load'/'unload' or pressed the gamepad mark button (rising edge)."""
        tag = self.marks.pop(0) if self.marks else None
        if remote is not None:
            pressed = bool(getattr(remote, "buttons", 0) & mark_mask)
            if pressed and not self._prev_mark and tag is None:
                tag = "gamepad_mark"
            self._prev_mark = pressed
        return tag

    def flush(self) -> None:
        """Forget key presses made earlier: every 'go' must be given AFTER the phase it confirms has started."""
        try:
            while True:
                self.lines.get_nowait()
        except queue.Empty:
            pass
        self.marks.clear()
        self._prev_go = True                       # a button still held down does not count; it must be pressed again
        self._prev_mark = True

    def ask(self, prompt: str) -> str:
        """Blocking question (only between trials, when the robot is in damping)."""
        self.flush()
        print(prompt, end="", flush=True)
        if not self.interactive:
            return ""
        return self.lines.get()

    def say(self, text: str) -> None:
        if not self.quiet:
            print(text, flush=True)


@dataclass
class RunOptions:
    rise_s: float = 3.0               # stand-up interpolation (official SONIC INIT duration)
    settle_s: float = 1.0             # minimum HOLD before the policy may start
    policy_stand_s: float = 1.0       # minimum policy stand (official gains) before the scored timeline
    auto_go: bool = False             # no operator (simulation / rehearsal against the fake robot)
    auto_go_load: float = 0.35        # hand-over from the PD stand to the policy when the LEGS carry this fraction
                                      # of the weight (from the leg joint torques, see TrialRunner._legs_load)
    end_hold_s: float = 1.0           # minimum policy stand after the trial
    auto_handover: bool = True        # attended runs: the policy also takes over by itself once the feet carry
                                      # auto_go_load of the weight (pure PD does not balance, so the moment matters)
    calibrate_accel: bool = True      # estimate the accelerometer bias while standing still in HOLD
    stop_on_fall: bool = True
    max_start_tilt: float = 0.6       # rad; the stand-up is refused when the robot is not upright (on the hoist)
    print_every: int = 50
    command_latency_s: float | None = None    # None: the tracker's official command timing; a number overrides it
                                              # (regression tests against logs recorded with another timing)
    withdraw_tilt_deg: float | None = None    # optional safety supervisor: withdraw injected shift if tilt > deg
    withdraw_z_m: float | None = None         # optional safety supervisor: withdraw injected shift if |z - z_ref| > m
    withdraw_leg_err_rad: float | None = None # optional safety supervisor: withdraw if 0.5 s mean leg |q - q_ref| > rad


class TrialRunner:
    def __init__(self, robot, tracker, impedance: Impedance, injector: ShiftInjector, reference: TrialReference,
                 safety: Safety, log: TrialLog, options: RunOptions | None = None, operator: Operator | None = None):
        self.robot, self.tracker, self.imp, self.inj = robot, tracker, impedance, injector
        self.ref, self.safety, self.log = reference, safety, log
        self.opt = options or RunOptions()
        self.op = operator or Operator(interactive=False)
        self.spec = tracker.robot
        self.nj = self.spec.nj
        self.sim = bool(getattr(robot, "lockstep", False))
        self.est = HardwareEstimator(tracker.nominal, tracker.adapter_tau_max(), self.spec, tracker.control_dt)
        self.hold = Command(tracker.default_q.copy(), tracker.kp.copy(), tracker.kd.copy(), np.zeros(self.nj))
        self.cmd_latency = float(tracker.command_latency_s if self.opt.command_latency_s is None
                                 else self.opt.command_latency_s)
        self.loop_ms: list[float] = []
        self._started = False               # robot.start() of this trial has passed (its start-up checks included)
        joints = self.spec.joints
        # Diagnostics for the operator; shown only on robots that have these joints / groups.
        self._hips = (tuple(joints.index(f"{side}_hip_pitch_joint") for side in ("left", "right"))
                      if all(f"{side}_hip_pitch_joint" in joints for side in ("left", "right")) else None)
        self._legs = list(self.spec.groups.get("legs", range(self.nj)))
        self._arms = list(self.spec.groups.get("arms", ()))
        self.GO = f"{self.spec.go_button} (or Enter)"
        self.KEYS_STOP = f"{self.spec.stop_button} (or q + Enter) = STOP, motors go limp"

    # ------------------------------------------------------------------ helpers
    def _frame(self):
        """Next sensor packet (shift telemetry applied) and estimator readings."""
        pkt = self.robot.read_frame()
        self._t_pkt = time.perf_counter()              # compute time is counted from the arrival of the packet
        pkt.tau = self.inj.telemetry(pkt.tau)
        return pkt, self.est.update(pkt)

    def _legs_load(self, pkt) -> float:
        """Fraction of the robot's weight carried by the legs, from the leg joint torques alone: on the 12 leg rows of
        the nominal model, statically, J^T w = bias - tau for the two foot wrenches w.  The estimator's own foot force
        balances the whole body, so it also counts whatever the hoist carries and reads about 100 % while the robot
        hangs; this one reads about 0 % there and rises as the robot is set down."""
        nm = self.tracker.nominal
        mj, m = nm.mujoco, nm.model
        if not hasattr(self, "_load_data"):
            self._load_data = mj.MjData(m)
            ids = np.asarray(nm.joint_qvel_ids, dtype=np.int64)
            self._load_ids = ids
            self._load_rows = ids[np.asarray(nm.canon_of_env, dtype=np.int64)[:12]]      # the 12 leg joints (adapter order)
        d, ids, rows = self._load_data, self._load_ids, self._load_rows
        d.qpos[:] = 0.0
        d.qpos[2] = 0.8
        d.qpos[3:7] = pkt.quat
        d.qpos[ids + 1] = self.est.to_env(pkt.q)
        d.qvel[:] = 0.0
        mj.mj_forward(m, d)
        tau = np.zeros(m.nv)
        tau[ids] = self.est.to_env(pkt.tau)
        cols = []
        for fid in self.est.sensing.feet:
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mj.mj_jacBody(m, d, jacp, jacr, int(fid))
            cols.append(np.vstack([jacp, jacr])[:, rows].T)
        A = np.hstack(cols)                                                               # (12, 12)
        w = np.linalg.solve(A.T @ A + 1e-4 * np.eye(12), A.T @ (d.qfrc_bias[rows] - tau[rows]))
        return float(w[2] + w[8]) / float(self.est.sensing.mg)

    def _banner(self, hardware: str, simulated: str) -> str:
        """What a phase prints when it starts: instructions for the operator of a robot, one line for a simulation."""
        return f">> {simulated} (simulated robot: no operator)" if self.sim else hardware

    def _damp(self, reason: str) -> None:
        # The stop command goes out before anything is printed (after a closed terminal printing itself fails), and
        # nothing here may raise: this runs inside the exception handlers of run(), and the trial log must still be
        # saved.  If the link itself is gone, what stops the robot is outside this process (G1: L2+B on the remote;
        # X2: the bridge and the guard process).
        failed = []
        for step in (lambda: self.robot.write(self.spec.damping(), 0.0), lambda: self.robot.stop(damping=True)):
            try:
                step()
            except BaseException as exc:          # also a KeyboardInterrupt: the second step must still run
                failed.append(repr(exc))
        if failed:
            self.log.meta.setdefault("damping_errors", []).extend(failed)
        self._say(f"!! STOPPED: {reason} -> the motors are in damping (limp)."
                  + ("" if self.sim else " Hold the robot / take up the hoist."))
        for text in failed:
            self._say(f"!! could not send the stop command ({text}): use the robot's own stop")

    def _say(self, text: str) -> None:
        try:
            self.op.say(text)
        except OSError:                   # the terminal is gone (SIGHUP); the log keeps the reason
            pass

    def _align(self, reading: dict) -> np.ndarray:
        """Yaw-only alignment of the reference to the robot (official SONIC / ScaleBFM start alignment)."""
        yaw0 = yaw_of(reading["root_quat"])
        origin = np.asarray(reading["root_pos_world"][:2], dtype=np.float64)
        ref = self.ref.aligned(yaw0, origin)
        self.tracker.align(ref, reading)
        self.log.meta["alignment"] = {"yaw": yaw0, "origin_xy": origin.tolist()}
        return ref

    def _prepare(self) -> None:
        """Everything slow happens here, before the robot is driven: reference precomputation and the first
        (lazy-allocation) calls of the tracker and the adapter.  The control loop must never stall: on hardware a
        gap of 150 ms without a command trips the watchdog."""
        t = self.tracker
        n_adapter = len(self.spec.adapter_joints)
        self.tracker.set_reference(self.ref.qpos)
        reading = {"q": np.asarray(t.default_q, dtype=np.float64), "qd": np.zeros(self.nj),
                   "root_quat": np.array([1.0, 0.0, 0.0, 0.0]), "root_angvel_local": np.zeros(3),
                   "root_linvel_world": np.zeros(3), "foot_force": np.full(2, 170.0), "tau_prev": np.zeros(n_adapter),
                   "tau_ext_hat": np.zeros(n_adapter), "root_pos_world": np.asarray(self.ref.qpos[0, :3], dtype=np.float64)}
        self.tracker.align(self.ref.qpos, reading)
        self.tracker.reset(reading)
        for _ in range(3):
            q_target = np.asarray(self.tracker.act(0, reading), dtype=np.float64)
        self.imp.warmup({**reading, "q_target": q_target})

    # ------------------------------------------------------------------ phases
    def _rise(self) -> str | None:
        """Interpolate from the measured posture to the stand pose at the official gains."""
        t = self.tracker
        pkt, _ = self._frame()
        if not self.sim:
            # Nothing has been commanded yet.  The stand-up interpolation is only meant for a robot hanging upright on
            # the hoist: refuse anything else (lying on the floor after the previous trial, tipped over, IMU garbage).
            tilt = float(tilt_error(pkt.quat, [1.0, 0.0, 0.0, 0.0]))
            if not np.isfinite(tilt) or tilt > self.opt.max_start_tilt:
                self.op.say(f"   the robot is tilted {np.degrees(tilt):.0f} deg: lift it upright on the hoist first")
                return "abort:not_upright_on_hoist"
            self.op.say(f">> STANDING UP ({self.opt.rise_s:.0f} s): the joints move to the stand pose while the robot "
                        f"hangs on the hoist. Keep clear. {self.KEYS_STOP}.")
        frames = 1 if self.sim else max(1, int(round(self.opt.rise_s / DT)))   # the simulated robot starts in the stand pose
        for i in range(frames):
            pkt, reading = self._frame()
            why = self._unscored_check(pkt, reading)
            if why is not None:
                return why
            ratio = (i + 1) / frames
            q = pkt.q * (1.0 - ratio) + t.default_q * ratio        # official INIT re-reads the current position every tick
            self.robot.write(self.safety.sanitize(Command(q, t.kp.copy(), t.kd.copy(), np.zeros(self.nj))), 0.0)
        return None

    def _unscored_check(self, pkt, reading) -> str | None:
        """Before the policy runs: the operator's STOP and the hardware checks (stale or non-finite state, motor
        errors, joint speed, temperature), not the fall rules (the robot hangs on the hoist)."""
        why = self.safety.check(-1, pkt, reading, None, 0.0, scored=False)
        if why is None and self.op.poll(pkt.remote) == "abort":
            why = "abort:operator"
        return self._estop_reason(why)

    def _estop_reason(self, why: str | None) -> str | None:
        """A stop the back-end tripped by itself (watchdog, link fault, ...) is in `robot.estop`, not in the
        operator's STOP button: end the phase with its real cause, even when nothing else is wrong."""
        estop = getattr(self.robot, "estop", None)
        if estop not in (None, "remote", "operator") and (why is None or why.startswith("abort:operator")):
            return f"abort:{estop}"
        return why

    def _hold(self, min_s: float, wait_go: bool, banner: str):
        """Pure PD at the stand pose.  Returns (abort reason | None, last packet, last reading)."""
        self.op.say(banner)
        self.op.flush()
        n_min = max(1, int(round(min_s / DT)))
        acc = []
        i = 0
        loaded = 0
        seen_hanging = False
        confirm_until = -1                  # frame until which a second GO hands over although the legs carry little
        go_pending = False                  # a GO given before the minimum hold time, acted on when it has passed
        while True:
            pkt, reading = self._frame()
            self.robot.write(self.hold, 0.0)
            why = self._estop_reason(self.safety.check(-1, pkt, reading, None, 0.0, scored=False))
            if why is not None:
                return why, pkt, reading
            cmd = self.op.poll(pkt.remote)
            if cmd == "abort":
                return self._estop_reason("abort:operator"), pkt, reading
            if float(np.linalg.norm(pkt.gyro)) < 0.05 and float(np.max(np.abs(pkt.dq))) < 0.1:
                acc.append(qmat(pkt.quat) @ pkt.acc_body + G_W)
            load = 0.0 if self.sim else self._legs_load(pkt)
            if i % 50 == 0 and wait_go:
                if self.opt.auto_handover:
                    todo = (f"(the policy takes over at {100 * self.opt.auto_go_load:.0f}%) | tilt "
                            f"{np.degrees(tilt_error(pkt.quat, [1, 0, 0, 0])):4.1f} deg | hottest motor {pkt.temperature:.0f} C"
                            f"   -> keep lowering.  {self.GO} = policy takes over now;  {self.KEYS_STOP}")
                else:
                    todo = (f"| tilt {np.degrees(tilt_error(pkt.quat, [1, 0, 0, 0])):4.1f} deg | hottest motor "
                            f"{pkt.temperature:.0f} C   -> lower until both feet stand flat, then {self.GO} = the policy "
                            f"takes over (it will NOT by itself);  {self.KEYS_STOP}")
                self.op.say(f"   holding the stand pose {i * DT:5.1f} s | the legs carry {100 * load:3.0f}% of the weight {todo}")
            i += 1
            loaded = loaded + 1 if load > self.opt.auto_go_load else 0
            seen_hanging = seen_hanging or load < 0.5 * self.opt.auto_go_load
            # Hand-over: by itself once the legs have gone from hanging to carrying auto_go_load of the weight for
            # 0.1 s (pure PD does not balance: the moment matters and is easy to miss by hand), or on GO.
            auto = seen_hanging and loaded >= 5 and (self.opt.auto_handover or not wait_go)
            if cmd == "go" and i < n_min:
                go_pending, cmd = True, None
            elif cmd is None and go_pending and i >= n_min:
                go_pending, cmd = False, "go"
            if wait_go and cmd == "go" and load < 0.5 * self.opt.auto_go_load and i > confirm_until:
                # A GO while the hoist still carries most of the weight hands the robot to a policy that then pushes
                # into the floor as the hoist keeps going down (HGPT on the fake G1 fell this way at 19 % load, and
                # stood when it took over at 35 %).  Ask for a second press.
                confirm_until = i + int(round(3.0 / DT))
                self.op.say(f"   !! the legs carry only {100 * load:.0f}% of the weight: lower further.  "
                            f"Press {self.GO} again within 3 s to hand over anyway.")
                cmd = None
            if self.sim:
                if i >= n_min:
                    break
            elif i >= n_min and (auto or (wait_go and cmd == "go") or (not wait_go and i * DT > 30.0)):
                self.log.meta["handover"] = {"legs_load": load, "by": "operator" if (wait_go and cmd == "go") else "load",
                                             "hold_s": i * DT}
                self.op.say(f"   the legs carry {100 * load:.0f}% of the weight -> the policy takes over"
                            + (" (operator)" if wait_go and cmd == "go" else ""))
                break
        if self.opt.calibrate_accel and len(acc) >= 25 and not self.sim:
            bias_body = qmat(pkt.quat).T @ np.mean(acc[-50:], axis=0)
            self.robot.set_accel_bias(bias_body)
            self.log.meta["accel_bias_body"] = bias_body.tolist()
            self.op.say(f"   accelerometer bias (body) {np.round(bias_body, 3)} m/s^2")
        return None, pkt, reading

    def _policy_stand(self, ref: np.ndarray, min_s: float, wait_go: bool, banner: str, waiting_for: str, pkt, reading,
                      first: int = 0, last: int = 0):
        """The frozen policy at the OFFICIAL gains, no adapter, on reference frames first..last (played once, then
        the last one is held): the stand pose at take-over, the move to the first frame, the final frame after the
        trial.  `waiting_for` ends every status line: what the operator has to do and which button comes next."""
        self.op.say(banner)
        self.op.flush()
        t = self.tracker
        n_min = max(1, int(round(min_s / DT))) + (last - first)
        i = 0
        go_pending = False                  # a GO given before the minimum time, acted on when it has passed
        while True:
            if i > 0:
                pkt, reading = self._frame()
            frame = min(first + i, last)
            why = self.safety.check(-1, pkt, reading, ref[frame], 0.0)
            cmd = self.op.poll(pkt.remote)
            if cmd == "abort":
                why = "abort:operator"
            why = self._estop_reason(why)
            if why is not None:
                return why, pkt, reading
            q_target = np.asarray(self.tracker.act(frame, reading), dtype=np.float64)
            why = self.safety.oscillation(q_target)
            if why is not None:
                return why, pkt, reading
            self.robot.write(self.safety.sanitize(Command(q_target, t.kp.copy(), t.kd.copy(), np.zeros(self.nj))),
                             0.0, self.cmd_latency)
            # the stand phases are kept in the log under "stand_*" (not part of the scored arrays)
            self.log.add(stand_t=pkt.t, stand_q=pkt.q, stand_dq=pkt.dq, stand_quat=pkt.quat, stand_gyro=pkt.gyro,
                         stand_tau=pkt.tau, stand_q_target=q_target, stand_est_p=reading["root_pos_world"],
                         stand_foot_force=reading["foot_force"], stand_n=pkt.n_samples,
                         stand_ms=(time.perf_counter() - self._t_pkt) * 1e3 if i > 0 else 0.0)
            if i % 50 == 0 and wait_go:
                ff = reading["foot_force"]
                line = (f"   the policy is balancing the robot {i * DT:5.1f} s | tilt error "
                        f"{np.degrees(tilt_error(reading['root_quat'], ref[frame, 3:7])):4.1f} deg | "
                        f"foot force L/R {ff[0]:4.0f}/{ff[1]:4.0f} N")
                if self._hips is not None:
                    fight = float(pkt.tau[self._hips[0]] - pkt.tau[self._hips[1]])    # hip-pitch torques pulling against each other
                    line += f" | hip-pitch torque L-R {fight:+5.1f} N m"
                    if abs(fight) > 25.0:
                        line += "  << feet staggered? STOP, lift and set down again"
                self.op.say(f"{line}   -> {waiting_for}")
            i += 1
            if cmd == "go" and i < n_min:
                go_pending = True
            if i >= n_min and (not wait_go or cmd == "go" or go_pending):
                stance = {"frame": int(frame), "foot_force": reading["foot_force"].tolist()}
                if self._hips is not None:
                    left, right = self._hips
                    stance.update(hip_pitch_torque_L_minus_R=float(pkt.tau[left] - pkt.tau[right]),
                                  hip_pitch_q_L_minus_R=float(pkt.q[left] - pkt.q[right]))
                self.log.meta.setdefault("stance", []).append(stance)
                return None, pkt, reading

    # ------------------------------------------------------------------ main
    def _start(self, wait: bool, next_step: str, begin: str):
        """Phases 1-3: stand up on the hoist, hold, hand over to the policy, balance in the stand pose until GO.
        `next_step` says what GO starts (a sentence of the banner), `begin` the same in a few words.
        Returns (abort reason | None, packet, reading, the reference aligned to the robot)."""
        self._prepare()
        self._started = False
        self.robot.start()
        self._started = True
        self.est.reset()
        why = self._rise()
        pkt = reading = ref = None
        if why is None:
            takeover = (f"The policy takes over BY ITSELF as soon as the legs carry the robot (or press {self.GO})."
                        if self.opt.auto_handover or not wait else
                        f"Press {self.GO} at the moment the feet carry the robot: the policy takes over.")
            why, pkt, reading = self._hold(0.06 if self.sim else self.opt.settle_s, wait, self._banner(
                ">> HOLDING THE STAND POSE on the motors alone (official gains). The robot does NOT balance yet: "
                "the hoist carries it.\n"
                "   NOW: lower the hoist steadily until both feet stand flat on the floor. " + takeover + "\n"
                f"   {self.KEYS_STOP}.", "stand pose on the motors alone"))
        if why is None:                           # policy take-over at the official gains
            ref = self._align(reading)
            self.tracker.reset(reading)
            why, pkt, reading = self._policy_stand(ref, self.opt.policy_stand_s, wait, self._banner(
                ">> THE POLICY IS BALANCING the robot in the stand pose (official gains). It stays in this pose "
                "until you start.\n"
                "   NOW: lower the hoist until the rope is slack, step back, check that the area is clear.\n"
                f"   THEN press {self.GO}: {next_step}\n"
                f"   {self.KEYS_STOP}.", "the policy balances in the stand pose (official gains)"),
                f"slacken the hoist, step back, then {self.GO} = {begin};  {self.KEYS_STOP}",
                pkt, reading, first=0, last=0)
        return why, pkt, reading, ref

    def _return_to_stand(self, ref: np.ndarray, pkt, reading):
        """Phase 6: unscored smooth blend from the motion's last frame back to the neutral stand pose (official gains,
        injected shift & torque cap removed).  Returns (abort/fall reason | None, last packet, last reading, hold frame)."""
        tl = self.ref.timeline
        if tl.return_blend <= 0:
            return None, pkt, reading, tl.total - 1
        self.inj.enabled = False
        self.inj.tick(0.0)
        if hasattr(self.robot, "set_torque_limit_scale"):
            self.robot.set_torque_limit_scale(None)
        pkt, reading = self._frame()
        ret_s = tl.return_blend * DT
        why, pkt, reading = self._policy_stand(
            ref, 0.0, False, self._banner(
                f">> RETURNING to the stand pose ({ret_s:.1f} s, official gains). Keep clear. {self.KEYS_STOP}.",
                f"returning to the stand pose ({ret_s:.1f} s, official gains)"),
            "", pkt, reading, first=tl.return_start, last=tl.return_end)
        return why, pkt, reading, tl.return_end

    def _end_stand(self, ref: np.ndarray, frame: int, wait: bool, pkt, reading) -> str | None:
        """Phase 7 on hardware: the policy balances on reference row `frame` (official gains, shift removed) until
        the operator has taken up the hoist and presses GO; then damping.  Returns why it ended early, or None."""
        self.inj.enabled = False
        self.inj.tick(0.0)
        if hasattr(self.robot, "set_torque_limit_scale"):
            self.robot.set_torque_limit_scale(None)
        pkt, reading = self._frame()
        why, _, _ = self._policy_stand(
            ref, self.opt.end_hold_s, wait,
            ">> DONE. The policy keeps balancing the robot in the stand pose (official gains).\n"
            "   FIRST take up the hoist until the rope is taut: at the next step the motors go limp and "
            "the robot will hang on it.\n"
            f"   ONLY THEN press {self.GO} = release to damping.",
            f"take up the hoist FIRST, then {self.GO} = release (motors limp);  STOP = release now",
            pkt, reading, first=frame, last=frame)
        if hasattr(self.robot, "set_motion_time"):
            self.robot.set_motion_time(None)
        self.robot.write(self.spec.damping(), 0.0)
        if why is not None:
            self.op.say(f"!! the stand at the end was ended by {why}")
        self.op.say(">> RELEASED: the motors are in damping, the robot hangs on the hoist.")
        return why

    def run(self) -> dict:
        tl = self.ref.timeline
        t0 = time.time()
        wait = not (self.sim or self.opt.auto_go)
        trial_s = (tl.total - tl.trial_start) * DT
        outcome = {"status": "error", "reason": "", "frames_done": 0, "window_frames_done": 0,
                   "completion": 0.0, "success": False}
        self.log.meta["command_latency_s"] = self.cmd_latency
        self._scored_frame = None           # the scored timeline frame being run (None: not started)
        self._trial_outcome = None          # the outcome of the scored timeline once it has ended
        try:
            why, pkt, reading, ref = self._start(
                wait, f"the robot moves to the first pose of the motion ({tl.lead * DT:.1f} s) and the trial runs by "
                      f"itself ({trial_s:.0f} s).", "begin the motion")
            if why is None:
                if tl.lead > 1:
                    pkt, reading = self._frame()
                    why, pkt, reading = self._policy_stand(ref, 0.0, False, self._banner(
                        f">> MOVING to the first pose of the motion ({tl.lead * DT:.1f} s, official gains). Nothing to do. "
                        f"{self.KEYS_STOP}.", f"moving to the first pose of the motion ({tl.lead * DT:.1f} s, official gains)"),
                        "", pkt, reading, first=1, last=tl.lead - 1)
            if why is not None:
                outcome.update(status="aborted_before_start", reason=why)
                self._damp(why)
                return self._finish(outcome, t0)

            # ---- scored timeline.  The reference is NOT re-aligned here: the robot is tracking it already.
            self.imp.reset(ref)
            self.op.flush()
            running = (f"TRIAL RUNNING: {self.tracker.name} / {self.imp.name} / {self.inj.spec.name}  "
                       f"({trial_s:.1f} s: {tl.stand * DT:.0f} s holding the first pose, {tl.window * DT:.0f} s motion, "
                       f"{tl.tail * DT:.0f} s holding the last pose)")
            mark_hint = "  [m + Enter / Triangle = mark physical load]" if not self.sim else ""
            self.op.say(self._banner(f">> {running}.{mark_hint}  {self.KEYS_STOP}.", running))
            why = None
            frame = tl.trial_start
            event_marks: list[dict] = []
            mark_seq = 0
            announced_cues: set[tuple[int, str]] = set()
            leg_err_win: list[float] = []
            withdrawal: dict | None = None
            for frame in range(tl.trial_start, tl.total):
                self._scored_frame = frame
                t_start = time.perf_counter()
                if frame > tl.trial_start:
                    pkt, reading = self._frame()
                else:
                    self._t_pkt = t_start
                t_sense = time.perf_counter()
                t_motion = tl.motion_time(frame)
                self.inj.tick(t_motion)
                if hasattr(self.robot, "set_motion_time"):
                    self.robot.set_motion_time(t_motion)
                phase = tl.phase(frame)
                loop_prev = 0.0 if (self.sim or not self.loop_ms) else self.loop_ms[-1]     # lock-step sim is not real time
                why = self.safety.check(frame, pkt, reading, ref[frame], loop_prev)
                if self.op.poll(pkt.remote) == "abort":
                    why = "abort:operator"
                mark_tag = self.op.poll_mark(pkt.remote)
                frame_mark = 0
                if mark_tag is not None:
                    mark_seq += 1
                    frame_mark = mark_seq
                    ev = {"id": mark_seq, "frame": int(frame), "t_motion": float(t_motion), "t": float(pkt.t), "tag": mark_tag}
                    event_marks.append(ev)
                    self.op.say(f"   ** MARK #{mark_seq} ({mark_tag}) at t={t_motion:6.2f}s **")
                if not self.sim and self.inj.spec.scheduled_loads:
                    for idx_ld, ld in enumerate(self.inj.spec.scheduled_loads):
                        where = "backpack" if ld["kind"] == "payload" else f"{ld['side']} {ld['kind']}"
                        if t_motion >= ld["start_s"] - 1.0 and (idx_ld, "prep") not in announced_cues:
                            announced_cues.add((idx_ld, "prep"))
                            self.op.say(f"   >>> PREPARE {ld['kg']:g} kg {where} (apply at t={ld['start_s']:g}s) ...")
                        if t_motion >= ld["start_s"] and (idx_ld, "on") not in announced_cues:
                            announced_cues.add((idx_ld, "on"))
                            self.op.say(f"   >>> APPLY {ld['kg']:g} kg {where} NOW (t={t_motion:.2f}s)! [press m / Triangle]")
                        if ld.get("end_s") is not None and t_motion >= ld["end_s"] and (idx_ld, "off") not in announced_cues:
                            announced_cues.add((idx_ld, "off"))
                            self.op.say(f"   >>> REMOVE {ld['kg']:g} kg {where} NOW (t={t_motion:.2f}s)! [press m / Triangle]")
                why = self._estop_reason(why)
                if why is not None and (why.startswith("abort") or self.opt.stop_on_fall):
                    break
                tilt_now = float(tilt_error(reading["root_quat"], ref[frame, 3:7]))
                leg_err_win.append(float(np.mean(np.abs(pkt.q[self._legs] - ref[frame, 7:][self._legs]))))
                if len(leg_err_win) > 25:
                    leg_err_win.pop(0)
                if withdrawal is None and self.inj.enabled and phase == "window":
                    w_why = None
                    if self.opt.withdraw_tilt_deg is not None and np.degrees(tilt_now) > self.opt.withdraw_tilt_deg:
                        w_why = f"tilt>{self.opt.withdraw_tilt_deg:g}deg"
                    elif (self.opt.withdraw_z_m is not None
                          and float(np.sum(reading.get("contact_weight", [1.0, 1.0]))) > 0.1
                          and abs(float(reading["root_pos_world"][2]) - float(ref[frame, 2])) > self.opt.withdraw_z_m):
                        w_why = f"z_err>{self.opt.withdraw_z_m:g}m"
                    elif (self.opt.withdraw_leg_err_rad is not None and len(leg_err_win) >= 25
                          and float(np.mean(leg_err_win)) > self.opt.withdraw_leg_err_rad):
                        w_why = f"leg_err>{self.opt.withdraw_leg_err_rad:g}rad"
                    if w_why is not None:
                        withdrawal = {
                            "frame": int(frame), "t_motion": float(t_motion), "reason": w_why,
                            "shift": float(self.inj.fraction),
                            "kp_scale_legs": float(np.mean(self.inj.kp_effective_scale[self._legs])),
                            "rho_legs": float(np.mean(self.inj.rho[self._legs])),
                        }
                        self.inj.enabled = False
                        self.inj.tick(t_motion)
                        self.op.say(f"   !! SUPERVISOR WITHDREW SHIFT at t={t_motion:.2f}s ({w_why}, "
                                    f"kp_scale={withdrawal['kp_scale_legs']:.2f}, rho={withdrawal['rho_legs']:.2f})")
                if hasattr(self.robot, "set_torque_limit_scale"):
                    self.robot.set_torque_limit_scale(self.inj.tau_limit_scale)
                q_target = np.asarray(self.tracker.act(frame, reading), dtype=np.float64)
                why = self.safety.oscillation(q_target)
                if why is not None:
                    break
                t_track = time.perf_counter()
                out = self.imp.step(frame, {**reading, "q_target": q_target})
                t_arm = time.perf_counter()
                cmd = self.safety.sanitize(Command(q_target, out.kp, out.kd, out.tau_ff))
                sent = self.inj.apply(cmd)
                self.robot.write(sent, self.inj.latency_s, self.cmd_latency)
                compute_ms = (time.perf_counter() - self._t_pkt) * 1e3      # estimator + tracker + adapter + write
                self.loop_ms.append(compute_ms)
                v_s = out.v_s if out.v_s is not None else np.ones(self.nj)
                v_d = out.v_d if out.v_d is not None else np.ones(self.nj)
                row = dict(frame=frame, phase=PHASES.index(phase), t=pkt.t, t_motion=t_motion, q=pkt.q, dq=pkt.dq,
                           quat=pkt.quat, gyro=pkt.gyro, tau=pkt.tau, dv=pkt.dv_world, acc=pkt.acc_body,
                           n_samples=pkt.n_samples, age=pkt.age_s, q_ref=ref[frame, 7:], root_ref=ref[frame, :7],
                           q_target=cmd.q, kp_cmd=cmd.kp, kd_cmd=cmd.kd, tau_ff=cmd.tau, kp_sent=sent.kp,
                           kd_sent=sent.kd, tau_sent=sent.tau, s=out.s, d=out.d, v_s=v_s, v_d=v_d, gate=out.gate,
                           effort_x_tau=out.effort_x_tau, effort_base_tau=out.effort_base_tau,
                           effort_xrel_tau=out.effort_xrel_tau, effort_xrel=out.effort_xrel,
                           shift=self.inj.fraction, kp_shift=self.inj.kp_fraction,
                           tau_limit_scale=self.inj.tau_limit_scale, latency=self.inj.latency_s,
                           event_mark=frame_mark, withdrawn=int(withdrawal is not None),
                           est_v=reading["root_linvel_world"],
                           est_p=reading["root_pos_world"], foot_force=reading["foot_force"],
                           tau_ext_hat=reading["tau_ext_hat"], ms_wait=(self._t_pkt - t_start) * 1e3,
                           ms_est=(t_sense - self._t_pkt) * 1e3,
                           ms_tracker=(t_track - t_sense) * 1e3, ms_arm=(t_arm - t_track) * 1e3, ms_total=compute_ms,
                           rot_err=angle_between(reading["root_quat"], ref[frame, 3:7]),
                           tilt_err=tilt_now, temperature=pkt.temperature)
                truth = getattr(self.robot, "truth", None)
                if truth is not None:
                    tr = truth()
                    row.update(true_root_pos=tr["root_pos"], true_root_quat=tr["root_quat"], true_q=tr["q"],
                               true_dq=tr["dq"], sat=tr["sat"])
                self.log.add(**row)
                if wait and self.opt.print_every and frame % self.opt.print_every == 0:
                    legs = float(np.exp(np.mean(np.log(np.maximum(out.s[self._legs], 1e-6)))))
                    v_legs = float(np.exp(np.mean(np.log(np.maximum(v_s[self._legs], 1e-6)))))
                    arm_str = (f"  arm k {float(np.exp(np.mean(np.log(np.maximum(out.s[self._arms], 1e-6))))):4.2f}"
                               if self._arms else "")
                    self.op.say(f"   {phase:9s} t={t_motion:6.2f}s  leg k {legs:4.2f} (v {v_legs:4.2f} g {out.gate:4.2f})"
                                f"{arm_str}  tilt {np.degrees(row['tilt_err']):4.1f} deg  {compute_ms:4.1f} ms")
            if event_marks:
                self.log.meta["event_marks"] = event_marks
            if withdrawal is not None:
                self.log.meta["withdrawal"] = withdrawal
            done = frame if why is not None else tl.total
            win_done = int(np.clip(done - tl.window_start, 0, tl.window))
            success = why is None or done >= tl.window_end
            status = "completed" if why is None else ("fell" if why.startswith("fall") else "aborted")
            if withdrawal is not None and why is None:
                status = f"withdrawn@{withdrawal['t_motion']:.2f}s"
                success = False
            outcome.update(status=status,
                           reason=(why or (f"withdrawn:{withdrawal['reason']}" if withdrawal is not None else "")),
                           frames_done=int(done), window_frames_done=win_done,
                           completion=win_done / tl.window, success=bool(success),
                           fail_time_window_s=(withdrawal["t_motion"] if withdrawal is not None
                                               else (None if success else tl.window_time(done))),
                           withdrawn=bool(withdrawal is not None))
            self._trial_outcome = dict(outcome)
            if why is not None:
                self._damp(why)
            else:
                end_why, pkt, reading, hold_frame = self._return_to_stand(ref, pkt, reading)
                if end_why is not None:
                    outcome["end_stand_reason"] = end_why
                    self._damp(end_why)
                else:
                    if not self.sim:              # stand under the policy at the official gains until the hoist is taken up
                        end_why = self._end_stand(ref, hold_frame, wait, pkt, reading)
                        if end_why is not None:   # the trial itself is complete; say why the stand ended early
                            outcome["end_stand_reason"] = end_why
                    self.robot.stop(damping=True)
                if hasattr(self.robot, "set_motion_time"):
                    self.robot.set_motion_time(None)
        except KeyboardInterrupt as exc:
            self._interrupted(outcome, f"abort:interrupt:{exc.args[0] if exc.args else 'SIGINT'}")
            self._damp(f"interrupted ({exc.args[0] if exc.args else 'Ctrl-C'})")
        except CommsError as exc:                      # the link dropped (cable, USB-Ethernet adapter, robot switched off)
            self._interrupted(outcome, f"error:CommsError:{exc}")
            self.log.meta["traceback"] = traceback.format_exc()
            self._comms_failed(exc)
        except Exception as exc:                       # any software fault: the robot must end in damping
            self._interrupted(outcome, f"error:{type(exc).__name__}:{exc}")
            self.log.meta["traceback"] = traceback.format_exc()
            self._damp(f"software error {exc!r}")
        return self._finish(outcome, t0)

    def _comms_failed(self, exc: Exception) -> None:
        """A CommsError: refused by the back-end's start-up checks (this trial commanded nothing: say what to fix),
        or the link lost during the trial (damping, check the cable).  Damping is requested in both cases; a back-end
        that has never commanded the robot sends nothing (it may still be under its own controller)."""
        if self._started:
            self._damp(f"the link to the robot was lost ({exc}); damping is commanded now and again as soon as the "
                       "link is back. Check the cable / USB-Ethernet adapter before the next trial")
            return
        try:
            self.robot.stop(damping=True)
        except BaseException as err:
            self.log.meta.setdefault("damping_errors", []).append(repr(err))
        self._say(f"!! NOT STARTED: the robot is not ready for this trial; this trial commanded nothing.\n{exc}\n"
                  "   Deal with what is named above, then start the trial again.")

    def _interrupted(self, outcome: dict, reason: str) -> None:
        """Outcome of a trial ended by an exception or a signal, from how far the scored timeline got: not started
        (it stays pending in a plan), cut short (scored like an abort, or an error to redo), or already complete (the
        stand after it was cut short: the trial keeps its result)."""
        tl = self.ref.timeline
        if self._trial_outcome is not None:
            outcome.update(self._trial_outcome)
            outcome["end_stand_reason"] = reason
            return
        if self._scored_frame is None:
            outcome.update(status="aborted_before_start" if reason.startswith("abort") else "error", reason=reason)
            return
        done = int(self._scored_frame)
        win_done = int(np.clip(done - tl.window_start, 0, tl.window))
        success = done >= tl.window_end
        outcome.update(status="aborted" if reason.startswith("abort") else "error", reason=reason, frames_done=done,
                       window_frames_done=win_done, completion=win_done / tl.window, success=bool(success),
                       fail_time_window_s=(None if success else tl.window_time(done)))

    def _finish(self, outcome: dict, t0: float) -> dict:
        ms = np.asarray(self.loop_ms) if self.loop_ms else np.zeros(1)
        outcome.update(wall_s=time.time() - t0, compute_ms_mean=float(ms.mean()), compute_ms_p99=float(np.percentile(ms, 99)),
                       compute_ms_max=float(ms.max()), overruns=int(np.sum(ms > 20.0)),
                       command_clips=int(self.safety.clip_count), clip_fields=dict(self.safety.clips),
                       target_excess_max_rad=float(self.safety.q_excess_max), safety_events=self.safety.events,
                       target_reversals_max=int(self.safety.osc_run_max),
                       missed_frames=int(getattr(self.robot, "missed_frames", 0)), rx_gaps=int(getattr(self.robot, "rx_gaps", 0)),
                       estop=getattr(self.robot, "estop", None), robot_events=list(getattr(self.robot, "events", [])),
                       max_rx_gap_ms=1e3 * float(getattr(self.robot, "max_rx_gap", 0.0)),
                       lost_samples=int(getattr(self.robot, "lost_samples", 0)))
        self.log.meta["backend_info"] = self.robot.describe()      # after the trial: it holds what was measured
        self.log.save(outcome)
        return outcome
