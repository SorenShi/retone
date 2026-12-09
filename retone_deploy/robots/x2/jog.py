"""Jog ONE joint of the X2 a little, to verify on the real robot that names, index order and sign are what
this package believes.  Robot hung on the hoist, feet off the floor, nobody within reach of the limbs.

    python -m retone_deploy.robots.x2.guard                              # terminal 1, first
    python -m retone_deploy.robots.x2.jog --joint left_knee_joint        # terminal 2
    python -m retone_deploy.robots.x2.jog --all                          # every joint in turn, a key between them
    python -m retone_deploy.robots.x2.jog --fake --all --yes             # rehearsal on the fake robot

What happens.  It uses the real back-end (X2Ros2: bridge, guard, heartbeat, start-up examination), so a jog
also proves that chain.  Then
  1. all 31 joints are held where they are: position target = measured position, the gains ramp from zero to
     the vendor's example gains for single-joint position control (kp 20-80, kd 2-8; hal.HOLD_KP / HOLD_KD);
     a waist joint, while it is the one jogged, gets the vendor's stand-up stiffness (hal.JOG_KP: it moves the whole
     hanging lower body);
  2. the named joint follows a small sine about its position (default 0.1 rad, 0.5 Hz, 3 cycles, amplitude
     fading in and out; moved off a joint limit first when it rests on one, e.g. a straight elbow);
     the POSITIVE half comes first, and the tool prints what that should look like;
  3. the gains ramp back to zero and the session ends in the stop command.
It reports from the robot's own state stream which joint moved most and whether it followed the command's
sign, and (unless --yes) asks the operator what he saw.  Any key, a STOP button of a gamepad, or s in the
guard's terminal stops at once.

Exit code 0 only when every jogged joint was the one that moved, with the commanded sign, and the operator
confirmed it.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from retone_deploy.mathx import smoothstep
from retone_deploy.robots.base import Command, CommsError
from retone_deploy.robots.x2 import hal
from retone_deploy.robots.x2.guard import Keys
from retone_deploy.robots.x2.ros2 import X2Ros2

RAMP_IN_S, RAMP_OUT_S, SETTLE_S, SHIFT_S = 1.5, 0.8, 0.5, 1.0
LIMIT_MARGIN = 0.03           # rad kept between the commanded motion and a joint limit
OUTSIDE_TOLERANCE = 0.03      # a joint resting further than this beyond its range is not jogged (nor pulled back)
MAX_AMPLITUDE = 0.3


class Stopped(Exception):
    pass


class Jog:
    def __init__(self, robot: X2Ros2, keys: Keys, a):
        self.robot, self.keys, self.a = robot, keys, a
        self.nj = robot.spec.nj
        self.dt = robot.control_dt
        pkt = robot.read_frame()
        self.q_hold = pkt.q.copy()            # where every joint is held
        self.kp = hal.HOLD_KP.copy()          # full-gain stiffness per joint (the jogged joint may have more)
        self.pkt = pkt

    def frame(self, target: np.ndarray, gain: float, damping: float = 1.0):
        """One control period: command, then the next packet.  Raises Stopped on any stop request."""
        cmd = Command(target, self.kp * gain, hal.HOLD_KD * damping, np.zeros(self.nj))
        self.robot.write(cmd)
        self.pkt = self.robot.read_frame()
        if self.pkt.remote.stop or self.robot.estop:
            raise Stopped(f"stop: {self.robot.estop or 'gamepad'}")
        key = self.keys.get()
        if key:
            raise Stopped("stop: key pressed")
        return self.pkt

    def ramp(self, start: float, end: float, seconds: float) -> None:
        n = max(1, int(round(seconds / self.dt)))
        for k in range(1, n + 1):
            gain = start + (end - start) * smoothstep(k / n)
            # ramping in, the damping comes first (over the first quarter); ramping out it stays until the stop command
            self.frame(self.q_hold, gain, min(1.0, 4.0 * gain) if end > start else 1.0)

    def hold(self, seconds: float, joint: int | None = None, kp_to: float | None = None) -> None:
        """Hold the pose; with `joint` / `kp_to`, that joint's stiffness moves smoothly to kp_to meanwhile."""
        n = max(1, int(round(seconds / self.dt)))
        kp0 = None if joint is None else float(self.kp[joint])
        for k in range(1, n + 1):
            if joint is not None:
                self.kp[joint] = kp0 + (kp_to - kp0) * smoothstep(k / n)
            self.frame(self.q_hold, 1.0)

    def wait_key(self, text: str) -> str:
        """Hold the pose until a key is pressed (the control loop keeps running)."""
        print(text, flush=True)
        while True:
            cmd = Command(self.q_hold, self.kp, hal.HOLD_KD, np.zeros(self.nj))
            self.robot.write(cmd)
            self.pkt = self.robot.read_frame()
            if self.pkt.remote.stop or self.robot.estop:
                raise Stopped(f"stop: {self.robot.estop or 'gamepad'}")
            key = self.keys.get()
            if key:
                return key

    def jog(self, joint: str) -> dict:
        a, j = self.a, hal.JOINTS.index(joint)
        group = next(g for g in hal.GROUPS if joint in hal.GROUP_JOINTS[g])
        lo, hi = hal.Q_LOWER[j] + LIMIT_MARGIN, hal.Q_UPPER[j] - LIMIT_MARGIN
        amp = min(a.amplitude, MAX_AMPLITUDE, 0.5 * (hi - lo))
        start = float(self.q_hold[j])
        center = min(max(start, lo + amp), hi - amp)
        print(f"\n{joint}  (robot index {j}; {group}[{hal.GROUP_JOINTS[group].index(joint)}])  now at {start:+.3f} rad, "
              f"range {hal.Q_LOWER[j]:+.2f} .. {hal.Q_UPPER[j]:+.2f}", flush=True)
        if start < hal.Q_LOWER[j] - OUTSIDE_TOLERANCE or start > hal.Q_UPPER[j] + OUTSIDE_TOLERANCE:
            # Moving it into the range would be a pull of unknown size on a joint whose zero or index may be wrong:
            # that is what the operator must look at first.  It stays held where it is.
            print("   NOT jogged: it rests outside its range (an encoder zero, the joint order, or another robot variant?); "
                  "it stays held where it is", flush=True)
            now = time.monotonic()
            return {"joint": joint, "index": j, "skipped": "rests outside its range", "start": start, "state_ok": False,
                    "operator": None, "t0_mono": now, "t1_mono": now, "freq": a.freq}
        if abs(center - start) > 1e-6:
            print(f"   it rests near a limit: first moving it to {center:+.3f} rad", flush=True)
        print(f"   {amp:.2f} rad at {a.freq:g} Hz, {a.cycles:g} cycles, POSITIVE direction first.\n"
              f"   You should see: {hal.describe_positive(joint)} - then back and the other way.", flush=True)
        target = self.q_hold.copy()
        for k in range(1, int(round(SHIFT_S / self.dt)) + 1 if abs(center - start) > 1e-6 else 1):
            target[j] = start + (center - start) * smoothstep(k * self.dt / SHIFT_S)
            self.frame(target, 1.0)
        self.q_hold[j] = center
        self.hold(SETTLE_S, j, float(hal.JOG_KP[j]))
        q_ref = self.pkt.q.copy()
        duration, fade = a.cycles / a.freq, 0.5 / a.freq
        n = int(round(duration / self.dt))
        t0 = time.monotonic()
        wanted, seen = [], []
        for k in range(1, n + 1):
            t = k * self.dt
            offset = amp * smoothstep(t / fade) * smoothstep((duration - t) / fade) * math.sin(2.0 * math.pi * a.freq * t)
            target[j] = center + offset
            pkt = self.frame(target, 1.0)
            wanted.append(offset)
            seen.append(pkt.q - q_ref)
        t1 = time.monotonic()
        target[j] = center
        self.hold(SETTLE_S, j, float(hal.HOLD_KP[j]))
        wanted, seen = np.asarray(wanted), np.asarray(seen)
        peak = np.abs(seen).max(axis=0)
        moved = int(np.argmax(peak))
        lag = max(1, int(round(0.04 / self.dt)))                     # the state follows the command a few periods later
        w, s = wanted[:-lag], seen[lag:, j]
        corr = float(w @ s / (np.linalg.norm(w) * np.linalg.norm(s) + 1e-12))
        others = peak.copy()
        others[j] = 0.0
        k2 = int(np.argmax(others))
        ok = moved == j and corr > 0.5 and peak[j] > 0.3 * amp
        print(f"   state stream: {hal.JOINTS[moved]} moved most ({peak[moved]:.3f} rad peak); {joint} followed the command with "
              f"correlation {corr:+.2f}; next largest: {hal.JOINTS[k2]} {others[k2]:.3f} rad  ->  {'OK' if ok else 'NOT AS COMMANDED'}",
              flush=True)
        return {"joint": joint, "index": j, "center": center, "amplitude": amp, "freq": a.freq, "cycles": a.cycles, "t0_mono": t0,
                "t1_mono": t1, "moved": hal.JOINTS[moved], "peak": float(peak[j]), "correlation": corr, "state_ok": bool(ok),
                "operator": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint", action="append", help="joint name (repeatable), e.g. left_knee_joint; see --list")
    ap.add_argument("--all", action="store_true", help="every joint, in robot order")
    ap.add_argument("--list", action="store_true", help="print the joint names with what a positive motion looks like, and exit")
    ap.add_argument("--amplitude", type=float, default=0.1, help=f"rad (at most {MAX_AMPLITUDE})")
    ap.add_argument("--freq", type=float, default=0.5, help="Hz")
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--fake", action="store_true", help="the fake robot instead of the real one")
    ap.add_argument("--imu-rotation", default="identity")
    ap.add_argument("--no-guard", action="store_true", help="do not insist on the guard process (bench tests only)")
    ap.add_argument("--reliable-commands", action="store_true")
    ap.add_argument("--allow-quiet-publisher", action="append", default=[], metavar="NODE", help="see check.py")
    ap.add_argument("--override", action="append", default=[], choices=("rate", "gap", "range", "imu"),
                    help="accept a start-up problem of this kind as a warning (see check.py; the jog does not use the IMU, "
                         "and it is the tool that verifies the joint order behind a 'range' problem)")
    ap.add_argument("--yes", action="store_true", help="no questions: do not wait for keys between joints, do not ask what was seen")
    ap.add_argument("--json", default=None, help="write the results to this file")
    a = ap.parse_args(argv)
    if a.list:
        for i, name in enumerate(hal.JOINTS):
            print(f"{i:2d} {name:28s} + : {hal.describe_positive(name)}")
        return 0
    joints = list(hal.JOINTS) if a.all else (a.joint or [])
    unknown = [j for j in joints if j not in hal.JOINTS]
    if unknown or not joints:
        ap.error(f"unknown joint(s) {unknown}; --list shows the names" if unknown else "give --joint NAME or --all")
    if not a.fake and not a.yes:
        print("REAL ROBOT. It must hang on the hoist with its feet off the floor, the native motion controller stopped, the guard "
              "running, the e-stop remote in your hand, nobody within reach of arms and legs.")
        if input("Type 'jog' to continue: ").strip().lower() != "jog":
            return 1
    from retone_deploy.robots.x2.wire import interrupt_on_signals
    interrupt_on_signals()
    robot = X2Ros2(real=not a.fake, imu_rotation=a.imu_rotation, require_guard=not a.no_guard, reliable_commands=a.reliable_commands,
                   quiet_publishers=a.allow_quiet_publisher, override=a.override)
    keys = None
    results, status = [], 0
    try:
        robot.start()
        keys = Keys()
        jog = Jog(robot, keys, a)
        print(f"holding all joints where they are; gains ramp up over {RAMP_IN_S:.1f} s (any key stops)", flush=True)
        jog.ramp(0.0, 1.0, RAMP_IN_S)
        for i, joint in enumerate(joints):
            result = jog.jog(joint)
            if not a.yes and "skipped" not in result:
                key = jog.wait_key("   Was that the joint, moving in that direction first?  y = yes, n = no, any other key = stop")
                if key not in ("y", "Y", "n", "N"):
                    raise Stopped("stop: key pressed")
                result["operator"] = key in ("y", "Y")
            results.append(result)
        jog.ramp(1.0, 0.0, RAMP_OUT_S)
    except Stopped as exc:
        print(f"\n{exc}", flush=True)
        status = 3
    except CommsError as exc:
        print(f"\nFAIL: {exc}", flush=True)
        status = 2
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
        status = 3
    finally:
        robot.stop()                          # only the stop command leaves from here on
        if keys is not None:
            keys.restore()
        for text in robot.events:
            print(f"   bridge: {text}")
        robot.close()
    wrong = [r["joint"] for r in results if not r["state_ok"] or r["operator"] is False]
    print(f"\n{len(results)} of {len(joints)} joints jogged; " + (f"NOT as expected: {wrong}" if wrong else "all as commanded")
          + ". The robot is in the stop command (damping).")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"results": results, "status": status, "events": robot.events}, f, indent=1)
    return status or (4 if wrong or len(results) < len(joints) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
