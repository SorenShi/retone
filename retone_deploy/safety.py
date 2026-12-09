"""Safety layer and the trial termination rule, identical with and without ReTone and on every back-end.

Termination ("fall") mirrors the benchmark's success rule (pelvis within 0.25 m vertically and 1.0 rad in
rotation of the reference) with onboard quantities:
    rotation error of the pelvis w.r.t. the aligned reference  > rot_fall   (IMU attitude)
    estimated pelvis height error                              > z_fall     (leg kinematics, when in contact)
plus an earlier yaw-free tilt threshold that protects the hardware.  Everything else is an abort
(operator, joint speed, communication, compute overrun, motor fault, oscillating targets); aborts are logged
with their reason and count as failures of the trial unless the operator marks the trial invalid.

Oscillation guard.  A tracker whose commands reach the drives earlier than its official timing can drive a joint
of the real G1 into a violent 25 Hz self-oscillation: the waist-roll position target jumped back and forth by
0.07-0.32 rad on every control frame (see trackers/scalebfm.py for the cause).  A period-2 oscillation is the
fastest one a 50 Hz loop can produce and no reference motion contains it, so the guard watches the commanded
position target of every joint in every phase in which the policy commands: when the frame-to-frame change of a
target reverses its sign on `osc_flips` consecutive frames and every one of those steps asks the drive for more
than `osc_step_fraction` of its torque limit (|step| x official kp > fraction x tau_max), the trial stops to
damping with abort:oscillation:<joint>.  The step is measured in torque because that is what makes it violent:
0.1 rad on a wrist (kp 17) is 1.7 N m, on the waist roll (kp 300) it is 30 N m.  The thresholds have margin on
both sides: in normal trials, on the robot and in simulation, falls included, such reversals come at most two in
a row; every step of the oscillation on the robot was above a fraction of 0.39 (median 1.2).
tests/test_guard.py replays that pattern and can replay your own trial logs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from retone_deploy.mathx import angle_between, tilt_error
from retone_deploy.robots.base import Command, FramePacket


@dataclass
class SafetyLimits:
    rot_fall: float = 1.0            # rad, full pelvis rotation error vs reference (benchmark bound)
    tilt_fall: float = 0.8           # rad, gravity-direction error vs reference
    z_fall: float = 0.25             # m, estimated pelvis height error (benchmark bound)
    dq_abort: float = 30.0           # rad/s on any joint (official SONIC check: 35)
    packet_age_abort: float = 0.10   # s without a fresh state sample
    overrun_frames: int = 5          # consecutive control periods longer than 20 ms
    temperature_warn: float = 90.0   # deg C (official SONIC warning level)
    temperature_abort: float = 115.0
    target_margin: float = 3.0       # rad beyond the hard joint range allowed in position targets.  The official
                                     # deployments do not clip targets, and under a weak or delayed drive the
                                     # trackers legitimately command 1-2 rad past the range to ask for torque;
                                     # this bound only stops a numerically diverging policy.
    kp_max_factor: float = 3.05      # caps relative to the tracker's table: ReTone's command box is kappa <= 3 and
    kd_max_factor: float = 3.5       # eta <= 2, i.e. kd <= sqrt(3) * 2 = 3.46 x D0
    ff_max_fraction: float = 0.5     # |tau_ff| <= fraction of tau_max (the adapter's own authority)
    osc_step_fraction: float = 0.25  # oscillation guard: a target step counts when |step| x kp exceeds this fraction
                                     # of the joint's torque limit ...
    osc_flips: int = 6               # ... and this many consecutive sign reversals of such steps stop the trial
                                     # (0.14 s from the first step of a period-2 oscillation)

    def to_dict(self) -> dict:
        return asdict(self)


class Safety:
    def __init__(self, tracker, limits: SafetyLimits | None = None):
        self.lim = limits or SafetyLimits()
        self.joints = tuple(tracker.robot.joints)
        self.nj = len(self.joints)
        self.q_lo = tracker.q_lower - self.lim.target_margin
        self.q_hi = tracker.q_upper + self.lim.target_margin
        base_kp = np.maximum(tracker.kp, tracker.kp_adapter)
        base_kd = np.maximum(tracker.kd, tracker.kd_adapter)
        self.kp_cap = base_kp * self.lim.kp_max_factor
        self.kd_cap = base_kd * self.lim.kd_max_factor
        self.ff_cap = np.asarray(tracker.tau_max, dtype=np.float64) * self.lim.ff_max_fraction * (1.0 + 1e-9)
        self.clip_count = 0
        self.clips = {"q": 0, "kp": 0, "kd": 0, "tau": 0}
        self.q_excess_max = 0.0          # largest position target beyond the hard joint range (rad), before clipping
        self.overrun = 0
        self.warned_temperature = False
        self.events: list[dict] = []
        kp, tau_max = np.asarray(tracker.kp, dtype=np.float64), np.asarray(tracker.tau_max, dtype=np.float64)
        # smallest target step (rad) the guard counts, per joint; a joint without a position gain cannot be driven by its target
        self.osc_step = np.where(kp > 0.0, self.lim.osc_step_fraction * tau_max / np.where(kp > 0.0, kp, 1.0), np.inf)
        self._osc_q = None                # previous position target
        self._osc_d = np.zeros(self.nj)   # previous frame-to-frame change
        self._osc_run = np.zeros(self.nj, dtype=np.int64)
        self.osc_run_max = 0              # longest run of large reversals seen in this trial (logged)

    def sanitize(self, cmd: Command) -> Command:
        """Bound a command before it leaves the computer.  Non-finite values raise (caller aborts to damping)."""
        for name, arr in (("q", cmd.q), ("kp", cmd.kp), ("kd", cmd.kd), ("tau", cmd.tau)):
            if arr.shape != (self.nj,) or not np.isfinite(arr).all():
                raise FloatingPointError(f"invalid command field {name}")
        m = self.lim.target_margin
        self.q_excess_max = max(self.q_excess_max, float(np.max(np.maximum(cmd.q - (self.q_hi - m), (self.q_lo + m) - cmd.q))))
        q = np.clip(cmd.q, self.q_lo, self.q_hi)
        kp = np.clip(cmd.kp, 0.0, self.kp_cap)
        kd = np.clip(cmd.kd, 0.0, self.kd_cap)
        tau = np.clip(cmd.tau, -self.ff_cap, self.ff_cap)
        hit = False
        for name, a, b in (("q", q, cmd.q), ("kp", kp, cmd.kp), ("kd", kd, cmd.kd), ("tau", tau, cmd.tau)):
            if not np.array_equal(a, b):
                self.clips[name] += 1
                hit = True
        self.clip_count += int(hit)
        return Command(q, kp, kd, tau)

    def oscillation(self, q_target: np.ndarray) -> str | None:
        """Feed the position target of one control frame (robot order, every frame in which the policy commands);
        returns 'abort:oscillation:<joint>' when a joint's target has been jumping back and forth, else None."""
        q = np.asarray(q_target, dtype=np.float64)
        if self._osc_q is None:
            self._osc_q = q.copy()
            return None
        d = q - self._osc_q
        big = np.abs(d) > self.osc_step
        flip = big & (np.abs(self._osc_d) > self.osc_step) & (d * self._osc_d < 0.0)
        self._osc_run = np.where(flip, self._osc_run + 1, 0)
        self._osc_q, self._osc_d = q.copy(), d
        worst = int(np.argmax(self._osc_run))
        self.osc_run_max = max(self.osc_run_max, int(self._osc_run[worst]))
        if self._osc_run[worst] >= self.lim.osc_flips:
            return f"abort:oscillation:{self.joints[worst]}"
        return None

    def check(self, frame: int, pkt: FramePacket, reading: dict, ref_row: np.ndarray, loop_ms: float,
              scored: bool = True) -> str | None:
        """Returns None, or 'fall:<why>' / 'abort:<why>'."""
        lim = self.lim
        if pkt.remote.stop:
            return "abort:operator_remote"
        if pkt.age_s > lim.packet_age_abort or pkt.n_samples == 0:
            return "abort:lowstate_timeout"
        if not (np.isfinite(pkt.q).all() and np.isfinite(pkt.dq).all() and np.isfinite(pkt.quat).all()):
            return "abort:nonfinite_state"
        if pkt.motor_error:
            return f"abort:motor_error_{pkt.motor_error}"
        if float(np.max(np.abs(pkt.dq))) > lim.dq_abort:
            return f"abort:joint_speed_{int(np.argmax(np.abs(pkt.dq)))}"
        if pkt.temperature >= lim.temperature_abort:
            return "abort:temperature"
        if pkt.temperature >= lim.temperature_warn and not self.warned_temperature:
            self.warned_temperature = True
            self.events.append({"frame": frame, "event": "temperature_warning", "value": pkt.temperature})
        self.overrun = self.overrun + 1 if loop_ms > 20.0 else 0
        if self.overrun >= lim.overrun_frames:
            return "abort:compute_overrun"
        if not scored:
            return None
        quat = reading["root_quat"]
        if angle_between(quat, ref_row[3:7]) > lim.rot_fall:
            return "fall:rotation"
        if tilt_error(quat, ref_row[3:7]) > lim.tilt_fall:
            return "fall:tilt"
        if float(np.sum(reading.get("contact_weight", [1.0, 1.0]))) > 0.1:
            if abs(float(reading["root_pos_world"][2]) - float(ref_row[2])) > lim.z_fall:
                return "fall:height"
        return None
