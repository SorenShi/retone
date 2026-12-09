"""Simulated robot (MuJoCo) in lock-step with the control loop, for any `RobotSpec`.

It emulates what a real robot offers and nothing more: motor-side PD on the latest received command
(q*, kp, kd, tau_ff) evaluated every physics step with torque saturation, and a state-sample stream
(encoders, root IMU attitude / gyro / accelerometer at the IMU position, drive torque) with the D1
sensor-error model of the benchmark.  The plant is the tracker's own scene and physics step, as in the
paper's benchmark.  The controller side (estimator, tracker, adapter, shift injector, safety) is
byte-for-byte the code that runs on hardware; only this class is replaced by the robot's real back-end.

Command timing.  write() is called at a frame boundary (simulation time t).  The command becomes active at
    max(t + loop delay, t + not_before_s) + delay_s
where the loop delay (`loop_delay_ms` +- uniform `loop_jitter_ms`) stands for the time a real loop needs to
compute and transmit, not_before_s is the tracker's official command timing and delay_s the injected
transport latency of an experiment condition.

Loose drives.  `loose_joints` gives single joints a drive with free play, the way a worn gearbox behaves:
a motor-side state (rotor inertia = the joint's armature, ENCODER ON THE MOTOR) coupled to the link through a
spring k [N m/rad], a damper c [N m s/rad] and a dead zone of +- backlash [rad].  The PD law of the drive then
acts on the motor side.  `waist_roll_joint:2000:1:0.02` reproduces the oscillation of ScaleBFM seen on the
real G1 when its command timing is not the official one (trackers/scalebfm.py).
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from retone_deploy.mathx import qmat, qmul, qnorm
from retone_deploy.robots.base import Command, FramePacket
from retone_deploy.sensing import FrameAggregator
from retone_deploy.shift import DelayLine

# tone.sense.LEVELS S1 + tone.onboard.LEVELS D1 (accelerometer bias / noise density)
NOISE = {
    "none": dict(a=0.0, b=0.0, s_tau=0.0, s_q=0.0, s_qd=0.0, s_g=0.0, s_a=0.0, b_acc=0.0, n_acc=0.0),
    "D1": dict(a=0.05, b=0.01, s_tau=0.01, s_q=0.0005, s_qd=0.02, s_g=0.01, s_a=0.005, b_acc=0.05, n_acc=0.003),
    "D2": dict(a=0.10, b=0.02, s_tau=0.02, s_q=0.0010, s_qd=0.05, s_g=0.02, s_a=0.010, b_acc=0.10, n_acc=0.006),
}


def _small_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate([[math.cos(th / 2.0)], math.sin(th / 2.0) * v / th])


# ScaleBFM's robot XML gives every "*_collision" capsule contype = conaffinity = 1 (its training framework narrows
# that in code).  Loaded as it is, the elbow and wrist capsules of each arm overlap by 2.2 cm at the zero pose: as
# soon as the policy moves a wrist, the contact pushes the wrist pitch joint to about +-82 deg and the 5 N m motor
# cannot pull it back.  The paper's benchmark loads the XML as it is and so contains this; a real arm does not.
# The deployment simulator therefore excludes these pairs.  RETONE_SIM_RAW_COLLISIONS=1 restores the benchmark plant.
RAW_COLLISIONS = os.environ.get("RETONE_SIM_RAW_COLLISIONS", "") == "1"
ARM_SELF_PAIRS = (("left_elbow_yaw_collision", "left_wrist_collision"),
                  ("right_elbow_yaw_collision", "right_wrist_collision"))


def overlapping_arm_pairs(mujoco, model) -> list:
    """Body pairs of ARM_SELF_PAIRS whose collision geoms exist, can collide and already overlap at the zero pose."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    touching = {(int(c.geom1), int(c.geom2)) for c in data.contact[:data.ncon] if c.dist < 0}
    out = []
    for g1, g2 in ARM_SELF_PAIRS:
        i1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g1)
        i2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g2)
        if i1 >= 0 and i2 >= 0 and ((i1, i2) in touching or (i2, i1) in touching):
            out.append((model.body(model.geom_bodyid[i1]).name, model.body(model.geom_bodyid[i2]).name))
    return out


def load_plant_model(mujoco, xml_path, loads=()):
    """The tracker's scene, optionally with rigid boxes welded to bodies: `loads` = [(name, body, offset, kg), ...]
    = ShiftSpec.plant_loads(), every strapped mass of a condition (backpack, hands, wrist / ankle weights).
    The boxes do not collide; only their mass and inertia act."""
    welds = [tuple(w) for w in loads]
    plain = mujoco.MjModel.from_xml_path(str(xml_path))
    excludes = [] if RAW_COLLISIONS else overlapping_arm_pairs(mujoco, plain)
    if not welds and not excludes:
        return plain
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for b1, b2 in excludes:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)
    for name, body, offset, mass in welds:
        parent = spec.body(body)
        if parent is None:
            raise ValueError(f"body {body!r} not in {xml_path}")
        box = parent.add_body(name=name, pos=list(offset))
        side = max(0.05, (mass / 2000.0) ** (1.0 / 3.0))             # ~2 kg/L
        geom = box.add_geom(name=name + "_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[side / 2] * 3,
                            rgba=[0.9, 0.5, 0.1, 1.0])
        geom.mass = float(mass)
        geom.contype = 0
        geom.conaffinity = 0
    return spec.compile()


def soften_floor(mujoco, model, tc_ms: float) -> None:
    """A compliant mat: the ground plane gets the contact time constant tc (critically damped) and priority over
    the feet's own contact parameters, so that the value holds for every scene.  The robot sinks about
    g tc^2 d^2 into it (2 cm at 50 ms with the default impedance d = 0.9)."""
    planes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    if not planes:
        raise ValueError("no ground plane in the scene")
    for g in planes:
        model.geom_solref[g] = [tc_ms / 1000.0, 1.0]
        model.geom_priority[g] = 1
    for p in range(model.npair):                              # explicitly declared foot-floor pairs carry their own values
        if int(model.pair_geom1[p]) in planes or int(model.pair_geom2[p]) in planes:
            model.pair_solref[p] = [tc_ms / 1000.0, 1.0]


@dataclass
class LooseJoint:
    """A drive with free play (see the module docstring)."""
    joint: str                    # joint name
    k: float                      # coupling stiffness, N m/rad
    c: float                      # coupling damping, N m s/rad
    backlash: float               # half-width of the dead zone, rad

    @staticmethod
    def parse(text: str) -> "LooseJoint":
        """'<joint name>:<k>:<c>:<backlash>', e.g. waist_roll_joint:2000:1:0.02"""
        parts = text.split(":")
        if len(parts) != 4:
            raise ValueError(f"{text!r}: expected <joint name>:<k N m/rad>:<c N m s/rad>:<backlash rad>")
        return LooseJoint(parts[0], float(parts[1]), float(parts[2]), float(parts[3]))


def _smooth_load_fraction(t: float, start_s: float, end_s: float | None, rise_s: float, fall_s: float) -> float:
    """Smoothstep in / smoothstep out fraction in [0, 1] for a scheduled mid-motion physical load."""
    if t <= start_s:
        return 0.0
    if end_s is not None and t >= end_s:
        return 0.0
    up = 1.0 if rise_s <= 0.0 else min(max((t - start_s) / rise_s, 0.0), 1.0)
    up = up * up * (3.0 - 2.0 * up)
    if end_s is None:
        return up
    down = 1.0 if fall_s <= 0.0 else min(max((end_s - t) / fall_s, 0.0), 1.0)
    down = down * down * (3.0 - 2.0 * down)
    return min(up, down)


class SimRobot:
    lockstep = True
    real = False

    def __init__(self, tracker, *, noise: str = "D1", seed: int = 0, stand_height: float | None = None,
                 viewer: bool = False, realtime: bool = False, loop_delay_ms: float = 0.0, loop_jitter_ms: float = 0.0,
                 loads=(), scheduled_loads=(), floor_tc_ms: float = 0.0, loose_joints=(), sat_500hz: bool = False):
        """loads: ShiftSpec.plant_loads() (static welded masses); scheduled_loads: ShiftSpec.scheduled_loads (mid-motion
        step loads applied via qfrc_applied); floor_tc_ms: soft mat; loose_joints: LooseJoint objects or text;
        sat_500hz: emulate the X2 500 Hz bridge torque-ceiling saturation (zero-gain + feedforward with hysteresis)."""
        import mujoco
        self.mj = mujoco
        self.spec = tracker.robot
        nj, joints = self.spec.nj, self.spec.joints
        self.scene_xml = tracker.scene_xml
        self.model = load_plant_model(mujoco, tracker.scene_xml, loads)
        if floor_tc_ms > 0:
            soften_floor(mujoco, self.model, floor_tc_ms)
        self.model.opt.timestep = float(tracker.sim_dt)
        self.data = mujoco.MjData(self.model)
        self.dt = float(tracker.sim_dt)
        self.substeps = int(round(float(tracker.control_dt) / self.dt))
        self.sample_every = max(1, int(round(0.002 / self.dt)))
        self.qadr = np.asarray([int(self.model.joint(n).qposadr[0]) for n in joints])
        self.vadr = np.asarray([int(self.model.joint(n).dofadr[0]) for n in joints])
        act_of_joint = {int(self.model.actuator_trnid[a][0]): a for a in range(self.model.nu)}
        self.act = np.asarray([act_of_joint[int(self.model.joint(n).id)] for n in joints])
        self.tau_max = np.asarray(tracker.tau_max, dtype=np.float64)
        self._tau_limit_scale = np.ones(nj, dtype=np.float64)
        self.sat_500hz = bool(sat_500hz)
        self._sat_mask = np.zeros(nj, dtype=bool)
        self._sat_cmd = None
        self._scheduled = []
        for ld in (scheduled_loads or ()):
            bid = int(self.model.body(ld["body"]).id)
            self._scheduled.append({
                "body_id": bid,
                "offset": np.asarray(ld["offset"], dtype=np.float64),
                "kg": float(ld["kg"]),
                "start_s": float(ld["start_s"]),
                "end_s": None if ld.get("end_s") is None else float(ld["end_s"]),
                "rise_s": float(ld.get("rise_s", 0.15)),
                "fall_s": float(ld.get("fall_s", 0.15)),
            })
        self._t_motion: float | None = None
        self.kp_hold, self.kd_hold = tracker.kp.copy(), tracker.kd.copy()
        self.default_q = np.asarray(tracker.default_q, dtype=np.float64)
        self.noise, self.seed = noise, int(seed)
        self.lv = dict(NOISE[noise])
        self.rng = np.random.default_rng(int(seed))
        lv = self.lv
        self.tau_scale = 1.0 + lv["a"] * self.rng.uniform(-1.0, 1.0, nj)
        self.tau_bias = lv["b"] * self.tau_max * self.rng.uniform(-1.0, 1.0, nj)
        self.acc_bias = lv["b_acc"] * self.rng.uniform(-1.0, 1.0, 3)
        self.r_imu = np.asarray(self.spec.imu_pos, dtype=np.float64)
        # The paper's benchmark applies a command the instant its control frame starts.  A real loop needs time to
        # compute and transmit it (estimator + tracker + adapter + DDS: about 4-9 ms on the laptop), during which the
        # drivers still hold the previous command.  loop_delay_ms (+ uniform jitter) emulates that in lock-step.
        self.loop_delay = float(loop_delay_ms) / 1000.0
        self.loop_jitter = float(loop_jitter_ms) / 1000.0
        self.agg = FrameAggregator(nj, self.spec.imu_pos)
        self.delay = DelayLine()
        self.cmd = Command(self.default_q.copy(), self.kp_hold.copy(), self.kd_hold.copy(), np.zeros(nj))
        self.t = 0.0
        self._steps = 0
        self._tau_acc = np.zeros(nj); self._tau_n = 0
        self.sat_fraction = 0.0
        self.viewer = None
        self.realtime = bool(realtime)
        self._want_viewer = bool(viewer)
        self.stand_height = stand_height
        self.loose_joints = [LooseJoint.parse(x) if isinstance(x, str) else x for x in loose_joints]
        self._loose = []                                      # per loose joint: parameters and the motor-side state
        for lj in self.loose_joints:
            if lj.joint not in joints:
                raise ValueError(f"loose joint {lj.joint!r} is not a joint of {self.spec.name}")
            j = self.spec.index(lj.joint)
            rotor = float(self.model.dof_armature[self.vadr[j]])
            if rotor <= 0.0:
                raise ValueError(f"loose joint {lj.joint!r}: the model gives this joint no armature (rotor inertia)")
            self.model.dof_armature[self.vadr[j]] = 1e-4      # the rotor inertia now lives on the motor side
            self._loose.append(dict(j=j, k=lj.k, c=lj.c, b=lj.backlash, jm=rotor, th=0.0, om=0.0))
        self._loose_sub = max(1, int(round(self.dt / 0.0002)))    # the stiff coupling is integrated at 0.2 ms

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        self._tau_limit_scale[:] = 1.0
        self._sat_mask[:] = False
        self._sat_cmd = None
        self._t_motion = None
        d.qpos[:] = 0.0
        d.qpos[2] = 0.79 if self.stand_height is None else float(self.stand_height) + 0.002
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = self.default_q
        d.qvel[:] = 0.0
        mj.mj_forward(m, d)
        for f in self._loose:
            f["th"], f["om"] = float(d.qpos[self.qadr[f["j"]]]), 0.0
        self._v_prev = d.qvel[0:3].copy(); self._w_prev = d.qvel[3:6].copy()
        if self._want_viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(m, d)
            try:                                              # follow the root body, so walking motions stay in view
                self.viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
                self.viewer.cam.trackbodyid = int(m.body(self.spec.root_body).id)
                self.viewer.cam.distance, self.viewer.cam.elevation, self.viewer.cam.azimuth = 3.0, -12.0, 130.0
            except Exception:
                pass
        self._wall0 = time.perf_counter() - self.t

    def stop(self, damping: bool = True) -> None:
        if self.viewer is not None:
            if self.realtime:
                time.sleep(1.5)                               # leave the final pose on screen for a moment
            self.viewer.close()
            self.viewer = None

    def set_accel_bias(self, bias_body: np.ndarray) -> None:
        self.agg.acc_bias = self.agg.acc_bias + np.asarray(bias_body, dtype=np.float64)

    def set_motion_time(self, t_motion: float | None) -> None:
        self._t_motion = None if t_motion is None else float(t_motion)

    def set_torque_limit_scale(self, scale: np.ndarray | None) -> None:
        if scale is None:
            self._tau_limit_scale[:] = 1.0
            self._sat_mask[:] = False
        else:
            self._tau_limit_scale[:] = np.clip(np.asarray(scale, dtype=np.float64), 0.05, 1.0)

    def describe(self) -> dict:
        return {"kind": "sim", "scene": str(self.scene_xml), "sim_dt": self.dt, "noise": self.noise, "seed": self.seed,
                "loop_delay_ms": 1e3 * self.loop_delay, "loop_jitter_ms": 1e3 * self.loop_jitter,
                "loose_joints": [asdict(lj) for lj in self.loose_joints], "raw_collisions": RAW_COLLISIONS,
                "sat_500hz": self.sat_500hz}

    # ------------------------------------------------------------------ interface
    def write(self, cmd: Command, delay_s: float = 0.0, not_before_s: float = 0.0) -> None:
        loop = self.loop_delay + (self.loop_jitter * float(self.rng.uniform(-1.0, 1.0)) if self.loop_jitter > 0 else 0.0)
        due = max(self.t + max(loop, 0.0), self.t + max(float(not_before_s), 0.0)) + max(float(delay_s), 0.0)
        self.delay.push(due, cmd.copy())

    def _apply_scheduled_loads(self, t_m: float) -> None:
        d = self.data
        d.qfrc_applied[:] = 0.0
        if not self._scheduled:
            return
        grav = np.asarray(self.model.opt.gravity, dtype=np.float64)
        zero_t = np.zeros(3, dtype=np.float64)
        for ld in self._scheduled:
            frac = _smooth_load_fraction(t_m, ld["start_s"], ld["end_s"], ld["rise_s"], ld["fall_s"])
            if frac <= 0.0:
                continue
            bid = ld["body_id"]
            rot = np.asarray(d.xmat[bid], dtype=np.float64).reshape(3, 3)
            point = np.asarray(d.xpos[bid], dtype=np.float64) + rot @ ld["offset"]
            self.mj.mj_applyFT(self.model, d, ld["kg"] * grav * frac, zero_t, point, bid, d.qfrc_applied)

    def read_frame(self) -> FramePacket:
        mj, m, d, lv, rng = self.mj, self.model, self.data, self.lv, self.rng
        nj = self.spec.nj
        sat = 0
        tau_cap = self.tau_max * self._tau_limit_scale
        cap_active = bool(np.any(self._tau_limit_scale < 1.0 - 1e-9))
        zero_torque = np.zeros(3, dtype=np.float64)
        for sub in range(self.substeps):
            due = self.delay.due(self.t)
            if due is not None:
                self.cmd = due
            c = self.cmd
            q_m = d.qpos[self.qadr] + lv["s_q"] * rng.standard_normal(nj)
            dq_m = d.qvel[self.vadr] + lv["s_qd"] * rng.standard_normal(nj)
            if self.sat_500hz and cap_active:
                # Re-evaluate the 500 Hz bridge saturation rule on sample_every ticks (every 2 ms, or every physics step
                # when sim_dt >= 2 ms) using zero-gain + feedforward clamping with hysteresis.
                if self._sat_cmd is None or self._steps % self.sample_every == 0:
                    tau_pred = c.kp * (c.q - q_m) - c.kd * dq_m + c.tau
                    capped = self._tau_limit_scale < 1.0 - 1e-9
                    enter = np.abs(tau_pred) > tau_cap
                    stay = self._sat_mask & (np.abs(tau_pred) >= 0.95 * tau_cap)
                    self._sat_mask = (enter | stay) & capped
                    kp_e = np.where(self._sat_mask, 0.0, c.kp)
                    kd_e = np.where(self._sat_mask, 0.0, c.kd)
                    tau_e = np.where(self._sat_mask, np.copysign(tau_cap, tau_pred), c.tau)
                    self._sat_cmd = Command(c.q, kp_e, kd_e, tau_e)
                ce = self._sat_cmd
                torque = ce.kp * (ce.q - q_m) - ce.kd * dq_m + ce.tau
                sat += int(np.count_nonzero(self._sat_mask | (np.abs(torque) > self.tau_max)))
                applied = np.clip(torque, -self.tau_max, self.tau_max)
            else:
                self._sat_cmd = None
                torque = c.kp * (c.q - q_m) - c.kd * dq_m + c.tau
                sat += int(np.count_nonzero(np.abs(torque) > tau_cap))
                applied = np.clip(torque, -tau_cap, tau_cap)
            link = applied.copy() if self._loose else applied   # the torque that reaches the link of each joint
            for f in self._loose:                             # motor-side dynamics of the loose drives
                j = f["j"]
                ql, dql = float(d.qpos[self.qadr[j]]), float(d.qvel[self.vadr[j]])
                h = self.dt / self._loose_sub
                acc_m = acc_c = 0.0
                for _ in range(self._loose_sub):
                    gap = f["th"] - ql
                    on = abs(gap) > f["b"]
                    tau_c = (f["k"] * (gap - math.copysign(f["b"], gap)) + f["c"] * (f["om"] - dql)) if on else 0.0
                    tau_m = float(np.clip(c.kp[j] * (c.q[j] - f["th"]) - c.kd[j] * f["om"] + c.tau[j], -tau_cap[j], tau_cap[j]))
                    f["om"] += h * (tau_m - tau_c) / f["jm"]
                    f["th"] += h * f["om"]
                    acc_m += tau_m; acc_c += tau_c
                applied[j] = acc_m / self._loose_sub          # what the drive reports: its motor torque
                link[j] = acc_c / self._loose_sub             # what moves the link: the coupling torque
            if self._scheduled:
                if self._t_motion is not None:
                    self._apply_scheduled_loads(self._t_motion + sub * self.dt)
                else:
                    d.qfrc_applied[:] = 0.0
            d.ctrl[self.act] = link
            mj.mj_step(m, d)
            self.t += self.dt
            self._steps += 1
            self._tau_acc += applied; self._tau_n += 1
            if self._steps % self.sample_every == 0:
                self._emit_sample()
        self.sat_fraction = sat / (self.substeps * nj)
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime:                                     # pace to wall-clock time (only for watching)
            ahead = self._wall0 + self.t - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
        return self.agg.pop()

    def _emit_sample(self) -> None:
        d, lv, rng = self.data, self.lv, self.rng
        nj = self.spec.nj
        dt_s = self.dt * self.sample_every
        R = qmat(d.qpos[3:7])
        v, w = d.qvel[0:3].copy(), d.qvel[3:6].copy()
        a_world = (v - self._v_prev) / dt_s
        alpha = (w - self._w_prev) / dt_s
        self._v_prev, self._w_prev = v, w
        f = R.T @ (a_world - np.array([0.0, 0.0, -9.81])) + np.cross(alpha, self.r_imu) + np.cross(w, np.cross(w, self.r_imu))
        f = f + self.acc_bias + (lv["n_acc"] / math.sqrt(dt_s)) * rng.standard_normal(3)
        quat = qnorm(qmul(d.qpos[3:7], _small_rot(lv["s_a"] * rng.standard_normal(3))))
        tau = self.tau_scale * (self._tau_acc / max(self._tau_n, 1)) + self.tau_bias + lv["s_tau"] * self.tau_max * rng.standard_normal(nj)
        self._tau_acc[:] = 0.0; self._tau_n = 0
        q_enc, dq_enc = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
        for fx in self._loose:                                # the encoder of a loose drive sits on its motor
            q_enc[fx["j"]], dq_enc[fx["j"]] = fx["th"], fx["om"]
        self.agg.push(self.t, q_enc + lv["s_q"] * rng.standard_normal(nj),
                      dq_enc + lv["s_qd"] * rng.standard_normal(nj), quat,
                      w + lv["s_g"] * rng.standard_normal(3), f, tau, nominal_dt=dt_s)

    # ------------------------------------------------------------------ ground truth (logging / metrics only)
    def truth(self) -> dict:
        d = self.data
        return {"root_pos": d.qpos[0:3].copy(), "root_quat": d.qpos[3:7].copy(), "root_linvel": d.qvel[0:3].copy(),
                "q": d.qpos[self.qadr].copy(), "dq": d.qvel[self.vadr].copy(), "sat": self.sat_fraction}
