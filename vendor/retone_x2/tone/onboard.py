"""Onboard sensing -- every input of the plug-in computed from what a Unitree G1 measures.

Why.  The benchmark hands the plug-in the simulator's base linear velocity and foot contact forces: the tone layer's and the
student's global features read them (tone/features.py), the forward model behind the effort features reads them
(tone/forward_model.py), and the floating-base momentum observer runs on the exact base state (impedance/observer.py).  A G1
measures neither.  OnboardController replaces, in all three places at once, every reading of the plug-in by what
a G1 host computer can compute at the frame rate:

  encoders              q + s_q n,  q_dot + s_qd n                                       (white, per frame)
  IMU                   attitude = true attitude x a small random rotation (s_a),  gyro + s_g n,
                        delta-velocity over the frame (world) = Delta v_true + (b_acc + g x dtheta_w) T + n_acc sqrt(T) n
                        (b_acc a per-episode accelerometer bias, g x dtheta_w the gravity leaking through the attitude error)
  drive torque          c tau_c + b + s_tau tau_max n, D frames late                     (the model of tone/sense.py)
  base linear velocity  Kalman filter (3 states, world frame): predict with the IMU delta-velocity, correct with leg odometry:
                        v_base = -(velocity of each foot with zero base linear velocity), from the NOMINAL model's kinematics at
                        the MEASURED joints, IMU attitude and gyro, weighted by that foot's estimated contact
  foot contact force    quasi-static estimate from the drive torque: J_leg^T w = bias_leg - tau_leg for each foot's 6-D wrench
                        (nominal model, damped least squares); the feature is |force| as in the benchmark (foot_forces)
  observer residual     impedance/observer.py on the nominal model, integrating the MEASURED torque along the ESTIMATED state

The simulator, the tracker's own observations and the driver-side PD are untouched, so a change in an arm's survival is due to
its own inputs.  The privileged obs fields (external force, load) are zeroed.  The episode's noise comes from a seed of
(sid, level, seed), identical for every arm (paired).  The first frame (before any measurement history) uses the reference
motion's root velocity expressed in the measured base frame and a nominal stance load.  Absent scn["onboard"] /
cfg["onboard"]: nothing here runs (bit-identical rows).

The env-side half (OnboardSensing) is created by impedance/hooks.make_observer in place of the MomentumObserver and exposes the
attributes model-based baselines read through controller.observer (mj, m, d, nv, jv, canon, r).  Diagnostics (estimation
errors against the simulator's truth, never fed back) go to $TONE_ONBOARD_DIAG/onboard_diag_<pid>.jsonl when that is set.

Shared sensing: one sensor stream for the whole robot.  Above, only the plug-in reads the sensors; the frozen
tracker and the driver PD read the simulator's truth, which a G1 does not offer them.  With onboard {"shared": true} the
frame's readings are computed once (OnboardController.reading) and handed to the tracker before its policy runs (encoders,
IMU attitude and gyro, and the onboard base-velocity estimate where a tracker reads one) and to the plug-in (step), and the
driver PD reads the encoders with the same white-noise levels at every physics substep (driver_sensing, its own paired seed).
Every arm is wrapped, so baselines without a plug-in run on the same sensors.  Frame 0
uses first() for the tracker's history as well.  Without "shared": only the plug-in reads the sensors, as above.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

import numpy as np

from tone.sense import LEVELS as SENSE_LEVELS, _qmul, _small_rot

G_W = np.array([0.0, 0.0, -9.81])
LEVELS: dict[str, dict[str, float]] = {
    # sensor errors of tone/sense.py S1 / S2 / S3 + accelerometer bias (m/s^2) and white-noise density (m/s^2/sqrt(Hz))
    "D1": {**SENSE_LEVELS["S1"], "b_acc": 0.05, "n_acc": 0.003},
    "D2": {**SENSE_LEVELS["S2"], "b_acc": 0.10, "n_acc": 0.006},
    "D3": {**SENSE_LEVELS["S3"], "b_acc": 0.20, "n_acc": 0.012},
}
KF_Q = 0.01            # m/s per frame: process noise of the velocity random walk (unmodelled acceleration-integration error)
KF_P0 = 0.2            # m/s: initial standard deviation
LEG_SIGMA = 0.05       # m/s: leg-odometry measurement noise at full contact (foot rolling, slip; R = sigma^2 / weight)
CONTACT_ON = 0.10      # contact weight ramps from 0.10 m g ...
CONTACT_SPAN = 0.25    # ... to 0.35 m g of estimated vertical force
WRENCH_DAMP = 1e-3     # damped least squares on J_leg^T (singular near straight legs)
BASE_Z = 0.8           # base position of the nominal model's state (M(q), bias and Jacobians do not depend on it)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
READ_KEYS = ("q", "qd", "root_quat", "root_angvel_local", "root_linvel_world", "foot_force", "tau_prev", "tau_ext_hat")


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class _State:
    """What MomentumObserver.step reads from MjData (qpos, qvel)."""

    def __init__(self, qpos: np.ndarray, qvel: np.ndarray):
        self.qpos = qpos
        self.qvel = qvel


class OnboardSensing:
    """Runs once per control frame at the frame's end (impedance/hooks.observe_frame calls step(data, ctrl_env)): reads the
    'hardware' (the simulator state through the sensor models), updates the estimator and the observer, and caches the readings
    the controller gets at the next frame."""

    def __init__(self, mujoco, model, nq: int, nv: int, joint_qvel_ids, canon_of_env, dt: float, lv: dict, seed: int,
                 tau_max_can: np.ndarray, gain: float = 10.0, mdot: bool = True, odom: bool = False, pos: str = "odom"):
        from impedance.observer import MomentumObserver
        self.mj, self.m = mujoco, model
        self.obsv = MomentumObserver(mujoco, model, nq, nv, joint_qvel_ids, canon_of_env, dt, gain=gain, mdot=mdot)
        self.dk = mujoco.MjData(model)
        self.nq, self.nv = int(nq), int(nv)
        self.jv = np.asarray(joint_qvel_ids, dtype=np.int64)
        self.jq = self.jv + 1                                   # hinge joints after the free joint: qpos index = qvel index + 1
        self.canon = np.asarray(canon_of_env, dtype=np.int64)   # canonical j -> env index
        self.dt = float(dt)
        dof_to_act = {int(model.jnt_dofadr[model.actuator_trnid[a, 0]]): a for a in range(model.nu)}
        self.act_ids = np.asarray([dof_to_act[int(d)] for d in self.jv], dtype=np.int64)
        self.lv = dict(lv)
        J = len(self.jv)
        rng = np.random.default_rng(int(seed))
        self.rng = rng
        self.rng0 = np.random.default_rng(int(seed) + 1)        # first-frame readings (before any frame end)
        tm_can = np.maximum(np.asarray(tau_max_can, dtype=np.float64), 1e-3)
        c_can = 1.0 + lv["a"] * rng.uniform(-1.0, 1.0, J)
        b_can = lv["b"] * tm_can * rng.uniform(-1.0, 1.0, J)
        self.c_can, self.b_can, self.tm_can = c_can, b_can, tm_can
        self.c_env = np.empty(J); self.c_env[self.canon] = c_can
        self.b_env = np.empty(J); self.b_env[self.canon] = b_can
        self.tm_env = np.empty(J); self.tm_env[self.canon] = tm_can
        self.b_acc = lv["b_acc"] * rng.uniform(-1.0, 1.0, 3)
        self.feet = [int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)) for n in FEET]
        root = int(model.body_rootid[self.feet[0]])               # the robot's subtree (a nominal model may hold other bodies)
        self.mg = float(np.sum(np.asarray(model.body_mass)[np.asarray(model.body_rootid) == root])) * 9.81
        self.leg_dofs = [self._chain_dofs(b) for b in self.feet]
        self.est_rows = np.concatenate([np.arange(6), self.leg_dofs[0], self.leg_dofs[1]])
        self.sole_depth = [self._sole_depth(b) for b in self.feet]
        self.hist: list[np.ndarray] = []
        self.prev_meas = None
        self.v_prev_true = None
        self.v = np.zeros(3); self.P = np.eye(3) * KF_P0 ** 2
        self.odom = bool(odom)                                  # shared sensing: base position by integrating the estimate
        self.pos = str(pos)                                     # diagnostic: "true" = simulator position, "kin" = z from legs
        assert self.pos in ("odom", "kin"), pos
        self.p = np.zeros(3)
        self.read: dict[str, Any] | None = None
        self.last = {}

    # attributes model-based baselines read through controller.observer
    @property
    def d(self):
        return self.obsv.d

    @property
    def r(self):
        return self.obsv.r

    @property
    def K(self):
        return self.obsv.K

    def _chain_dofs(self, body: int) -> np.ndarray:
        m, out = self.m, []
        b = int(body)
        while b > 0:
            for k in range(int(m.body_dofnum[b])):
                dof = int(m.body_dofadr[b]) + k
                if dof >= 6:
                    out.append(dof)
            b = int(m.body_parentid[b])
        return np.asarray(sorted(out), dtype=np.int64)

    def _sole_depth(self, body: int) -> float:
        """Depth of the foot's collision sole below the body origin (body frame z), from its sphere / box / capsule geoms."""
        m, low = self.m, []
        for g in np.flatnonzero(np.asarray(m.geom_bodyid) == int(body)):
            if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
                continue
            t, z, sz = int(m.geom_type[g]), float(m.geom_pos[g][2]), np.asarray(m.geom_size[g], dtype=np.float64)
            if t == int(self.mj.mjtGeom.mjGEOM_SPHERE):
                low.append(z - sz[0])
            elif t == int(self.mj.mjtGeom.mjGEOM_BOX):
                low.append(z - sz[2])
            elif t in (int(self.mj.mjtGeom.mjGEOM_CAPSULE), int(self.mj.mjtGeom.mjGEOM_CYLINDER)):
                low.append(z - sz[0])
        return float(min(max(-min(low), 0.0), 0.12)) if low else 0.04

    def init_velocity(self, v0: np.ndarray) -> None:
        self.v = np.asarray(v0, dtype=np.float64).copy(); self.P = np.eye(3) * KF_P0 ** 2

    def first(self, obs: dict[str, Any], ref_qpos, control_dt: float) -> dict[str, Any]:
        """Readings for frame 0 (no frame end yet): noisy joints / IMU, the reference's root velocity in the measured base frame,
        a nominal stance load; no torque history (tau_prev = 0 on every arm at frame 0)."""
        lv, r0, J = self.lv, self.rng0, len(self.jv)
        n_q = r0.standard_normal(J); n_qd = r0.standard_normal(J); n_g = r0.standard_normal(3); n_a = r0.standard_normal(3)
        quat = _qmul(np.asarray(obs["root_quat"], dtype=np.float64), _small_rot(lv["s_a"] * n_a))
        quat = quat / np.linalg.norm(quat)
        v0 = np.zeros(3)
        if ref_qpos is not None and len(ref_qpos) > 1:
            ref = np.asarray(ref_qpos, dtype=np.float64)
            v_ref = (ref[1, :3] - ref[0, :3]) / float(control_dt)
            v0 = quat_to_matrix(quat) @ (quat_to_matrix(ref[0, 3:7]).T @ v_ref)
        self.init_velocity(v0)
        out = dict(obs)
        out.update({"q": np.asarray(obs["q"], dtype=np.float64) + lv["s_q"] * n_q,
                    "qd": np.asarray(obs["qd"], dtype=np.float64) + lv["s_qd"] * n_qd,
                    "root_quat": quat,
                    "root_angvel_local": np.asarray(obs["root_angvel_local"], dtype=np.float64) + lv["s_g"] * n_g,
                    "root_linvel_world": v0.copy(), "foot_force": np.full(2, 0.5 * self.mg),
                    "tau_prev": self.c_can * np.asarray(obs["tau_prev"], dtype=np.float64) + self.b_can,
                    "tau_ext_hat": np.zeros(J)})
        if self.odom:                                            # the start pose is known (the episode's initial placement)
            self.p = np.array([0.0, 0.0, BASE_Z])
            if self.pos == "kin":
                self.dk.qpos[:self.nq] = 0.0
                self.dk.qpos[2] = BASE_Z
                self.dk.qpos[3:7] = quat
                self.dk.qpos[self.jq[self.canon]] = out["q"]
                self.mj.mj_forward(self.m, self.dk)
                self.p[2] = max(self.sole_depth[k] - (self.dk.xpos[f][2] - BASE_Z)
                                for k, f in enumerate(self.feet))
            out["root_pos_world"] = self.p.copy()
        return out

    def step(self, data, ctrl_env) -> dict[str, np.ndarray]:
        mj, m, dk, lv, rng = self.mj, self.m, self.dk, self.lv, self.rng
        J, T = len(self.jv), self.dt
        qpos = np.asarray(data.qpos[:self.nq], dtype=np.float64)
        qvel = np.asarray(data.qvel[:self.nv], dtype=np.float64)
        n_tau = rng.standard_normal(J); n_q = rng.standard_normal(J); n_qd = rng.standard_normal(J)
        n_g = rng.standard_normal(3); n_a = rng.standard_normal(3); n_acc = rng.standard_normal(3)
        # ---- sensors (env order)
        qj = qpos[self.jq] + lv["s_q"] * n_q
        vj = qvel[self.jv] + lv["s_qd"] * n_qd
        w_m = qvel[3:6] + lv["s_g"] * n_g
        dth = lv["s_a"] * n_a                                    # attitude error (body frame)
        quat = _qmul(qpos[3:7], _small_rot(dth)); quat = quat / np.linalg.norm(quat)
        tau_c = np.asarray(ctrl_env, dtype=np.float64)
        tm = self.c_env * tau_c + self.b_env + lv["s_tau"] * self.tm_env * n_tau
        self.hist.append(tm)
        if len(self.hist) > int(lv["D"]) + 1:
            self.hist.pop(0)
        t_meas = self.hist[0]
        v_true = qvel[0:3].copy()
        dv = np.zeros(3) if self.v_prev_true is None else v_true - self.v_prev_true
        self.v_prev_true = v_true
        leak = np.cross(G_W, quat_to_matrix(qpos[3:7]) @ dth)     # a_est - a ~ (R dth) x (a - g) ~ g x (R dth)
        dv_m = dv + (self.b_acc + leak) * T + lv["n_acc"] * math.sqrt(T) * n_acc
        result = self.update(qj, vj, quat, w_m, t_meas, dv_m)
        self.last["v_err"] = float(np.linalg.norm(self.v - v_true))
        self.last["p_err"] = float(np.linalg.norm(self.p - qpos[:3]))
        return result

    def update(self, qj, vj, quat, w_m, t_meas, dv_m):
        """Update from measured encoders, IMU and motor-current torque only.

        Joint/torque arrays use model order; quaternion is wxyz, gyro is body
        rad/s, and dv_m is gravity-compensated IMU delta velocity in world m/s.
        No simulator state, contacts, injected parameters or ground-truth velocity
        enters this method. The same estimator serves simulation and hardware.
        """
        mj, m, dk = self.mj, self.m, self.dk
        T = self.dt
        for value, shape in ((qj, (len(self.jv),)), (vj, (len(self.jv),)),
                             (quat, (4,)), (w_m, (3,)), (t_meas, (len(self.jv),)), (dv_m, (3,))):
            if np.shape(value) != shape or not np.isfinite(value).all():
                raise ValueError("Invalid sensor packet")
        if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
            raise ValueError("IMU quaternion must be normalized (wxyz)")
        # ---- Kalman predict
        v_est_prev = self.v.copy()
        self.v = self.v + dv_m
        self.P = self.P + np.eye(3) * KF_Q ** 2
        # ---- nominal kinematics at the measured state
        dk.qpos[:self.nq] = 0.0
        dk.qpos[2] = BASE_Z; dk.qpos[3:7] = quat; dk.qpos[self.jq] = qj
        dk.qvel[:self.nv] = 0.0
        dk.qvel[0:3] = self.v; dk.qvel[3:6] = w_m; dk.qvel[self.jv] = vj
        dk.ctrl[:] = 0.0
        dk.ctrl[self.act_ids] = t_meas
        mj.mj_forward(m, dk)
        tau_dof = np.asarray(dk.qfrc_actuator[:self.nv], dtype=np.float64)
        bias = np.asarray(dk.qfrc_bias[:self.nv], dtype=np.float64)
        # inverse dynamics over the frame: J^T w = M a + bias - tau, a = frame-mean acceleration from the IMU delta-velocity, the
        # gyro and encoder-velocity differences (consistent with the frame-mean drive torque); quasi-static on the first frame
        acc = np.zeros(m.nv)
        if self.prev_meas is not None:
            w_prev, vj_prev = self.prev_meas
            acc[0:3] = dv_m / T; acc[3:6] = (w_m - w_prev) / T; acc[self.jv] = (vj - vj_prev) / T
        self.prev_meas = (w_m.copy(), vj.copy())
        Ma = np.zeros(m.nv); mj.mj_mulM(m, dk, Ma, acc)
        # both feet's 6-D wrenches from the floating base's 6 rows and both legs' 6 rows (18 equations, 12 unknowns): a straight
        # leg's axial load hardly moves its own joints, but it moves the base rows (total force from the IMU acceleration, the
        # left / right split through the base moments) -- the contact-consistent estimate of Flacco et al. 2016
        rows = self.est_rows
        y = (Ma + bias - tau_dof)[rows]
        Jw, vorg, wfoot = [], [], []
        for fid in self.feet:
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mj.mj_jacBody(m, dk, jacp, jacr, fid)
            Jw.append(np.vstack([jacp, jacr]))                    # (6, nv): unit foot wrench -> generalized force J^T w
            vorg.append(jacp[:, 3:self.nv] @ dk.qvel[3:self.nv])  # foot origin velocity with zero base linear velocity
            wfoot.append(jacr[:, 3:self.nv] @ dk.qvel[3:self.nv])  # foot angular velocity (world)
        A = np.hstack([Jw[0][:, rows].T, Jw[1][:, rows].T])       # (18, 12)
        wr = np.linalg.solve(A.T @ A + WRENCH_DAMP * np.eye(12), A.T @ y)
        forces = [wr[0:3], wr[6:9]]
        # zero-velocity point = the centre of pressure, not the ankle origin (a foot pivoting on its toe or heel moves its origin):
        # closest point of the wrench's line of action to the origin, f x n / |f|^2 (bounded by the foot), down to the sole
        vfoot = []
        for k, (f, n) in enumerate(((wr[0:3], wr[3:6]), (wr[6:9], wr[9:12]))):
            ff = float(f @ f)
            r = np.cross(f, n) / ff if ff > (0.05 * self.mg) ** 2 else np.zeros(3)
            nr = float(np.linalg.norm(r))
            if nr > 0.15:
                r = r * (0.15 / nr)
            r = r - self.sole_depth[k] * np.array([0.0, 0.0, 1.0])
            vfoot.append(vorg[k] + np.cross(wfoot[k], r))
        weights = [float(np.clip((f[2] - CONTACT_ON * self.mg) / (CONTACT_SPAN * self.mg), 0.0, 1.0)) for f in forces]
        fqs = forces
        # ---- Kalman update: leg odometry, each foot weighted by its contact
        for w, vf in zip(weights, vfoot):
            if w > 0.05:
                Rm = np.eye(3) * (LEG_SIGMA ** 2 / w)
                K = self.P @ np.linalg.inv(self.P + Rm)
                self.v = self.v + K @ (-vf - self.v)
                self.P = (np.eye(3) - K) @ self.P
        # ---- observer on the estimated state with the measured torque
        qpos_e = dk.qpos[:self.nq].copy()
        qvel_e = dk.qvel[:self.nv].copy(); qvel_e[0:3] = self.v
        out = self.obsv.step(_State(qpos_e, qvel_e), t_meas)
        self.read = {"q": qj[self.canon], "qd": vj[self.canon], "root_quat": quat, "root_angvel_local": w_m,
                     "root_linvel_world": self.v.copy(),
                     "foot_force": np.array([float(np.linalg.norm(forces[0])), float(np.linalg.norm(forces[1]))]),
                     "tau_prev": t_meas[self.canon], "tau_ext_hat": out["tau_hat"]}
        if self.odom:                                            # leg-inertial odometry: trapezoid over the frame
            self.p = self.p + 0.5 * (v_est_prev + self.v) * T
            if self.pos == "kin" and sum(weights) > 0.1:          # height above flat ground (z = 0) from the stance legs
                zs = [self.sole_depth[k] - (float(dk.xpos[fid][2]) - BASE_Z) for k, fid in enumerate(self.feet)]
                self.p[2] = float(np.dot(weights, zs) / sum(weights))
            self.read["root_pos_world"] = self.p.copy()
        self.last = {"w": weights, "fqs": [float(np.linalg.norm(f)) for f in forces]}
        return out



class OnboardController:
    """Wraps any controller: the env builds OnboardSensing in place of its observer (onboard_factory), and step() hands the
    inner controller the onboard readings.  Attributes are delegated (read and written), like tone/sense.SensedController."""

    _OWN = ("_inner", "_lv", "_level", "_seed", "_spec", "_sid", "_tag", "_sensing", "_ref", "_diag", "_shared", "_meas", "_pos")

    def __init__(self, inner, cfg: dict, spec, sid: str, tag: str = ""):
        levels = list(cfg.get("levels") or [cfg.get("level", "D1")])
        seed = int(cfg.get("seed", 0))
        if len(levels) > 1:                                      # training mixtures: the level of this (scenario, seed)
            h = hashlib.sha256(json.dumps(["onboard-pick", sid, seed]).encode()).digest()
            level = levels[int.from_bytes(h[:4], "little") % len(levels)]
        else:
            level = levels[0]
        lv = dict(LEVELS[level])
        lv.update({k: float(v) for k, v in cfg.items() if k in lv})
        if cfg.get("enc_extra"):                                 # a noisy-encoder world (scn["sensing"]) under shared sensing:
            e_q, e_qd = (float(x) for x in cfg["enc_extra"])     # its independent noise joins the shared encoder readings, which
            lv["s_q"] = math.hypot(lv["s_q"], e_q)               # the tracker, the plug-in and the drives' PD all read
            lv["s_qd"] = math.hypot(lv["s_qd"], e_qd)
            lv["enc_extra"] = (e_q, e_qd)
        h = hashlib.sha256(json.dumps(["onboard", sid, level, seed]).encode()).digest()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_lv", lv)
        object.__setattr__(self, "_level", level)
        object.__setattr__(self, "_seed", int.from_bytes(h[:8], "little") % (2 ** 63 - 1))
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_sid", sid)
        object.__setattr__(self, "_tag", str(tag))
        object.__setattr__(self, "_sensing", None)
        object.__setattr__(self, "_ref", None)
        object.__setattr__(self, "_diag", None)
        object.__setattr__(self, "_shared", bool(cfg.get("shared", False)))   # shared sensing
        object.__setattr__(self, "_meas", None)
        object.__setattr__(self, "_pos", str(cfg.get("pos", "odom")))           # diagnostic
        if not getattr(inner, "observer_cfg", None):             # the readings come out of the observer hook
            setattr(inner, "observer_cfg", {"gain": 10.0})

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        if name in OnboardController._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def onboard_factory(self, mujoco, model, nq, nv, joint_qvel_ids, canon_of_env, dt):
        cfg = getattr(self._inner, "observer_cfg", None) or {}
        sn = OnboardSensing(mujoco, model, nq, nv, joint_qvel_ids, canon_of_env, dt, self._lv, self._seed,
                            np.asarray(self._spec.tau_max, dtype=np.float64), gain=float(cfg.get("gain", 10.0)),
                            mdot=bool(cfg.get("mdot", True)), odom=self._shared, pos=self._pos)
        self._sensing = sn
        return sn

    def reset(self, ctx: dict[str, Any]) -> None:
        self._ref = ctx.get("ref_qpos")
        self._diag = {"v_err": [], "f_err": [], "c_agree": [], "n": 0}
        self._meas = None
        self._inner.reset(ctx)

    def driver_sensing(self) -> dict[str, Any]:
        """Shared sensing: noise spec of the driver PD's encoder readings (per physics substep)."""
        return {"sigma_q": self._lv["s_q"], "sigma_qd": self._lv["s_qd"], "seed": (self._seed + 2) % (2 ** 63 - 1)}

    def reading(self, frame: int, obs: dict[str, Any]) -> dict[str, Any]:
        """Shared sensing: the frame's readings (the keys of OnboardSensing.read), computed once per frame, so that the tracker
        (the env calls this before the tracker's policy) and the plug-in (step) read the same values.  obs is the frame's
        truth (q, qd canonical, root_quat, root_angvel_local, tau_prev); first() reads it at frame 0 only."""
        if self._meas is None or self._meas[0] != frame:
            sn = self._sensing
            if sn is None:
                raise RuntimeError("onboard sensing needs the env's observer hook (impedance/hooks.make_observer)")
            m = sn.first(obs, self._ref, float(self._spec.control_dt)) if sn.read is None else sn.read
            self._meas = (frame, {k: m[k] for k in READ_KEYS + ("root_pos_world",) if k in m})
        return self._meas[1]

    def step(self, frame: int, obs: dict[str, Any]):
        sn = self._sensing
        if sn is None:
            raise RuntimeError("onboard sensing needs the env's observer hook (impedance/hooks.make_observer)")
        if self._shared:
            o = dict(obs); o.update(self.reading(frame, obs))
        elif sn.read is None:
            o = sn.first(obs, self._ref, float(self._spec.control_dt))
        else:
            o = dict(obs); o.update(sn.read)
        o["ext_force_world"] = np.zeros(3); o["load_mass_kg"] = 0.0; o["load_fraction"] = 0.0
        dg = self._diag
        if dg is not None and os.environ.get("TONE_ONBOARD_DEBUG"):       # per-frame dump for the estimator check only
            dg.setdefault("dbg", []).append(np.concatenate([np.asarray(obs["foot_force"], dtype=np.float64),
                                                            np.asarray(o["foot_force"], dtype=np.float64),
                                                            np.asarray(sn.last.get("w", [np.nan, np.nan]), dtype=np.float64),
                                                            np.asarray(sn.last.get("fqs", [np.nan, np.nan]), dtype=np.float64),
                                                            np.asarray(obs["root_linvel_world"], dtype=np.float64),
                                                            np.asarray(o["root_linvel_world"], dtype=np.float64)]))
        if dg is not None and frame > 0:
            dg["v_err"].append(float(np.linalg.norm(np.asarray(o["root_linvel_world"]) - np.asarray(obs["root_linvel_world"]))))
            ft = np.asarray(obs["foot_force"], dtype=np.float64); fe = np.asarray(o["foot_force"], dtype=np.float64)
            dg["f_err"].append(float(np.mean(np.abs(fe - ft))) / sn.mg)
            dg["c_agree"].append(float(np.mean((ft > CONTACT_ON * sn.mg) == (fe > (CONTACT_ON + 0.5 * CONTACT_SPAN) * sn.mg))))
            if sn.odom:
                dg.setdefault("p_err", []).append(float(sn.last.get("p_err", np.nan)))
        return self._inner.step(frame, o)

    def episode_record(self):
        dg, out_dir = self._diag, os.environ.get("TONE_ONBOARD_DIAG")
        if out_dir and dg is not None and dg["v_err"]:
            v = np.asarray(dg["v_err"])
            line = {"sid": self._sid, "level": self._level, "tag": self._tag, "frames": int(len(v)),
                    "v_err_mean": float(v.mean()), "v_err_rms": float(np.sqrt(np.mean(v * v))), "v_err_p95": float(np.percentile(v, 95)),
                    "f_err_mean_mg": float(np.mean(dg["f_err"])), "contact_agree": float(np.mean(dg["c_agree"]))}
            if self._shared:
                line["shared"] = True
            if dg.get("p_err"):                                  # odometry drift of the base position
                line.update(p_err_end=float(dg["p_err"][-1]), p_err_max=float(np.max(dg["p_err"])))
            try:
                with open(os.path.join(out_dir, f"onboard_diag_{os.getpid()}.jsonl"), "a") as f:
                    f.write(json.dumps(line) + "\n")
                if getattr(self._sensing, "dbg_terms", None):
                    np.save(os.path.join(out_dir, f"onboard_terms_{self._sid}.npy"), np.stack(self._sensing.dbg_terms))
                if dg.get("dbg"):
                    np.save(os.path.join(out_dir, f"onboard_dbg_{self._sid}_{self._tag[-12:].replace('#', '_')}.npy"), np.stack(dg["dbg"]))
            except OSError:
                pass
        return self._inner.episode_record()


def shared_sensing(controller):
    """Shared sensing: the controller's OnboardController when its onboard config says "shared" (the env then feeds the tracker
    and the driver PD from it), else None."""
    return controller if getattr(controller, "_shared", False) is True else None


def gyro_site_rotation(mujoco, model, sensor_name: str) -> tuple[slice, np.ndarray]:
    """Shared sensing: sensordata slice of a gyro and the rotation of its site in the floating base's frame, so that a body-frame
    angular-velocity reading w becomes the gyro's reading R^T w."""
    sid = int(model.sensor(sensor_name).id)
    assert int(model.sensor_objtype[sid]) == int(mujoco.mjtObj.mjOBJ_SITE), sensor_name
    site = int(model.sensor_objid[sid])
    body = int(model.site_bodyid[site])
    jnt = int(model.body_jntadr[body])
    assert jnt >= 0 and int(model.jnt_type[jnt]) == int(mujoco.mjtJoint.mjJNT_FREE), f"{sensor_name}: site not on the floating base"
    adr, dim = int(model.sensor_adr[sid]), int(model.sensor_dim[sid])
    return slice(adr, adr + dim), quat_to_matrix(np.asarray(model.site_quat[site], dtype=np.float64))


class SensorDataView:
    """Nominal-model kinematics reconstructed solely from the measured state.

    HGPT computes auxiliary fields even with its nonprivileged checkpoint.
    This object owns an independent nominal MjData; no simulated plant data
    or perturbed plant parameters enter the reconstruction.
    """

    _FIELDS = frozenset(("qpos", "qvel", "sensordata", "site_xmat", "xmat",
                         "xpos", "cvel", "ncon", "contact"))

    def __init__(self, mujoco, nominal_model):
        self._mj = mujoco
        self._model = nominal_model
        self._estimated = mujoco.MjData(nominal_model)

    def update(self, qpos, qvel, gyro_slice, gyro):
        self._estimated.qpos[:] = qpos
        self._estimated.qvel[:] = qvel
        self._mj.mj_forward(self._model, self._estimated)
        self._estimated.sensordata[gyro_slice] = gyro
        return self

    def __getattr__(self, name):
        if name in self._FIELDS:
            return getattr(self._estimated, name)
        raise AttributeError(f"Tracker requested non-sensor field {name!r}")
