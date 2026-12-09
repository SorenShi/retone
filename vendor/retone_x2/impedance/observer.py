"""Generalized-momentum observer on the tracker's nominal MuJoCo model (floating base included).

MuJoCo's equations of motion:  M(q) vdot = qfrc_actuator + qfrc_passive - qfrc_bias + qfrc_applied + J^T xfrc + qfrc_constraint,
so with p = M v the momentum balance over one control frame of length dt is
    p_{k+1} - p_k = int (tau_act + passive - bias + Mdot v + tau_ext) dt,
where tau_ext collects everything the nominal model does not explain (external loads/forces, contact forces).
First-order momentum observer (De Luca 2006; Haddadin et al. T-RO 2017), discretised at the control rate:
    z_{k+1} = z_k + dt (known_k + r_k),   z_0 = p_0,   known_k = tau_act,k + passive - bias + Mdot v
    r_{k+1} = K_o (p_{k+1} - z_{k+1})
r is a first-order low-pass (time constant 1/K_o) of tau_ext.  Inputs are proprioception (q, v), the torque actually
applied over the frame (frame-average of the clipped PD output; motor current on hardware) and the nominal model.
Nothing privileged is used.  The Mdot v term is evaluated by finite differences of M v (exact discrete balance up to
integration error); set mdot=False to drop it as ADAPT (Lyu et al. 2026) does.

Ground truth for diagnostics (privileged): qfrc_applied (windowed loads) + xfrc_applied mapped through mj_applyFT
(force schedules) = external non-contact generalized force; qfrc_constraint = contact / joint-limit forces.
"""
from __future__ import annotations

import numpy as np


class MomentumObserver:
    def __init__(self, mujoco, nominal_model, nq: int, nv: int, joint_qvel_ids, canon_of_env, dt: float,
                 gain: float | np.ndarray = 10.0, mdot: bool = True):
        self.mj = mujoco
        self.m = nominal_model
        self.d = mujoco.MjData(nominal_model)
        self.nq, self.nv = int(nq), int(nv)
        self.jv = np.asarray(joint_qvel_ids, dtype=np.int64)          # nv indices of the actuated joints, env order
        self.canon = np.asarray(canon_of_env, dtype=np.int64)          # canonical j -> env index (mu_of_src); x_env[canon] = canonical
        self.dt = float(dt)
        self.K = np.broadcast_to(np.asarray(gain, dtype=np.float64), (self.nv,)).copy()
        self.mdot = bool(mdot)
        dof_to_act = {int(nominal_model.jnt_dofadr[nominal_model.actuator_trnid[a, 0]]): a for a in range(nominal_model.nu)}
        self.act_ids = np.asarray([dof_to_act[int(d)] for d in self.jv], dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.z = None
        self.r = np.zeros(self.nv)
        self.v_prev = None
        self.p_prev = None
        self.pb_prev = None

    def step(self, data, ctrl_env: np.ndarray) -> dict[str, np.ndarray]:
        """data: the simulator's MjData at the end of the frame; ctrl_env: torque applied over the frame (env actuator order)."""
        mj, m, d = self.mj, self.m, self.d
        d.qpos[:self.nq] = data.qpos[:self.nq]
        d.qvel[:self.nv] = data.qvel[:self.nv]
        d.ctrl[:] = 0.0
        d.ctrl[self.act_ids] = np.asarray(ctrl_env, dtype=np.float64)
        mj.mj_forward(m, d)
        v = d.qvel[:self.nv].copy()
        p = np.zeros(self.nv); mj.mj_mulM(m, d, p, v)
        pb = (d.qfrc_passive[:self.nv] - d.qfrc_bias[:self.nv]).copy()
        act = d.qfrc_actuator[:self.nv].copy()
        if self.z is None:
            self.z = p.copy(); self.r = np.zeros(self.nv)
        else:
            mdotv = 0.0
            if self.mdot:
                Mv_prev = np.zeros(self.nv); mj.mj_mulM(m, d, Mv_prev, self.v_prev)      # M_{k+1} v_k
                mdotv = (Mv_prev - self.p_prev) / self.dt
            known = act + 0.5 * (pb + self.pb_prev) + mdotv
            self.z = self.z + self.dt * (known + self.r)
            self.r = self.K * (p - self.z)
        self.v_prev, self.p_prev, self.pb_prev = v, p, pb
        rj = self.r[self.jv]
        return {"tau_hat": rj[self.canon].copy(), "base_hat": self.r[:6].copy()}


def external_truth(mujoco, sim_model, data, nv: int, joint_qvel_ids, canon_of_env):
    """Privileged decomposition of the generalized external force at the current state (diagnostics only)."""
    q = np.asarray(data.qfrc_applied, dtype=np.float64).copy()
    xf = np.asarray(data.xfrc_applied)
    for b in np.nonzero(np.any(xf != 0.0, axis=1))[0]:
        mujoco.mj_applyFT(sim_model, data, xf[b, :3], xf[b, 3:], data.xipos[b], int(b), q)
    ext = q[:nv]
    con = np.asarray(data.qfrc_constraint, dtype=np.float64)[:nv]
    jv = np.asarray(joint_qvel_ids, dtype=np.int64); canon = np.asarray(canon_of_env, dtype=np.int64)
    return ext[jv][canon].copy(), con[jv][canon].copy(), ext[:6].copy(), con[:6].copy()
