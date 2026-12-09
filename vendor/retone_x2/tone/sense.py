"""Deployment-like sensing for the plug-in's inputs.

The plug-in (tone layer, student, RLS, oracle base) reads q, qd, the IMU, the frame's commanded torque tau_prev and the momentum-
observer residual tau_ext_hat.  On a G1 these come from motor encoders (velocity by differentiation), the IMU and tau_est
(motor current x NOMINAL torque constant), so they carry calibration errors, offsets, noise and transport delay.  This wrapper
gives the plug-in such readings; the simulator, the tracker's own observations and the driver-side PD (kHz, its own sensing)
are untouched, so any change in an arm's survival is the plug-in's sensitivity to its inputs.

Per joint j (canonical order), drawn once per episode from a seed of (sid, level), identical for every arm (paired):
  tau_meas = c_j tau_c + b_j + s_tau tau_max_j n_k     c_j ~ U[1 - a, 1 + a] (torque-constant error), b_j ~ U[-b, b] tau_max_j,
             n_k white; then delayed by D control frames (D = 0: the frame's own average).
  The observer integrates the measured torque.  For the discrete first-order momentum observer (impedance/observer.py) an
  error e_k in the joint torque it integrates moves the residual by delta_{k+1} = (1 - K dt) delta_k - K dt e_k (exact, linear),
  so tau_ext_hat_meas = tau_ext_hat + delta.  A velocity-measurement error dv enters its momentum as M dv: added as
  K I_j dv_k (I_j standing diagonal inertia incl. armature; first-order).
  q_meas = q + s_q n, qd_meas = qd + s_qd n, gyro + s_g n, attitude rotated by a small random rotation of std s_a (rad).
Base linear velocity and foot forces are NOT perturbed here: their deployable estimates
(IMU + leg kinematics) are in tone/onboard.py.
Draw order per frame is fixed (29 + 29 + 29 + 3 + 3 normals), so every arm sees the same noise at frame k.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

LEVELS: dict[str, dict[str, float]] = {
    #        tau scale  tau offset  tau noise  delay   encoder   velocity  gyro      attitude
    "S1": {"a": 0.05, "b": 0.01, "s_tau": 0.01, "D": 0, "s_q": 0.0005, "s_qd": 0.02, "s_g": 0.01, "s_a": 0.005},
    "S2": {"a": 0.10, "b": 0.02, "s_tau": 0.02, "D": 0, "s_q": 0.0010, "s_qd": 0.05, "s_g": 0.02, "s_a": 0.010},
    "S3": {"a": 0.20, "b": 0.04, "s_tau": 0.04, "D": 1, "s_q": 0.0020, "s_qd": 0.10, "s_g": 0.04, "s_a": 0.020},
}


def _standing_inertia(n: int) -> np.ndarray:
    try:
        from tone.teacher_caps import standing_inertia
        I = np.asarray(standing_inertia(), dtype=np.float64)
        if I.shape == (n,):
            return I
    except Exception:
        pass
    return np.zeros(n)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.asarray([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _small_rot(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0])
    ax = v / th
    return np.concatenate([[math.cos(th / 2.0)], math.sin(th / 2.0) * ax])


class SensedController:
    """Wraps any controller; step() hands it perturbed readings, everything else is delegated (attributes read AND written:
    the env sets controller.observer, reads tau_ff / target_cmd / observer_cfg / want_traces through the wrapper)."""

    _OWN = ("_inner", "_lv", "_seed", "_tmax", "_I", "_rng", "_c", "_b", "_delta", "_hist", "_alpha", "_K", "_level")

    def __init__(self, inner, cfg: dict, spec, sid: str):
        level = str(cfg.get("level"))
        lv = dict(LEVELS[level])
        lv.update({k: float(v) for k, v in cfg.items() if k in lv})             # explicit overrides (sweeps)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_lv", lv)
        object.__setattr__(self, "_level", level)
        h = hashlib.sha256(json.dumps(["e-sense", sid, level, int(cfg.get("seed", 0))]).encode()).digest()
        object.__setattr__(self, "_seed", int.from_bytes(h[:8], "little") % (2 ** 63 - 1))
        tm = np.maximum(np.asarray(spec.tau_max, dtype=np.float64), 1e-3)
        object.__setattr__(self, "_tmax", tm)
        object.__setattr__(self, "_I", _standing_inertia(len(tm)))
        self._init_state(float(spec.control_dt))

    def _init_state(self, dt: float) -> None:
        J = len(self._tmax)
        rng = np.random.default_rng(self._seed)
        object.__setattr__(self, "_rng", rng)
        object.__setattr__(self, "_c", 1.0 + self._lv["a"] * rng.uniform(-1.0, 1.0, J))
        object.__setattr__(self, "_b", self._lv["b"] * self._tmax * rng.uniform(-1.0, 1.0, J))
        object.__setattr__(self, "_delta", np.zeros(J))
        object.__setattr__(self, "_hist", [])
        K = float((getattr(self._inner, "observer_cfg", None) or {}).get("gain", 10.0))
        object.__setattr__(self, "_K", K)
        object.__setattr__(self, "_alpha", min(K * dt, 1.0))

    # delegation ---------------------------------------------------------------------------------------------------------
    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        if name in SensedController._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    # controller API -----------------------------------------------------------------------------------------------------
    def reset(self, ctx: dict[str, Any]) -> None:
        spec = ctx.get("spec")
        self._init_state(float(spec.control_dt) if spec is not None else 0.02)
        self._inner.reset(ctx)

    def step(self, frame: int, obs: dict[str, Any]):
        lv, rng, J = self._lv, self._rng, len(self._tmax)
        n_tau = rng.standard_normal(J); n_q = rng.standard_normal(J); n_qd = rng.standard_normal(J)
        n_g = rng.standard_normal(3); n_a = rng.standard_normal(3)
        o = dict(obs)
        tc = np.asarray(obs["tau_prev"], dtype=np.float64)
        tm = self._c * tc + self._b + lv["s_tau"] * self._tmax * n_tau
        self._hist.append(tm)                     # transport delay of D frames: the oldest of the last D + 1 readings
        if len(self._hist) > int(lv["D"]) + 1:
            self._hist.pop(0)
        t_meas = self._hist[0]
        e = t_meas - tc
        a = self._alpha
        self._delta = (1.0 - a) * self._delta - a * e
        dv = lv["s_qd"] * n_qd
        o["tau_prev"] = t_meas
        o["tau_ext_hat"] = np.asarray(obs["tau_ext_hat"], dtype=np.float64) + self._delta + self._K * self._I * dv
        o["q"] = np.asarray(obs["q"], dtype=np.float64) + lv["s_q"] * n_q
        o["qd"] = np.asarray(obs["qd"], dtype=np.float64) + dv
        o["root_angvel_local"] = np.asarray(obs["root_angvel_local"], dtype=np.float64) + lv["s_g"] * n_g
        q0 = np.asarray(obs["root_quat"], dtype=np.float64)
        qn = _qmul(q0, _small_rot(lv["s_a"] * n_a))
        o["root_quat"] = qn / np.linalg.norm(qn)
        return self._inner.step(frame, o)

    def episode_record(self):
        return self._inner.episode_record()
