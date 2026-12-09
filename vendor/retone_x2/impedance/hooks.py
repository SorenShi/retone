"""Env-side wiring for the impedance package (called from the rollout loops; no-ops unless the controller asks).

A controller opts in through attributes:
  observer_cfg : dict  -> a MomentumObserver runs on the nominal model; obs["tau_ext_hat"] (canonical, N·m) is the
                          previous frame's estimate (zeros on the first frame and when no observer is requested)
  want_traces  : bool  -> FrameStats keeps per-frame joint traces (droop, observer output, privileged truth)
  tau_ff       : array -> canonical per-joint feedforward torque added to the PD torque at every substep of the frame
"""
from __future__ import annotations

import numpy as np

from tone.spec import NUM_JOINTS


def make_observer(controller, mujoco, nominal_model, nq: int, nv: int, joint_qvel_ids, canon_of_env, dt: float):
    cfg = getattr(controller, "observer_cfg", None)
    if not cfg:
        return None
    fac = getattr(controller, "onboard_factory", None)          # onboard sensing in place of the observer
    if fac is not None:
        obsv = fac(mujoco, nominal_model, nq, nv, joint_qvel_ids, canon_of_env, dt)
        controller.observer = obsv
        return obsv
    from impedance.observer import MomentumObserver
    obsv = MomentumObserver(mujoco, nominal_model, nq, nv, joint_qvel_ids, canon_of_env, dt,
                            gain=float(cfg.get("gain", 10.0)), mdot=bool(cfg.get("mdot", True)))
    controller.observer = obsv                 # model-based baselines read the nominal model / Jacobians through it
    return obsv


def observe_frame(obsv, stats, frame: int, sim_model, data, ctrl_env, mujoco, nv: int, joint_qvel_ids, canon_of_env):
    """Advance the observer with the torque applied over the frame; record traces; return the canonical estimate."""
    est = obsv.step(data, ctrl_env)
    if stats.traces_on:
        stats.tau_ext_hat[frame] = est["tau_hat"]; stats.base_ext_hat[frame] = est["base_hat"]
        from impedance.observer import external_truth
        ext, con, bext, bcon = external_truth(mujoco, sim_model, data, nv, joint_qvel_ids, canon_of_env)
        stats.tau_ext_true[frame] = ext; stats.tau_contact_true[frame] = con
        stats.base_ext_true[frame] = bext; stats.base_contact_true[frame] = bcon
    return est["tau_hat"]


def frame_tau_ff(controller, mu_of_src=None, n_env: int = NUM_JOINTS):
    """Canonical feedforward torque of the controller mapped to the env's actuator order (None when absent/zero)."""
    tff = getattr(controller, "tau_ff", None)
    if tff is None:
        return None
    tff = np.asarray(tff, dtype=np.float64)
    if not np.any(tff):
        return None
    if mu_of_src is None:
        return tff.copy()
    out = np.zeros(n_env); out[np.asarray(mu_of_src, dtype=np.int64)] = tff
    return out
