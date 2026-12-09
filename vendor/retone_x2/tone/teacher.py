"""Eq. (2): coefficient restoration and instantaneous torque completion."""
from __future__ import annotations

import numpy as np


def restore(kappa, eta, rho, kp_scale, kd_scale, kp0, kd0, error, velocity,
            tau_load=0.0, stiffness_cap=3.0, damping_floor=0.5):
    """Return gain and feed-forward targets before temporal/authority limits.

    tau_load is an opposing plant-side load (Coulomb plus viscous friction).
    The nominal tone law has zero feed-forward, so there is no f_v parameter.
    Multiplicative restoration is exact inside the gain box. With clipping,
    the feed-forward completes the torque at this observed state only.
    """
    arrays = np.broadcast_arrays(*map(np.asarray, (kappa, eta, rho, kp_scale, kd_scale,
                                                   kp0, kd0, error, velocity, tau_load,
                                                   stiffness_cap, damping_floor)))
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Teacher inputs must be finite")
    k, e, r, ks, ds, kp, kd, err, vel, load, cap, floor = arrays
    if any(np.any(x <= 0) for x in (k, e, r, ks, ds, kp, kd, cap, floor)):
        raise ValueError("Strength, gains and limits must be positive")
    kt, et = np.minimum(k, cap), np.maximum(e, floor)
    kb = np.clip(kt / (r * ks), 1 / 3, 3)
    eb = np.clip(et * np.sqrt(ks / r) / ds, 0.5, 2)
    desired = kp * kt * err - kd * np.sqrt(kt) * et * vel
    box = kp * ks * kb * err - kd * ds * np.sqrt(kb) * eb * vel
    feedforward = (desired + load) / r - box
    return kb, eb, feedforward


def labels(kappa, eta, rho, kp_scale, kd_scale, kp0, kd0, error, velocity,
           tau_load, authority):
    """Encode the bounded teacher action, completing the representable gains."""
    kb, eb, _ = restore(kappa, eta, rho, kp_scale, kd_scale, kp0, kd0,
                        error, velocity, tau_load)
    lk = np.clip(np.log(kb) / np.log(3), -.995, .995)
    le = np.clip(np.log(eb) / np.log(2), -.995, .995)
    kb, eb = np.exp(np.log(3) * lk), np.exp(np.log(2) * le)
    desired = kp0 * kappa * error - kd0 * np.sqrt(kappa) * eta * velocity
    commanded = kp0 * kp_scale * kb * error - kd0 * kd_scale * np.sqrt(kb) * eb * velocity
    ff = (desired + tau_load) / rho - commanded
    return np.arctanh(np.stack([lk, le, np.clip(ff / authority, -.99, .99)], axis=-1))
