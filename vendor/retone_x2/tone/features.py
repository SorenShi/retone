"""Dimensionless per-joint / global features for the tone network.

All inputs arrive in canonical joint order.  Nothing here identifies the motion,
the scenario, or true external forces (those go to the privileged critic only).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tone.spec import FAMILIES, FAMILY_IDS, NUM_JOINTS, SIDES, PlantSpec

LN3 = math.log(3.0)
LN2 = math.log(2.0)
JOINT_DYN_DIM = 9  # Minimal Reference-Free: e_tgt, de_tgt, dq_tgt, qd_n, u, tau_prev_n, sat, log_s, log_d
JOINT_STATIC_DIM = 3 + len(FAMILIES)   # patch_log, log10(tau_max/50), side, family one-hot
JOINT_DIM = JOINT_DYN_DIM + JOINT_STATIC_DIM
EFFORT_DIM = 6                          # optional efference-copy effort block (tone/effort.py): z, lp_fast(e), lp_slow(e), lp_fast(ed), lp_slow(ed), x_rel
EFFORT_DIM_TORQUE = 8                   # + torque-unit channel (momentum observer): lp(tau_ext_hat)/tau_max, x_rel_tau (whole-body relative rise)
GLOBAL_DIM = 15
PRIV_DIM = 6      # ext force local (3), |F|/200, load mass/10, load fraction
ROBOT_MASS_KG = 43.477
G = 9.81


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def joint_static_features(spec: PlantSpec) -> np.ndarray:
    onehot = np.zeros((NUM_JOINTS, len(FAMILIES)), dtype=np.float64)
    onehot[np.arange(NUM_JOINTS), FAMILY_IDS] = 1.0
    static = np.concatenate([
        spec.patch_log[:, None],
        np.log10(spec.tau_max / 50.0)[:, None],
        SIDES[:, None],
        onehot,
    ], axis=1)
    assert static.shape == (NUM_JOINTS, JOINT_STATIC_DIM)
    return static


class Calibration:
    """Per-tracker clean statistics used to make features dimensionless."""

    def __init__(self, e0: np.ndarray, qd_typ: np.ndarray):
        self.e0 = np.maximum(np.asarray(e0, dtype=np.float64), 2.0e-3)
        self.qd_typ = np.maximum(np.asarray(qd_typ, dtype=np.float64), 0.05)

    def to_dict(self) -> dict:
        return {"e0": self.e0.tolist(), "qd_typ": self.qd_typ.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "Calibration":
        return Calibration(np.asarray(d["e0"]), np.asarray(d["qd_typ"]))

    @staticmethod
    def default() -> "Calibration":
        return Calibration(np.full(NUM_JOINTS, 0.05), np.full(NUM_JOINTS, 1.0))


class FeatureBuilder:
    def __init__(self, spec: PlantSpec, calib: Calibration):
        self.spec = spec
        self.calib = calib
        self.static = joint_static_features(spec)
        self.reset(None)

    def reset(self, ref_qpos: np.ndarray | None = None) -> None:
        del ref_qpos  # strictly Reference-Free (Component 1)
        self.prev_e_tgt = None
        self.prev_q_tgt = None
        self.prev_linvel = None
        self.linacc_ema = np.zeros(3)

    def step(self, frame: int, obs: dict[str, Any], log_s_prev: np.ndarray,
             log_d_prev: np.ndarray, effort: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del frame  # strictly causal, zero frame-index dependency
        spec, cal = self.spec, self.calib
        q = np.asarray(obs["q"], dtype=np.float64)
        qd = np.asarray(obs["qd"], dtype=np.float64)
        q_tgt = np.asarray(obs["q_target"], dtype=np.float64)
        e_tgt = np.clip((q_tgt - q) / cal.e0, -8.0, 8.0) / 4.0
        de_tgt = np.zeros(NUM_JOINTS) if self.prev_e_tgt is None else np.clip(
            (e_tgt - self.prev_e_tgt) * 5.0, -2.0, 2.0)
        dq_tgt = np.zeros(NUM_JOINTS) if self.prev_q_tgt is None else np.clip(
            (q_tgt - self.prev_q_tgt) / 0.5, -2.0, 2.0)
        self.prev_e_tgt = e_tgt
        self.prev_q_tgt = q_tgt.copy()
        qd_n = np.clip(qd / cal.qd_typ, -6.0, 6.0) / 3.0
        u = np.clip((spec.kp0 * (q_tgt - q) - spec.kd0 * qd) / spec.tau_max, -2.0, 2.0)
        tau_prev_n = np.clip(np.asarray(obs["tau_prev"], dtype=np.float64) / spec.tau_max, -1.2, 1.2)
        sat = (np.abs(tau_prev_n) > 0.95).astype(np.float64)
        dyn = np.stack([
            e_tgt, de_tgt, dq_tgt, qd_n, u, tau_prev_n, sat,
            log_s_prev / LN3, log_d_prev / LN2], axis=1)
        fj = np.concatenate([dyn, self.static], axis=1)
        if effort is not None:
            fj = np.concatenate([fj, np.asarray(effort, dtype=np.float64)], axis=1)

        R = quat_to_matrix(obs["root_quat"])
        gravity_local = R.T @ np.array([0.0, 0.0, -1.0])
        linvel_local = R.T @ np.asarray(obs["root_linvel_world"], dtype=np.float64)
        if self.prev_linvel is None:
            linacc = np.zeros(3)
        else:
            linacc = (linvel_local - self.prev_linvel) / spec.control_dt
        self.prev_linvel = linvel_local
        self.linacc_ema = 0.6 * self.linacc_ema + 0.4 * linacc
        base_speed = float(np.linalg.norm(linvel_local))
        foot = np.clip(np.asarray(obs["foot_force"], dtype=np.float64) / (ROBOT_MASS_KG * G), 0.0, 2.0)
        fg = np.concatenate([
            np.clip(np.asarray(obs["root_angvel_local"], dtype=np.float64) / 5.0, -2.0, 2.0),
            gravity_local,
            np.clip(linvel_local / 2.0, -2.0, 2.0),
            np.clip(self.linacc_ema / 10.0, -2.0, 2.0),
            foot,
            [min(base_speed / 2.0, 2.0)],
        ])
        assert fj.shape[0] == NUM_JOINTS and JOINT_DIM <= fj.shape[1] <= JOINT_DIM + EFFORT_DIM_TORQUE, fj.shape
        assert fg.shape == (GLOBAL_DIM,), fg.shape
        return fj.astype(np.float32), fg.astype(np.float32)

    @staticmethod
    def privileged(obs: dict[str, Any]) -> np.ndarray:
        R = quat_to_matrix(obs["root_quat"])
        f_world = np.asarray(obs.get("ext_force_world", np.zeros(3)), dtype=np.float64)
        f_local = R.T @ f_world
        mag = float(np.linalg.norm(f_world))
        return np.asarray([
            *np.clip(f_local / 200.0, -3.0, 3.0), min(mag / 200.0, 3.0),
            min(float(obs.get("load_mass_kg", 0.0)) / 10.0, 2.0),
            float(obs.get("load_fraction", 0.0)),
        ], dtype=np.float32)
