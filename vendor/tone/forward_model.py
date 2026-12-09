"""Nominal one-step forward model of the closed loop (tracker policy + PD + plant) used by the
predictive-impedance ("expected-trajectory") tone channel.

Input at control frame t (after the policy has produced q_target_t): a short history of proprioception and the
frame's command; output: the change of joint position / velocity over the frame under NOMINAL conditions.
Prediction error at runtime = effect of unmodelled disturbances (external force, load) -> the quantity the
impedance channel resists.  Nothing here sees external forces or loads.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from tone.spec import NUM_JOINTS

J = NUM_JOINTS
HIST = 3                     # frames of history (current + 2 previous)
# layout of one recorded state row
COLS = {"q": (0, 29), "qd": (29, 58), "q_target": (58, 87), "tau_prev": (87, 116), "root_quat": (116, 120),
        "root_angvel": (120, 123), "root_linvel": (123, 126), "foot": (126, 128), "s": (128, 157), "d": (157, 186),
        "ext_force": (186, 189), "load_mass": (189, 190), "load_frac": (190, 191)}
ROW_DIM = 191


def _quat_to_gravity(q: np.ndarray) -> np.ndarray:
    """Gravity direction in the base frame for quaternions (N,4) wxyz."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # third row of R^T applied to (0,0,-1): -(R[2,:]) -> R^T g = -[R20, R21, R22]
    r20 = 2 * (x * z - w * y); r21 = 2 * (y * z + w * x); r22 = 1 - 2 * (x * x + y * y)
    return -np.stack([r20, r21, r22], axis=1)


def frame_features(rows: np.ndarray) -> np.ndarray:
    """Per-frame feature vector (N, F) from raw rows (N, ROW_DIM); history stacking is done separately."""
    g = lambda k: rows[:, COLS[k][0]:COLS[k][1]]
    grav = _quat_to_gravity(g("root_quat"))
    return np.concatenate([g("q"), g("qd"), g("q_target") - g("q"), g("tau_prev"), grav, g("root_angvel"),
                           g("root_linvel"), g("foot"), np.log(np.maximum(g("s"), 1e-3)), np.log(np.maximum(g("d"), 1e-3))],
                          axis=1).astype(np.float32)


FRAME_DIM = 29 * 6 + 3 + 3 + 3 + 2          # 185
IN_DIM = FRAME_DIM * HIST
OUT_DIM = 2 * J                              # dq, dqd over one frame


def stack_history(feat: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """(N,F) -> (N, HIST*F) with per-episode zero-padded history (episodes given by ep ids, contiguous)."""
    out = np.zeros((len(feat), HIST * feat.shape[1]), np.float32)
    for h in range(HIST):
        shifted = np.zeros_like(feat)
        if h == 0:
            shifted[:] = feat
        else:
            shifted[h:] = feat[:-h]
            same = np.zeros(len(feat), bool); same[h:] = ep[h:] == ep[:-h]
            shifted[~same] = feat[~same] if h == 0 else 0.0
            # frames whose h-th predecessor belongs to another episode: repeat the current frame instead of zeros
            shifted[~same] = feat[~same]
        out[:, h * feat.shape[1]:(h + 1) * feat.shape[1]] = shifted
    return out


class ForwardModel(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, out_dim: int = OUT_DIM, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, out_dim))
        self.register_buffer("x_mean", torch.zeros(in_dim)); self.register_buffer("x_std", torch.ones(in_dim))
        self.register_buffer("y_mean", torch.zeros(out_dim)); self.register_buffer("y_std", torch.ones(out_dim))
        self.register_buffer("sigma_nom", torch.ones(J))     # nominal |dq error| scale per joint (validation clean)

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean


def load_forward_model(path: str | Path, device="cpu") -> ForwardModel:
    ck = torch.load(str(path), map_location=device)
    fm = ForwardModel(hidden=int(ck.get("hidden", 512)))
    fm.load_state_dict(ck["state"]); fm.eval()
    return fm


class OnlinePredictor:
    """Runtime wrapper: feed obs each control frame, get the predicted (q, qd) at the end of the frame."""

    def __init__(self, fm: ForwardModel):
        self.fm = fm; self.hist: list[np.ndarray] = []

    def reset(self):
        self.hist = []

    @staticmethod
    def row_from_obs(obs, s, d) -> np.ndarray:
        return np.concatenate([obs["q"], obs["qd"], obs["q_target"], obs["tau_prev"], obs["root_quat"], obs["root_angvel_local"],
                               obs["root_linvel_world"], np.asarray(obs["foot_force"], dtype=np.float64), s, d,
                               np.zeros(3), [0.0, 0.0]]).astype(np.float32)

    def predict(self, obs, s, d) -> tuple[np.ndarray, np.ndarray]:
        row = self.row_from_obs(obs, s, d)[None]
        f = frame_features(row)[0]
        self.hist.append(f)
        if len(self.hist) > HIST:
            self.hist.pop(0)
        frames = [self.hist[-1 - h] if h < len(self.hist) else self.hist[-1] for h in range(HIST)]   # pad with current frame (as in training)
        x = torch.from_numpy(np.concatenate(frames)[None])
        with torch.no_grad():
            y = self.fm(x)[0].numpy().astype(np.float64)
        q1 = np.asarray(obs["q"], dtype=np.float64) + y[:J]
        qd1 = np.asarray(obs["qd"], dtype=np.float64) + y[J:]
        return q1, qd1
