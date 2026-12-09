"""Controllers: identity / fixed / learned tone (with AR(1) exploration and safety contract)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tone.features import JOINT_DIM, LN2, LN3, Calibration, FeatureBuilder
from tone.spec import NUM_JOINTS, PlantSpec

import os as _os
EMA_TAU_S = float(_os.environ.get("TONE_CONTRACT_EMA_S", 0.04))          # contract smoothing (s); env override for the no-contract ablation
RATE_LIMIT_LOG = float(_os.environ.get("TONE_CONTRACT_RATE", 0.15))      # max |Δlog s| per control frame (~16 %/frame)
S_MIN, S_MAX = 1.0 / 3.0, 3.0
D_MIN, D_MAX = 0.5, 2.0


class IdentityController:
    name = "factory"

    def reset(self, ctx: dict[str, Any]) -> None:
        pass

    def step(self, frame: int, obs: dict[str, Any]):
        return np.ones(NUM_JOINTS), np.ones(NUM_JOINTS)

    def episode_record(self) -> dict[str, Any]:
        return {}


class FixedController(IdentityController):
    def __init__(self, scale: float | np.ndarray, d: float = 1.0):
        self.s = np.broadcast_to(np.asarray(scale, dtype=np.float64), (NUM_JOINTS,)).copy()
        self.d = np.broadcast_to(np.asarray(d, dtype=np.float64), (NUM_JOINTS,)).copy()
        self.name = f"fixed{float(np.mean(self.s)):g}"

    def step(self, frame, obs):
        return self.s, self.d






class ToneController:
    """Learned tone: torch actor in-process (CPU, 1 thread), exploration optional."""

    name = "tone"

    def __init__(self, actor, spec: PlantSpec, calib: Calibration, *, explore: bool,
                 rho: float = math.exp(-0.02 / 0.3), seed: int = 0, record: bool = True,
                 hidden_every: int = 64, freeze_mean: np.ndarray | None = None,
                 time_shuffle: np.ndarray | None = None, effort=None, reflex_d: float = 0.0):
        import torch
        self.torch = torch
        self.actor = actor
        self.spec = spec
        self.fb = FeatureBuilder(spec, calib)
        self.explore = explore
        self.rho = rho
        self.rng = np.random.default_rng(seed)
        self.record = record
        self.hidden_every = hidden_every
        self.freeze_mean = freeze_mean          # (J,2) log-space constants: ablation
        self.time_shuffle = time_shuffle        # (T,J,2) recorded log-space schedule: ablation
        self.effort = effort                    # tone.effort.EffortFeatures or None
        self.reflex_d = float(reflex_d)         # predictive damping reflex multiplier (0 = off)
        if self.reflex_d > 0 and self.effort is not None:
            self.srs = (np.zeros(NUM_JOINTS), np.zeros(NUM_JOINTS)); self.srs_traj = None
        with torch.no_grad():
            self.sigma = torch.exp(actor.log_std).cpu().numpy().astype(np.float64)

    def reset(self, ctx: dict[str, Any]) -> None:
        torch = self.torch
        self.fb.reset(None)
        if self.effort is not None:
            self.effort.reset()
            if self.reflex_d > 0:
                self.srs = (np.zeros(NUM_JOINTS), np.zeros(NUM_JOINTS)); self.srs_traj = None
        self.h = self.actor.init_hidden(1, NUM_JOINTS)
        self.eps = np.zeros((NUM_JOINTS, 2))
        self.log_s = np.zeros(NUM_JOINTS)
        self.log_d = np.zeros(NUM_JOINTS)
        self.ema_s = np.zeros(NUM_JOINTS)
        self.ema_d = np.zeros(NUM_JOINTS)
        self.alpha = math.exp(-self.spec.control_dt / EMA_TAU_S)
        self.rec = {k: [] for k in ("fj", "fg", "mu", "a", "eps_prev", "logp", "priv")}
        self.rec_h = []          # hidden at frames multiple of hidden_every
        self.frame = 0

    def step(self, frame: int, obs: dict[str, Any]):
        torch = self.torch
        ef = None
        if self.effort is not None:
            ef = self.effort.step(obs, np.exp(self.log_s), np.exp(self.log_d))
            n_eff = int(getattr(self.actor, "joint_dim", JOINT_DIM + ef.shape[1])) - JOINT_DIM
            if 0 < n_eff < ef.shape[1]:
                ef = ef[:, :n_eff]                  # early effort actors (5 effort columns)
            if self.reflex_d > 0:               # damping against unexpected velocity around the predicted trajectory
                self.srs = (np.zeros(NUM_JOINTS), np.full(NUM_JOINTS, self.reflex_d))
                self.srs_traj = self.effort.predicted_trajectory(obs)
        fj, fg = self.fb.step(frame, obs, self.log_s, self.log_d, effort=ef)
        if self.record and frame % self.hidden_every == 0:
            self.rec_h.append(self.h[0].numpy().copy())
        with torch.no_grad():
            mu_t, self.h = self.actor.step(torch.from_numpy(fj)[None], torch.from_numpy(fg)[None], self.h)
        mu = mu_t[0].numpy().astype(np.float64)
        eps_prev = self.eps.copy()
        if self.explore:
            xi = self.rng.standard_normal((NUM_JOINTS, 2))
            self.eps = self.rho * eps_prev + math.sqrt(1.0 - self.rho ** 2) * xi
            a = mu + self.sigma * self.eps
            # marginal likelihood (colored sampling, i.i.d. surrogate: gSDE/pink-noise practice)
            logp = float(np.sum(-0.5 * ((a - mu) / self.sigma) ** 2
                                - np.log(self.sigma) - 0.5 * math.log(2 * math.pi)))
        else:
            a = mu
            logp = 0.0
        if self.freeze_mean is not None:
            a = self.freeze_mean
        if self.time_shuffle is not None:
            a = self.time_shuffle[min(frame, len(self.time_shuffle) - 1)]
        target_s = LN3 * np.tanh(a[:, 0])
        target_d = LN2 * np.tanh(a[:, 1])
        # plant-side smoothing + rate limit + bounds (safety contract)
        self.ema_s = self.alpha * self.ema_s + (1.0 - self.alpha) * target_s
        self.ema_d = self.alpha * self.ema_d + (1.0 - self.alpha) * target_d
        self.log_s = self.log_s + np.clip(self.ema_s - self.log_s, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_d = self.log_d + np.clip(self.ema_d - self.log_d, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_s = np.clip(self.log_s, math.log(S_MIN), math.log(S_MAX))
        self.log_d = np.clip(self.log_d, math.log(D_MIN), math.log(D_MAX))
        if self.record:
            r = self.rec
            r["fj"].append(fj); r["fg"].append(fg); r["mu"].append(mu.astype(np.float32))
            r["a"].append(a.astype(np.float32)); r["eps_prev"].append(eps_prev.astype(np.float32))
            r["logp"].append(logp); r["priv"].append(FeatureBuilder.privileged(obs))
        self.frame = frame + 1
        return np.exp(self.log_s), np.exp(self.log_d)

    def episode_record(self) -> dict[str, Any]:
        if not self.record or not self.rec["fj"]:
            return {}
        out = {k: np.stack(v) for k, v in self.rec.items()}
        out["logp"] = np.asarray(self.rec["logp"], dtype=np.float32)
        out["h0"] = np.stack(self.rec_h).astype(np.float32)
        out["sigma"] = self.sigma.astype(np.float32)
        out["rho"] = np.float32(self.rho)
        return out
