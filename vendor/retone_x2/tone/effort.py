"""Efference-copy effort features: multi-timescale statistics of the nominal forward-model prediction error.

A sustained external load or force makes the nominal one-step prediction err persistently in one direction; a brief
impact makes it err briefly.  Low-passing the (position, velocity) prediction errors at a fast and a slow time constant
gives per-joint features that encode "how much unexplained effort is acting on this joint, and for how long" without
any external-force sensing.  The tone policy maps them (through a learned monotone per-family function plus a
residual network) to stiffness / damping multipliers.  Nothing here sees privileged information.
"""
from __future__ import annotations

import math

import numpy as np

from tone.forward_model import ForwardModel, OnlinePredictor
from tone.spec import NUM_JOINTS, PlantSpec

from tone.features import EFFORT_DIM, EFFORT_DIM_TORQUE  # 6 (+2 with the torque channel): z, lp_fast(e), lp_slow(e), lp_fast(ed), lp_slow(ed), x_rel [, lp(tau_hat)/tau_max, x_rel_tau]
DEFAULT_TAUS = (0.10, 1.0)
BASELINE_WINDOW_FRAMES = 400       # 8 s: baseline = min of the slow whole-body statistic over this window


class EffortFeatures:
    """Per control frame: feed obs (+ current gain multipliers); returns (J, EFFORT_DIM) features.

    e_t   = q_t - q̂_t          prediction error realised at frame t (q̂_t predicted at t-1 from nominal dynamics)
    ed_t  = qd_t - q̂d_t
    z_t   = |e_t| / σ_nom       onset statistic (σ_nom = nominal robust error scale per joint from validation)
    lp_k  = EMA of (e / σ_nom) and (ed / σ_nom * dt) with time constants taus (fast, slow)
    """

    def __init__(self, fm: ForwardModel, spec: PlantSpec, taus=DEFAULT_TAUS, clip: float = 8.0, gate_tau: float | None = None,
                 torque_channel: bool = False):
        self.pred = OnlinePredictor(fm)
        self.gate_tau = float(gate_tau) if gate_tau else None          # gate statistic from its own (faster) EMA; None = slow channel (tau[1])
        # torque-unit channel: the env's momentum-observer estimate obs["tau_ext_hat"] (N m, canonical), low-passed at the gate
        # time constant and normalised by tau_max.  Gain-invariant: a load produces the same statistic whatever (s, d) the tone applies,
        # unlike the position-unit prediction error which shrinks as the joint stiffens (the "self-closing gate").
        self.torque_channel = bool(torque_channel)
        self.tau_max = np.maximum(np.asarray(spec.tau_max, dtype=np.float64), 1e-3)
        self.alpha_tau = math.exp(-float(spec.control_dt) / (self.gate_tau or 0.15))
        self.sigma = np.maximum(fm.sigma_nom.detach().cpu().numpy().astype(np.float64), 1e-5)
        self.dt = float(spec.control_dt)
        self.alphas = [math.exp(-self.dt / t) for t in taus]
        self.alpha_gate = math.exp(-self.dt / self.gate_tau) if self.gate_tau else None
        self.clip = clip
        self.reset()

    def reset(self) -> None:
        self.pred.reset()
        self.q_hat = None
        self.qd_hat = None
        self.lp_e = [np.zeros(NUM_JOINTS) for _ in self.alphas]
        self.lp_ed = [np.zeros(NUM_JOINTS) for _ in self.alphas]
        self.lp_gate = np.zeros(NUM_JOINTS)
        self.z = np.zeros(NUM_JOINTS)
        self.e = np.zeros(NUM_JOINTS)
        self.ed = np.zeros(NUM_JOINTS)
        self.xg_hist: list[float] = []
        self.x_rel = 0.0
        self.n_steps = 0
        self.lp_tau = np.zeros(NUM_JOINTS)
        self.xt_hist: list[float] = []
        self.x_rel_tau = 0.0
        self.x_tau = 0.0

    def step(self, obs, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        q = np.asarray(obs["q"], dtype=np.float64)
        qd = np.asarray(obs["qd"], dtype=np.float64)
        if self.q_hat is not None:
            self.e = np.clip((q - self.q_hat) / self.sigma, -self.clip, self.clip)
            self.ed = np.clip((qd - self.qd_hat) * self.dt / self.sigma, -self.clip, self.clip)
            self.z = np.abs(self.e)
            for k, a in enumerate(self.alphas):
                self.lp_e[k] = a * self.lp_e[k] + (1.0 - a) * self.e
                self.lp_ed[k] = a * self.lp_ed[k] + (1.0 - a) * self.ed
            if self.alpha_gate is not None:
                self.lp_gate = self.alpha_gate * self.lp_gate + (1.0 - self.alpha_gate) * self.e
        # whole-body slow statistic and its rise relative to a min-tracking baseline (motion- and gain-independent)
        src = self.lp_gate if self.alpha_gate is not None else self.lp_e[1]
        xg = float(np.sort(np.abs(src))[-4:].mean() / 4.0)
        self.n_steps += 1
        if self.n_steps > 40:                                  # skip the slow-EMA warm-up (~0.8 s) before tracking the baseline
            self.xg_hist.append(xg)
            if len(self.xg_hist) > BASELINE_WINDOW_FRAMES:
                self.xg_hist.pop(0)
        if len(self.xg_hist) >= 15:
            baseline = max(float(np.percentile(self.xg_hist, 20)), 0.05)
            self.x_rel = float(np.clip(xg / baseline - 1.0, -1.0, 4.0))
        else:
            self.x_rel = 0.0
        # predict the end of this frame under nominal dynamics (uses the policy's command for this frame)
        self.q_hat, self.qd_hat = self.pred.predict(obs, s, d)
        cols = [self.z / 4.0, self.lp_e[0] / 4.0, self.lp_e[1] / 4.0, self.lp_ed[0] / 4.0, self.lp_ed[1] / 4.0,
                np.full(NUM_JOINTS, self.x_rel)]
        if self.torque_channel:
            tau_hat = np.asarray(obs.get("tau_ext_hat", np.zeros(NUM_JOINTS)), dtype=np.float64)
            self.lp_tau = self.alpha_tau * self.lp_tau + (1.0 - self.alpha_tau) * tau_hat
            xt = np.abs(self.lp_tau) / self.tau_max
            self.x_tau = float(np.sort(xt)[-4:].mean())
            if self.n_steps > 40:
                self.xt_hist.append(self.x_tau)
                if len(self.xt_hist) > BASELINE_WINDOW_FRAMES:
                    self.xt_hist.pop(0)
            if len(self.xt_hist) >= 15:
                base_t = max(float(np.percentile(self.xt_hist, 20)), 0.01)
                self.x_rel_tau = float(np.clip(self.x_tau / base_t - 1.0, -1.0, 4.0))
            else:
                self.x_rel_tau = 0.0
            cols += [np.clip(self.lp_tau / self.tau_max, -2.0, 2.0), np.full(NUM_JOINTS, self.x_rel_tau)]
        return np.stack(cols, axis=1).astype(np.float32)

    def predicted_trajectory(self, obs):
        """(q0, q1, qd0, qd1) for the impedance/damping reflex term (env interpolates within the frame)."""
        return (np.asarray(obs["q"], dtype=np.float64), self.q_hat, np.asarray(obs["qd"], dtype=np.float64), self.qd_hat)
