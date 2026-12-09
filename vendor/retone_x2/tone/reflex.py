"""Two-layer plug-in: tone layer + reflex layer on the actuation interface of a frozen tracker.

  tone layer   (co-contraction):  per-joint kappa, eta.  Taken frozen from a tone-only checkpoint with its head zeroed, i.e.
               exactly the `tone_nodelta` arm: log kappa = ln3 tanh(b) + A_fam g, log eta = ln2 tanh(b_d) + E_fam g.
  reflex layer (equilibrium shift):  a runtime network adds dq to the tracker's OUTPUT q* (downstream).  Inside one PD
               frame dq is constant, so kappa kp0 (q* + dq - q) = kappa kp0 (q* - q) + kappa kp0 dq: it is realised
               through the envs' existing feedforward hook as tau_ff = authority * tau_max * u, u in (-1, 1), and the
               equivalent dq = tau_ff / (kappa kp0) is what a robot would send as q = q* + dq.  No env change is needed.

Action channels per joint: 0 / 1 = tone pre-tanh (deterministic), 2 = reflex pre-tanh u (explored, PPO-trained).
The reflex head is zero-initialised, so an untrained actor IS the tone layer (and `reflex_off` reproduces it).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from tone.features import GLOBAL_DIM, JOINT_DIM, LN2, LN3, Calibration, FeatureBuilder
from tone.net import JointEncoder, ToneActor
from tone.policy import D_MAX, D_MIN, EMA_TAU_S, RATE_LIMIT_LOG, S_MAX, S_MIN
from tone.spec import NUM_JOINTS, PlantSpec

REFLEX_EXTRA = 3            # per-joint reflex features appended after the tone features: u_prev, dqd (accel. proxy), raw tau_hat/tau_max
REFLEX_EXTRA_V2 = 2         # feat_v2: slow drive statistics, 1 s EMA -- corr(tau_hat, tau_cmd) / E[tau_cmd^2] (-> rho - 1 for a weak
                            # motor, since the observer sees the commanded torque) and the RMS commanded torque / tau_max
STAT_TAU_S = 1.0


class ReflexActor(nn.Module):
    def __init__(self, tone_joint_dim: int = JOINT_DIM + 8, gate_alloc: bool = True, alloc_eta: bool = True,
                 eta_fam: bool = True, hidden: int = 64, heads: int = 4, authority: float = 0.3, rate: float = 0.5,
                 log_std_init: float = math.log(0.3), tone_off: bool = False, uprev_mean: bool = False,
                 feat_v2: bool = False, tone_head: bool = False, log_std_tone_init: float = math.log(0.05)):
        super().__init__()
        self.tone_head = bool(tone_head)          # a trainable residual on the tone channels (kappa, eta), same encoder
        self.tone_off = bool(tone_off)            # reflex-only arm: the tone channels are held at the factory table
        self.uprev_mean = bool(uprev_mean)        # u_prev input = the deterministic command, never the explored one
        self.feat_v2 = bool(feat_v2)
        self.tone = ToneActor(hidden=hidden, joint_dim=tone_joint_dim, gate_alloc=gate_alloc, alloc_eta=alloc_eta,
                              eta_fam=eta_fam)
        for p in self.tone.parameters():
            p.requires_grad_(False)
        self.tone_joint_dim = int(tone_joint_dim)
        self.joint_dim = self.tone_joint_dim + REFLEX_EXTRA + (REFLEX_EXTRA_V2 if self.feat_v2 else 0)
        self.hidden = hidden
        self.enc = JointEncoder(self.joint_dim, GLOBAL_DIM, hidden, heads)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.log_std = nn.Parameter(torch.full((1,), float(log_std_init)))
        self.log_std_tone = nn.Parameter(torch.full((1,), float(log_std_tone_init)), requires_grad=False)
        if self.tone_head:
            self.head_tone = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 2))
            nn.init.zeros_(self.head_tone[-1].weight)
            nn.init.zeros_(self.head_tone[-1].bias)
        self.register_buffer("meta", torch.tensor([tone_joint_dim, float(gate_alloc), float(alloc_eta), float(eta_fam),
                                                   authority, rate, hidden, float(self.tone_off), float(self.uprev_mean),
                                                   float(self.feat_v2), float(self.tone_head)], dtype=torch.float32))

    @staticmethod
    def from_tone_checkpoint(tone_state: dict, **kw) -> "ReflexActor":
        a = tone_state["arch"]                                   # (gate_alloc, alloc_eta, alloc_zero_mean, eta_fam) flags
        ga = bool(float(a[0]) > 0.5); ge = bool(float(a[1]) > 0.5) if a.numel() > 1 else False
        gf = bool(float(a[3]) > 0.5) if a.numel() > 3 else False
        assert ga, "the tone layer must be a law-coordinate (gate_alloc) checkpoint"
        tdim = JOINT_DIM + 8
        actor = ReflexActor(tone_joint_dim=tdim, gate_alloc=ga, alloc_eta=ge, eta_fam=gf, **kw)
        own = actor.tone.state_dict()
        compat = {k: v for k, v in tone_state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        actor.tone.load_state_dict(compat, strict=False)
        with torch.no_grad():                                    # tone_nodelta: the tone head is never used, zero it anyway
            actor.tone.head[-1].weight.zero_(); actor.tone.head[-1].bias.zero_()
        return actor

    @staticmethod
    def from_state(state: dict) -> "ReflexActor":
        m = state["meta"].tolist()
        m = m + [0.0] * (11 - len(m))                            # older checkpoints carry 7 or 10 meta entries
        actor = ReflexActor(tone_joint_dim=int(m[0]), gate_alloc=bool(m[1] > 0.5), alloc_eta=bool(m[2] > 0.5),
                            eta_fam=bool(m[3] > 0.5), authority=float(m[4]), rate=float(m[5]), hidden=int(m[6]),
                            tone_off=bool(m[7] > 0.5), uprev_mean=bool(m[8] > 0.5), feat_v2=bool(m[9] > 0.5),
                            tone_head=bool(m[10] > 0.5))
        st = dict(state)
        if st["meta"].numel() < 11:
            st["meta"] = actor.meta.clone()
        if "log_std_tone" not in st:
            st["log_std_tone"] = actor.log_std_tone.detach().clone()
        actor.load_state_dict(st, strict=True)
        return actor

    def init_hidden(self, B: int, J: int, device=None) -> torch.Tensor:
        return torch.zeros(B, J, self.hidden, device=device)

    def tone_mean(self, fj: torch.Tensor) -> torch.Tensor:
        """(B,J,2) tone pre-tanh means: the frozen law-coordinate tone with delta = 0 (== the tone_nodelta arm)."""
        ft = fj[..., :self.tone_joint_dim]
        zeros = torch.zeros(ft.shape[:-1], dtype=ft.dtype, device=ft.device)
        if self.tone_off:
            return torch.zeros(*ft.shape[:-1], 2, dtype=ft.dtype, device=ft.device)
        return self.tone.joint_bias + self.tone.gate_term(ft, zeros, None)

    def _enc_in(self, fj):
        """Columns hidden from the encoder only (the frozen tone layer, and the teacher, still read them)."""
        idx = getattr(self, "enc_mask_idx", None)
        if idx is None:
            return fj
        fj = fj.clone(); fj[..., idx] = 0.0
        return fj

    def step(self, fj, fg, h):
        with torch.no_grad():
            tone = self.tone_mean(fj)
        if getattr(self, "reset_each_step", False):
            h = torch.zeros_like(h)
        y, _g, h_new = self.enc.step(self._enc_in(fj), fg, h)
        u = self.head(y)                                         # (B,J,1) reflex pre-tanh
        if self.tone_head:
            tone = tone + self.head_tone(y)                      # residual on the frozen tone layer (pre-tanh)
        return torch.cat([tone, u], dim=-1), h_new

    def forward_seq(self, fj, fg, h0):
        h = h0
        out = []
        for t in range(fj.shape[1]):
            mu, h = self.step(fj[:, t], fg[:, t], h)
            out.append(mu)
        return torch.stack(out, dim=1)


class ReflexController:
    """Runs the two-layer actor in the rollout worker (CPU, 1 thread).  Exploration only on the reflex channel."""

    name = "reflex"

    def __init__(self, actor: ReflexActor, spec: PlantSpec, calib: Calibration, effort, *, explore: bool,
                 rho: float = math.exp(-0.02 / 0.2), seed: int = 0, record: bool = True, hidden_every: int = 64,
                 reflex_on: bool = True, obs_gain: float = 10.0, rho_tone: float | None = None,
                 teacher: dict | None = None, beta: float = 0.0, tone_res_on: bool | None = None,
                 teacher_cap: dict | None = None, sim_dt: float | None = None, act_on_target: bool = False,
                 teacher_exact: bool = True):
        self.actor = actor
        self.spec = spec
        self.calib = calib
        self.fb = FeatureBuilder(spec, calib)
        self.effort = effort
        self.explore = explore
        self.rho = rho
        self.rho_tone = float(rho if rho_tone is None else rho_tone)   # the tone residual explores more slowly
        self.tone_res_on = bool(reflex_on if tone_res_on is None else tone_res_on)   # head ablations: tone residual on/off
        self.teacher = teacher                     # privileged robot state (scn["robot"] or {}) -> per-frame labels
        self.beta = float(beta)
        self.teacher_exact = True
        if not teacher_exact:
            raise ValueError("The release requires the exact teacher")   # cap from the start (delays act from t = 0), friction label / rho
        if teacher is not None:
            one = np.ones(NUM_JOINTS); zero = np.zeros(NUM_JOINTS)
            self.t_rho = np.asarray(teacher.get("strength", one), dtype=np.float64)
            self.t_kps = np.asarray(teacher.get("kp_scale", one), dtype=np.float64)
            self.t_kds = np.asarray(teacher.get("kd_scale", one), dtype=np.float64)
            self.t_fric = np.asarray(teacher.get("frictionloss", zero), dtype=np.float64)
            self.t_visc = np.asarray(teacher.get("damping", zero), dtype=np.float64)
            self.t_onset = float(teacher.get("onset_s") or 0.0)
            self.t_ramp = float(teacher.get("ramp_s") or 0.0)          # drifting conditions: follow the state in force
            self.t_end = (self.t_rho.copy(), self.t_kps.copy(), self.t_kds.copy(), self.t_fric.copy(), self.t_visc.copy())
            # cap on the tone law's DELIVERED stiffness under latency (tone/teacher_caps.py);
            # None = no latency term
            from tone.teacher_caps import state_cap, state_eta_floor
            self.t_kcap = state_cap(teacher, teacher_cap, spec.kp0, spec.kd0, sim_dt)
            self.t_efloor = state_eta_floor(teacher, teacher_cap)            # damping-ratio floor under command latency
        self.rng = np.random.default_rng(seed)
        self.record = record
        self.hidden_every = hidden_every
        self.reflex_on = bool(reflex_on)
        self.tau_max = np.asarray(spec.tau_max, dtype=np.float64)
        self.authority = float(actor.meta[4]); self.rate = float(actor.meta[5])
        with torch.no_grad():
            self.sigma = float(torch.exp(actor.log_std[0]))
            self.sigma_tone = float(torch.exp(actor.log_std_tone[0]))
        self.observer_cfg = {"gain": float(obs_gain)}          # the tone gate reads the momentum observer (torque units)
        self.tau_ff = np.zeros(NUM_JOINTS)
        self.act_on_target = bool(act_on_target)                # deliver the command at the action level
        assert not self.act_on_target or self.actor.tone_head, "act_on_target needs a tone-residual actor"
        self.target_cmd = None

    def reset(self, ctx: dict[str, Any]) -> None:
        self.fb.reset(None)
        self.effort.reset()
        self.h = self.actor.init_hidden(1, NUM_JOINTS)
        self.eps = np.zeros(NUM_JOINTS)
        self.eps_t = np.zeros((NUM_JOINTS, 2))
        self.log_s = np.zeros(NUM_JOINTS); self.log_d = np.zeros(NUM_JOINTS)
        self.ema_s = np.zeros(NUM_JOINTS); self.ema_d = np.zeros(NUM_JOINTS)
        self.alpha = math.exp(-self.spec.control_dt / EMA_TAU_S)
        self.u = np.zeros(NUM_JOINTS); self.u_det = np.zeros(NUM_JOINTS); self.qd_prev = None
        self.tau_ff = np.zeros(NUM_JOINTS)
        self.st_c = np.zeros(NUM_JOINTS); self.st_p = np.zeros(NUM_JOINTS)
        self.target_cmd = None                                   # action-level delivery: the frozen tone layer's own contract state
        self.log_s0 = np.zeros(NUM_JOINTS); self.log_d0 = np.zeros(NUM_JOINTS)
        self.ema_s0 = np.zeros(NUM_JOINTS); self.ema_d0 = np.zeros(NUM_JOINTS)
        self.rec = {k: [] for k in ("fj", "fg", "mu", "a", "eps_prev", "logp", "priv", "u")}
        self.exec_teacher = self.teacher is not None and self.rng.random() < self.beta
        self.rec_h = []

    def features(self, frame: int, obs: dict[str, Any]):
        ef = self.effort.step(obs, np.exp(self.log_s), np.exp(self.log_d))
        fj, fg = self.fb.step(frame, obs, self.log_s, self.log_d, effort=ef)
        qd = np.asarray(obs["qd"], dtype=np.float64)
        dqd = np.zeros(NUM_JOINTS) if self.qd_prev is None else np.clip((qd - self.qd_prev) / self.calib.qd_typ, -4.0, 4.0) / 4.0
        self.qd_prev = qd
        raw = np.clip(np.asarray(obs.get("tau_ext_hat", np.zeros(NUM_JOINTS)), dtype=np.float64) / self.tau_max, -2.0, 2.0)
        u_in = self.u_det if self.actor.uprev_mean else self.u
        cols = [fj, u_in[:, None], dqd[:, None], raw[:, None]]
        if self.actor.feat_v2:
            tc = np.asarray(obs["tau_prev"], dtype=np.float64) / self.tau_max
            th = np.asarray(obs.get("tau_ext_hat", np.zeros(NUM_JOINTS)), dtype=np.float64) / self.tau_max
            b = math.exp(-self.spec.control_dt / STAT_TAU_S)
            self.st_c = b * self.st_c + (1.0 - b) * th * tc
            self.st_p = b * self.st_p + (1.0 - b) * tc * tc
            ratio = np.clip(self.st_c / (self.st_p + 1e-3), -1.0, 0.5)
            cols += [ratio[:, None], np.sqrt(np.clip(self.st_p, 0.0, 1.0))[:, None]]
        fj = np.concatenate(cols, axis=1).astype(np.float32)
        if getattr(self, "feat_mask", None) is not None:   # masked input columns
            fj[:, self.feat_mask] = 0.0
        return fj, fg

    def step(self, frame: int, obs: dict[str, Any]):
        fj, fg = self.features(frame, obs)
        if self.record and frame % self.hidden_every == 0:
            self.rec_h.append(self.h[0].numpy().copy())
        with torch.no_grad():
            mu_t, self.h = self.actor.step(torch.from_numpy(fj)[None], torch.from_numpy(fg)[None], self.h)
        mu = mu_t[0].numpy().astype(np.float64)                  # (J,3)
        a = mu.copy()
        eps_prev = self.eps.copy()
        logp = 0.0
        res = np.zeros((NUM_JOINTS, 2))
        if self.actor.tone_head:
            with torch.no_grad():
                base = self.actor.tone_mean(torch.from_numpy(fj)[None])[0].numpy().astype(np.float64)
            if not self.tone_res_on:                             # twin / reflex_off / reflex-head-only: frozen tone layer
                mu = mu.copy(); mu[:, :2] = base
                a = mu.copy()
            res = mu[:, :2] - base
        if self.teacher is not None:
            tgt = self._teacher_targets(frame, obs, fj)
            if self.record:
                self.rec.setdefault("tgt", []).append(tgt.astype(np.float32))
            if self.exec_teacher:
                a = tgt.copy()
        if self.explore and self.actor.tone_head:
            xt = self.rng.standard_normal((NUM_JOINTS, 2))
            self.eps_t = self.rho_tone * self.eps_t + math.sqrt(1.0 - self.rho_tone ** 2) * xt
            a[:, :2] = mu[:, :2] + self.sigma_tone * self.eps_t
            logp += float(np.sum(-0.5 * ((a[:, :2] - mu[:, :2]) / self.sigma_tone) ** 2 - math.log(self.sigma_tone)
                                 - 0.5 * math.log(2 * math.pi)))
        if self.explore:
            xi = self.rng.standard_normal(NUM_JOINTS)
            self.eps = self.rho * eps_prev + math.sqrt(1.0 - self.rho ** 2) * xi
            a[:, 2] = mu[:, 2] + self.sigma * self.eps
            logp += float(np.sum(-0.5 * ((a[:, 2] - mu[:, 2]) / self.sigma) ** 2 - math.log(self.sigma)
                                - 0.5 * math.log(2 * math.pi)))
        # tone layer: the same plant-side contract as ToneController (EMA, per-frame rate limit, box)
        target_s = LN3 * np.tanh(a[:, 0]); target_d = LN2 * np.tanh(a[:, 1])
        self.ema_s = self.alpha * self.ema_s + (1.0 - self.alpha) * target_s
        self.ema_d = self.alpha * self.ema_d + (1.0 - self.alpha) * target_d
        self.log_s = self.log_s + np.clip(self.ema_s - self.log_s, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_d = self.log_d + np.clip(self.ema_d - self.log_d, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_s = np.clip(self.log_s, math.log(S_MIN), math.log(S_MAX))
        self.log_d = np.clip(self.log_d, math.log(D_MIN), math.log(D_MAX))
        # reflex layer: bounded, rate-limited feedforward torque (== downstream dq = tau_ff / (kappa kp0))
        if not self.reflex_on:
            a[:, 2] = 0.0
        u_tgt = np.tanh(a[:, 2])
        self.u = self.u + np.clip(u_tgt - self.u, -self.rate, self.rate)
        u_det_tgt = np.tanh(mu[:, 2]) if self.reflex_on else np.zeros(NUM_JOINTS)
        self.u_det = self.u_det + np.clip(u_det_tgt - self.u_det, -self.rate, self.rate)
        self.tau_ff = self.authority * self.tau_max * self.u
        if self.record:
            r = self.rec
            r["fj"].append(fj); r["fg"].append(fg); r["mu"].append(mu.astype(np.float32))
            r["a"].append(a.astype(np.float32)); r["eps_prev"].append(eps_prev.astype(np.float32)[:, None])
            r["logp"].append(logp); r["priv"].append(FeatureBuilder.privileged(obs)); r["u"].append(self.u.astype(np.float32))
            if self.actor.tone_head:
                r.setdefault("res", []).append(res.astype(np.float32))
        if self.act_on_target:
            return self._to_target(obs, fj)
        return np.exp(self.log_s), np.exp(self.log_d)

    def _to_target(self, obs: dict[str, Any], fj: np.ndarray):
        """Action-level delivery of this frame's command (TeAR-style comparison).  The servo keeps the frozen tone
        layer's own (kappa, eta) under the same contract (EMA, rate limit, box); the plug-in's stiffness ratio and feed-forward
        reach the drivers only through the held target, q_cmd = q + g (q* - q) + tau_ff / (kp0 kappa_tone), g = kappa / kappa_tone,
        so the frame-start P-term plus feed-forward equal the servo-level command; damping and the in-frame stiffness stay the
        tone layer's.  Features, labels and the contract on the command are those of the servo-level student."""
        with torch.no_grad():
            base = self.actor.tone_mean(torch.from_numpy(fj)[None])[0].numpy().astype(np.float64)
        ts = LN3 * np.tanh(base[:, 0]); td = LN2 * np.tanh(base[:, 1])
        self.ema_s0 = self.alpha * self.ema_s0 + (1.0 - self.alpha) * ts
        self.ema_d0 = self.alpha * self.ema_d0 + (1.0 - self.alpha) * td
        self.log_s0 = self.log_s0 + np.clip(self.ema_s0 - self.log_s0, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_d0 = self.log_d0 + np.clip(self.ema_d0 - self.log_d0, -RATE_LIMIT_LOG, RATE_LIMIT_LOG)
        self.log_s0 = np.clip(self.log_s0, math.log(S_MIN), math.log(S_MAX))
        self.log_d0 = np.clip(self.log_d0, math.log(D_MIN), math.log(D_MAX))
        s0, d0 = np.exp(self.log_s0), np.exp(self.log_d0)
        q = np.asarray(obs["q"], dtype=np.float64); qt = np.asarray(obs["q_target"], dtype=np.float64)
        g = np.exp(self.log_s - self.log_s0)
        self.target_cmd = q + g * (qt - q) + self.tau_ff / (np.asarray(self.spec.kp0, dtype=np.float64) * s0)
        self.tau_ff = np.zeros(NUM_JOINTS)                     # delivered through the target, not added by the servo
        return s0, d0

    def _teacher_targets(self, frame: int, obs: dict[str, Any], fj: np.ndarray) -> np.ndarray:
        """(J,3) pre-tanh teacher action: tone channels restore the nominal delivered PD law of the frozen tone layer
        (kappa <- kappa / (rho kp_scale), eta <- eta sqrt(kp_scale) / (sqrt(rho) kd_scale)) inside the contract box;
        the reflex channel supplies what the box leaves missing (frame start) plus a smooth friction feedforward."""
        with torch.no_grad():
            base = self.actor.tone_mean(torch.from_numpy(fj)[None])[0].numpy().astype(np.float64)
        lk_t = LN3 * np.tanh(base[:, 0]); le_t = LN2 * np.tanh(base[:, 1])
        before_onset = frame * self.spec.control_dt < self.t_onset - 1e-9
        if self.t_ramp > 0.0:
            a = min(max((frame * self.spec.control_dt - self.t_onset) / self.t_ramp, 0.0), 1.0)
            r1, k1, d1, f1, v1 = self.t_end
            self.t_rho = 1.0 + a * (r1 - 1.0); self.t_kps = 1.0 + a * (k1 - 1.0); self.t_kds = 1.0 + a * (d1 - 1.0)
            self.t_fric = a * f1; self.t_visc = a * v1
        if self.t_kcap is not None:                   # latency -> the delivered law never exceeds the cap
            lk_t = np.minimum(lk_t, np.log(self.t_kcap))
        if self.t_efloor is not None:                 # command latency -> the delivered damping ratio never below the floor
            le_t = np.maximum(le_t, math.log(self.t_efloor))
        from tone.teacher import labels
        velocity = np.asarray(obs["qd"], dtype=np.float64)
        error = np.asarray(obs["q_target"], dtype=np.float64) - np.asarray(obs["q"], dtype=np.float64)
        tau_load = 0.0 if before_onset else self.t_fric * np.tanh(velocity / 0.2) + self.t_visc * velocity
        rho, kps, kds = (1., 1., 1.) if before_onset else (self.t_rho, self.t_kps, self.t_kds)
        return labels(np.exp(lk_t), np.exp(le_t), rho, kps, kds,
                      self.spec.kp0, self.spec.kd0, error, velocity, tau_load,
                      self.authority * self.tau_max)

    def episode_record(self) -> dict[str, Any]:
        if not self.record or not self.rec["fj"]:
            return {}
        out = {k: np.stack(v) for k, v in self.rec.items()}
        out["logp"] = np.asarray(self.rec["logp"], dtype=np.float32)
        out["h0"] = np.stack(self.rec_h).astype(np.float32)
        out["sigma"] = np.asarray([self.sigma], dtype=np.float32)
        out["rho"] = np.float32(self.rho)
        return out


_CACHE: dict[str, Any] = {"key": None, "actor": None}


# ---- masking named student input columns --------
def student_joint_feature_names(actor) -> list[str]:
    """Per-joint input columns of the two-head student, in order (tone/features.py FeatureBuilder + EffortFeatures + the
    reflex columns of ReflexController.features).  Checked against actor.joint_dim."""
    from tone.spec import FAMILIES
    names = ["e_tgt", "de_tgt", "dq_tgt", "qd_n", "u", "tau_prev_n", "sat", "log_s_prev", "log_d_prev",
             "patch_log", "log_tau_max", "side"] + [f"fam_{f}" for f in FAMILIES]
    names += ["eff_z", "eff_lpf_e", "eff_lps_e", "eff_lpf_ed", "eff_lps_ed", "eff_xrel", "eff_lp_tau", "eff_xrel_tau"]
    names += ["u_prev", "dqd", "raw_tau_hat"]
    if getattr(actor, "feat_v2", False):
        names += ["drive_ratio", "drive_rms"]
    assert len(names) == actor.joint_dim, (len(names), actor.joint_dim)
    return names


_MASK_CACHE: dict = {}


def feat_mask_for(actor_path: str, actor) -> np.ndarray | None:
    """Column indices to zero for a checkpoint whose run config (<dir of the checkpoint>/config.json) lists "feat_mask";
    None for every other checkpoint, which therefore runs unchanged."""
    key = str(actor_path)
    if key not in _MASK_CACHE:
        import json as _json
        from pathlib import Path as _P
        cfg_p = _P(actor_path).parent / "config.json"
        names = _json.loads(cfg_p.read_text()).get("feat_mask") if cfg_p.exists() else None
        if names:
            all_names = student_joint_feature_names(actor)
            unknown = [n for n in names if n not in all_names]
            assert not unknown, f"unknown feature names {unknown}"
            _MASK_CACHE[key] = np.asarray([all_names.index(n) for n in names], dtype=np.int64)
        else:
            _MASK_CACHE[key] = None
    return _MASK_CACHE[key]


def build_reflex_controller(cfg: dict, env, fm_loader, seed_offset: int, scn: dict | None = None):
    """Worker-side constructor."""
    import torch as _t
    key = (cfg["actor"], str(cfg.get("version")))
    if _CACHE["key"] != key:
        state = _t.load(cfg["actor"], map_location="cpu", weights_only=True)
        actor = ReflexActor.from_state(state); actor.eval()
        _CACHE.update(key=key, actor=actor)
    actor = _CACHE["actor"]
    from tone.effort import EffortFeatures
    effort = EffortFeatures(fm_loader(cfg["fm"]), env.spec, gate_tau=float(cfg.get("gate_tau") or 0.15), torque_channel=True)
    calib = Calibration.from_dict(cfg["calib"]) if cfg.get("calib") else Calibration.default()
    ctl = ReflexController(actor, env.spec, calib, effort, explore=bool(cfg.get("explore", False)),
                            rho=float(cfg.get("rho", math.exp(-0.02 / 0.2))), seed=int(cfg.get("seed", 0)) + seed_offset,
                            record=bool(cfg.get("record", True)), hidden_every=int(cfg.get("hidden_every", 64)),
                            reflex_on=bool(cfg.get("reflex_on", True)),
                            obs_gain=float((cfg.get("observer") or {}).get("gain", 10.0)),
                            rho_tone=(float(cfg["rho_tone"]) if cfg.get("rho_tone") is not None else None),
                            teacher=((scn or {}).get("robot") or {}) if cfg.get("teacher") else None,
                            beta=float(cfg.get("beta", 0.0)),
                            tone_res_on=(bool(cfg["tone_res_on"]) if cfg.get("tone_res_on") is not None else None),
                            teacher_cap=cfg.get("teacher_cap"), sim_dt=getattr(env, "SIM_DT", None),
                            act_on_target=bool(cfg.get("act_on_target", False)),
                            teacher_exact=bool(cfg.get("teacher_exact", True)))
    # Read the run-side experiment configuration for every constructed controller.
    # Never infer a variant from its filename; this also resets cached actor flags.
    import json as _json
    from pathlib import Path as _Path
    _config_path = _Path(cfg["actor"]).parent / "config.json"
    _config = _json.loads(_config_path.read_text()) if _config_path.exists() else {}
    actor.reset_each_step = bool(_config.get("reset_each_step", False))
    ctl.feat_mask = feat_mask_for(cfg["actor"], actor)
    actor.enc_mask_idx = enc_mask_for(cfg["actor"], actor)        # None unless the run's config.json lists "enc_mask"
    return ctl


_ENC_CACHE: dict = {}


def enc_mask_for(actor_path: str, actor):
    """Torch index tensor of the columns the run's config.json lists under "enc_mask", else None."""
    key = str(actor_path)
    if key not in _ENC_CACHE:
        import json as _json
        from pathlib import Path as _P
        cfg_p = _P(actor_path).parent / "config.json"
        names = _json.loads(cfg_p.read_text()).get("enc_mask") if cfg_p.exists() else None
        if names:
            all_names = student_joint_feature_names(actor)
            unknown = [n for n in names if n not in all_names]
            assert not unknown, f"unknown feature names {unknown}"
            _ENC_CACHE[key] = torch.as_tensor([all_names.index(n) for n in names], dtype=torch.long)
        else:
            _ENC_CACHE[key] = None
    return _ENC_CACHE[key]
