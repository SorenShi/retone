"""ToneNet: per-joint GRU + cross-joint attention; actor (2 outputs/joint) and critic."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tone.features import EFFORT_DIM, GLOBAL_DIM, JOINT_DIM, PRIV_DIM
from tone.spec import FAMILIES, FAMILY_IDS, NUM_JOINTS
EFFORT_SLOW_E = JOINT_DIM + 2           # column of |lp_slow(e)| inside an effort-augmented joint feature vector
EFFORT_XREL = JOINT_DIM + 5             # column of the whole-body relative rise x_rel (same value on every joint)
EFFORT_XREL_TAU = JOINT_DIM + 7         # torque-unit relative rise (momentum observer channel); present iff joint_dim == JOINT_DIM + 8

LN3 = math.log(3.0)
LN2 = math.log(2.0)


class JointEncoder(nn.Module):
    def __init__(self, fj: int, fg: int, hidden: int, heads: int):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Sequential(nn.Linear(fj + fg, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.glob = nn.Linear(fg, hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.ln2 = nn.LayerNorm(hidden)

    def step(self, fj: torch.Tensor, fg: torch.Tensor, h: torch.Tensor):
        """fj (B,J,Fj) fg (B,Fg) h (B,J,H) -> y (B,J,H), g (B,H), h_new (B,J,H)."""
        B, J, _ = fj.shape
        x = torch.cat([fj, fg[:, None, :].expand(B, J, fg.shape[-1])], dim=-1)
        x = self.inp(x)
        h_new = self.gru(x.reshape(B * J, -1), h.reshape(B * J, -1)).reshape(B, J, -1)
        g = self.glob(fg)[:, None, :]
        tokens = torch.cat([h_new, g], dim=1)
        a, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.ln1(tokens + a)
        tokens = self.ln2(tokens + self.ff(tokens))
        return tokens[:, :J], tokens[:, J], h_new


class ToneActor(nn.Module):
    """joint_dim = JOINT_DIM or JOINT_DIM + EFFORT_DIM (effort-augmented features).  With the effort block the
    actor also carries a structured 'effort head': per joint family a signed saturating map of the slow prediction-error
    magnitude, h(x) = a * x / (1 + x / c), added to the pre-tanh mean (zero-init => identity)."""

    ETA_AMP = 0.35        # option: learned damping schedule, |dlog eta| <= ETA_AMP at full gate (the law has no eta schedule)

    def __init__(self, hidden: int = 64, heads: int = 4, log_std_init: float = math.log(0.15), joint_dim: int = JOINT_DIM,
                 gate_alloc: bool = False, alloc_eta: bool = False, alloc_zero_mean: bool = False, eta_fam: bool = False):
        super().__init__()
        self.joint_dim = joint_dim
        # "gate-alloc": the network is written in the derived law's coordinates.  log kappa_j = ln3 tanh(b_j) + A_fam(j) (1 + delta_j) g,
        # with g the law's gate on the torque-unit relative rise, A_fam in log-kappa units (warm-started at the law's amplitude),
        # delta_j in [-1/2, 1/2] from the recurrent head (zero-init).  The free pre-tanh residual is removed: the network can only
        # act while the law's gate is open, and A_fam = A, delta = 0 IS the derived law (mogate) exactly.
        self.gate_alloc = bool(gate_alloc) and joint_dim > JOINT_DIM
        self.alloc_eta = bool(alloc_eta) and self.gate_alloc
        # the allocation head can only redistribute the gated stiffening across joints (A-weighted zero mean per frame),
        # never scale it -- the level stays with the law and A_fam, so delta cannot buy smoothness by shrinking
        self.alloc_zero_mean = bool(alloc_zero_mean) and self.gate_alloc
        self.eta_fam = bool(eta_fam) and self.gate_alloc                                   # eff_a[:, 1] is a per-family damping amplitude
        self.register_buffer("arch", torch.tensor([float(self.gate_alloc), float(self.alloc_eta), float(self.alloc_zero_mean), float(self.eta_fam)]))   # read by the worker
        self.enc = JointEncoder(joint_dim, GLOBAL_DIM, hidden, heads)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, (2 if self.alloc_eta else 1) if self.gate_alloc else 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.log_std = nn.Parameter(torch.full((2,), log_std_init))
        self.joint_bias = nn.Parameter(torch.zeros(NUM_JOINTS, 2))   # tonic (slow) component
        self.hidden = hidden
        self.use_effort = joint_dim > JOINT_DIM          # any effort block (5 columns in early checkpoints, 6 since)
        if self.use_effort:
            # Whole-body load gate: x_glob = robust max (top-4 mean over joints) of the slow prediction-error magnitude
            # (clean episodes ~0.12-0.25 incl. exploration, heavy loads ~0.4-0.6 on the loaded joints);
            # h_j = a_fam(j) * sigmoid((x_glob - x0) / w) in [0, a]; a >= 0 (load -> stiffer, per the oracle).
            self.eff_a = nn.Parameter(torch.zeros(len(FAMILIES), 2))                      # gain per family (s, d), [0, 0.7]
            self.eff_x0 = nn.Parameter(torch.full((len(FAMILIES), 2), 0.60))               # gate centre on x_rel (relative rise)
            self.eff_w = 0.20
            self.register_buffer("fam_ids", torch.as_tensor(FAMILY_IDS, dtype=torch.long))

    def init_hidden(self, B: int, J: int, device=None) -> torch.Tensor:
        return torch.zeros(B, J, self.hidden, device=device)

    def load_state_dict(self, state_dict, strict: bool = True):
        """Tolerate the 'arch' buffer growing across versions (2 -> 3 -> 4 flags): pad/truncate it to the current size."""
        sd = dict(state_dict)
        a = sd.get("arch")
        if a is not None and a.numel() != self.arch.numel():
            b = torch.zeros_like(self.arch); n = min(int(a.numel()), int(self.arch.numel())); b[:n] = a.flatten()[:n].to(b.dtype)
            sd["arch"] = b
        if "arch" in sd and int(sd["arch"].numel()) > 3:
            sd["arch"] = sd["arch"].clone(); sd["arch"][3] = float(self.eta_fam)             # the damping-amplitude flag is decided at construction
        return super().load_state_dict(sd, strict)

    def _x_glob(self, fj):
        """Whole-body gate statistic (B,1,1): torque-unit relative rise, position relative rise or top-4 |e|, by the width of the effort block."""
        if fj.shape[-1] > EFFORT_XREL_TAU:                                                 # torque-unit (gain-invariant) relative rise
            return fj[..., EFFORT_XREL_TAU].mean(dim=-1, keepdim=True).unsqueeze(-1)
        if fj.shape[-1] > EFFORT_XREL:                                                     # position relative rise statistic
            return fj[..., EFFORT_XREL].mean(dim=-1, keepdim=True).unsqueeze(-1)            # (B,1,1) (identical across joints)
        x = fj[..., EFFORT_SLOW_E].abs()                                                   # earliest checkpoints: absolute top-4 statistic
        return x.topk(min(4, x.shape[-1]), dim=-1).values.mean(dim=-1, keepdim=True).unsqueeze(-1)

    def effort_term(self, fj):
        if not self.use_effort:
            return 0.0
        x_glob = self._x_glob(fj)
        a = self.eff_a[self.fam_ids].clamp(min=0.0); x0 = self.eff_x0[self.fam_ids]         # (J,2)
        return a * torch.sigmoid((x_glob - x0) / self.eff_w)

    def gate(self, fj):
        """The derived law's gate g in [0,1], (B,J) (one value per joint family centre; x0 is shared in practice)."""
        x0 = self.eff_x0[self.fam_ids][:, 0]                                               # (J,)
        return torch.sigmoid((self._x_glob(fj).squeeze(-1) - x0) / self.eff_w)             # (B,J)

    def gate_term(self, fj, delta, delta_eta=None):
        """Pre-tanh increment that realises log kappa_j = ln3 tanh(b_j) + A_fam(j) (1 + delta_j) g exactly, and (with eta_fam)
        log eta_j = ln2 tanh(b_dj) + E_fam(j) g [+ ETA_AMP delta_eta_j g under alloc_eta]; E_fam = eff_a[:, 1] (0 in older runs)."""
        A = self.eff_a[self.fam_ids][:, 0].clamp(min=0.0)                                  # (J,) log-kappa units
        g = self.gate(fj)                                                                  # (B,J)
        b = self.joint_bias[:, 0]                                                          # (J,) pre-tanh table
        lk = LN3 * torch.tanh(b)
        target = torch.clamp((lk + A * (1.0 + delta) * g) / LN3, -0.95, 0.95)
        inc_s = torch.atanh(target) - b
        E = self.eff_a[self.fam_ids][:, 1].clamp(min=0.0) if self.eta_fam else 0.0        # (J,) per-family damping amplitude E_fam (log eta at full gate; with eta_fam only)
        bd = self.joint_bias[:, 1]
        inc_eta = E * g + (self.ETA_AMP * delta_eta * g if delta_eta is not None else 0.0)
        target_d = torch.clamp((LN2 * torch.tanh(bd) + inc_eta) / LN2, -0.95, 0.95)
        return torch.stack([inc_s, torch.atanh(target_d) - bd], dim=-1)                    # (B,J,2)

    def step(self, fj, fg, h):
        y, _g, h_new = self.enc.step(fj, fg, h)
        if self.gate_alloc:
            out = self.head(y)
            delta = 0.5 * torch.tanh(out[..., 0])                                          # (B,J) bounded allocation correction
            if self.alloc_zero_mean:
                w = self.eff_a[self.fam_ids][:, 0].clamp(min=0.0) + 1e-6                   # (J,)
                delta = delta - (delta * w).sum(dim=-1, keepdim=True) / w.sum()            # sum_j A_j delta_j = 0
            delta_eta = torch.tanh(out[..., 1]) if self.alloc_eta else None
            return self.joint_bias + self.gate_term(fj, delta, delta_eta), h_new
        return self.head(y) + self.joint_bias + self.effort_term(fj), h_new      # pre-tanh mean (B,J,2)

    def forward_seq(self, fj, fg, h0):
        """fj (B,T,J,Fj) fg (B,T,Fg) h0 (B,J,H) -> mu (B,T,J,2)."""
        h = h0
        out = []
        for t in range(fj.shape[1]):
            mu, h = self.step(fj[:, t], fg[:, t], h)
            out.append(mu)
        return torch.stack(out, dim=1)

    @staticmethod
    def squash(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return LN3 * torch.tanh(a[..., 0]), LN2 * torch.tanh(a[..., 1])


class ToneCritic(nn.Module):
    def __init__(self, hidden: int = 96, heads: int = 4, priv_dim: int = PRIV_DIM + 4, joint_dim: int = JOINT_DIM):
        super().__init__()
        self.enc = JointEncoder(joint_dim, GLOBAL_DIM, hidden, heads)
        self.priv = nn.Sequential(nn.Linear(priv_dim, hidden), nn.ELU())
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.hidden = hidden

    def init_hidden(self, B: int, J: int, device=None) -> torch.Tensor:
        return torch.zeros(B, J, self.hidden, device=device)

    def step(self, fj, fg, priv, h):
        y, g, h_new = self.enc.step(fj, fg, h)
        pooled = y.mean(dim=1)
        v = self.head(torch.cat([pooled, g, self.priv(priv)], dim=-1))
        return v.squeeze(-1), h_new

    def forward_seq(self, fj, fg, priv, h0):
        h = h0
        out = []
        for t in range(fj.shape[1]):
            v, h = self.step(fj[:, t], fg[:, t], priv[:, t], h)
            out.append(v)
        return torch.stack(out, dim=1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
