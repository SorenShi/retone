"""What sets the per-joint stiffness, damping and feed-forward torque of each 20 ms command.

  original   the tracker's official PD table, untouched, no feed-forward (the released deployment).
  tone       the frozen ReTone tone layer alone (desired gains from effort gate, zero network residual & feed-forward).
  retone     the full ReTone adapter underneath the frozen tracker: kp = K0 kappa, kd = D0 sqrt(kappa) eta, tau_ff.

The ReTone controller object is the benchmark's tone.reflex.ReflexController built exactly as
tone.reflex.build_reflex_controller does for the paper's "ReTone" arm: gate_tau 0.15, observer gain 10, the
adapter checkpoint that assets/retone/<tracker>/selected.json names.  For the "tone" arm, the same
ReflexController is built with reflex_on=False and tone_res_on=False (the benchmark's tone-only arm).

Run-time per robot.  Each robot has its own build of the adapter code, taken from the benchmark it was trained
in (retone_deploy/paths.py RUNTIMES): vendor/ for the Unitree G1 (G1 mass in tone/features.py, G1 drives in the
gain-formula table of tone/spec.py), vendor/retone_x2/ for the AgiBot X2 Ultra (43.477 kg, the X2's drives, the
measured torque written to the actuator of each joint by name).  A tracker gets ReTone when its robot has a build
and a trained adapter is installed in assets/retone/<tracker>/ (selected.json, the actor checkpoint it names,
calib.json, fm.pt).

Plant spec.  The adapter reads K0 = kp_adapter, D0 = kd_adapter and tau_max = Tracker.adapter_tau_max(): the
torque limits of the plant it was TRAINED on (its static features and the bound of its feed-forward torque,
authority * tau_max, scale with them).  They differ from the tracker's tau_max only where the tracker runs on
another model than the adapter was trained on (MorphMimic X2 on the X2 Ultra -N: the drives' own limits stay in
tau_max, where the command is clipped).  An adapter whose selected.json records its training spec ("plant_spec":
kp0, kd0, tau_max in adapter order; the X2 one) always reads that one, so that other weights of the same tracker
(--model, with their own sidecar) cannot change it; the commanded gains stay the tracker's K0 times kappa.

Joint orders.  The adapter works on its 29 training joints (`RobotSpec.adapter_joints`): what it reads
(q, qd, q_target, the estimator's torque quantities, the reference) and what it returns (kappa, eta, tau_ff)
are in adapter order.  This module converts at its boundary; joints of the robot outside the adapter always
get the tracker's own gains and no feed-forward.  On the Unitree G1 the two orders are the same.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retone_deploy.paths import ASSETS, ROOT, RUNTIMES, asset, check_runtime, use_runtime

MODES = ("original", "tone", "retone")
KAPPA_BOX = 3.0                   # ReTone's own bound on the stiffness multiplier (1/3 .. 3)
_LN3 = math.log(3.0)
_LN2 = math.log(2.0)


def normalize_mode(retone: bool | str = False, mode: str | None = None) -> str:
    """Resolve (retone, mode) into one of MODES ('original' | 'tone' | 'retone')."""
    if mode is not None:
        m = str(mode).strip().lower()
        if m not in MODES:
            raise ValueError(f"unknown impedance mode {mode!r}; choose from {MODES}")
        return m
    if isinstance(retone, str):
        m = retone.strip().lower()
        if m in MODES:
            return m
        raise ValueError(f"unknown impedance mode {retone!r}; choose from {MODES}")
    return "retone" if retone else "original"


@dataclass
class ImpedanceOutput:
    """One control frame, robot order."""
    kp: np.ndarray
    kd: np.ndarray
    tau_ff: np.ndarray
    s: np.ndarray                 # stiffness multiplier kappa on the adapter's base table (1 outside the adapter)
    d: np.ndarray                 # damping-ratio multiplier eta
    v_s: np.ndarray | None = None # tone layer desired stiffness multiplier kappa_v (1 outside the adapter)
    v_d: np.ndarray | None = None # tone layer desired damping-ratio multiplier eta_v
    gate: float = 0.0             # tone layer whole-body gate g in [0, 1]
    effort_x_tau: float = 0.0     # momentum-observer effort y_k
    effort_base_tau: float = 0.0  # 8 s 20th-percentile baseline y_under_k
    effort_xrel_tau: float = 0.0  # relative rise epsilon_k (torque channel)
    effort_xrel: float = 0.0      # relative rise (position prediction-error channel)


# robot -> directory holding that robot's build of the ReTone run-time (tone/, impedance/)
RETONE_RUNTIMES = RUNTIMES


def retone_problem(tracker_name: str, robot: str) -> str | None:
    """Why ReTone cannot run under this tracker here, or None when it can."""
    if robot not in RETONE_RUNTIMES:
        return (f"there is no ReTone run-time for the {robot!r} robot: ReTone on {robot!r} needs that robot's build of "
                f"tone/ and impedance/ (retone_deploy/paths.py RUNTIMES) and an adapter trained for {tracker_name!r} "
                f"in assets/retone/{tracker_name}/. Run with the official gains (without --retone).")
    folder = ASSETS / "retone" / tracker_name
    if not (folder / "selected.json").exists():
        return (f"no ReTone adapter for {tracker_name!r} is installed: expected {folder}/selected.json with the actor "
                f"checkpoint it names, calib.json and fm.pt (scripts/fetch_assets.sh)")
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        import sys
        return (f"ReTone needs torch in this Python ({sys.executable}): pip install torch "
                f"(CPU build: --index-url https://download.pytorch.org/whl/cpu)")
    return None


def load_retone_controller(tracker, mode: str = "retone"):
    use_runtime(tracker.robot.name)
    import torch
    from tone.effort import EffortFeatures
    from tone.features import Calibration
    from tone.forward_model import load_forward_model
    from tone.reflex import ReflexActor, ReflexController
    from tone.spec import PlantSpec
    torch.set_num_threads(1)
    base = ("retone", tracker.name)
    selected = json.loads(asset(*base, "selected.json").read_text())
    state = torch.load(asset(*base, selected["checkpoint"]), map_location="cpu", weights_only=True)
    actor = ReflexActor.from_state(state)
    actor.eval()
    actor.reset_each_step = False
    actor.enc_mask_idx = None
    to_adapter = tracker.robot.to_adapter
    kp0, kd0 = to_adapter(tracker.kp_adapter), to_adapter(tracker.kd_adapter)
    tau_max = to_adapter(tracker.adapter_tau_max())
    trained = selected.get("plant_spec")          # adapter order; recorded with the X2 adapter
    same_spec = None
    if trained is not None:
        t_kp0, t_kd0, t_tau = (np.asarray(trained[k], dtype=np.float64) for k in ("kp0", "kd0", "tau_max"))
        same_spec = bool(np.allclose(kp0, t_kp0, rtol=1e-9) and np.allclose(kd0, t_kd0, rtol=1e-9)
                         and np.allclose(tau_max, t_tau, rtol=1e-9))
        if not same_spec:
            print(f"WARNING: the gains / torque limits of this {tracker.name} checkpoint are not those the ReTone "
                  f"adapter was trained with; the adapter keeps its trained ones for its features and its "
                  f"feed-forward bound (selected.json plant_spec), the commanded gains stay this checkpoint's "
                  f"table times kappa", flush=True)
        kp0, kd0, tau_max = t_kp0, t_kd0, t_tau
    spec = PlantSpec(tracker.name, kp0, kd0, tau_max, tracker.control_dt)
    calib = Calibration.from_dict(json.loads(asset(*base, "calib.json").read_text()))
    effort = EffortFeatures(load_forward_model(str(asset(*base, "fm.pt"))), spec, gate_tau=0.15, torque_channel=True)
    full = mode == "retone"
    ctl = ReflexController(actor, spec, calib, effort, explore=False, record=False, obs_gain=10.0,
                           reflex_on=full, tone_res_on=full)
    ctl.feat_mask = None
    check_runtime(tracker.robot.name)
    meta = {"checkpoint": selected["checkpoint"], "sha256": selected.get("sha256"),
            "runtime": RUNTIMES[tracker.robot.name].relative_to(ROOT).as_posix(),
            "reflex_on": full, "tone_res_on": full}
    if same_spec is not None:
        meta["plant_spec_as_trained"] = same_spec
    # An adapter is trained under one policy.  selected.json may name its files (X2: the released MorphMimic graphs);
    # a tracker run with other weights (--model) gets the adapter all the same, with a warning in the log and here.
    trained = selected.get("tracker_sha256") or {}
    model_path = getattr(tracker, "model_path", None)
    if trained and model_path is not None:
        graphs = {v for k, v in trained.items() if k.endswith(".onnx")}
        used = {Path(model_path): graphs}
        sidecar = getattr(getattr(tracker, "sidecar", None), "path", None)
        if sidecar is not None and "x2.json" in trained:
            used[Path(sidecar)] = {trained["x2.json"]}
        other = [str(path) for path, known in used.items() if _sha256(path) not in known]
        meta["trained_under_this_policy"] = not other
        if other:
            print(f"WARNING: the ReTone adapter of {tracker.name} was trained under the released policy (the asset "
                  f"bundle's {', '.join(sorted(trained))}); this run uses other weights ({', '.join(other)}), which it "
                  f"has never run under", flush=True)
    return ctl, meta


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _ToneReadout:
    """Fast pure-numpy mirror of ToneActor.gate() / tone_mean() for 50 Hz telemetry logging without editing vendor/."""

    def __init__(self, actor):
        self.tone_off = bool(getattr(actor, "tone_off", False))
        tone = actor.tone
        self.nj = int(tone.joint_bias.shape[0])
        fam_ids = tone.fam_ids.detach().cpu().numpy().astype(np.int64)
        eff_a = tone.eff_a.detach().cpu().numpy().astype(np.float64)
        eff_x0 = tone.eff_x0.detach().cpu().numpy().astype(np.float64)
        jb = tone.joint_bias.detach().cpu().numpy().astype(np.float64)
        self.x0 = eff_x0[fam_ids, 0]
        self.eff_w = float(tone.eff_w)
        self.A = np.maximum(eff_a[fam_ids, 0], 0.0)
        self.E = np.maximum(eff_a[fam_ids, 1], 0.0) if bool(getattr(tone, "eta_fam", False)) else np.zeros(self.nj)
        self.lk0 = _LN3 * np.tanh(jb[:, 0])
        self.ld0 = _LN2 * np.tanh(jb[:, 1])

    def eval(self, effort) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
        x_tau = float(getattr(effort, "x_tau", 0.0))
        xt_hist = getattr(effort, "xt_hist", ())
        base_tau = max(float(np.percentile(xt_hist, 20)), 0.01) if len(xt_hist) >= 15 else 0.0
        x_rel_tau = float(getattr(effort, "x_rel_tau", 0.0))
        x_rel = float(getattr(effort, "x_rel", 0.0))
        if self.tone_off:
            return np.ones(self.nj), np.ones(self.nj), 0.0, x_tau, base_tau, x_rel_tau, x_rel
        g = 1.0 / (1.0 + np.exp(-np.clip((x_rel_tau - self.x0) / self.eff_w, -40.0, 40.0)))
        v_s = np.exp(np.clip(self.lk0 + self.A * g, -0.95 * _LN3, 0.95 * _LN3))
        v_d = np.exp(np.clip(self.ld0 + self.E * g, -0.95 * _LN2, 0.95 * _LN2))
        return v_s, v_d, float(np.mean(g)), x_tau, base_tau, x_rel_tau, x_rel


class Impedance:
    """`mode='original'` (`retone=False`): the official table.
    `mode='tone'`: the frozen ReTone tone layer alone (desired gains from effort gate, zero restoration network).
    `mode='retone'` (`retone=True`): full ReTone, optionally limited by kappa_max and ff_scale."""

    def __init__(self, tracker, retone: bool | str = False, kappa_max: float = KAPPA_BOX, ff_scale: float = 1.0,
                 mode: str | None = None):
        self.name = normalize_mode(retone, mode)
        self.tracker = tracker
        self.robot = tracker.robot
        self.kappa_max = float(kappa_max)
        self.ff_scale = float(ff_scale)
        self.ctl = None
        self._tone_readout = None
        # The trial log keeps this under "arm" (the key the trial logs and the tools use).
        self.info: dict = {"arm": self.name}
        if self.name != "original":
            problem = retone_problem(tracker.name, self.robot.name)
            if problem is not None:
                raise RuntimeError(problem)
            self.ctl, meta = load_retone_controller(tracker, mode=self.name)
            self._tone_readout = _ToneReadout(self.ctl.actor)
            self.info.update(meta)
        self.info.update(kappa_max=self.kappa_max, ff_scale=self.ff_scale)

    @property
    def retone(self) -> bool:
        return self.name == "retone"

    @property
    def uses_adapter(self) -> bool:
        return self.ctl is not None

    def _adapter_obs(self, obs: dict) -> dict:
        """Estimator readings + "q_target" as the adapter reads them (the per-joint entries in adapter order)."""
        o = dict(obs)
        if not self.robot.adapter_is_identity:
            for key in ("q", "qd", "q_target"):
                o[key] = self.robot.to_adapter(obs[key])
        o["ext_force_world"] = np.zeros(3); o["load_mass_kg"] = 0.0; o["load_fraction"] = 0.0
        return o

    def reset(self, ref_qpos: np.ndarray | None = None) -> None:
        """ref_qpos: the aligned trial reference [T, 7 + nj] (robot order), or None."""
        if self.ctl is None:
            return
        if ref_qpos is not None and not self.robot.adapter_is_identity:
            ref_qpos = np.concatenate([ref_qpos[:, :7], ref_qpos[:, 7:][:, self.robot.adapter_index]], axis=1)
        self.ctl.reset({"ref_qpos": ref_qpos, "spec": self.ctl.spec})

    def warmup(self, obs: dict, n: int = 3) -> None:
        """Run the adapter a few times on a real observation so that its first scored step is not slow
        (lazy allocations make the very first call take tens of ms); its state is reset by reset() afterwards."""
        if self.ctl is None:
            return
        self.reset(None)
        o = self._adapter_obs(obs)
        for i in range(n):
            self.ctl.step(i, o)
        self.reset(None)

    def step(self, frame: int, obs: dict) -> ImpedanceOutput:
        """obs: estimator readings + "q_target" (robot order)."""
        t = self.tracker
        nj = self.robot.nj
        if self.ctl is None:
            ones = np.ones(nj)
            return ImpedanceOutput(t.kp.copy(), t.kd.copy(), np.zeros(nj), ones.copy(), ones.copy(),
                                   v_s=ones.copy(), v_d=ones.copy())
        s, d = self.ctl.step(frame, self._adapter_obs(obs))
        s = np.asarray(s, dtype=np.float64).copy(); d = np.asarray(d, dtype=np.float64).copy()
        tff = np.asarray(self.ctl.tau_ff, dtype=np.float64).copy() * self.ff_scale
        if self.kappa_max < KAPPA_BOX:
            s = np.minimum(s, self.kappa_max)
        if not (np.isfinite(s).all() and np.isfinite(d).all() and np.isfinite(tff).all()):
            raise FloatingPointError("non-finite adapter output")
        v_s, v_d, gate, x_tau, base_tau, x_rel_tau, x_rel = self._tone_readout.eval(self.ctl.effort)
        to_adapter, from_adapter = self.robot.to_adapter, self.robot.from_adapter
        kp = from_adapter(to_adapter(t.kp_adapter) * s, t.kp)
        kd = from_adapter(to_adapter(t.kd_adapter) * np.sqrt(s) * d, t.kd)
        return ImpedanceOutput(
            kp, kd, from_adapter(tff, 0.0), from_adapter(s, 1.0), from_adapter(d, 1.0),
            v_s=from_adapter(v_s, 1.0), v_d=from_adapter(v_d, 1.0), gate=gate,
            effort_x_tau=x_tau, effort_base_tau=base_tau, effort_xrel_tau=x_rel_tau, effort_xrel=x_rel,
        )
