"""Reference motions for a hardware trial: [T, 7 + nj] = root position, root quaternion (w, x, y, z), joints in
robot order, 50 Hz.

Benchmark episodes teleport the simulated robot onto the first reference frame.  A real robot starts
from its PD-held stand pose, so a trial reference is

    [ lead: blend stand pose -> window frame 0 | hold frame 0 | 12 s test window | hold last frame
      | (optional unscored pad + 1.5 s blend last frame -> stand pose at the ending heading & xy) ]

all of it tracked by the frozen policy itself.  The policy takes over on the lead segment and then
balances on the HELD FIRST FRAME of the motion, which is what the official SONIC deployment does before
"play" and how the official ScaleBFM deployment starts (a tracker may stand poorly on an artificial stand
pose it never saw; it stands well on the first frame of its own motion).  The operator starts the scored
timeline from that state: a fixed-length hold of frame 0 (the adapter engages, the hidden shift ramps in),
the window, and a hold of the last frame.  After the scored timeline finishes, the optional return segment
(padded behind the tail by `RETURN_PAD` copies of the last frame so no tracker's look-ahead sees it during
the scored window or tail) smoothly returns the robot to the neutral stand pose at its ending position and
heading before END STAND holds it for the hoist.  Windows are test-set motions cut at [start_frame, start_frame +
n_frames) that begin and end at low speed with both feet down.  The whole reference is rigidly aligned to
the robot when the policy takes over (yaw to the measured heading, horizontal origin to the estimator
position: the yaw-only alignment of the official SONIC and ScaleBFM deployments).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from retone_deploy.mathx import qmul, qnorm, slerp, smoothstep, yaw_of, yaw_quat
from retone_deploy.paths import ASSETS, ROOT

FPS = 50.0
DT = 1.0 / FPS
RETURN_PAD = 50               # >= max tracker lookahead (SONIC: 45) + 1 so tail never sees the return blend


@dataclass
class Timeline:
    """Frame indices of the trial reference (50 Hz)."""
    lead: int = 75            # 1.5 s blend from the stand pose to window frame 0 (policy take-over, not scored)
    stand: int = 150          # 3.0 s hold of frame 0: the scored timeline starts here (adapter on, shift ramps in)
    window: int = 600         # the scored 12 s
    tail: int = 50            # 1.0 s hold of the last frame
    return_blend: int = 0     # unscored blend from the last frame back to the stand pose (e.g. 75 = 1.5 s; 0 = hold last)
    return_pad: int = 0       # unscored hold of the last frame before return_blend (defaults to RETURN_PAD when return_blend > 0)

    def __post_init__(self) -> None:
        if self.return_blend < 0 or self.return_pad < 0:
            raise ValueError("return_blend and return_pad must be >= 0")
        if self.return_blend > 0 and self.return_pad == 0:
            self.return_pad = RETURN_PAD
        elif self.return_blend == 0:
            self.return_pad = 0

    @property
    def trial_start(self) -> int:             # first frame of the scored timeline
        return self.lead

    @property
    def window_start(self) -> int:
        return self.lead + self.stand

    @property
    def window_end(self) -> int:
        return self.window_start + self.window

    @property
    def total(self) -> int:                   # end of the scored timeline (exclusive)
        return self.window_end + self.tail

    @property
    def return_start(self) -> int:            # first frame of the post-trial return blend (or last frame if disabled)
        return self.total + self.return_pad if self.return_blend > 0 else self.total - 1

    @property
    def return_end(self) -> int:              # last frame of the post-trial return blend (neutral stand pose)
        return self.total + self.return_pad + self.return_blend - 1 if self.return_blend > 0 else self.total - 1

    @property
    def ref_total(self) -> int:               # total rows in TrialReference.qpos (includes unscored return segment)
        return self.total + self.return_pad + self.return_blend

    def motion_time(self, frame: int) -> float:
        """Seconds relative to the start of the test window (negative during the hold of frame 0)."""
        return (frame - self.window_start) * DT

    window_time = motion_time

    def phase(self, frame: int) -> str:
        if frame < self.lead:
            return "lead"
        if frame < self.window_start:
            return "stand"
        if frame < self.window_end:
            return "window"
        if frame < self.total:
            return "tail"
        return "return"


@dataclass
class TrialReference:
    qpos: np.ndarray                      # [T, 7 + nj] in the reference's own world frame (window frame 0 at the origin, yaw 0)
    timeline: Timeline
    motion: str = ""
    start_frame: int = 0
    meta: dict = field(default_factory=dict)

    def aligned(self, yaw: float, origin_xy: np.ndarray) -> np.ndarray:
        """Rigidly move the reference so that its first frame has heading `yaw` and stands at `origin_xy`."""
        return transform_qpos(self.qpos, yaw - yaw_of(self.qpos[0, 3:7]), np.asarray(origin_xy, dtype=np.float64),
                              pivot_xy=self.qpos[0, :2])


def transform_qpos(qpos: np.ndarray, dyaw: float, new_xy: np.ndarray, pivot_xy: np.ndarray) -> np.ndarray:
    out = np.array(qpos, dtype=np.float64, copy=True)
    c, s = np.cos(dyaw), np.sin(dyaw)
    rel = out[:, :2] - np.asarray(pivot_xy, dtype=np.float64)
    out[:, 0] = c * rel[:, 0] - s * rel[:, 1] + new_xy[0]
    out[:, 1] = s * rel[:, 0] + c * rel[:, 1] + new_xy[1]
    out[:, 3:7] = qnorm(qmul(np.broadcast_to(yaw_quat(dyaw), (len(out), 4)), out[:, 3:7]))
    return out


def motion_entry(name_or_path: str, registry: Path | None = None) -> dict:
    """A key of the motion registry (experiments/motions.json) or a path to an npz ([:start[:frames]] may follow
    a path).  Returns {"key", "path", "start_frame", "n_frames", ...}."""
    reg_path = registry or (ROOT / "experiments" / "motions.json")
    if reg_path.exists():
        reg = json.loads(reg_path.read_text())
        if name_or_path in reg:
            e = dict(reg[name_or_path]); e["key"] = name_or_path
            p = Path(e["file"])
            e["path"] = str(p if p.is_absolute() else ASSETS / p)
            return e
    parts = name_or_path.split(":")
    path = Path(parts[0]).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"motion {name_or_path!r} is neither in {reg_path} nor a file")
    return {"key": path.stem, "path": str(path), "start_frame": int(parts[1]) if len(parts) > 1 else 0,
            "n_frames": int(parts[2]) if len(parts) > 2 else None, "source": str(path)}       # None: to the end


def load_window(path: str | Path, nj: int, start_frame: int = 0, n_frames: int | None = None) -> np.ndarray:
    """Frames [start_frame, start_frame + n_frames) of a motion file for a robot with nj joints."""
    with np.load(Path(path), allow_pickle=False) as z:
        qpos = np.asarray(z["qpos"], dtype=np.float64)
        freq = float(z["frequency"]) if "frequency" in z.files else FPS
    if abs(freq - FPS) > 1e-6:
        raise ValueError(f"{path}: expected a 50 Hz motion, got {freq}")
    if qpos.ndim != 2 or qpos.shape[1] != 7 + nj:
        raise ValueError(f"{path}: expected qpos [T, {7 + nj}], got {list(qpos.shape)}")
    end = len(qpos) if n_frames is None else start_frame + int(n_frames)
    if start_frame < 0 or end > len(qpos):
        raise ValueError(f"{path}: window [{start_frame}, {end}) outside the {len(qpos)}-frame motion")
    out = qpos[start_frame:end].copy()
    out[:, 3:7] = qnorm(out[:, 3:7])
    for t in range(1, len(out)):                       # continuous quaternion sign
        if np.dot(out[t, 3:7], out[t - 1, 3:7]) < 0.0:
            out[t, 3:7] = -out[t, 3:7]
    return out


def stand_pose(default_q: np.ndarray, stand_height: float, xy=(0.0, 0.0), yaw: float = 0.0) -> np.ndarray:
    pose = np.zeros(7 + len(default_q))
    pose[0:2] = xy; pose[2] = stand_height
    pose[3:7] = yaw_quat(yaw)
    pose[7:] = default_q
    return pose


def blend_poses(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n frames moving from pose a (exclusive) to pose b (inclusive) with a quintic ease (zero end velocity/acceleration)."""
    out = np.zeros((n, len(a)))
    for i in range(n):
        w = smoothstep((i + 1) / n)
        out[i, :3] = (1.0 - w) * a[:3] + w * b[:3]
        out[i, 3:7] = slerp(a[3:7], b[3:7], w)
        out[i, 7:] = (1.0 - w) * a[7:] + w * b[7:]
    return out


def build_trial_reference(window: np.ndarray, default_q: np.ndarray, stand_height: float,
                          timeline: Timeline | None = None, motion: str = "", start_frame: int = 0) -> TrialReference:
    tl = timeline or Timeline(window=len(window))
    if tl.window != len(window):
        raise ValueError("timeline.window must equal the window length")
    w = transform_qpos(window, -yaw_of(window[0, 3:7]), np.zeros(2), pivot_xy=window[0, :2])   # frame 0: origin, yaw 0
    first, last = w[0], w[-1]
    s0 = stand_pose(default_q, stand_height, first[:2], yaw_of(first[3:7]))
    lead = blend_poses(s0, first, tl.lead) if tl.lead > 1 else np.repeat(first[None], tl.lead, axis=0)
    if tl.lead > 0:
        lead = np.concatenate([s0[None], lead[:-1]], axis=0)          # row 0 is the stand pose itself
    parts = [lead, np.repeat(first[None], tl.stand, axis=0), w, np.repeat(last[None], tl.tail, axis=0)]
    if tl.return_blend > 0:
        s_end = stand_pose(default_q, stand_height, last[:2], yaw_of(last[3:7]))
        if tl.return_pad > 0:
            parts.append(np.repeat(last[None], tl.return_pad, axis=0))
        parts.append(blend_poses(last, s_end, tl.return_blend))
    qpos = np.concatenate([p for p in parts if len(p)], axis=0)
    assert len(qpos) == tl.ref_total
    return TrialReference(qpos=qpos, timeline=tl, motion=motion, start_frame=int(start_frame))


def stand_height_of(mujoco, model, default_q: np.ndarray, joint_names, feet) -> float:
    """Root height at which the soles of the stand pose touch the floor (nominal model kinematics).
    joint_names: the robot's joint order; feet: its foot bodies (RobotSpec.joints / .feet)."""
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[2] = 1.0; data.qpos[3] = 1.0
    for name, q in zip(joint_names, default_q):
        data.qpos[int(model.joint(name).qposadr[0])] = q
    mujoco.mj_forward(model, data)
    lowest = np.inf
    for foot in feet:
        body = int(model.body(foot).id)
        for g in np.flatnonzero(np.asarray(model.geom_bodyid) == body):
            if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
                continue
            size = np.asarray(model.geom_size[g], dtype=np.float64)
            typ = int(model.geom_type[g])
            if typ == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                low = data.geom_xpos[g][2] - size[0]
            elif typ == int(mujoco.mjtGeom.mjGEOM_BOX):
                R = data.geom_xmat[g].reshape(3, 3)
                low = data.geom_xpos[g][2] - float(np.abs(R[2]) @ size)
            elif typ in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                R = data.geom_xmat[g].reshape(3, 3)
                low = data.geom_xpos[g][2] - abs(R[2, 2]) * size[1] - size[0]
            else:
                continue
            lowest = min(lowest, float(low))
    if not np.isfinite(lowest):                       # mesh-only feet: fall back to the foot-body origin and a 4 cm sole
        lowest = min(float(data.xpos[int(model.body(f).id)][2]) for f in feet) - 0.04
    return float(1.0 - lowest)
