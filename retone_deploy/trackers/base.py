"""Common interface of the frozen trackers.

A tracker owns: the robot it drives, its OFFICIAL PD table / torque limits / command timing, the nominal
MuJoCo model the estimator runs on, the scene used by the simulated plant, and the policy with the official
observation construction.  The control loop only calls set_reference / align / reset / act.

Adding a tracker: subclass `Tracker` in a new module of this package, fill in the attributes below from the
official release (say where each number comes from), and register it in retone_deploy/catalog.py.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from retone_deploy.estimator import NominalModel
from retone_deploy.robots.base import ADAPTER_JOINTS, RobotSpec

CANONICAL_JOINTS = ADAPTER_JOINTS            # Unitree G1 29-DoF motor order (kept under its historical name)

# G1 stand pose shared by the SONIC / ScaleBFM / SuperMimic official configurations.
DEFAULT_ANGLES = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
# Unitree actuator-class constants the official G1 tables are built from (stiffness = armature (2 pi 10 Hz)^2, zeta = 2).
_W = 10.0 * 2.0 * 3.1415926535
ARM = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
KP = {k: v * _W * _W for k, v in ARM.items()}
KD = {k: 2.0 * 2.0 * v * _W for k, v in ARM.items()}
EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}


class Tracker:
    name: str = ""
    label: str = ""
    robot: RobotSpec                     # the robot this tracker drives; every per-joint array below is in ITS joint order
    control_dt: float = 0.02
    sim_dt: float = 0.005                # physics step of the tracker's own simulation (used by the simulated plant)
    command_latency_s: float = 0.0       # official command timing: a command reaches the drives no earlier than this
                                         # after the sensor sample it was computed from (0 = as soon as it is computed)
    lookahead: int = 0                   # reference frames beyond `frame` that act() reads (a live source must supply them)
    auto_handover: bool = True           # the policy may take over from the PD stand by itself, when the leg-torque load
                                         # estimate says the feet carry the robot (runner.py).  False where that estimate
                                         # is unreliable in the tracker's stand pose or not yet validated on its robot:
                                         # then only the operator's Start hands over.
    kp: np.ndarray                       # OFFICIAL gains sent by the released deployment
    kd: np.ndarray
    tau_max: np.ndarray
    kp_adapter: np.ndarray               # K0, D0 the ReTone adapter multiplies (differs from kp only for SONIC hip pitch)
    kd_adapter: np.ndarray
    trained_tau_max: np.ndarray | None = None   # torque limits of the plant the adapter was trained on, where the model
                                                # the tracker runs on has others (MorphMimic X2 on the X2 Ultra -N)
    default_q: np.ndarray = DEFAULT_ANGLES
    nominal: NominalModel
    scene_xml: Any
    clip_targets: bool = False           # official code clips joint targets to its soft limits
    q_lower: np.ndarray
    q_upper: np.ndarray

    def adapter_tau_max(self) -> np.ndarray:
        """tau_max of the ReTone adapter's plant spec, robot order: the limits it was trained with (its features
        and the bound of its feed-forward torque scale with them).  The drives' real limits stay in tau_max."""
        return self.tau_max if self.trained_tau_max is None else self.trained_tau_max

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Hard joint ranges of the nominal model, robot order."""
        mj, m = self.nominal.mujoco, self.nominal.model
        nj = self.robot.nj
        lo = np.full(nj, -np.inf); hi = np.full(nj, np.inf)
        for j, name in enumerate(self.robot.joints):
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0 and m.jnt_limited[jid]:
                lo[j], hi[j] = m.jnt_range[jid]
        return lo, hi

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        """Load a reference [T, 7 + nj] (root position, root quaternion wxyz, joints in robot order; 50 Hz) and
        precompute everything that does not depend on where the robot stands.  May take 100s of ms: it is called
        BEFORE the robot is driven."""
        raise NotImplementedError

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """The same reference rigidly moved (yaw + horizontal shift) onto the robot.  Must be cheap: it is called
        inside the control loop when the policy takes over."""
        raise NotImplementedError

    def reset(self, reading: dict) -> None:
        """Clear the policy histories (called after align)."""
        raise NotImplementedError

    def act(self, frame: int, reading: dict) -> np.ndarray:
        """Joint position targets (robot order) for reference frame `frame`.

        `reading` is the estimator output: "q", "qd" (robot order), "root_quat" (w, x, y, z), "root_angvel_local",
        "root_linvel_world", "root_pos_world", "foot_force", and the adapter-order torque quantities."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "label": self.label, "robot": self.robot.name, "kp": self.kp.tolist(),
                "kd": self.kd.tolist(), "tau_max": self.tau_max.tolist(), "kp_adapter": self.kp_adapter.tolist(),
                "kd_adapter": self.kd_adapter.tolist(), "sim_dt": self.sim_dt, "clip_targets": self.clip_targets,
                "command_latency_s": self.command_latency_s}


def nominal_from_names(mujoco, model, robot: RobotSpec | None = None) -> NominalModel:
    """Nominal model for the estimator: the 29 adapter joints of `model`, located by name (canonical order)."""
    names = ADAPTER_JOINTS if robot is None else robot.adapter_joints
    qvel_ids = np.asarray([int(model.joint(n).dofadr[0]) for n in names], dtype=np.int64)
    return NominalModel(mujoco, model, int(model.nq), int(model.nv), qvel_ids, np.arange(len(names)))
