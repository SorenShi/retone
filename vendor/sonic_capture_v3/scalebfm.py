"""ScaleBFM-M inference and online SMPL-to-G1 reference preparation.

This module owns only the 29 G1 body joints; hands are outside its scope.

The policy architecture is imported from the pinned ScaleBFM checkout at
runtime.  MuJoCo is used only for deterministic kinematics and a small online
damped-least-squares retargeter; it does not advance physics here.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import mujoco
import numpy as np

from .tracker_contract import (
    SCALEBFM_BODY_JOINT_COUNT,
    SCALEBFM_CHECKPOINT_SHA256,
    SCALEBFM_COMMIT,
    SCALEBFM_MODE_INDEX,
)


NUM_BODY_JOINTS = SCALEBFM_BODY_JOINT_COUNT
CONTEXT_LENGTH = 3
FUTURE_LENGTH = 6
NUM_TRACKED_LINKS = 14
WHOLE_BODY_MODE_INDEX = SCALEBFM_MODE_INDEX
EXPECTED_CHECKPOINT_SHA256 = SCALEBFM_CHECKPOINT_SHA256
EXPECTED_SCALEBFM_COMMIT = SCALEBFM_COMMIT

# MuJoCo / Unitree LowState motor order.
XML_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint",
    "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

# ScaleBFM's Isaac Lab articulation order.  This is also the existing SONIC
# refstream joint_pos order; the six wrist columns are interleaved by side.
ISAACLAB_JOINT_NAMES = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)

TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)

SMPL_PARENTS = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
     9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=np.int64,
)
SMPL_INDEX = {
    name: index for index, name in enumerate((
        "pelvis", "left_hip", "right_hip", "spine1", "left_knee",
        "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
        "left_foot", "right_foot", "neck", "left_collar", "right_collar",
        "head", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hand",
        "right_hand",
    ))
}

# SMPL rest-frame correction used by the existing SONIC convention.
SMPL_BASE = np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
SMPL_BASE_CONJ = np.asarray([0.5, -0.5, -0.5, -0.5], dtype=np.float64)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_quat(value: np.ndarray) -> np.ndarray:
    q = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(norm < 1.0e-8):
        raise ValueError("quaternion must be finite and non-zero")
    return q / norm


def quat_conjugate(value: np.ndarray) -> np.ndarray:
    q = np.asarray(value, dtype=np.float64)
    result = q.copy()
    result[..., 1:] *= -1.0
    return result


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), axis=-1)


def quat_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    q = _normalize_quat(quaternion)
    v = np.asarray(vector, dtype=np.float64)
    qvec = q[..., 1:]
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def quat_rotate_inverse(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return quat_rotate(quat_conjugate(_normalize_quat(quaternion)), vector)


def axis_angle_to_quat(value: np.ndarray) -> np.ndarray:
    aa = np.asarray(value, dtype=np.float64)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.empty_like(angle)
    small = angle < 1.0e-8
    scale[small] = 0.5
    scale[~small] = np.sin(half[~small]) / angle[~small]
    return _normalize_quat(np.concatenate((np.cos(half), aa * scale), axis=-1))


def quat_error_vector(desired: np.ndarray, current: np.ndarray) -> np.ndarray:
    error = _normalize_quat(quat_multiply(
        _normalize_quat(desired), quat_conjugate(_normalize_quat(current))))
    if error[0] < 0.0:
        error = -error
    sine = float(np.linalg.norm(error[1:]))
    if sine < 1.0e-9:
        return 2.0 * error[1:]
    angle = 2.0 * math.atan2(sine, float(np.clip(error[0], -1.0, 1.0)))
    return error[1:] * (angle / sine)


def xml_to_isaac(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.shape[-1] != NUM_BODY_JOINTS:
        raise ValueError(f"expected {NUM_BODY_JOINTS} body joints")
    indices = [XML_JOINT_NAMES.index(name) for name in ISAACLAB_JOINT_NAMES]
    return array[..., indices]


def isaac_to_xml(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.shape[-1] != NUM_BODY_JOINTS:
        raise ValueError(f"expected {NUM_BODY_JOINTS} body joints")
    indices = [ISAACLAB_JOINT_NAMES.index(name) for name in XML_JOINT_NAMES]
    return array[..., indices]


ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQUENCY = 20.0 * math.pi
DAMPING_RATIO = 2.0
STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQUENCY**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQUENCY**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQUENCY**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQUENCY**2
DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQUENCY
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQUENCY
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQUENCY
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQUENCY


@dataclass(frozen=True)
class JointControlParameters:
    default: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    effort: np.ndarray
    velocity: np.ndarray
    action_scale: np.ndarray


def _joint_parameter(name: str) -> tuple[float, float, float, float, float]:
    default = 0.0
    if name.endswith("hip_pitch_joint"):
        default = -0.312
        return default, STIFFNESS_7520_14, DAMPING_7520_14, 88.0, 32.0
    if name.endswith("hip_roll_joint"):
        return default, STIFFNESS_7520_22, DAMPING_7520_22, 139.0, 20.0
    if name.endswith("hip_yaw_joint"):
        return default, STIFFNESS_7520_14, DAMPING_7520_14, 88.0, 32.0
    if name.endswith("knee_joint"):
        return 0.669, STIFFNESS_7520_22, DAMPING_7520_22, 139.0, 20.0
    if name.endswith("ankle_pitch_joint"):
        default = -0.363
        return default, 2.0 * STIFFNESS_5020, 2.0 * DAMPING_5020, 50.0, 37.0
    if name.endswith("ankle_roll_joint"):
        return default, 2.0 * STIFFNESS_5020, 2.0 * DAMPING_5020, 50.0, 37.0
    if name == "waist_yaw_joint":
        return default, 100.0, 2.0, 88.0, 32.0
    if name in {"waist_roll_joint", "waist_pitch_joint"}:
        return default, 300.0, 5.0, 50.0, 37.0
    if name.endswith("shoulder_pitch_joint"):
        default = 0.2
    elif name == "left_shoulder_roll_joint":
        default = 0.2
    elif name == "right_shoulder_roll_joint":
        default = -0.2
    elif name.endswith("elbow_joint"):
        default = 0.6
    if name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")):
        return default, STIFFNESS_4010, DAMPING_4010, 5.0, 22.0
    return default, STIFFNESS_5020, DAMPING_5020, 25.0, 37.0


def joint_control_parameters(
    names: Iterable[str] = ISAACLAB_JOINT_NAMES,
) -> JointControlParameters:
    rows = [_joint_parameter(name) for name in names]
    default, stiffness, damping, effort, velocity = (
        np.asarray(values, dtype=np.float32) for values in zip(*rows, strict=True)
    )
    action_scale = np.asarray([
        0.25 if name.startswith("waist_")
        else 0.25 * float(effort[index]) / float(stiffness[index])
        for index, name in enumerate(names)
    ], dtype=np.float32)
    return JointControlParameters(
        default=default,
        stiffness=stiffness,
        damping=damping,
        effort=effort,
        velocity=velocity,
        action_scale=action_scale,
    )


@dataclass(frozen=True)
class RetargetTask:
    robot_body: str
    human_body: str
    position_weight: float
    rotation_weight: float
    rotation_offset: tuple[float, float, float, float]
    scale: float


_HIP_ROT = (0.4267755048530407, -0.5637931078484661,
            -0.5637931078484661, -0.4267755048530407)
_LEFT_SHOULDER_ROT = (-0.70710678, 0.0, 0.70710678, 0.0)
_RIGHT_SHOULDER_ROT = (0.0, 0.70710678, 0.0, 0.70710678)
_RIGHT_ARM_ROT = (0.0, 0.0, 0.0, -1.0)

# Same correspondences and weights as ScaleRetarget's pinned
# amass_to_unitree_g1.yaml.  Position offsets are all zero for these tasks.
RETARGET_TASKS = (
    RetargetTask("pelvis", "pelvis", 50, 10, tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("left_hip_roll_link", "left_hip", 10, 0, _HIP_ROT, 0.9),
    RetargetTask("left_hip_yaw_link", "left_hip", 0, 10, _HIP_ROT, 0.9),
    RetargetTask("left_knee_link", "left_knee", 10, 5,
                 tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("left_ankle_roll_link", "left_ankle", 10, 5,
                 tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("left_toe_link", "left_foot", 50, 10,
                 (-0.5, 0.5, 0.5, 0.5), 0.9),
    RetargetTask("right_hip_roll_link", "right_hip", 10, 0, _HIP_ROT, 0.9),
    RetargetTask("right_hip_yaw_link", "right_hip", 0, 10, _HIP_ROT, 0.9),
    RetargetTask("right_knee_link", "right_knee", 10, 5,
                 tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("right_ankle_roll_link", "right_ankle", 10, 5,
                 tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("right_toe_link", "right_foot", 50, 10,
                 (-0.5, 0.5, 0.5, 0.5), 0.9),
    RetargetTask("torso_link", "spine3", 0, 50,
                 tuple(SMPL_BASE_CONJ), 0.9),
    RetargetTask("left_shoulder_roll_link", "left_shoulder", 10, 0,
                 _LEFT_SHOULDER_ROT, 0.8),
    RetargetTask("left_shoulder_yaw_link", "left_shoulder", 0, 10,
                 _LEFT_SHOULDER_ROT, 0.8),
    RetargetTask("left_elbow_link", "left_elbow", 10, 5,
                 (1.0, 0.0, 0.0, 0.0), 0.8),
    RetargetTask("left_wrist_yaw_link", "left_wrist", 10, 10,
                 (1.0, 0.0, 0.0, 0.0), 0.8),
    RetargetTask("right_shoulder_roll_link", "right_shoulder", 10, 0,
                 _RIGHT_SHOULDER_ROT, 0.8),
    RetargetTask("right_shoulder_yaw_link", "right_shoulder", 0, 10,
                 _RIGHT_SHOULDER_ROT, 0.8),
    RetargetTask("right_elbow_link", "right_elbow", 10, 5,
                 _RIGHT_ARM_ROT, 0.8),
    RetargetTask("right_wrist_yaw_link", "right_wrist", 10, 10,
                 _RIGHT_ARM_ROT, 0.8),
)


def _smpl_global_relative_rotations(pose21: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose21, dtype=np.float64)
    if pose.shape != (21, 3):
        raise ValueError(f"smpl_pose must be (21,3), got {pose.shape}")
    local = np.zeros((24, 3), dtype=np.float64)
    local[1:22] = pose
    local_quat = axis_angle_to_quat(local)
    result = np.zeros((24, 4), dtype=np.float64)
    result[0, 0] = 1.0
    for joint in range(1, 24):
        result[joint] = quat_multiply(
            result[SMPL_PARENTS[joint]], local_quat[joint])
    return _normalize_quat(result)


def smpl_task_targets(
    smpl_joints: np.ndarray,
    smpl_pose: np.ndarray,
    body_quat: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    joints = np.asarray(smpl_joints, dtype=np.float64)
    if joints.shape != (24, 3) or not np.all(np.isfinite(joints)):
        raise ValueError("smpl_joints must be finite (24,3)")
    root_quat = _normalize_quat(np.asarray(body_quat, dtype=np.float64))
    if root_quat.shape != (4,):
        raise ValueError("body_quat must be (4,)")
    relative_rotations = _smpl_global_relative_rotations(smpl_pose)
    raw_smpl_root = quat_multiply(root_quat, SMPL_BASE)
    pelvis = joints[SMPL_INDEX["pelvis"]]
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for task in RETARGET_TASKS:
        human_index = SMPL_INDEX[task.human_body]
        local_position = (joints[human_index] - pelvis) * task.scale
        position = quat_rotate(root_quat, local_position)
        if task.human_body == "pelvis":
            human_rotation = raw_smpl_root
        else:
            human_rotation = quat_multiply(
                raw_smpl_root, relative_rotations[human_index])
        rotation = _normalize_quat(quat_multiply(
            human_rotation, np.asarray(task.rotation_offset)))
        result[task.robot_body] = (position, rotation)
    return result


class G1Kinematics:
    """Pinned G1 MuJoCo kinematics shared by policy and retargeting."""

    def __init__(self, xml_path: Path):
        self.xml_path = Path(xml_path).expanduser().resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        if self.model.nq != 36 or self.model.nv != 35:
            raise ValueError(
                f"ScaleBFM G1 XML must be free-base 29-DoF, got "
                f"nq={self.model.nq}, nv={self.model.nv}"
            )
        self.current_data = mujoco.MjData(self.model)
        self.retarget_data = mujoco.MjData(self.model)
        self.joint_qpos_address: dict[str, int] = {}
        self.joint_dof_address: dict[str, int] = {}
        for name in XML_JOINT_NAMES:
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"ScaleBFM G1 XML is missing joint {name}")
            self.joint_qpos_address[name] = int(self.model.jnt_qposadr[joint_id])
            self.joint_dof_address[name] = int(self.model.jnt_dofadr[joint_id])
        requested_bodies = (
            set(TRACKED_BODY_NAMES)
            | {task.robot_body for task in RETARGET_TASKS}
        )
        self.body_id = {
            name: index
            for name in requested_bodies
            if (index := mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
        }
        missing_tracked = [
            name for name in TRACKED_BODY_NAMES if name not in self.body_id
        ]
        if missing_tracked:
            raise ValueError(
                "ScaleBFM G1 XML is missing tracked bodies: "
                + ", ".join(missing_tracked)
            )

        self.parameters_xml = joint_control_parameters(XML_JOINT_NAMES)
        self.lower_xml = np.full(NUM_BODY_JOINTS, -math.inf, dtype=np.float64)
        self.upper_xml = np.full(NUM_BODY_JOINTS, math.inf, dtype=np.float64)
        for index, name in enumerate(XML_JOINT_NAMES):
            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if int(self.model.jnt_limited[joint_id]):
                low, high = self.model.jnt_range[joint_id]
                self.lower_xml[index] = float(low) * 0.95
                self.upper_xml[index] = float(high) * 0.95
        if not (
            np.all(np.isfinite(self.lower_xml))
            and np.all(np.isfinite(self.upper_xml))
            and np.all(self.lower_xml < self.upper_xml)
        ):
            raise ValueError("every ScaleBFM body joint must have finite limits")
        self._retarget_xml = np.asarray(
            self.parameters_xml.default, dtype=np.float64).copy()
        self._retarget_initialized = False

    def reset_retarget(self) -> None:
        self._retarget_xml = np.asarray(
            self.parameters_xml.default, dtype=np.float64).copy()
        self._retarget_initialized = False

    def _set_qpos(
        self,
        data: mujoco.MjData,
        joint_xml: np.ndarray,
        root_quat: np.ndarray,
        root_position: np.ndarray | None = None,
        *,
        jacobian: bool = False,
    ) -> None:
        values = np.asarray(joint_xml, dtype=np.float64)
        if values.shape != (NUM_BODY_JOINTS,) or not np.all(np.isfinite(values)):
            raise ValueError("G1 joint position must be finite (29,)")
        data.qpos[:] = 0.0
        data.qpos[:3] = (
            np.zeros(3) if root_position is None
            else np.asarray(root_position, dtype=np.float64)
        )
        data.qpos[3:7] = _normalize_quat(root_quat)
        for index, name in enumerate(XML_JOINT_NAMES):
            data.qpos[self.joint_qpos_address[name]] = values[index]
        # Retargeting needs only body transforms and, during DLS iterations,
        # the COM/dof terms consumed by mj_jacBody.  mj_forward also computes
        # velocity, actuation, constraints and acceleration, none of which are
        # used here and together push six-frame online retargeting over 20 ms.
        mujoco.mj_kinematics(self.model, data)
        if jacobian:
            mujoco.mj_comPos(self.model, data)

    def current_links(
        self, joint_isaac: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._set_qpos(
            self.current_data,
            isaac_to_xml(np.asarray(joint_isaac, dtype=np.float64)),
            np.asarray([1.0, 0.0, 0.0, 0.0]),
        )
        positions = np.stack([
            self.current_data.xpos[self.body_id[name]].copy()
            for name in TRACKED_BODY_NAMES
        ])
        rotations = np.stack([
            self.current_data.xquat[self.body_id[name]].copy()
            for name in TRACKED_BODY_NAMES
        ])
        return positions, _normalize_quat(rotations)

    def _clamp_xml(self, value: np.ndarray) -> np.ndarray:
        return np.clip(value, self.lower_xml, self.upper_xml)

    def _solve_one(
        self,
        targets: Mapping[str, tuple[np.ndarray, np.ndarray]],
        wrist_isaac: np.ndarray | None,
        *,
        iterations: int,
        damping: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        root_rotation = targets["pelvis"][1]
        q_xml = self._retarget_xml.copy()
        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        body_dofs = np.asarray([
            self.joint_dof_address[name] for name in XML_JOINT_NAMES
        ], dtype=np.int64)

        for _ in range(max(1, iterations)):
            self._set_qpos(
                self.retarget_data,
                q_xml,
                root_rotation,
                jacobian=True,
            )
            rows: list[np.ndarray] = []
            errors: list[np.ndarray] = []
            for task in RETARGET_TASKS:
                # ScaleTrack's policy XML ends at ankle_roll while the
                # ScaleRetarget source XML adds explicit toe links.  The toe
                # tasks are useful offline but optional here; ankle position
                # and orientation remain constrained in the exact policy XML.
                if (
                    task.robot_body == "pelvis"
                    or task.robot_body not in self.body_id
                ):
                    continue
                body = self.body_id[task.robot_body]
                desired_position, desired_rotation = targets[task.robot_body]
                mujoco.mj_jacBody(
                    self.model, self.retarget_data,
                    jac_pos, jac_rot, body,
                )
                if task.position_weight > 0.0:
                    weight = math.sqrt(task.position_weight)
                    rows.append(jac_pos[:, body_dofs] * weight)
                    errors.append((
                        desired_position - self.retarget_data.xpos[body]
                    ) * weight)
                if task.rotation_weight > 0.0:
                    weight = math.sqrt(task.rotation_weight)
                    rows.append(jac_rot[:, body_dofs] * weight)
                    errors.append(quat_error_vector(
                        desired_rotation,
                        self.retarget_data.xquat[body],
                    ) * weight)
            matrix = np.concatenate(rows, axis=0)
            residual = np.concatenate(errors, axis=0)
            normal = matrix.T @ matrix
            normal.flat[:: normal.shape[0] + 1] += damping
            try:
                delta = np.linalg.solve(normal, matrix.T @ residual)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(normal, matrix.T @ residual, rcond=None)[0]
            delta = np.clip(delta, -0.15, 0.15)
            q_xml = self._clamp_xml(q_xml + delta)
            if float(np.linalg.norm(delta)) < 1.0e-4:
                break

        if wrist_isaac is not None:
            wrist = np.asarray(wrist_isaac, dtype=np.float64)
            if wrist.shape != (NUM_BODY_JOINTS,) or not np.all(np.isfinite(wrist)):
                raise ValueError("reference joint_pos must be finite (29,)")
            for name in (
                "left_wrist_roll_joint", "left_wrist_pitch_joint",
                "left_wrist_yaw_joint", "right_wrist_roll_joint",
                "right_wrist_pitch_joint", "right_wrist_yaw_joint",
            ):
                xml_index = XML_JOINT_NAMES.index(name)
                isaac_index = ISAACLAB_JOINT_NAMES.index(name)
                q_xml[xml_index] = wrist[isaac_index]
            q_xml = self._clamp_xml(q_xml)

        self._set_qpos(self.retarget_data, q_xml, root_rotation)
        positions = np.stack([
            self.retarget_data.xpos[self.body_id[name]].copy()
            for name in TRACKED_BODY_NAMES
        ])
        rotations = _normalize_quat(np.stack([
            self.retarget_data.xquat[self.body_id[name]].copy()
            for name in TRACKED_BODY_NAMES
        ]))
        return q_xml, positions, rotations

    def retarget_chunk(
        self,
        smpl_joints: np.ndarray,
        smpl_pose: np.ndarray,
        body_quat: np.ndarray,
        joint_pos: np.ndarray | None,
        *,
        iterations: int = 3,
        future_iterations: int | None = None,
        horizon_iterations: int = 2,
        initialization_iterations: int = 12,
        damping: float = 2.0e-2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        joints = np.asarray(smpl_joints, dtype=np.float64)
        pose = np.asarray(smpl_pose, dtype=np.float64)
        rotations = np.asarray(body_quat, dtype=np.float64)
        if (
            joints.shape != (FUTURE_LENGTH, 24, 3)
            or pose.shape != (FUTURE_LENGTH, 21, 3)
            or rotations.shape != (FUTURE_LENGTH, 4)
            or not np.all(np.isfinite(joints))
            or not np.all(np.isfinite(pose))
            or not np.all(np.isfinite(rotations))
        ):
            raise ValueError("ScaleBFM reference chunk has invalid shape or values")
        wrist = None if joint_pos is None else np.asarray(joint_pos, dtype=np.float64)
        if wrist is not None and (
            wrist.shape != (FUTURE_LENGTH, NUM_BODY_JOINTS)
            or not np.all(np.isfinite(wrist))
        ):
            raise ValueError("ScaleBFM reference joint_pos must be finite (6,29)")
        if (
            iterations < 1
            or horizon_iterations < 1
            or initialization_iterations < 1
            or (future_iterations is not None and future_iterations < 1)
        ):
            raise ValueError("retarget iterations must be positive")
        causal_iterations = (
            max(iterations, initialization_iterations)
            if not self._retarget_initialized
            else iterations
        )

        reference_q = np.zeros((FUTURE_LENGTH, NUM_BODY_JOINTS), dtype=np.float64)
        reference_pos = np.zeros(
            (FUTURE_LENGTH, NUM_TRACKED_LINKS, 3), dtype=np.float64)
        reference_rot = np.zeros(
            (FUTURE_LENGTH, NUM_TRACKED_LINKS, 4), dtype=np.float64)

        repeated = (
            np.allclose(joints, joints[:1], rtol=0.0, atol=1.0e-7)
            and np.allclose(pose, pose[:1], rtol=0.0, atol=1.0e-7)
            and np.allclose(rotations, rotations[:1], rtol=0.0, atol=1.0e-7)
            and (
                wrist is None
                or np.allclose(wrist, wrist[:1], rtol=0.0, atol=1.0e-7)
            )
        )
        if repeated:
            targets = smpl_task_targets(joints[0], pose[0], rotations[0])
            q_xml, link_pos, link_rot = self._solve_one(
                targets,
                None if wrist is None else wrist[0],
                iterations=causal_iterations,
                damping=damping,
            )
            reference_q[:] = xml_to_isaac(q_xml)
            reference_pos[:] = link_pos
            reference_rot[:] = link_rot
            self._retarget_xml = q_xml.copy()
            self._retarget_initialized = True
            return reference_q, reference_pos, reference_rot

        # A full per-frame DLS solve takes longer than one 20 ms controller
        # period under concurrent video rendering.  Production therefore
        # solves the causal sample and the 100 ms horizon endpoint, then
        # interpolates a feasible joint-space path between them.  Exact Quest
        # wrist values and each sample's root orientation are still applied
        # before forward kinematics.  A non-None future_iterations retains the
        # slower per-sample path for parity/error diagnostics.
        first_targets = smpl_task_targets(joints[0], pose[0], rotations[0])
        first_q, first_pos, first_rot = self._solve_one(
            first_targets,
            None if wrist is None else wrist[0],
            iterations=causal_iterations,
            damping=damping,
        )
        reference_q[0] = xml_to_isaac(first_q)
        reference_pos[0] = first_pos
        reference_rot[0] = first_rot
        causal_start = first_q.copy()

        if future_iterations is not None:
            horizon_start = first_q.copy()
            for index in range(1, FUTURE_LENGTH):
                self._retarget_xml = horizon_start
                targets = smpl_task_targets(
                    joints[index], pose[index], rotations[index])
                q_xml, link_pos, link_rot = self._solve_one(
                    targets,
                    None if wrist is None else wrist[index],
                    iterations=future_iterations,
                    damping=damping,
                )
                reference_q[index] = xml_to_isaac(q_xml)
                reference_pos[index] = link_pos
                reference_rot[index] = link_rot
                horizon_start = q_xml.copy()
        else:
            self._retarget_xml = first_q.copy()
            final_targets = smpl_task_targets(
                joints[-1], pose[-1], rotations[-1])
            final_q, final_pos, final_rot = self._solve_one(
                final_targets,
                None if wrist is None else wrist[-1],
                iterations=horizon_iterations,
                damping=damping,
            )
            reference_q[-1] = xml_to_isaac(final_q)
            reference_pos[-1] = final_pos
            reference_rot[-1] = final_rot
            for index in range(1, FUTURE_LENGTH - 1):
                alpha = index / (FUTURE_LENGTH - 1)
                q_xml = self._clamp_xml(
                    first_q + alpha * (final_q - first_q))
                if wrist is not None:
                    for name in (
                        "left_wrist_roll_joint",
                        "left_wrist_pitch_joint",
                        "left_wrist_yaw_joint",
                        "right_wrist_roll_joint",
                        "right_wrist_pitch_joint",
                        "right_wrist_yaw_joint",
                    ):
                        xml_index = XML_JOINT_NAMES.index(name)
                        isaac_index = ISAACLAB_JOINT_NAMES.index(name)
                        q_xml[xml_index] = wrist[index, isaac_index]
                    q_xml = self._clamp_xml(q_xml)
                targets = smpl_task_targets(
                    joints[index], pose[index], rotations[index])
                self._set_qpos(
                    self.retarget_data,
                    q_xml,
                    targets["pelvis"][1],
                )
                reference_q[index] = xml_to_isaac(q_xml)
                reference_pos[index] = np.stack([
                    self.retarget_data.xpos[self.body_id[name]].copy()
                    for name in TRACKED_BODY_NAMES
                ])
                reference_rot[index] = _normalize_quat(np.stack([
                    self.retarget_data.xquat[self.body_id[name]].copy()
                    for name in TRACKED_BODY_NAMES
                ]))
        self._retarget_xml = causal_start
        self._retarget_initialized = True
        return reference_q, reference_pos, reference_rot


@dataclass(frozen=True)
class PolicyOutput:
    joint_target_isaac: np.ndarray
    raw_action: np.ndarray
    inference_ms: float


class ScaleBFMPolicy:
    """Strict ScaleBFM-M actor loader and deterministic 50 Hz inference."""

    def __init__(
        self,
        checkpoint: Path,
        kinematics: G1Kinematics,
        *,
        source_path: Path,
        device: str = "cuda",
    ):
        import torch

        # The policy is CUDA-bound and the online IK solves only 29x29
        # systems.  Large CPU thread pools add scheduler jitter under the
        # simulator's concurrent video render/encode load without improving
        # throughput, so keep PyTorch's host-side work deterministic.
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch permits this setting only before its first inter-op
            # launch.  Repeated in-process policy construction in diagnostics
            # can legitimately arrive later; the first setting still holds.
            pass

        source_path = Path(source_path).expanduser().resolve()
        specification = importlib.util.spec_from_file_location(
            "sonic_v3_scalebfm_humanoid_transformer", source_path)
        if specification is None or specification.loader is None:
            raise ImportError(
                f"cannot import ScaleBFM transformer source: {source_path}")
        architecture = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(architecture)
        HumanoidTransformer = architecture.HumanoidTransformer
        TaskEmbedder = architecture.TaskEmbedder

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("ScaleBFM was configured for CUDA but CUDA is unavailable")
        self.device = torch.device(device)
        self.kinematics = kinematics
        self.parameters = joint_control_parameters(ISAACLAB_JOINT_NAMES)

        payload = torch.load(
            Path(checkpoint), map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError("ScaleBFM checkpoint has no model_state_dict")
        state = payload["model_state_dict"]
        if not isinstance(state, dict):
            raise ValueError("ScaleBFM model_state_dict is not a mapping")

        self.actor = HumanoidTransformer(
            64, 29, 29, 256, 4, 256, 4).eval()
        self.task_embedder = TaskEmbedder(267, 256, None, []).eval()
        self.actor.load_state_dict(
            self._subset(state, "actor"), strict=True)
        self.task_embedder.load_state_dict(
            self._subset(state, "actor_task_embedder"), strict=True)
        self.actor.to(self.device)
        self.task_embedder.to(self.device)

        self._root_history: deque[np.ndarray] = deque(maxlen=CONTEXT_LENGTH)
        self._angular_history: deque[np.ndarray] = deque(maxlen=CONTEXT_LENGTH)
        self._position_history: deque[np.ndarray] = deque(maxlen=CONTEXT_LENGTH)
        self._velocity_history: deque[np.ndarray] = deque(maxlen=CONTEXT_LENGTH)
        self._action_history: deque[np.ndarray] = deque(maxlen=CONTEXT_LENGTH)
        self.reset()
        self._warmup()

    @staticmethod
    def _subset(state: Mapping[str, Any], prefix: str) -> dict[str, Any]:
        marker = prefix + "."
        result = {
            key[len(marker):]: value
            for key, value in state.items()
            if key.startswith(marker)
        }
        if not result:
            raise ValueError(f"ScaleBFM checkpoint is missing {prefix} weights")
        return result

    def reset(self) -> None:
        self._root_history.clear()
        self._angular_history.clear()
        self._position_history.clear()
        self._velocity_history.clear()
        self._action_history.clear()

    def _warmup(self) -> None:
        torch = self.torch
        with torch.inference_mode():
            task = self.task_embedder(torch.zeros(
                1, FUTURE_LENGTH, 267, dtype=torch.float32,
                device=self.device,
            ))
            output = self.actor(
                torch.zeros(1, CONTEXT_LENGTH, 64, device=self.device),
                torch.zeros(1, CONTEXT_LENGTH, 29, device=self.device),
                task,
            )
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError("ScaleBFM warmup produced non-finite actions")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _fill(history: deque[np.ndarray], value: np.ndarray) -> None:
        if not history:
            for _ in range(CONTEXT_LENGTH):
                history.append(np.asarray(value, dtype=np.float32).copy())
        else:
            history.append(np.asarray(value, dtype=np.float32).copy())

    def infer(
        self,
        *,
        root_quat_world: np.ndarray,
        base_angular_velocity: np.ndarray,
        joint_position_isaac: np.ndarray,
        joint_velocity_isaac: np.ndarray,
        target_position_base: np.ndarray,
        target_rotation_base: np.ndarray,
    ) -> PolicyOutput:
        root = _normalize_quat(np.asarray(root_quat_world, dtype=np.float64))
        angular = np.asarray(base_angular_velocity, dtype=np.float64)
        position = np.asarray(joint_position_isaac, dtype=np.float64)
        velocity = np.asarray(joint_velocity_isaac, dtype=np.float64)
        target_pos = np.asarray(target_position_base, dtype=np.float64)
        target_rot = _normalize_quat(
            np.asarray(target_rotation_base, dtype=np.float64))
        if (
            root.shape != (4,)
            or angular.shape != (3,)
            or position.shape != (29,)
            or velocity.shape != (29,)
            or target_pos.shape != (6, 14, 3)
            or target_rot.shape != (6, 14, 4)
        ):
            raise ValueError("ScaleBFM inference input shape mismatch")
        packed = np.concatenate((root, angular, position, velocity,
                                 target_pos.reshape(-1), target_rot.reshape(-1)))
        if not np.all(np.isfinite(packed)):
            raise ValueError("ScaleBFM inference inputs must be finite")

        self._fill(self._root_history, root)
        self._fill(self._angular_history, angular)
        self._fill(self._position_history, position)
        self._fill(self._velocity_history, velocity)
        if not self._action_history:
            for _ in range(CONTEXT_LENGTH):
                self._action_history.append(np.zeros(29, dtype=np.float32))

        roots = np.stack(self._root_history)
        gravity = quat_rotate_inverse(
            roots, np.broadcast_to(np.asarray([0.0, 0.0, -1.0]), (3, 3)))
        prop = np.concatenate((
            gravity,
            np.stack(self._angular_history),
            np.stack(self._position_history) - self.parameters.default,
            np.stack(self._velocity_history) * 0.05,
        ), axis=-1).astype(np.float32)

        current_pos, current_rot = self.kinematics.current_links(position)
        target_relative_pos = target_pos - current_pos[None, :, :]
        tangent = np.broadcast_to(
            np.asarray([1.0, 0.0, 0.0]), (6, 14, 3))
        normal = np.broadcast_to(
            np.asarray([0.0, 0.0, 1.0]), (6, 14, 3))
        target_six = np.concatenate((
            quat_rotate(target_rot, tangent),
            quat_rotate(target_rot, normal),
        ), axis=-1)
        relative_rot = quat_multiply(
            target_rot,
            quat_conjugate(np.broadcast_to(current_rot, (6, 14, 4))),
        )
        relative_six = np.concatenate((
            quat_rotate(relative_rot, tangent),
            quat_rotate(relative_rot, normal),
        ), axis=-1)
        time_offsets = np.arange(FUTURE_LENGTH, dtype=np.float32)[:, None]
        task = np.concatenate((
            target_pos.reshape(6, -1),
            target_relative_pos.reshape(6, -1),
            target_six.reshape(6, -1),
            relative_six.reshape(6, -1),
            time_offsets,
            np.ones((FUTURE_LENGTH, NUM_TRACKED_LINKS), dtype=np.float64),
        ), axis=-1).astype(np.float32)
        if task.shape != (6, 267):
            raise AssertionError(f"ScaleBFM task observation is {task.shape}")

        torch = self.torch
        started = time.perf_counter()
        with torch.inference_mode():
            task_tensor = torch.from_numpy(task[None]).to(self.device)
            task_tokens = self.task_embedder(task_tensor)
            raw = self.actor(
                torch.from_numpy(prop[None]).to(self.device),
                torch.from_numpy(np.stack(self._action_history)[None]).to(
                    self.device),
                task_tokens,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        inference_ms = (time.perf_counter() - started) * 1000.0
        raw_numpy = raw.detach().cpu().numpy()[0].astype(np.float64)
        if raw_numpy.shape != (29,) or not np.all(np.isfinite(raw_numpy)):
            raise RuntimeError("ScaleBFM produced an invalid action")
        self._action_history.append(raw_numpy.astype(np.float32))
        target = (
            raw_numpy * self.parameters.action_scale.astype(np.float64)
            + self.parameters.default.astype(np.float64)
        )
        if not np.all(np.isfinite(target)):
            raise RuntimeError("ScaleBFM produced a non-finite joint target")
        return PolicyOutput(
            joint_target_isaac=target,
            raw_action=raw_numpy,
            inference_ms=inference_ms,
        )


def reference_to_current_base(
    reference_position_anchor: np.ndarray,
    reference_rotation_anchor: np.ndarray,
    *,
    anchor_position_world: np.ndarray,
    anchor_rotation_world: np.ndarray,
    current_position_world: np.ndarray,
    current_rotation_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(reference_position_anchor, dtype=np.float64)
    rotations = _normalize_quat(
        np.asarray(reference_rotation_anchor, dtype=np.float64))
    if positions.shape != (6, 14, 3) or rotations.shape != (6, 14, 4):
        raise ValueError("reference link targets must be (6,14,3/4)")
    anchor_position = np.asarray(anchor_position_world, dtype=np.float64)
    anchor_rotation = _normalize_quat(
        np.asarray(anchor_rotation_world, dtype=np.float64))
    current_position = np.asarray(current_position_world, dtype=np.float64)
    current_rotation = _normalize_quat(
        np.asarray(current_rotation_world, dtype=np.float64))
    world_positions = anchor_position + quat_rotate(
        anchor_rotation, positions)
    base_positions = quat_rotate_inverse(
        current_rotation, world_positions - current_position)
    world_rotations = quat_multiply(anchor_rotation, rotations)
    base_rotations = _normalize_quat(quat_multiply(
        quat_conjugate(current_rotation), world_rotations))
    return base_positions, base_rotations


class SafeJointTargetLimiter:
    """Finite, joint-limit and per-tick rate guard for body LowCmd targets."""

    def __init__(self, kinematics: G1Kinematics, rate_fraction: float = 0.75):
        if not 0.0 < rate_fraction <= 1.0:
            raise ValueError("rate_fraction must be in (0,1]")
        self.kinematics = kinematics
        self.rate_fraction = float(rate_fraction)
        self.parameters_xml = joint_control_parameters(XML_JOINT_NAMES)
        self.previous_xml: np.ndarray | None = None

    def reset(self, current_xml: np.ndarray | None = None) -> None:
        self.previous_xml = (
            None if current_xml is None
            else np.asarray(current_xml, dtype=np.float64).copy()
        )

    def apply(
        self,
        target_isaac: np.ndarray,
        current_xml: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        target = isaac_to_xml(np.asarray(target_isaac, dtype=np.float64))
        current = np.asarray(current_xml, dtype=np.float64)
        if (
            target.shape != (29,) or current.shape != (29,)
            or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(current))
            or not math.isfinite(dt)
        ):
            raise ValueError("body command limiter received invalid values")
        target = np.clip(
            target, self.kinematics.lower_xml, self.kinematics.upper_xml)
        previous = current if self.previous_xml is None else self.previous_xml
        step = (
            self.parameters_xml.velocity.astype(np.float64)
            * self.rate_fraction * float(np.clip(dt, 0.005, 0.05))
        )
        target = np.clip(target, previous - step, previous + step)
        self.previous_xml = target.copy()
        return target
