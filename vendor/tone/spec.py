"""Plant specification in the canonical (ScaleTrack XML) 29-joint order."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CANONICAL_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
NUM_JOINTS = len(CANONICAL_JOINTS)
FAMILIES = (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw",
)
FAMILY_INDEX = {name: i for i, name in enumerate(FAMILIES)}

# Ecosystem formula table: stiffness = armature_class * (2*pi*10)^2, zeta = 2
_S_7520_14 = 0.010177520 * (20.0 * math.pi) ** 2      # 40.179
_S_7520_22 = 0.025101925 * (20.0 * math.pi) ** 2      # 99.098
_S_5020 = 0.003609725 * (20.0 * math.pi) ** 2         # 14.251
_S_4010 = 0.00425 * (20.0 * math.pi) ** 2             # 16.778
FORMULA_KP = {
    "hip_pitch": _S_7520_14, "hip_roll": _S_7520_22, "hip_yaw": _S_7520_14, "knee": _S_7520_22,
    "ankle_pitch": 2.0 * _S_5020, "ankle_roll": 2.0 * _S_5020,
    "waist_yaw": _S_7520_14, "waist_roll": 2.0 * _S_5020, "waist_pitch": 2.0 * _S_5020,
    "shoulder_pitch": _S_5020, "shoulder_roll": _S_5020, "shoulder_yaw": _S_5020, "elbow": _S_5020,
    "wrist_roll": _S_5020, "wrist_pitch": _S_4010, "wrist_yaw": _S_4010,
}


def family_of(joint: str) -> str:
    name = joint
    for prefix in ("left_", "right_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name.endswith("_joint"):
        name = name[:-len("_joint")]
    if name not in FAMILY_INDEX:
        raise KeyError(f"unknown joint family for {joint}")
    return name


def side_of(joint: str) -> float:
    if joint.startswith("left_"):
        return -1.0
    if joint.startswith("right_"):
        return 1.0
    return 0.0


FAMILY_IDS = np.asarray([FAMILY_INDEX[family_of(j)] for j in CANONICAL_JOINTS], dtype=np.int64)
SIDES = np.asarray([side_of(j) for j in CANONICAL_JOINTS], dtype=np.float64)
KP_FORMULA = np.asarray([FORMULA_KP[family_of(j)] for j in CANONICAL_JOINTS], dtype=np.float64)


@dataclass
class PlantSpec:
    """Deployed PD table of one tracker, canonical order."""

    tracker: str
    kp0: np.ndarray
    kd0: np.ndarray
    tau_max: np.ndarray
    control_dt: float = 0.02

    def __post_init__(self) -> None:
        self.kp0 = np.asarray(self.kp0, dtype=np.float64)
        self.kd0 = np.asarray(self.kd0, dtype=np.float64)
        self.tau_max = np.asarray(self.tau_max, dtype=np.float64)
        for arr in (self.kp0, self.kd0, self.tau_max):
            if arr.shape != (NUM_JOINTS,):
                raise ValueError("plant arrays must be canonical 29-vectors")

    @property
    def patch_log(self) -> np.ndarray:
        """log(kp0 / formula): vendor patches show up here (SONIC hips, ScaleBFM waist)."""
        return np.log(self.kp0 / KP_FORMULA)

    def to_dict(self) -> dict:
        return {"tracker": self.tracker, "kp0": self.kp0.tolist(), "kd0": self.kd0.tolist(),
                "tau_max": self.tau_max.tolist(), "control_dt": self.control_dt}

    @staticmethod
    def from_dict(d: dict) -> "PlantSpec":
        return PlantSpec(d["tracker"], np.asarray(d["kp0"]), np.asarray(d["kd0"]),
                         np.asarray(d["tau_max"]), float(d.get("control_dt", 0.02)))
