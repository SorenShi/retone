#!/usr/bin/env python3
"""Benchmark ScaleBFM-M/XL on a common 50 Hz G1 reference trajectory.

The benchmark runs the released policies in closed-loop MuJoCo simulation
using ScaleTrack's own G1 XML and the production sonic_capture_v3 PD/command
limiter.  Its tracking metrics intentionally mirror Humanoid-GPT's public
``tracking.metrics`` definitions so the same motion can be compared without
mixing position-error conventions.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from sonic_capture_v3.scalebfm import (
    CONTEXT_LENGTH,
    G1Kinematics,
    ISAACLAB_JOINT_NAMES,
    TRACKED_BODY_NAMES,
    XML_JOINT_NAMES,
    SafeJointTargetLimiter,
    ScaleBFMPolicy,
    joint_control_parameters,
    quat_conjugate,
    quat_multiply,
    quat_rotate_inverse,
    reference_to_current_base,
    xml_to_isaac,
)


CONTROL_DT = 0.02
SIM_DT = 0.001
FUTURE_FRAMES = 6

VARIANTS = {
    "M": ("humanoid_transformer_m", 256, 4, 256, 4),
    "XL": ("humanoid_transformer_xl", 384, 6, 384, 6),
}


class VariantPolicy(ScaleBFMPolicy):
    """ScaleBFM loader with the released architecture size made explicit."""

    def __init__(
        self,
        checkpoint: Path,
        kinematics: G1Kinematics,
        *,
        source_path: Path,
        embedding_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        device: str,
    ):
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        specification = importlib.util.spec_from_file_location(
            f"scalebfm_benchmark_{embedding_dim}_{num_layers}", source_path)
        if specification is None or specification.loader is None:
            raise ImportError(f"cannot import ScaleBFM source {source_path}")
        architecture = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(architecture)

        self.torch = torch
        self.device = torch.device(device)
        self.kinematics = kinematics
        self.parameters = joint_control_parameters(ISAACLAB_JOINT_NAMES)

        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = payload["model_state_dict"]
        self.actor = architecture.HumanoidTransformer(
            64,
            29,
            29,
            embedding_dim,
            num_heads,
            ff_dim,
            num_layers,
        ).eval()
        self.task_embedder = architecture.TaskEmbedder(
            267, embedding_dim, None, []).eval()
        self.actor.load_state_dict(self._subset(state, "actor"), strict=True)
        self.task_embedder.load_state_dict(
            self._subset(state, "actor_task_embedder"), strict=True)
        self.actor.to(self.device)
        self.task_embedder.to(self.device)

        self._root_history = deque(maxlen=CONTEXT_LENGTH)
        self._angular_history = deque(maxlen=CONTEXT_LENGTH)
        self._position_history = deque(maxlen=CONTEXT_LENGTH)
        self._velocity_history = deque(maxlen=CONTEXT_LENGTH)
        self._action_history = deque(maxlen=CONTEXT_LENGTH)
        self.reset()
        self._warmup()


def ema_qpos(qpos: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    """Match the EMA applied by Humanoid-GPT's public inference script."""
    result = np.empty_like(qpos)
    result[0] = qpos[0]
    for index in range(1, len(qpos)):
        previous_quat = result[index - 1, 3:7]
        current_quat = qpos[index, 3:7]
        if np.dot(previous_quat, current_quat) < 0.0:
            current_quat = -current_quat
        result[index, :3] = (
            alpha * result[index - 1, :3]
            + (1.0 - alpha) * qpos[index, :3]
        )
        result[index, 7:] = (
            alpha * result[index - 1, 7:]
            + (1.0 - alpha) * qpos[index, 7:]
        )
        blended = alpha * previous_quat + (1.0 - alpha) * current_quat
        result[index, 3:7] = blended / np.linalg.norm(blended)
    return result


def recompute_qvel(
    model: mujoco.MjModel, qpos: np.ndarray, dt: float,
) -> np.ndarray:
    qvel = np.zeros((len(qpos), model.nv), dtype=np.float64)
    if len(qpos) < 2:
        return qvel
    for index in range(1, len(qpos)):
        mujoco.mj_differentiatePos(
            model, qvel[index], dt, qpos[index - 1], qpos[index])
    qvel[0] = qvel[1]
    return qvel


def quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
         2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
         2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x),
         1 - 2 * (x * x + y * y)],
    ])


def quat_yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def yaw_matrix(yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.asarray([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def wrap_pi(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def rotation_angles(matrices: np.ndarray) -> np.ndarray:
    traces = np.trace(matrices, axis1=-2, axis2=-1)
    return np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0))


def reference_kinematics(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    body_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    count = len(qpos)
    positions = np.empty((count, len(body_ids), 3), dtype=np.float64)
    quaternions = np.empty((count, len(body_ids), 4), dtype=np.float64)
    nav_positions = np.empty_like(positions)
    nav_rotations = np.empty((count, len(body_ids), 3, 3), dtype=np.float64)

    for index, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        positions[index] = data.xpos[body_ids]
        quaternions[index] = data.xquat[body_ids]
        navigation_rotation = yaw_matrix(quat_yaw(pose[3:7]))
        navigation_origin = np.asarray([pose[0], pose[1], 0.0])
        nav_positions[index] = (
            navigation_rotation.T
            @ (positions[index] - navigation_origin).T
        ).T
        body_rotations = data.xmat[body_ids].reshape(-1, 3, 3)
        nav_rotations[index] = (
            navigation_rotation.T[None] @ body_rotations)

    anchor_position = qpos[0, :3]
    anchor_rotation = qpos[0, 3:7]
    anchor_positions = quat_rotate_inverse(
        anchor_rotation,
        positions - anchor_position[None, None, :],
    )
    anchor_quaternion = np.broadcast_to(
        quat_conjugate(anchor_rotation), quaternions.shape)
    anchor_rotations = quat_multiply(anchor_quaternion, quaternions)
    return {
        "position_anchor": anchor_positions,
        "rotation_anchor": anchor_rotations,
        "position_nav": nav_positions,
        "rotation_nav": nav_rotations,
    }


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(np.max(array)),
    }


def current_error_transforms(
    data: mujoco.MjData,
    body_ids: np.ndarray,
    reference_position_nav: np.ndarray,
    reference_rotation_nav: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    navigation_rotation = yaw_matrix(quat_yaw(data.qpos[3:7]))
    navigation_origin = np.asarray([data.qpos[0], data.qpos[1], 0.0])
    current_position_nav = (
        navigation_rotation.T
        @ (data.xpos[body_ids] - navigation_origin).T
    ).T
    current_rotation_world = data.xmat[body_ids].reshape(-1, 3, 3)
    current_rotation_nav = (
        navigation_rotation.T[None] @ current_rotation_world)

    error_rotation = (
        np.swapaxes(current_rotation_nav, -1, -2)
        @ reference_rotation_nav)
    error_position = np.einsum(
        "kij,kj->ki",
        np.swapaxes(current_rotation_nav, -1, -2),
        reference_position_nav - current_position_nav,
    )
    transforms = np.broadcast_to(
        np.eye(4), (len(body_ids), 4, 4)).copy()
    transforms[:, :3, :3] = error_rotation
    transforms[:, :3, 3] = error_position
    return transforms, error_position, error_rotation


def run_variant(
    *,
    name: str,
    checkpoint: Path,
    source_path: Path,
    kinematics: G1Kinematics,
    reference_qpos: np.ndarray,
    reference_qvel: np.ndarray,
    reference: dict[str, np.ndarray],
    body_ids: np.ndarray,
    architecture: tuple[int, int, int, int],
    device: str,
    policy: VariantPolicy | None = None,
    stop_on_termination: bool = False,
) -> dict[str, object]:
    embedding_dim, num_heads, ff_dim, num_layers = architecture
    owns_policy = policy is None
    if policy is None:
        policy = VariantPolicy(
            checkpoint,
            kinematics,
            source_path=source_path,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            num_layers=num_layers,
            device=device,
        )
    limiter = SafeJointTargetLimiter(kinematics)
    parameters = joint_control_parameters(XML_JOINT_NAMES)
    model = kinematics.model
    model.opt.timestep = SIM_DT
    data = mujoco.MjData(model)
    data.qpos[:] = reference_qpos[0]
    data.qvel[:] = reference_qvel[0]
    mujoco.mj_forward(model, data)
    limiter.reset(reference_qpos[0, 7:])
    policy.reset()

    sensor_id = int(model.sensor("base_gyro").id)
    sensor_address = int(model.sensor_adr[sensor_id])
    sensor_dimension = int(model.sensor_dim[sensor_id])
    sensor_slice = slice(sensor_address, sensor_address + sensor_dimension)
    qpos_ids = np.asarray([
        kinematics.joint_qpos_address[joint] for joint in XML_JOINT_NAMES
    ])
    qvel_ids = np.asarray([
        kinematics.joint_dof_address[joint] for joint in XML_JOINT_NAMES
    ])

    metric_kpt_position: list[float] = []
    metric_kpt_rotation: list[float] = []
    metric_joint_position: list[float] = []
    metric_joint_velocity: list[float] = []
    metric_root_position_mm: list[float] = []
    metric_root_velocity_mms: list[float] = []
    metric_root_yaw: list[float] = []
    inference_ms: list[float] = []
    policy_call_ms: list[float] = []
    full_step_ms: list[float] = []
    qpos_history: list[np.ndarray] = []
    alignment: np.ndarray | None = None
    termination_step = len(reference_qpos)
    termination_reason: str | None = None

    anchor_position = reference_qpos[0, :3].copy()
    anchor_rotation = reference_qpos[0, 3:7].copy()
    for frame in range(len(reference_qpos)):
        step_started = time.perf_counter()
        future_indices = np.minimum(
            frame + np.arange(FUTURE_FRAMES), len(reference_qpos) - 1)
        target_position, target_rotation = reference_to_current_base(
            reference["position_anchor"][future_indices],
            reference["rotation_anchor"][future_indices],
            anchor_position_world=anchor_position,
            anchor_rotation_world=anchor_rotation,
            current_position_world=data.qpos[:3],
            current_rotation_world=data.qpos[3:7],
        )
        current_joint_position = data.qpos[qpos_ids].copy()
        current_joint_velocity = data.qvel[qvel_ids].copy()
        policy_started = time.perf_counter()
        output = policy.infer(
            root_quat_world=data.qpos[3:7],
            base_angular_velocity=data.sensordata[sensor_slice],
            joint_position_isaac=xml_to_isaac(current_joint_position),
            joint_velocity_isaac=xml_to_isaac(current_joint_velocity),
            target_position_base=target_position,
            target_rotation_base=target_rotation,
        )
        policy_call_ms.append((time.perf_counter() - policy_started) * 1000.0)
        inference_ms.append(output.inference_ms)
        target_xml = limiter.apply(
            output.joint_target_isaac, current_joint_position, CONTROL_DT)

        for _ in range(round(CONTROL_DT / SIM_DT)):
            torque = (
                parameters.stiffness * (target_xml - data.qpos[qpos_ids])
                - parameters.damping * data.qvel[qvel_ids]
            )
            data.ctrl[:] = np.clip(
                torque, -parameters.effort, parameters.effort)
            mujoco.mj_step(model, data)
        full_step_ms.append((time.perf_counter() - step_started) * 1000.0)

        transforms, position_error, rotation_error = current_error_transforms(
            data,
            body_ids,
            reference["position_nav"][frame],
            reference["rotation_nav"][frame],
        )
        metric_kpt_position.append(float(np.mean(np.abs(position_error))))
        metric_kpt_rotation.append(float(np.mean(rotation_angles(rotation_error))))
        metric_joint_position.append(float(np.mean(
            np.abs(data.qpos[qpos_ids] - reference_qpos[frame, 7:]))))
        metric_joint_velocity.append(float(np.mean(
            np.abs(data.qvel[qvel_ids] - reference_qvel[frame, 6:]))))
        metric_root_position_mm.append(float(
            np.mean(np.abs(data.qpos[:3] - reference_qpos[frame, :3]))
            * 1000.0))
        metric_root_velocity_mms.append(float(
            np.mean(np.abs(data.qvel[:3] - reference_qvel[frame, :3]))
            * 1000.0))
        metric_root_yaw.append(abs(wrap_pi(
            quat_yaw(data.qpos[3:7])
            - quat_yaw(reference_qpos[frame, 3:7]))))
        qpos_history.append(data.qpos[7:].copy())

        if alignment is None:
            alignment = transforms.copy()
        if termination_step == len(reference_qpos):
            aligned = transforms @ np.linalg.inv(alignment)
            pelvis_torso = aligned[[0, 7]]
            bad_height = np.any(np.abs(pelvis_torso[:, 2, 3]) > 0.25)
            bad_rotation = np.any(
                rotation_angles(pelvis_torso[:, :3, :3]) > 1.0)
            bad_number = not (
                np.all(np.isfinite(data.qpos))
                and np.all(np.isfinite(data.qvel)))
            if bad_height or bad_rotation or bad_number:
                termination_step = frame + 1
                reasons = []
                if bad_height:
                    reasons.append("pelvis/torso relative height error > 0.25 m")
                if bad_rotation:
                    reasons.append("pelvis/torso relative rotation error > 1.0 rad")
                if bad_number:
                    reasons.append("non-finite state")
                termination_reason = "; ".join(reasons)
                if stop_on_termination:
                    break

    positions = np.stack(qpos_history)
    joint_jerk: float | None = None
    if len(positions) >= 4:
        acceleration = (
            positions[2:] - 2.0 * positions[1:-1] + positions[:-2]
        ) / CONTROL_DT**2
        jerk = np.diff(acceleration, axis=0) / CONTROL_DT
        joint_jerk = float(np.mean(np.abs(jerk)))

    params = int(
        sum(value.numel() for value in policy.actor.parameters())
        + sum(value.numel() for value in policy.task_embedder.parameters()))
    result: dict[str, object] = {
        "model": f"ScaleBFM-{name}",
        "frames": len(reference_qpos),
        "evaluated_frames": len(positions),
        "completion": termination_step / len(reference_qpos),
        "termination_step": termination_step,
        "termination_reason": termination_reason,
        "kpt_position_mae_m": float(np.mean(metric_kpt_position)),
        "kpt_position_frame_max_m": float(np.max(metric_kpt_position)),
        "kpt_rotation_mae_rad": float(np.mean(metric_kpt_rotation)),
        "kpt_rotation_frame_max_rad": float(np.max(metric_kpt_rotation)),
        "joint_position_mae_rad": float(np.mean(metric_joint_position)),
        "joint_position_frame_max_rad": float(np.max(metric_joint_position)),
        "joint_velocity_mae_rad_s": float(np.mean(metric_joint_velocity)),
        "joint_velocity_frame_max_rad_s": float(np.max(metric_joint_velocity)),
        "root_position_error_mm": float(np.mean(metric_root_position_mm)),
        "root_position_frame_max_mm": float(np.max(metric_root_position_mm)),
        "root_velocity_error_mm_s": float(np.mean(metric_root_velocity_mms)),
        "root_velocity_frame_max_mm_s": float(np.max(metric_root_velocity_mms)),
        "root_yaw_error_rad": float(np.mean(metric_root_yaw)),
        "root_yaw_frame_max_rad": float(np.max(metric_root_yaw)),
        "joint_jerk_rad_s3": joint_jerk,
        "inference_ms": describe(inference_ms),
        "policy_call_ms": describe(policy_call_ms),
        "full_control_and_physics_step_ms": describe(full_step_ms),
        "parameters": params,
        "architecture": {
            "embedding_dim": embedding_dim,
            "heads": num_heads,
            "ff_dim": ff_dim,
            "layers": num_layers,
        },
    }
    if owns_policy:
        del policy
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=tuple(VARIANTS), default=["M", "XL"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    xml_path = args.scale_root / (
        "ScaleTrack/source/scaletrack/scaletrack/assets/robots/"
        "g1_29dof/g1_29dof.xml")
    source_path = args.scale_root / (
        "ScaleTrack/source/my_rsl_rl/my_rsl_rl/networks/"
        "humanoid_transformer.py")
    kinematics = G1Kinematics(xml_path)
    kinematics.model.opt.timestep = SIM_DT

    with np.load(args.trajectory, allow_pickle=False) as payload:
        qpos = np.asarray(payload["qpos"], dtype=np.float64)
    qpos = ema_qpos(qpos)
    if args.max_frames > 0:
        qpos = qpos[:args.max_frames]
    qvel = recompute_qvel(kinematics.model, qpos, CONTROL_DT)
    body_ids = np.asarray([
        kinematics.body_id[name] for name in TRACKED_BODY_NAMES])
    reference = reference_kinematics(
        kinematics.model, qpos, body_ids)

    results = []
    for model_name in args.models:
        checkpoint_dir, embedding, heads, ff_dim, layers = VARIANTS[model_name]
        checkpoint = (
            args.checkpoint_root / checkpoint_dir / "model_22200.pt")
        results.append(run_variant(
            name=model_name,
            checkpoint=checkpoint,
            source_path=source_path,
            kinematics=kinematics,
            reference_qpos=qpos,
            reference_qvel=qvel,
            reference=reference,
            body_ids=body_ids,
            architecture=(embedding, heads, ff_dim, layers),
            device=args.device,
        ))
    print(json.dumps({
        "trajectory": str(args.trajectory.resolve()),
        "control_hz": round(1.0 / CONTROL_DT),
        "sim_dt": SIM_DT,
        "ema_alpha": 0.8,
        "results": results,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
