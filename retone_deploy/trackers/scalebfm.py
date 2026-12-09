"""ScaleBFM-M (official release, model_22200) with the official control parameters.

Gains / action scale / defaults: ScaleTrack robots/g1_29dof.py, identical to the released deployment
metadata (compiled_checkpoint/humanoid_transformer_m/*/model_22200_tensorrt_metadata.json: stiffness,
damping, action_scale; verified value by value, and re-checked at load when the JSON is in assets/).
Notable official values: hip pitch stays in the 7520_14 class (40.18 / 2.56), waist yaw 100 / 2,
waist roll / pitch 300 / 5, waist action scale 0.25.

The released real-robot package (ScaleBridge) runs a TorchScript + TensorRT export that cannot run on
macOS; here the same weights are loaded from the raw checkpoint through the benchmark's wrapper
(vendor/sonic_capture_v3/scalebfm.py), which builds the 64-d proprioception and 6 x 267-d task tokens.

Root position (`root_mode`):
  "ref"   official ScaleBridge default (reference_forcing: True): the reference pelvis position is
          substituted for the current root position, so targets are R_imu^T (ref_body(t+k) - ref_pelvis(t)).
  "odom"  what the ReTone benchmark fed the tracker: leg-inertial odometry of the onboard estimator
          (the analogue of ScaleBridge's "global" mode without an external tracker).
Joint targets are clipped to the 0.95 soft joint limits (soft_joint_pos_limit_factor of the official
robot config), as in the benchmark.

Command timing (`command_latency_s = control_dt`).  The official ScaleBridge control loop calls env.step(action),
which publishes the joint targets and reads the NEXT observation immediately, and only then sleeps for the rest of
the control period.  The policy output computed from that observation is therefore published at the following
step: every command reaches the drives one full control period (20 ms) after the sensor sample it was computed
from, and each observation is taken just before a new command lands, when the transient of the previous one has
decayed.  The policy depends on this.  It feeds the waist-roll velocity back strongly (d target / d dq =
-0.0195 rad per rad/s, i.e. 5.85 N m s/rad through kp 300, more than the drive's own kd of 5); the waist drive of
the real G1 has free play, so right after a command change the motor-side velocity spikes; a loop that applies the
command as soon as it is computed (10-12 ms after the sample on the laptop) lets the next sample catch that spike,
and the joint goes into a violent 25 Hz self-oscillation.  That happened on a real G1 and is
reproduced in simulation with a loose waist drive (`--sim-loose-joint
waist_roll_joint:2000:1:0.02`): chatter only when the command lands 12-18 ms into the period, none at <= 10 ms or
at >= 20 ms.  Every back-end honours the official timing through Robot.write(cmd, delay_s, not_before_s).
"""
from __future__ import annotations

import json

import numpy as np

from retone_deploy.paths import ASSETS, asset
from retone_deploy.robots.g1 import G1
from retone_deploy.trackers.base import CANONICAL_JOINTS, Tracker, nominal_from_names


class ScaleBFMTracker(Tracker):
    name = "scalebfm"
    label = "ScaleBFM-M (official release, original PD)"
    robot = G1
    sim_dt = 0.001
    command_latency_s = Tracker.control_dt           # official ScaleBridge timing, see the module docstring
    clip_targets = True

    def __init__(self, device: str = "cpu", root_mode: str = "ref"):
        import mujoco
        from benchmark_scalebfm_variants import (CONTROL_DT, FUTURE_FRAMES, SIM_DT, VARIANTS, VariantPolicy,
                                                 reference_kinematics)
        from sonic_capture_v3.scalebfm import (G1Kinematics, TRACKED_BODY_NAMES, XML_JOINT_NAMES, isaac_to_xml,
                                               joint_control_parameters, reference_to_current_base, xml_to_isaac)
        from tone.onboard import gyro_site_rotation
        if tuple(XML_JOINT_NAMES) != CANONICAL_JOINTS:
            raise RuntimeError("ScaleBFM XML joint order is not the canonical order")
        if root_mode not in ("ref", "odom"):
            raise ValueError(root_mode)
        self.root_mode = root_mode
        xml = asset("scalebfm", "g1_29dof", "g1_29dof.xml")
        _, emb, heads, ff, layers = VARIANTS["M"]
        self.kin = G1Kinematics(xml)
        self.kin.model.opt.timestep = SIM_DT
        self.sim_dt, self.control_dt, self.future = float(SIM_DT), float(CONTROL_DT), int(FUTURE_FRAMES)
        self.command_latency_s = self.control_dt
        self.lookahead = self.future - 1
        self.policy = VariantPolicy(asset("scalebfm", "model_22200.pt"), self.kin,
                                    source_path=asset("scalebfm", "humanoid_transformer.py"),
                                    embedding_dim=emb, num_heads=heads, ff_dim=ff, num_layers=layers, device=device)
        params = joint_control_parameters(XML_JOINT_NAMES)
        self.kp = params.stiffness.astype(np.float64)
        self.kd = params.damping.astype(np.float64)
        self.tau_max = params.effort.astype(np.float64)
        self.default_q = params.default.astype(np.float64)
        self.kp_adapter, self.kd_adapter = self.kp.copy(), self.kd.copy()
        self._check_official_metadata(joint_control_parameters)
        self.scene_xml = xml
        self.nominal = nominal_from_names(mujoco, self.kin.model)
        self.q_lower, self.q_upper = self.joint_limits()
        _, self.gyro_R = gyro_site_rotation(mujoco, self.kin.model, "base_gyro")
        self._refkin, self._r2b, self._x2i, self._i2x = reference_kinematics, reference_to_current_base, xml_to_isaac, isaac_to_xml
        self._body_ids = np.asarray([self.kin.body_id[n] for n in TRACKED_BODY_NAMES])
        self.ref = None

    def _check_official_metadata(self, joint_control_parameters) -> None:
        """Compare with the released deployment metadata (assets/scalebfm/model_22200_tensorrt_metadata.json):
        joint order, tracked bodies, history length, future offsets, gains, action scale, defaults, torque limits."""
        from sonic_capture_v3.scalebfm import CONTEXT_LENGTH, FUTURE_LENGTH, ISAACLAB_JOINT_NAMES, TRACKED_BODY_NAMES
        path = ASSETS / "scalebfm" / "model_22200_tensorrt_metadata.json"
        self.official_metadata_checked = False
        if not path.exists():
            return
        meta = json.loads(path.read_text())
        if tuple(meta["joint_names"]) != tuple(ISAACLAB_JOINT_NAMES) or tuple(meta["action_names"]) != tuple(ISAACLAB_JOINT_NAMES):
            raise RuntimeError("ScaleBFM joint order differs from the official deployment metadata")
        if tuple(meta["selected_body_names"]) != tuple(TRACKED_BODY_NAMES):
            raise RuntimeError("ScaleBFM tracked bodies differ from the official deployment metadata")
        if int(meta["history_buffer_size"]) != CONTEXT_LENGTH or list(meta["future_idx"]) != list(range(FUTURE_LENGTH)):
            raise RuntimeError("ScaleBFM history / future layout differs from the official deployment metadata")
        ours = joint_control_parameters(tuple(meta["joint_names"]))
        for key, value in (("stiffness", ours.stiffness), ("damping", ours.damping), ("action_scale", ours.action_scale),
                           ("default_dof_pos", ours.default), ("torque_limit", ours.effort)):
            if not np.allclose(np.asarray(meta[key], dtype=np.float64), value, rtol=1e-5, atol=1e-6):
                raise RuntimeError(f"ScaleBFM {key} differs from the official deployment metadata")
        self.official_metadata_checked = True

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        # link poses relative to the first frame: unchanged by any rigid alignment of the reference
        self.ref = np.asarray(ref_qpos, dtype=np.float64).copy()
        self.kinref = self._refkin(self.kin.model, self.ref, self._body_ids)
        self.anchor_position = self.ref[0, :3].copy()
        self.anchor_rotation = self.ref[0, 3:7].copy()

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        self.ref = np.asarray(ref_aligned, dtype=np.float64).copy()
        self.anchor_position = self.ref[0, :3].copy()
        self.anchor_rotation = self.ref[0, 3:7].copy()

    def reset(self, reading: dict) -> None:
        self.policy.reset()

    def act(self, frame: int, reading: dict) -> np.ndarray:
        T = len(self.ref)
        fut = np.minimum(frame + np.arange(self.future), T - 1)
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        if self.root_mode == "odom":
            position = np.asarray(reading["root_pos_world"], dtype=np.float64)
        else:
            position = self.ref[min(frame, T - 1), :3]
        target_position, target_rotation = self._r2b(
            self.kinref["position_anchor"][fut], self.kinref["rotation_anchor"][fut],
            anchor_position_world=self.anchor_position, anchor_rotation_world=self.anchor_rotation,
            current_position_world=position, current_rotation_world=quat)
        output = self.policy.infer(
            root_quat_world=quat,
            base_angular_velocity=self.gyro_R.T @ np.asarray(reading["root_angvel_local"], dtype=np.float64),
            joint_position_isaac=self._x2i(np.asarray(reading["q"], dtype=np.float64)),
            joint_velocity_isaac=self._x2i(np.asarray(reading["qd"], dtype=np.float64)),
            target_position_base=target_position, target_rotation_base=target_rotation)
        return np.clip(self._i2x(output.joint_target_isaac), self.kin.lower_xml, self.kin.upper_xml)
