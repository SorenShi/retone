"""HoloMotion v1.4.1 (Horizon Robotics, released motion-tracking model model_16200.onnx) with the official settings.

Source of every constant (HoloMotion @ v1.4.1, model repository revision e3c90dd1):
  * gains, action scale, default pose, joint order of the network: the ONNX metadata (joint_stiffness,
    joint_damping, action_scale, default_joint_pos, joint_names), read at load time.  Both official consumers
    take them from there: the MuJoCo evaluator (holomotion/src/evaluation/eval_mujoco_sim2sim.py,
    _apply_onnx_metadata) and the robot runtime (deployment/unitree_g1_ros2_29dof/src/humanoid_policy/
    onnx_policy.py, read_onnx_metadata).  The tables below are that metadata transcribed (three decimals, as
    stored) and only serve as a cross-check at load.
  * torque limits: actuator ctrlrange of assets/robots/unitree/G1/29dof/g1_29dof.xml (where the evaluator clips).
  * observation (604 values, no history; the memory is the transformer's key/value cache): the actor schema of
    the released config.yaml (modules.actor.obs_schema; obs.context_length 1, obs.n_fut_frames 10), assembled
    as evaluation/obs/obs_builder.py::PolicyObsBuilder does from MujocoEvaluator._get_obs_*.  Joints in the
    ONNX (IsaacLab) order, single precision like the evaluator.
          0 reference gravity direction in the reference root frame        3
          3 reference root linear velocity in the reference root frame     3
          6 reference root angular velocity in the reference root frame    3
          9 reference joint positions (raw)                               29
         38 reference root height                                          1
         39 sin, cos of yaw(reference root) - yaw(robot root)              2
         41 gravity direction in the robot root frame                      3
         44 root angular velocity, root frame                              3
         47 joint positions - default pose                                29
         76 joint velocities                                              29
        105 previous raw action                                           29
        134 reference joint positions, frames t+1 .. t+10               10x29
        424 reference root height, t+1 .. t+10                            10
        434 reference gravity direction, t+1 .. t+10                    10x3
        464 reference root linear velocity, t+1 .. t+10                 10x3
        494 reference root angular velocity, t+1 .. t+10                10x3
        524 sin, cos of yaw(reference t+k) - yaw(reference t)           10x2
        544 first two columns of R(robot root)^T R(reference root t+k)  10x6   (row by row)
    Future frames past the end of the reference repeat its last frame.
  * action: q_target = action * action_scale + default pose; no clipping, no filter, dq = 0, tau = 0.
  * reference velocities: the paper benchmark's conversion:
    central differences at 50 Hz (one-sided at the two ends) of the root position and of the sign-continuous
    root quaternion (omega_world = 2 vec(q_dot q*)).  Only the root pose and the joints of a reference enter
    the observation; the root body pose is the free-joint pose.
  * root state: the pelvis IMU quaternion (taken with w >= 0) and gyro, used as they come, in both the
    evaluator and the robot runtime.

Official robot runtime (deployment/unitree_g1_ros2_29dof): same gains from the metadata, dq = 0, tau = 0, policy
at 50 Hz with the newest command re-published at 500 Hz, raw IMU / motor readings, each command sent as soon as
it is computed (command_latency_s = 0), yaw alignment at motion entry (yaw offset = robot yaw - reference yaw on
every reference root quaternion; here the control loop hands over the reference already aligned).  It clamps
targets to the joint ranges widened x2 about their midpoint, which a tracked motion does not reach; the
evaluator does not clamp and neither does this wrapper.

Recurrence index (`official_step_index`), the one place where the two official code paths differ:
  False  the MuJoCo evaluator, which is what the paper benchmark ran and the ReTone adapter was trained on:
         step_idx = (policy steps since reset) mod 32, the cache is never cleared at the wrap
         (32 = algo.config.num_steps_per_env = cache length of the ONNX).
  True   the robot runtime (policy_runtime.py): step_idx counts up; at rope_max_seq_len - 64 (8192 - 64, about
         163 s) the cache is zeroed and the index restarts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from retone_deploy.mathx import qconj, qmul, qnorm
from retone_deploy.paths import asset
from retone_deploy.robots.g1 import G1
from retone_deploy.trackers.base import CANONICAL_JOINTS, Tracker, nominal_from_names

SIM_DT = 0.005                       # simulation_dt of the official evaluator (200 Hz, 4 substeps per policy step)
OBS_DIM, NUM_JOINTS, N_FUT = 604, 29, 10
CONTEXT_LEN = 32                     # config.yaml algo.config.num_steps_per_env
ROPE_RESET_MARGIN = 64               # humanoid_policy/config.py motion_rope_reset_margin
KV_SHAPE = (1, 2, 1, CONTEXT_LEN, 4, 64)

# ONNX metadata of model_16200.onnx in the Unitree motor order (legs L / R, waist yaw / roll / pitch, arms L / R)
_LEG_KP, _LEG_KD = (40.179, 99.098, 40.179, 99.098, 28.501, 28.501), (2.558, 6.309, 2.558, 6.309, 1.814, 1.814)
_ARM_KP, _ARM_KD = (14.251,) * 5 + (16.778,) * 2, (0.907,) * 5 + (1.068,) * 2
_LEG_SCALE, _ARM_SCALE = (0.548, 0.351, 0.548, 0.351, 0.439, 0.439), (0.439,) * 5 + (0.075,) * 2
_LEG_Q0 = (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0)
EXPECTED_KP = np.array(_LEG_KP * 2 + (40.179, 28.501, 28.501) + _ARM_KP * 2)
EXPECTED_KD = np.array(_LEG_KD * 2 + (2.558, 1.814, 1.814) + _ARM_KD * 2)
EXPECTED_ACTION_SCALE = np.array(_LEG_SCALE * 2 + (0.548, 0.439, 0.439) + _ARM_SCALE * 2)
EXPECTED_DEFAULT = np.array(_LEG_Q0 * 2 + (0.0, 0.0, 0.1)
                            + (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0) + (0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0))
EXPECTED_TAU = np.array((88.0, 88.0, 88.0, 139.0, 50.0, 50.0) * 2 + (88.0, 50.0, 50.0)
                        + ((25.0,) * 5 + (5.0,) * 2) * 2)


def _central_diff(series: np.ndarray, dt: float) -> np.ndarray:
    out = np.empty_like(series)
    if len(series) < 2:
        out[:] = 0.0
        return out
    out[1:-1] = (series[2:] - series[:-2]) / (2.0 * dt)
    out[0] = (series[1] - series[0]) / dt
    out[-1] = (series[-1] - series[-2]) / dt
    return out


def _continuous(quats: np.ndarray) -> np.ndarray:
    """Remove sign flips between consecutive quaternions (the benchmark's rule, applied in sequence)."""
    q = np.array(quats, dtype=np.float64, copy=True)
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0.0:
            q[t] = -q[t]
    return q


# Single-precision quaternion helpers, (w, x, y, z), written like the evaluator's torch helpers so that the
# observation agrees with it to rounding.
def _inverse(q: np.ndarray) -> np.ndarray:
    return q * np.float32([1.0, -1.0, -1.0, -1.0]) / np.sum(q * q, axis=-1, keepdims=True)


def _rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q)^T v."""
    qi = _inverse(q)
    t = np.cross(qi[..., 1:], v) * np.float32(2.0)
    return v + qi[..., 0:1] * t + np.cross(qi[..., 1:], t)


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _yaw(q: np.ndarray) -> np.ndarray:
    return np.arctan2(np.float32(2.0) * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                      np.float32(1.0) - np.float32(2.0) * (q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3]))


def _first_two_columns(q: np.ndarray) -> np.ndarray:
    """[..., 6] = R00, R01, R10, R11, R20, R21 of the rotation matrix of q."""
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    s = np.float32(2.0) / np.sum(q * q, axis=-1)
    one = np.float32(1.0)
    return np.stack([one - s * (j * j + k * k), s * (i * j - k * r),
                     s * (i * j + k * r), one - s * (i * i + k * k),
                     s * (i * k - j * r), s * (j * k + i * r)], axis=-1)


class HoloMotionPolicy:
    """The released ONNX (mixture-of-experts transformer with a key/value cache) and its metadata."""

    def __init__(self, path: Path, threads: int = 1, official_step_index: bool = False):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        shapes = {node.name: tuple(node.shape) for node in self.session.get_inputs()}
        if shapes != {"obs": (1, OBS_DIM), "past_key_values": KV_SHAPE, "step_idx": (1,)}:
            raise RuntimeError(f"not the released HoloMotion v1.4.1 layout: {shapes}")
        meta = self.session.get_modelmeta().custom_metadata_map

        def floats(key: str) -> np.ndarray:
            return np.array([float(x) for x in meta[key].split(",") if x != ""], dtype=np.float32)

        self.joint_names = [x for x in meta["joint_names"].split(",") if x != ""]
        self.kp, self.kd = floats("joint_stiffness"), floats("joint_damping")
        self.action_scale, self.default = floats("action_scale"), floats("default_joint_pos")
        self.rope_max_seq_len = int(meta["rope_max_seq_len"])
        self.official_step_index = bool(official_step_index)
        self.reset()

    def reset(self) -> None:
        self.kv = np.zeros(KV_SHAPE, dtype=np.float32)
        self.steps = 0
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def step(self, obs: np.ndarray) -> np.ndarray:
        """obs [604] -> joint targets in ONNX order (single precision, as the evaluator computes them)."""
        if self.official_step_index:
            if self.steps >= self.rope_max_seq_len - ROPE_RESET_MARGIN:
                self.kv = np.zeros(KV_SHAPE, dtype=np.float32)
                self.steps = 0
            index = self.steps
        else:
            index = self.steps % CONTEXT_LEN
        action, self.kv = self.session.run(["actions", "present_key_values"],
                                           {"obs": obs[None, :], "past_key_values": self.kv,
                                            "step_idx": np.array([index], dtype=np.int64)})
        self.steps += 1
        self.last_action = action.reshape(-1).astype(np.float32, copy=True)
        if not np.isfinite(self.last_action).all():
            raise RuntimeError("non-finite HoloMotion action")
        return self.last_action * self.action_scale + self.default


class HoloMotionTracker(Tracker):
    name = "holomotion"
    label = "HoloMotion v1.4.1 (official release model_16200, ONNX metadata PD)"
    robot = G1
    sim_dt = SIM_DT
    command_latency_s = 0.0
    lookahead = N_FUT
    clip_targets = False

    def __init__(self, device: str = "cpu", threads: int = 1, official_step_index: bool = False):
        import mujoco
        scene = asset("holomotion", "scene", "scene_29dof.xml")
        model = mujoco.MjModel.from_xml_path(str(scene))
        model.opt.timestep = SIM_DT
        if (model.nq, model.nv, model.nu) != (36, 35, NUM_JOINTS):
            raise RuntimeError(f"unexpected HoloMotion scene layout nq={model.nq} nv={model.nv} nu={model.nu}")
        self.policy = HoloMotionPolicy(asset("holomotion", "model_16200.onnx"), threads, official_step_index)
        if sorted(self.policy.joint_names) != sorted(CANONICAL_JOINTS):
            raise RuntimeError("HoloMotion ONNX joint names are not the 29 G1 joints")
        # robot index of every network joint, and network index of every robot joint
        self.robot_of_onnx = np.asarray([CANONICAL_JOINTS.index(n) for n in self.policy.joint_names], dtype=np.int64)
        self.onnx_of_robot = np.asarray([self.policy.joint_names.index(n) for n in CANONICAL_JOINTS], dtype=np.int64)
        actuator_of = {model.joint(int(model.actuator_trnid[a][0])).name: a for a in range(model.nu)}
        ctrl_hi = np.asarray(model.actuator_ctrlrange[:, 1], dtype=np.float64)
        self.kp = self.policy.kp[self.onnx_of_robot].astype(np.float64)
        self.kd = self.policy.kd[self.onnx_of_robot].astype(np.float64)
        self.tau_max = np.asarray([ctrl_hi[actuator_of[n]] for n in CANONICAL_JOINTS])
        self.default_q = self.policy.default[self.onnx_of_robot].astype(np.float64)
        for what, ours, expected in (("joint_stiffness", self.kp, EXPECTED_KP), ("joint_damping", self.kd, EXPECTED_KD),
                                     ("action_scale", self.policy.action_scale[self.onnx_of_robot], EXPECTED_ACTION_SCALE),
                                     ("default_joint_pos", self.default_q, EXPECTED_DEFAULT),
                                     ("ctrlrange", self.tau_max, EXPECTED_TAU)):
            if not np.allclose(ours, expected, rtol=0.0, atol=1e-4):         # the metadata is parsed in single precision
                raise RuntimeError(f"HoloMotion {what} differs from the released v1.4.1 values")
        self.kp_adapter, self.kd_adapter = self.kp.copy(), self.kd.copy()
        self.scene_xml = scene
        self.nominal = nominal_from_names(mujoco, model, self.robot)
        self.q_lower, self.q_upper = self.joint_limits()
        self.obs = np.zeros(OBS_DIM, dtype=np.float32)
        self.ref_joints = None

    def describe(self) -> dict:
        return {**super().describe(), "official_step_index": self.policy.official_step_index}

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        ref = np.asarray(ref_qpos, dtype=np.float64)
        dt = self.control_dt
        quat = _continuous(qnorm(ref[:, 3:7]))
        linvel_world = _central_diff(ref[:, 0:3], dt).astype(np.float32)
        angvel_world = (2.0 * qmul(_central_diff(quat, dt), qconj(quat))[:, 1:]).astype(np.float32)
        quat32 = quat.astype(np.float32)
        down = np.broadcast_to(np.float32([0.0, 0.0, -1.0]), linvel_world.shape)
        self.ref_joints = ref[:, 7:][:, self.robot_of_onnx].astype(np.float32)
        self.ref_height = ref[:, 2].astype(np.float32)
        self.ref_gravity = _rotate_inverse(quat32, down)
        self.ref_linvel = _rotate_inverse(quat32, linvel_world)
        self.ref_angvel = _rotate_inverse(quat32, angvel_world)
        self._set_root_quat(quat32)

    def _set_root_quat(self, quat32: np.ndarray) -> None:
        self.ref_quat = quat32
        self.ref_yaw = _yaw(quat32)

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """Only the reference heading depends on where the robot stands: gravity direction, root-frame velocities,
        height and joints are unchanged by a rigid yaw + horizontal shift."""
        self._set_root_quat(qnorm(np.asarray(ref_aligned, dtype=np.float64)[:, 3:7]).astype(np.float32))

    def reset(self, reading: dict) -> None:
        self.policy.reset()

    def act(self, frame: int, reading: dict) -> np.ndarray:
        last = len(self.ref_joints) - 1
        t = min(int(frame), last)
        fut = np.minimum(t + 1 + np.arange(N_FUT), last)
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        quat = (quat if quat[0] >= 0.0 else -quat).astype(np.float32)
        w, x, y, z = quat
        two, one = np.float32(2.0), np.float32(1.0)
        obs = self.obs
        obs[0:3] = self.ref_gravity[t]
        obs[3:6] = self.ref_linvel[t]
        obs[6:9] = self.ref_angvel[t]
        obs[9:38] = self.ref_joints[t]
        obs[38] = self.ref_height[t]
        yaw_error = self.ref_yaw[t] - _yaw(quat)
        obs[39], obs[40] = np.sin(yaw_error), np.cos(yaw_error)
        obs[41:44] = (two * (-z * x + w * y), -two * (z * y + w * x), one - two * (w * w + z * z))
        obs[44:47] = reading["root_angvel_local"]
        obs[47:76] = np.asarray(reading["q"], dtype=np.float64)[self.robot_of_onnx] - self.policy.default
        obs[76:105] = np.asarray(reading["qd"], dtype=np.float64)[self.robot_of_onnx]
        obs[105:134] = self.policy.last_action
        obs[134:424] = self.ref_joints[fut].reshape(-1)
        obs[424:434] = self.ref_height[fut]
        obs[434:464] = self.ref_gravity[fut].reshape(-1)
        obs[464:494] = self.ref_linvel[fut].reshape(-1)
        obs[494:524] = self.ref_angvel[fut].reshape(-1)
        yaw_ahead = self.ref_yaw[fut] - self.ref_yaw[t]
        obs[524:544] = np.stack([np.sin(yaw_ahead), np.cos(yaw_ahead)], axis=-1).reshape(-1)
        obs[544:604] = _first_two_columns(_multiply(_inverse(quat), self.ref_quat[fut])).reshape(-1)
        return self.policy.step(obs)[self.onnx_of_robot].astype(np.float64)
