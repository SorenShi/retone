"""HumanoidGPT (Galaxy General Robotics, released transformer tracker pns_wo_priv216_trans.onnx), official settings.

Source of every constant (Humanoid-GPT main, ONNX git blob 82ed6796):
  * gains, torque limits, nominal pose, joint order: tracking/constants.py (BASE_KPs, BASE_KDs, TORQUE_LIMIT,
    DEFAULT_QPOS[7:], ACTION_JOINT_NAMES = Unitree motor order), transcribed below.  The official robot code
    (projects/transformer/deploy.py -> deploy/real_robot.py LowLevelControlG1.step) sends exactly consts.KPs /
    consts.KDs with dq = 0 and tau = 0, one command per 50 Hz policy step as soon as it is computed
    (command_latency_s = 0), raw sensor readings, no filter, no clipping of targets.
  * action: q_target = nominal + action * 0.25 * TORQUE_LIMIT / KPs (tracking/infer_utils.py: nn2motor_action,
    g1_infer_env_config action_scale = 0.25), stored in single precision.
  * observation: 16 frames of 136 values, oldest first; the first frame after a reset fills the whole history
    and the previous action starts at zero (projects/transformer/infer_utils.py, G1TrackTransformerInferFn;
    one frame = tracking/infer_utils.py, G1TrackInferFn.get_nn_state):
          0 pelvis gyro                                                      3
          3 gravity direction in the pelvis frame (minus the third row of R) 3
          6 joint positions - nominal pose                                  29
         35 joint velocities                                                29
         64 previous raw action                                             29
         93 reference joint positions (frame t+1) - nominal pose            29
        122 reference pelvis height (t+1)                                    1
        123 reference gravity direction in the reference pelvis frame (t+1)  3
        126 reference root velocity [angular, linear] in the reference heading frame (t+1)   6
        132 cos, sin of wrap(yaw(reference t) - yaw(robot))                  2
        134 R(-yaw(robot)) (xy(reference t) - xy(robot))                     2
  * reference preparation (`prepare_reference`), as the paper benchmark and the official offline player do:
    tracking/infer_utils.py apply_ema_qpos (alpha 0.8, in single precision) followed by
    tracking/convert_qpos2kpt.py qpos2kpt on scene_mjx_track.xml: finite-difference velocities (recompute_qvel:
    forward differences, first row copied from the second), mj_forward per frame, pelvis pose and pelvis
    `cvel` expressed in the heading frame.  Two properties of that upstream code are kept because the policy was
    trained on its output:
      - recompute_qvel writes the WORLD-frame angular velocity into qvel[3:6], which MuJoCo reads as the
        body-frame one; the root-velocity term therefore depends on the absolute heading of the reference.
        Upstream and the benchmark compute it at whatever heading the clip has in its file.  Here it is
        computed on the reference as given to set_reference (a trial reference starts its motion window at
        heading 0) and is NOT recomputed when the control loop aligns the reference to the robot, so a trial
        does not depend on which way the robot faces.
      - `cvel` is the velocity of the pelvis body taken at the whole-robot centre of mass, not at the pelvis.
    The 50 -> 50 Hz resampling of qpos2kpt is the identity on the frames (upstream loses one frame for about 7 %
    of the clip lengths through a floating-point floor; a reference here always keeps its frame count).
    The official player also blends 0.5 s from / to the default pose (interp_sec, end_default_sec); the paper
    benchmark does not and neither does this wrapper: the control loop brings the robot to the first frame.

Command table versus the model file: scene_mjx_track.xml is the G1 variant with 5010 wrist motors (joint
actuatorfrcrange 13.4 N m, armature 0.01) and it limits the ankle and waist roll / pitch joints to 35 N m, while
the policy constants keep 16.778 / 5 N m for the wrists and 50 N m for those joints.  The command table and
tau_max below are the policy constants (what the official robot code sends and what the ReTone adapter was
fitted on); the model file is used for the kinematics of the reference and as the estimator's nominal model.
The estimator's copy gets its torque limits widened to the policy constants: the real drives deliver 50 N m,
and in our runs on a real G1 ankle and waist torques exceeded 35 N m on up to 10 % of the frames.  With the
file's 35 N m the momentum observer would read the excess as an external torque and the foot-force estimate
would shift.  Below 35 N m (everything the benchmark ever produced) the result is the same.

Root position (`root_mode`); the heading always comes from the pelvis IMU:
  "odom"      onboard leg-inertial odometry (reading["root_pos_world"]) against the reference the control loop
              aligned to the robot when the policy took over.  The paper benchmark also feeds this odometry,
              but starts its robot at xy = 0 next to a reference that keeps the clip's own xy.
  "official"  the official robot code has no position estimate and always reports xy = 0
              (G1TrackInferFn.infer_onnx_real): the robot is taken to stand still at the aligned start, so the
              xy term is the distance the reference has travelled, seen from the robot's current heading.
"""
from __future__ import annotations

import numpy as np

from retone_deploy.mathx import qmat, qmul, qnorm, yaw_of, yaw_quat
from retone_deploy.paths import asset
from retone_deploy.robots.g1 import G1
from retone_deploy.trackers.base import CANONICAL_JOINTS, KD, KP, Tracker, nominal_from_names

SIM_DT = 0.001                       # G1TrackMjSim: 1 kHz physics, 20 substeps per policy step
FRAME_DIM, HISTORY_LEN, NUM_JOINTS = 136, 16, 29
EMA_ALPHA = 0.8                      # tracking/infer_utils.py EMA_ALPHA
ACTION_SCALE = 0.25                  # g1_infer_env_config
_KP22, _KP14, _KP50X2, _KP50, _KP40 = 99.09842682, 40.17923737, 28.5012455, 14.25062275, 16.77832794
_KD22, _KD14, _KD50X2, _KD50, _KD40 = 6.30880165, 2.5578897, 1.81444573, 0.90722287, 1.06814146
# tracking/constants.py, Unitree motor order; KPs / KDs are single precision upstream
KPS = np.float32((_KP14, _KP22, _KP14, _KP22, _KP50X2, _KP50X2) * 2 + (_KP14, _KP50X2, _KP50X2)
                 + ((_KP50,) * 5 + (_KP40,) * 2) * 2).astype(np.float64)
KDS = np.float32((_KD14, _KD22, _KD14, _KD22, _KD50X2, _KD50X2) * 2 + (_KD14, _KD50X2, _KD50X2)
                 + ((_KD50,) * 5 + (_KD40,) * 2) * 2).astype(np.float64)
TORQUE_LIMIT = np.array((88.0, 139.0, 88.0, 139.0, 50.0, 50.0) * 2 + (88.0, 50.0, 50.0)
                        + ((25.0,) * 5 + (5.0,) * 2) * 2)
NOMINAL = np.float32((-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2 + (0.0, 0.0, 0.0)
                     + (0.2, 0.3, 0.0, 1.28, 0.0, 0.0, 0.0) + (0.2, -0.3, 0.0, 1.28, 0.0, 0.0, 0.0))

# the transcription is the Unitree actuator-class table (stiffness = armature (2 pi 10 Hz)^2, damping ratio 2)
assert abs(_KP22 - KP["7520_22"]) < 1e-5 and abs(_KP14 - KP["7520_14"]) < 1e-5 and abs(_KP40 - KP["4010"]) < 1e-5
assert abs(_KP50 - KP["5020"]) < 1e-5 and abs(_KP50X2 - 2 * KP["5020"]) < 1e-5 and abs(_KD22 - KD["7520_22"]) < 1e-5


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _heading(quat):
    """Upstream quat2yaw: heading of the body x axis; keeps the precision of its argument."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return _wrap(np.arctan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z)))


def _matrices(quat: np.ndarray) -> np.ndarray:
    """[T, 4] unit quaternions (w, x, y, z) -> [T, 3, 3]."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1).reshape(-1, 3, 3)


def _rotation_vectors(quat: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, angle in [0, pi]) of each unit quaternion."""
    q = np.where(quat[:, 0:1] < 0.0, -quat, quat)
    norm = np.linalg.norm(q[:, 1:], axis=1)
    angle = 2.0 * np.arctan2(norm, q[:, 0])
    small = norm < 1e-12
    factor = np.where(small, 2.0, angle / np.where(small, 1.0, norm))
    return q[:, 1:] * factor[:, None]


def smooth_reference(qpos: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    """Upstream apply_ema_qpos: x[t] = alpha x[t-1] + (1 - alpha) qpos[t] on position, joints and (sign-fixed,
    renormalised) quaternion, in the precision of `qpos`."""
    out = np.empty_like(qpos)
    out[0] = qpos[0]
    for t in range(1, len(qpos)):
        q_prev, q_cur = out[t - 1, 3:7], qpos[t, 3:7]
        if np.dot(q_prev, q_cur) < 0:
            q_cur = -q_cur
        out[t, :3] = out[t - 1, :3] * alpha + qpos[t, :3] * (1 - alpha)
        out[t, 7:] = out[t - 1, 7:] * alpha + qpos[t, 7:] * (1 - alpha)
        blended = q_prev * alpha + q_cur * (1 - alpha)
        out[t, 3:7] = blended / max(np.linalg.norm(blended), 1e-8)
    return out


def reference_velocities(qpos: np.ndarray, dt: float) -> np.ndarray:
    """Upstream recompute_qvel(frame="world"): forward differences; the angular velocity is the rotation vector
    of q[t-1]^-1 q[t] per second, turned to the world frame; row 0 is a copy of row 1."""
    qvel = np.zeros((len(qpos), qpos.shape[1] - 1))
    if len(qpos) < 2:
        return qvel
    quat = qpos[:, 3:7]
    rate = 1.0 / dt
    step = qmul(quat[:-1] * np.array([1.0, -1.0, -1.0, -1.0]), quat[1:])
    omega_body = _rotation_vectors(step) * rate
    qvel[1:, 0:3] = np.diff(qpos[:, 0:3], axis=0) * rate
    qvel[1:, 3:6] = np.einsum("tij,tj->ti", _matrices(quat[:-1]), omega_body)
    qvel[1:, 6:] = np.diff(qpos[:, 7:], axis=0) * rate
    qvel[0] = qvel[1]
    return qvel


def prepare_reference(mujoco, model, ref_qpos: np.ndarray, dt: float) -> dict:
    """The benchmark's reference: apply_ema_qpos, then qpos2kpt(interp_sec=0, end_default_sec=0) reduced to what
    the non-privileged policy reads.  Single-precision arrays, one row per reference frame:
    qpos [T, 36], height [T], gravity [T, 3], root_velocity [T, 6]."""
    smoothed = smooth_reference(np.asarray(ref_qpos, dtype=np.float32)).astype(np.float64)
    smoothed[:, 3:7] = qnorm(smoothed[:, 3:7])
    qpos32 = smoothed.astype(np.float32)
    qvel32 = reference_velocities(smoothed, dt).astype(np.float32)
    pelvis = int(model.body("pelvis").id)
    data = mujoco.MjData(model)
    frames = len(qpos32)
    world = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))          # pelvis pose in the world
    cvel = np.zeros((frames, 6), dtype=np.float32)
    for t in range(frames):
        data.qpos[:] = qpos32[t]
        data.qvel[:] = qvel32[t]
        mujoco.mj_forward(model, data)
        world[t, :3, :3] = data.xmat[pelvis].reshape(3, 3)
        world[t, :3, 3] = data.xpos[pelvis]
        cvel[t] = data.cvel[pelvis]
    # heading ("gravity-view") frame: z up, x along the horizontal projection of the pelvis x axis, origin on the
    # ground below the pelvis (upstream batch_base2navi)
    x_body = _matrices(smoothed[:, 3:7])[:, :, 0]
    x_body = x_body / np.linalg.norm(x_body, axis=-1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(up, x_body)
    y_axis = y_axis / np.linalg.norm(y_axis, axis=-1, keepdims=True)
    heading = np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1))
    heading[:, :3, :3] = np.stack([np.cross(y_axis, up), y_axis, np.broadcast_to(up, y_axis.shape)], axis=-1)
    heading[:, :2, 3] = smoothed[:, :2]
    pose = np.linalg.inv(heading) @ world                                  # pelvis pose in the heading frame
    to_heading = np.swapaxes(heading[:, :3, :3], -1, -2)
    velocity = np.concatenate([np.einsum("tij,tj->ti", to_heading, cvel[:, :3]),
                               np.einsum("tij,tj->ti", to_heading, cvel[:, 3:])], axis=-1)
    return {"qpos": qpos32, "height": pose[:, 2, 3].copy(), "gravity": -pose[:, 2, :3],
            "root_velocity": velocity.astype(np.float32)}


def _widen_torque_limits(mujoco, model, limit: np.ndarray) -> None:
    """Raise every torque bound of the 29 actuated joints (joint actuatorfrcrange, actuator ctrlrange / forcerange)
    to at least `limit` (canonical order), in place."""
    for j, name in enumerate(CANONICAL_JOINTS):
        jid = int(model.joint(name).id)
        lim = float(limit[j])
        if model.jnt_actfrclimited[jid]:
            lo, hi = model.jnt_actfrcrange[jid]
            model.jnt_actfrcrange[jid] = (min(lo, -lim), max(hi, lim))
        for a in np.flatnonzero(np.asarray(model.actuator_trnid)[:, 0] == jid):
            if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            gear = abs(float(model.actuator_gear[a][0])) or 1.0
            if model.actuator_ctrllimited[a]:
                lo, hi = model.actuator_ctrlrange[a]
                model.actuator_ctrlrange[a] = (min(lo, -lim / gear), max(hi, lim / gear))
            if model.actuator_forcelimited[a]:
                lo, hi = model.actuator_forcerange[a]
                model.actuator_forcerange[a] = (min(lo, -lim), max(hi, lim))


class HgptTracker(Tracker):
    name = "hgpt"
    label = "HumanoidGPT (official release pns_wo_priv216_trans, original PD)"
    robot = G1
    sim_dt = SIM_DT
    command_latency_s = 0.0
    lookahead = 1
    # The near-straight stand pose (knee 0.3) makes the leg-torque load estimate about twice as sensitive to torque
    # errors (0.10 of the weight per N m, 0.05 in the other trackers' stand pose).  The automatic hand-over stays on:
    # it needs the estimate to fall below half the threshold first and then stay above it for 0.1 s, and on the fake
    # G1 HGPT stood after taking over at 35 % and at 60 %, while a hand-over at 19 % (an early GO) let it fall.
    clip_targets = False

    def __init__(self, device: str = "cpu", threads: int = 2, root_mode: str = "odom"):
        import mujoco
        import onnxruntime
        if root_mode not in ("odom", "official"):
            raise ValueError(f"root_mode {root_mode!r}: choose 'odom' or 'official'")
        self.root_mode = root_mode
        scene = asset("hgpt", "scene", "scene_mjx_track.xml")
        model = mujoco.MjModel.from_xml_path(str(scene))
        model.opt.timestep = SIM_DT
        joints = tuple(model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE)
        if joints != CANONICAL_JOINTS or (model.nq, model.nv, model.nu) != (36, 35, NUM_JOINTS):
            raise RuntimeError("HumanoidGPT scene: the joints are not the 29 G1 joints in motor order")
        self._mujoco, self._model = mujoco, model
        self.kp, self.kd, self.tau_max = KPS.copy(), KDS.copy(), TORQUE_LIMIT.copy()
        self.kp_adapter, self.kd_adapter = self.kp.copy(), self.kd.copy()
        self.default_q = NOMINAL.astype(np.float64)
        self.target_scale = ACTION_SCALE * TORQUE_LIMIT / KPS
        self.scene_xml = scene                                    # the simulated plant keeps the file's 35 N m limits
        _widen_torque_limits(mujoco, model, TORQUE_LIMIT)
        self.nominal = nominal_from_names(mujoco, model, self.robot)
        self.q_lower, self.q_upper = self.joint_limits()
        gyro_site = int(model.sensor_objid[int(model.sensor("gyro_pelvis").id)])
        self.gyro_R = qmat(model.site_quat[gyro_site])           # gyro axes in the pelvis frame
        opts = onnxruntime.SessionOptions()
        # Two threads by default: HGPT re-encodes its 16-frame history every step (no key/value cache); on an Apple M5
        # one thread takes 4.3 / 6.7 ms (mean / p99) per step, two 3.2 / 4.3 ms, which keeps HGPT + ReTone well
        # inside the time the other trackers need.
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(asset("hgpt", "pns_wo_priv216_trans.onnx")), sess_options=opts,
                                                    providers=["CPUExecutionProvider"])
        node = self.session.get_inputs()[0]
        if node.name != "obs" or tuple(node.shape[1:]) != (HISTORY_LEN, FRAME_DIM):
            raise RuntimeError(f"not the released HumanoidGPT layout: {node.name} {node.shape}")
        self.ref = None
        self.history = None
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def describe(self) -> dict:
        return {**super().describe(), "root_mode": self.root_mode}

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        self.source = np.asarray(ref_qpos, dtype=np.float64)
        self.ref = prepare_reference(self._mujoco, self._model, self.source, self.control_dt)
        self.ref_joints = self.ref["qpos"][:, 7:] - NOMINAL
        self._place(0.0, self.source[0, :2], self.source[0, :2])

    def _place(self, dyaw: float, pivot_xy: np.ndarray, new_xy: np.ndarray) -> None:
        """Heading and horizontal position of the smoothed reference after turning it by dyaw about pivot_xy and
        moving the pivot to new_xy (the smoothing commutes with such a rigid motion)."""
        c, s = np.cos(dyaw), np.sin(dyaw)
        rel = self.ref["qpos"][:, :2].astype(np.float64) - pivot_xy
        xy = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], axis=-1) + new_xy
        quat = qmul(np.broadcast_to(yaw_quat(dyaw), (len(rel), 4)), self.ref["qpos"][:, 3:7].astype(np.float64))
        self.ref_xy = xy.astype(np.float32)
        self.ref_yaw = _heading(quat.astype(np.float32))
        self.start_xy = self.ref_xy[0].astype(np.float64)

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """The pelvis height, gravity direction, heading-frame velocity and joints of the reference stay as
        prepared; only its heading and horizontal position move with the alignment."""
        aligned = np.asarray(ref_aligned, dtype=np.float64)
        dyaw = yaw_of(aligned[0, 3:7]) - yaw_of(self.source[0, 3:7])
        pivot, new_xy = self.source[0, :2], aligned[0, :2]
        c, s = np.cos(dyaw), np.sin(dyaw)
        end = self.source[-1, :2] - pivot
        if np.linalg.norm(np.array([c * end[0] - s * end[1], s * end[0] + c * end[1]]) + new_xy - aligned[-1, :2]) > 1e-6:
            raise ValueError("align(): not a rigid yaw + horizontal shift of the reference given to set_reference()")
        self._place(dyaw, pivot, new_xy)

    def reset(self, reading: dict) -> None:
        self.history = None
        self.last_action = np.zeros(NUM_JOINTS, dtype=np.float32)

    def act(self, frame: int, reading: dict) -> np.ndarray:
        last = len(self.ref_joints) - 1
        t, nxt = min(int(frame), last), min(int(frame) + 1, last)
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        w, x, y, z = quat
        yaw = _heading(quat)
        xy = self.start_xy if self.root_mode == "official" else np.asarray(reading["root_pos_world"], dtype=np.float64)[:2]
        yaw_error = _wrap(self.ref_yaw[t] - yaw)
        dx, dy = self.ref_xy[t] - xy
        c, s = np.cos(-yaw), np.sin(-yaw)
        obs = np.empty(FRAME_DIM, dtype=np.float32)
        obs[0:3] = self.gyro_R.T @ np.asarray(reading["root_angvel_local"], dtype=np.float64)
        obs[3:6] = (-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y)))
        obs[6:35] = np.asarray(reading["q"], dtype=np.float64) - NOMINAL
        obs[35:64] = reading["qd"]
        obs[64:93] = self.last_action
        obs[93:122] = self.ref_joints[nxt]
        obs[122] = self.ref["height"][nxt]
        obs[123:126] = self.ref["gravity"][nxt]
        obs[126:132] = self.ref["root_velocity"][nxt]
        obs[132], obs[133] = np.cos(yaw_error), np.sin(yaw_error)
        obs[134], obs[135] = c * dx - s * dy, s * dx + c * dy
        if self.history is None:
            self.history = np.repeat(obs[None, :], HISTORY_LEN, axis=0)
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs
        action = self.session.run(["continuous_actions"], {"obs": self.history[None]})[0].reshape(-1)
        if not np.isfinite(action).all():
            raise RuntimeError("non-finite HumanoidGPT action")
        self.last_action = action.astype(np.float32, copy=True)
        return (NOMINAL + self.last_action * self.target_scale).astype(np.float32).astype(np.float64)
