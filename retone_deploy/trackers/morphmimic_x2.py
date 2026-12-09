"""MorphMimic (github lzyang2000/morphmimic @ 770394b4; released unified policy v0.1, iteration 60000) on the AgiBot X2.

The released deployment path re-implemented in numpy (nothing of upstream is imported at run time):
deploy/sim2sim/obs.py (policy inputs), deploy/sim2sim/policy_node.py (PolicyRunner.step, ClipReference),
deploy/hardware/node.py (the robot-agnostic hardware loop).  The numbers are READ FROM THE CHECKPOINT'S SIDECAR
x2.json (written by upstream deploy/export_onnx.py from the training code); the tables below only cross-check it.
Upstream has run this policy on the X2 in simulation only (README: "their sim2real tests are waiting for the robots").

Official settings
  * gains: the sidecar's robot.pd (hardware node: Gains.from_deploy) = AgiBot's own RL gains, AimDK extra
    aimdk-extra-x2_rl_deploy-v1.1 x2_rl_deploy_controller/config/motion_control.yaml rl_config.kps / kds, as
    transcribed in morphmimic/robots/x2_agibot.py AGIBOT_PD: hip pitch 120 / 5, hip roll and yaw 100 / 4, knee
    150 / 5, ankles 40 / 2, waist yaw 40.1792 / 2.5579, waist pitch and roll 200 / 2, shoulders and elbow 50 / 3,
    wrists 20 / 2; head 20 / 2 (MorphMimic's).  kp_adapter / kd_adapter are the same table.
  * action: 29 values in the canonical (Unitree G1) joint order.  target = action offset + delta with
    delta[perm] = sign * action * scale[perm] (obs.Robot.targets): scale 0.25 on every body joint (AgiBot's
    action_scale), offset = the training default pose (knees bent: -0.312 / 0.669 / -0.363, elbows -0.6).  The two
    head joints are outside the policy and are commanded to 0.  Canonical joint j is native joint perm[j],
    q_canon = sign * (q[perm] - offset): on the X2 the canonical wrist ROLL slot is the X2 wrist YAW joint negated
    (the forearm twist), the canonical wrist yaw slot is the X2 wrist roll joint, and the elbow zero differs by
    90 deg (offset -pi/2).  This functional map is the policy's own; the ReTone adapter's by-name map
    (RobotSpec.adapter_index) is a different one.
  * nothing between the policy and the drives: no action clip, no target clamp, no filter (Robot.targets -> node.send).
  * observation: 10 frames, oldest first, the first frame after a reset filling every slot, each
    [q_canon - offset_canon (29), dq_canon (29), pelvis gyro (3), gravity in the pelvis frame (3), last action (29)].
  * goal: reference frames frame + 1 .. frame + 10 (policy_node.REFERENCE_LEAD = 1), held at the last frame of a
    clip; per frame [q_ref (29), dq_ref (29), the reference torso position in the heading frame of the WINDOW'S
    FIRST pelvis pose (origin: its x, y on the floor), the 6D rotation of the reference torso relative to the
    robot torso].  The robot torso orientation is the pelvis IMU orientation composed with the three waist joints
    (Robot.anchor_quat).  The goal is position-free: only the heading of the reference has to agree with the
    robot's (goal_anchor "reference"; an export with goal_anchor "robot" is refused, as on upstream hardware).
  * reference velocities: central differences of the 50 Hz joint angles, one-sided at the two ends of a clip
    (morphmimic/data/seed_convert.py finite_diff_velocities = numpy.gradient).  act(frame) therefore reads the
    reference up to frame + 11: lookahead = 11.
  * command timing: the hardware loop reads the state at the 20 ms tick, waits (at most 10 ms) for the policy's
    answer to that very state and sends it at once (node.py policy_loop: read_state -> state_out.send ->
    _await_action -> self.send in the same tick; send_delay_s = 0 by default).  A command leaves as soon as it is
    computed: command_latency_s = 0.  Training randomised a target delay of 0 to 20 ms (env_cfg.ACTUATOR_DELAY_MAX_S).
  * stand: default_q is the pose the upstream hardware node moves to on START and holds until the policy runs,
    its "neutral stand" (NEUTRAL_STAND; node.py stand_pose, --stand neutral), not the action offset;
    stand="default" selects the training default pose, as upstream's --stand default.  With these gains the
    simulated robot does NOT stand on plain PD in either pose (2 x 40 N m/rad at the ankles against about
    190 N m/rad of gravity: it falls forward within 1.0 to 1.4 s); the policy
    holds the stand.  Keep the robot on the hoist until the policy has taken over.
  * simulation plant: physics 5 ms x 4 (sidecar timing); the scene is the trained one of
    morphmimic_env_cfg(eval=True) with one torque motor per joint for the package's explicit PD.

Hardware generation (model_xml)
  The released weights were trained on the older "X2 Ultra" (model x2t2.5, 43.5 kg; motor limits 118 / 36 / 24 /
  48 / 2.2 N m).  model_xml="ultra" (default) is that trained plant, model_xml="ultra_n" the vendor's
  X2_URDF-v1.4.0 "X2 Ultra -N" (44.8 kg; 120 / 60 / 36 / 36 / 6 N m), or the path of any MJCF with the 31 joints,
  one torque motor per joint and a floor.  The chosen MJCF gives tau_max, the joint ranges, the estimator's
  nominal model and the simulated plant.  Nothing in the policy's action mapping depends on a torque limit (flat
  scale 0.25), so gains, action scale and the pelvis -> torso kinematics of the goal stay the checkpoint's.

Estimator model and ReTone
  `nominal` is built on the chosen MJCF with torque motors on the 29 adapter joints only, in adapter order (see
  _estimator_model).  The ReTone adapter (assets/retone/morphmimic_x2, run-time vendor/retone_x2) was trained on
  the "ultra" plant with this sidecar's gains and effort limits: its plant spec keeps those limits
  (trained_tau_max) whatever model_xml is chosen; the drives' own limits (tau_max) only clip the command.

Handing over newly trained weights
  A checkpoint is the folder written by upstream `python -m deploy.export_onnx`:
      policy.onnx   inputs obs_history [B, 93 H], goal_motion [B, 670] and the normalisers / morphology vector
                    named in x2.json `inputs`; output action_motion [B, 29].  A graph that also carries the human
                    interface (goal_human, masks, action_human: the release does) is accepted: those inputs are
                    fed zeros.  Cutting it down to action_motion, as the upstream node does at every start, makes
                    a call about 2.5 times faster:  python -m retone_deploy.trackers.morphmimic_x2 <folder> --cut
                    writes policy_motion.onnx next to it, which is then preferred.
      x2.json       `inputs` and `robot`: native joint names, default pose, action scale, perm / sign / offset, the
                    pelvis -> torso kinematic tree, pd gains and effort limits, timing.
  Run it with  MorphMimicX2Tracker(model="/path/to/folder", model_xml="ultra_n")  (CLI: --model, --model-xml);
  `python -m retone_deploy.trackers.morphmimic_x2 <folder> --model-xml ultra_n` checks it without a run.
  The loader refuses, saying why: a sidecar whose joint list is not the X2's 31 in order, whose canonical order is
  not the 29 adapter joints, whose perm / sign / offset, gains or limits are malformed, whose IMU / root body is not
  the pelvis, whose goal is not the position-free version 2, whose waist axes do not reproduce the chosen MJCF; an
  ONNX without obs_history / goal_motion / action_motion of these widths or with an input nobody provides; and,
  when no model_xml is named, a checkpoint whose trained effort limits are not the default model's motor limits.

Rolling reference window (live sources)
  act_window(window, reading) takes rows [frame - 1, frame, frame + 1 .. frame + 11] ([13, 7 + 31], already turned
  to the robot's heading) and returns exactly what act(frame) returns on the clip those rows were cut from.
  Nothing of the goal is carried from one call to the next: the anchor heading frame is recomputed from row 2
  (frame + 1) on every call, so a window that slides by one frame per call gives a continuous goal.  Only the
  observation history (reset()) is state.  Row 0 (frame - 1) is not read by this policy: the goal starts at
  frame + 1 and its first velocity is the central difference of rows 1 and 3.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from retone_deploy.mathx import qconj, qmul, qnorm
from retone_deploy.paths import asset
from retone_deploy.robots.base import ADAPTER_JOINTS
from retone_deploy.robots.x2 import X2
from retone_deploy.trackers.base import Tracker, nominal_from_names

PROPRIO_DIM, GOAL_K, GOAL_FRAME_DIM, NUM_CANON = 93, 10, 67, 29
REFERENCE_LEAD = 1                 # policy_node.py: at step t the policy sees reference frames t + 1 .. t + K
MOTION_GRAPH = "policy_motion.onnx"            # policy.onnx cut down to action_motion (cut_to_motion)
MODEL_XML = {"ultra": ("x2", "ultra", "morphmimic_x2.xml"),        # the plant the released weights were trained on
             "ultra_n": ("x2", "ultra_n", "x2_ultra_n.xml")}       # vendor X2_URDF-v1.4.0 "X2 Ultra -N"
# AgiBot's RL gains (kp, kd) as transcribed in morphmimic/robots/x2_agibot.py; the head pair is MorphMimic's.
AGIBOT_PD = {"hip_pitch": (120.0, 5.0), "hip_roll": (100.0, 4.0), "hip_yaw": (100.0, 4.0), "knee": (150.0, 5.0),
             "ankle_pitch": (40.0, 2.0), "ankle_roll": (40.0, 2.0), "waist_yaw": (40.1792, 2.5579),
             "waist_pitch": (200.0, 2.0), "waist_roll": (200.0, 2.0), "shoulder_pitch": (50.0, 3.0),
             "shoulder_roll": (50.0, 3.0), "shoulder_yaw": (50.0, 3.0), "elbow": (50.0, 3.0), "wrist_yaw": (20.0, 2.0),
             "wrist_pitch": (20.0, 2.0), "wrist_roll": (20.0, 2.0), "head_yaw": (20.0, 2.0), "head_pitch": (20.0, 2.0)}
# The stand the upstream hardware node moves to on START and holds until the policy runs (deploy/hardware/node.py
# stand_pose, --stand neutral): deploy/vr_teleop/gmr_configs/stand.json "x2" joint_pos, the X2 retarget of one SEED
# standing frame (230413/dance_hiphop_scooby_doo_R_002__A320 frame 36).  X2 robot order.
NEUTRAL_STAND = np.array([
    -0.00636, 0.04335, 0.08753, 0.15071, -0.15043, -0.08717,
    0.01848, -0.04182, -0.23001, 0.12661, -0.18377, 0.10025,
    -0.04337, 0.04672, -0.00211,
    0.25084, 0.53545, -0.67941, -1.07314, 0.17864, 0.25246, -0.22905,
    0.20124, -0.52145, 0.55837, -1.04326, -0.18355, 0.24664, 0.18802,
    0.02191, -0.05141])
# Inputs of the released graph that belong to the human interface.  action_motion does not read them (the upstream
# node cuts them away); the full graph still wants a feed for each: zeros / False.
HUMAN_INPUTS = ("goal_human", "human_point_mask", "human_frame_mask", "human_heading", "human_heading_mask")
_DOWN = np.array([0.0, 0.0, -1.0])


def agibot_gains() -> tuple[np.ndarray, np.ndarray]:
    """AGIBOT_PD as (kp, kd) in X2 robot order."""
    table = [AGIBOT_PD[n.replace("left_", "").replace("right_", "").replace("_joint", "")] for n in X2.joints]
    return np.array([t[0] for t in table]), np.array([t[1] for t in table])


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v rotated by the unit quaternion q (leading dimensions broadcast)."""
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + q[..., :1] * t + np.cross(xyz, t)


def _rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - q[..., :1] * t + np.cross(xyz, t)


def _inverse(q: np.ndarray) -> np.ndarray:
    return qconj(q) / np.sum(q * q, axis=-1, keepdims=True).clip(min=1e-9)


def _yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])


def _rot6d(q: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix, row by row (obs.rot6d)."""
    r, i, j, k = np.moveaxis(q, -1, 0)
    s = 2.0 / np.sum(q * q, axis=-1)
    return np.stack((1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * j + k * r), 1 - s * (i * i + k * k),
                     s * (i * k - j * r), s * (j * k + i * r)), axis=-1)


class Sidecar:
    """The checkpoint's x2.json, checked against the X2 spec."""

    def __init__(self, path: Path):
        self.path = path

        def bad(why: str) -> RuntimeError:
            return RuntimeError(f"{path}: {why}")

        doc = json.loads(path.read_text())
        if "robot" not in doc or "inputs" not in doc:
            raise bad("not a MorphMimic deployment sidecar (it needs the entries `robot` and `inputs`)")
        rob = doc["robot"]
        native = tuple(rob["native_joint_names"])
        if native != tuple(X2.joints):
            diff = [f"{i}: {a} / {b}" for i, (a, b) in enumerate(zip(native, X2.joints)) if a != b][:4]
            raise bad(f"native_joint_names ({len(native)}) are not the X2 joint order ({X2.nj}); first differences "
                      f"(sidecar / X2): {diff}")
        canon = tuple(doc.get("canonical_joint_order", rob.get("canonical_joint_names", ())))
        if canon != tuple(ADAPTER_JOINTS):
            raise bad("canonical joint order is not the 29-joint Unitree G1 order the policy outputs")
        if doc.get("goal_anchor", "reference") != "reference":
            raise bad(f"goal_anchor {doc['goal_anchor']!r}: only the position-free goal (\"reference\") is supported; "
                      "the robot-anchored goal needs a pose source that the upstream hardware node does not have either")
        if int(doc.get("goal_version", 2)) != 2:
            raise bad(f"goal_version {doc['goal_version']} (this wrapper builds version 2, the position-free goal)")
        tr = rob["translator"]
        self.perm = np.asarray(tr["perm"], dtype=np.int64)
        self.sign = np.asarray(tr["sign"], dtype=np.float64)
        self.offset = np.asarray(tr["offset"], dtype=np.float64)
        if self.perm.shape != (NUM_CANON,) or len(set(self.perm.tolist())) != NUM_CANON or \
                self.perm.min() < 0 or self.perm.max() >= X2.nj:
            raise bad("translator.perm must list 29 different native joint indices")
        if self.sign.shape != (NUM_CANON,) or not np.all(np.abs(self.sign) == 1.0):
            raise bad("translator.sign must be 29 values of +1 or -1")
        if self.offset.shape != (NUM_CANON,) or not np.isfinite(self.offset).all():
            raise bad("translator.offset must be 29 finite angles")
        self.default_q = np.asarray(rob["default_joint_pos"], dtype=np.float64)
        self.action_scale = np.asarray(rob["action_scale"], dtype=np.float64)
        pd = rob["pd"]
        self.kp = np.asarray(pd["kp"], dtype=np.float64)
        self.kd = np.asarray(pd["kd"], dtype=np.float64)
        self.effort_limit = np.asarray(pd["effort_limit"], dtype=np.float64)
        for name, arr, positive in (("default_joint_pos", self.default_q, False), ("action_scale", self.action_scale, True),
                                    ("pd.kp", self.kp, True), ("pd.kd", self.kd, True),
                                    ("pd.effort_limit", self.effort_limit, True)):
            if arr.shape != (X2.nj,) or not np.isfinite(arr).all() or (positive and not np.all(arr > 0.0)):
                raise bad(f"robot.{name} must be {X2.nj} finite{' positive' if positive else ''} values (native order)")
        if "dc_motor" in rob:
            raise bad("this export drives joints through a DC-motor torque-speed curve (`dc_motor`); the wrapper "
                      "implements the built-in PD plant of the X2's AgiBot gains only")
        if rob["imu_body"] != X2.root_body or rob["root_body"] != X2.root_body or rob["tracked_bodies"][0] != X2.root_body:
            raise bad(f"the policy's IMU body / root body / tracked slot 0 must be the {X2.root_body} "
                      f"(got {rob['imu_body']}, {rob['root_body']}, {rob['tracked_bodies'][0]})")
        self.physics_dt = float(rob["timing"]["physics_dt"])
        self.control_dt = self.physics_dt * int(rob["timing"]["decimation"])
        if abs(self.control_dt - 0.02) > 1e-9:
            raise bad(f"control period {self.control_dt} s; the package runs trackers at 50 Hz")
        fk = rob["fk"]
        self.fk_names = [b["name"] for b in fk["bodies"]]
        self.fk_parent = [int(b["parent"]) for b in fk["bodies"]]
        if not all("pos" in b for b in fk["bodies"]):
            raise bad("the kinematic tree has no body offsets (`fk` `pos`); re-export with the current export_onnx.py")
        self.fk_pos = np.asarray([b["pos"] for b in fk["bodies"]], dtype=np.float64)
        self.fk_quat = np.asarray([b["quat"] for b in fk["bodies"]], dtype=np.float64)
        self.fk_joints = [[(int(j["native_index"]), np.asarray(j["axis"], dtype=np.float64), float(j["ref"]))
                           for j in b["joints"]] for b in fk["bodies"]]
        self.fk_anchor, self.fk_imu, self.fk_slot0 = int(fk["anchor"]), int(fk["imu"]), int(fk["slot0"])
        self.anchor_body = rob["anchor_body"]
        if self.fk_parent[0] != -1 or self.fk_names[0] != X2.root_body or self.fk_slot0 != 0 or self.fk_imu != 0 or \
                self.fk_names[self.fk_anchor] != self.anchor_body:
            raise bad("the kinematic tree must start at the pelvis (IMU and slot 0) and reach the anchor body")
        self.inputs = {k: np.asarray(v, dtype=np.float32) for k, v in doc["inputs"].items()}
        self.facts = {k: doc.get(k) for k in ("run", "iteration", "goal_version", "goal_anchor", "source_checkpoint")}

    def to_canonical(self, q: np.ndarray) -> np.ndarray:
        return self.sign * (q[..., self.perm] - self.offset)

    def to_canonical_delta(self, x: np.ndarray) -> np.ndarray:
        return self.sign * x[..., self.perm]

    def targets(self, action: np.ndarray) -> np.ndarray:
        delta = np.zeros(X2.nj)
        delta[self.perm] = self.sign * action * self.action_scale[self.perm]
        return self.default_q + delta

    def tree(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Orientation [..., n, 4] and position [..., n, 3] of every tree body in the pelvis frame, from native
        joint angles q [..., 31] (Robot._tree_quats / anchor_pose)."""
        lead = q.shape[:-1]
        quat = np.zeros(lead + (len(self.fk_parent), 4))
        pos = np.zeros(lead + (len(self.fk_parent), 3))
        for b, parent in enumerate(self.fk_parent):
            if parent < 0:
                rot = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), lead + (4,))
            else:
                rot = qmul(quat[..., parent, :], self.fk_quat[b])
                pos[..., b, :] = pos[..., parent, :] + _rotate(quat[..., parent, :], self.fk_pos[b])
            for joint, axis, ref in self.fk_joints[b]:
                half = (q[..., joint] - ref)[..., None] / 2.0
                rot = qmul(rot, np.concatenate((np.cos(half), np.sin(half) * axis), axis=-1))
            quat[..., b, :] = rot
        return quat, pos

    def anchor_pose(self, root_pos: np.ndarray, root_quat: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position and orientation of the anchor body (torso) for pelvis poses and native joint angles."""
        quat, pos = self.tree(q)
        return (root_pos + _rotate(root_quat, pos[..., self.fk_anchor, :]),
                qmul(root_quat, quat[..., self.fk_anchor, :]))


class MorphMimicX2Tracker(Tracker):
    name = "morphmimic_x2"
    label = "MorphMimic (released unified policy, AgiBot PD) on the X2 Ultra"
    robot = X2
    command_latency_s = 0.0
    lookahead = REFERENCE_LEAD + GOAL_K            # goal frames frame + 1 .. frame + 10, and frame + 11 for the last velocity
    auto_handover = False                          # the leg-torque load estimate has not been validated on the X2
    clip_targets = False

    def __init__(self, model: str | Path | None = None, model_xml: str | Path | None = None, stand: str = "neutral",
                 threads: int = 1, device: str = "cpu"):
        import mujoco
        import onnxruntime
        self.model_path = self._resolve_model(model)
        self.sidecar = sc = Sidecar(self.model_path.with_name("x2.json"))
        self.variant = "ultra" if model_xml is None else str(model_xml)
        xml = asset(*MODEL_XML[self.variant]) if self.variant in MODEL_XML else Path(self.variant).expanduser()
        if not xml.is_file():
            raise FileNotFoundError(f"model_xml {self.variant!r}: not one of {sorted(MODEL_XML)} and not an MJCF file")
        self.scene_xml = xml
        self.control_dt, self.sim_dt = sc.control_dt, sc.physics_dt
        self.kp, self.kd = sc.kp.copy(), sc.kd.copy()
        self.kp_adapter, self.kd_adapter = sc.kp.copy(), sc.kd.copy()
        if stand not in ("neutral", "default"):
            raise ValueError(f"stand {stand!r}: \"neutral\" (upstream's stand) or \"default\" (the training default pose)")
        self.stand = stand
        self.default_q = NEUTRAL_STAND.copy() if stand == "neutral" else sc.default_q.copy()
        mj_model = mujoco.MjModel.from_xml_path(str(xml))
        self.tau_max = self._motor_limits(mujoco, mj_model, xml)
        self.nominal = nominal_from_names(mujoco, self._estimator_model(mujoco, xml), X2)
        self.q_lower, self.q_upper = self.joint_limits()
        self.anchor_offset = self._check_kinematics(mujoco, mj_model, xml)
        self.trained_limits = bool(np.allclose(self.tau_max, sc.effort_limit, rtol=1e-6))
        # the plant the policy and its ReTone adapter were trained on had these limits (adapter_tau_max)
        self.trained_tau_max = sc.effort_limit.copy()
        if model_xml is None and not self.trained_limits:
            raise RuntimeError(f"{sc.path}: this checkpoint was trained with effort limits {sc.effort_limit.tolist()}, "
                               f"which are not the motor limits of the default model {xml}; name the robot model it is "
                               f"for with model_xml= ({sorted(MODEL_XML)} or an MJCF path)")
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(self.model_path), sess_options=opts,
                                                    providers=["CPUExecutionProvider"])
        self.static_feeds, self.history_len = self._check_graph()
        self.ref = None
        self.frames = None
        self.last_action = np.zeros(NUM_CANON)

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _resolve_model(model) -> Path:
        """None: the released policy of the asset bundle; a folder (an upstream export): its motion-only graph when
        it has been cut, else its policy.onnx; an ONNX file; or the name of a file in assets/x2/morphmimic."""
        if model is None:
            return asset("x2", "morphmimic", MOTION_GRAPH)
        path = Path(model).expanduser()
        if path.is_dir():
            path = path / (MOTION_GRAPH if (path / MOTION_GRAPH).is_file() else "policy.onnx")
        elif not path.exists() and len(path.parts) == 1:
            path = asset("x2", "morphmimic", path.name)
        if not path.is_file():
            raise FileNotFoundError(f"MorphMimic model {model!r}: no such ONNX file ({path})")
        if not path.with_name("x2.json").is_file():
            raise FileNotFoundError(f"{path}: the sidecar x2.json (written next to policy.onnx by upstream "
                                    "deploy/export_onnx.py) is missing")
        if path.name == MOTION_GRAPH:
            # upstream export_onnx writes into an existing folder and never removes an old cut graph: a cut graph
            # older than the policy or its sidecar would run the OLD weights with the NEW normalisers
            newer = [p.name for p in (path.with_name("policy.onnx"), path.with_name("x2.json"))
                     if p.is_file() and p.stat().st_mtime > path.stat().st_mtime + 1.0]
            if newer:
                raise RuntimeError(f"{path} is older than {' and '.join(newer)} next to it (a re-export into the same "
                                   f"folder): cut it again with  python -m retone_deploy.trackers.morphmimic_x2 "
                                   f"{path.parent} --cut   (or delete it to run policy.onnx)")
        return path

    @staticmethod
    def _motor_limits(mujoco, model, xml) -> np.ndarray:
        """Torque limit of the one torque motor each joint must have (the simulated plant writes torques to it)."""
        motor = {}
        for a in range(model.nu):
            plain = (model.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED and model.actuator_gainprm[a, 0] == 1.0
                     and model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE and model.actuator_gear[a, 0] == 1.0
                     and model.actuator_ctrllimited[a])
            if not plain:
                raise RuntimeError(f"{xml}: actuator {model.actuator(a).name!r} is not a torque motor with gear 1 and a "
                                   "ctrlrange")
            motor[model.joint(int(model.actuator_trnid[a, 0])).name] = float(model.actuator_ctrlrange[a, 1])
        missing = [n for n in X2.joints if n not in motor]
        if missing or model.nu != X2.nj:
            raise RuntimeError(f"{xml}: expected one motor per X2 joint ({X2.nj}); {model.nu} actuators, without a "
                               f"motor: {missing}")
        return np.array([motor[n] for n in X2.joints])

    @staticmethod
    def _estimator_model(mujoco, xml):
        """The chosen MJCF with torque motors on the 29 adapter joints only, in adapter order: the G1 build of the
        onboard estimator writes the measured drive torque of adapter joint j to actuator j of its nominal model
        (vendor/tone/onboard.py, impedance/observer.py: ctrl[:] = torque), the X2 build (vendor/retone_x2) to the
        actuator of each joint, which on this model is the same one.  The two head joints stay in the model without
        a motor, at zero."""
        spec = mujoco.MjSpec.from_file(str(xml))
        limit = {a.target: np.array(a.ctrlrange) for a in spec.actuators}
        for a in list(spec.actuators):
            spec.delete(a)
        for joint in X2.adapter_joints:
            spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=True,
                              ctrlrange=limit[joint])
        return spec.compile()

    def _check_kinematics(self, mujoco, model, xml) -> float:
        """The checkpoint's pelvis -> torso tree against the chosen MJCF over 20 random poses.  The torso ORIENTATION
        must agree (it enters the goal through the robot's IMU and waist encoders); a different torso POSITION is
        the other hardware generation's link lengths and is returned (m) for the trial log."""
        sc, rng, data = self.sidecar, np.random.default_rng(0), mujoco.MjData(model)
        qadr = np.asarray([int(model.joint(n).qposadr[0]) for n in X2.joints])
        anchor = int(model.body(sc.anchor_body).id)
        root = int(model.body(X2.root_body).id)
        worst_pos = worst_rot = 0.0
        for _ in range(20):
            data.qpos[:] = model.qpos0
            data.qpos[3:7] = qnorm(rng.normal(size=4))
            q = rng.uniform(-0.8, 0.8, size=X2.nj)
            data.qpos[qadr] = q
            mujoco.mj_kinematics(model, data)
            pos, quat = sc.anchor_pose(data.xpos[root].copy(), data.xquat[root].copy(), q)
            worst_pos = max(worst_pos, float(np.linalg.norm(pos - data.xpos[anchor])))
            worst_rot = max(worst_rot, 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(quat, data.xquat[anchor])))))))
        if worst_rot > 1e-5:
            raise RuntimeError(f"{xml}: the checkpoint's pelvis -> {sc.anchor_body} joint axes ({sc.path}) give a torso "
                               f"orientation {worst_rot:.2e} rad off this model: the weights are for another body")
        return worst_pos

    def _check_graph(self) -> tuple[dict, int]:
        """Feeds that never change (normalisers, morphology vector, idle human interface) and the history length."""
        sc, path = self.sidecar, self.model_path
        inputs = {i.name: i for i in self.session.get_inputs()}
        outputs = {o.name: o for o in self.session.get_outputs()}

        def width(node) -> int:
            return int(node.shape[-1]) if node.shape and isinstance(node.shape[-1], int) else -1

        if "action_motion" not in outputs or width(outputs["action_motion"]) != NUM_CANON:
            raise RuntimeError(f"{path}: no output action_motion [B, {NUM_CANON}] (outputs: "
                               f"{ {k: v.shape for k, v in outputs.items()} }); a policy that acts through the human "
                               "goal only (--policy-goal human) cannot track a robot reference")
        for name, mult in (("obs_history", PROPRIO_DIM), ("goal_motion", GOAL_K * GOAL_FRAME_DIM)):
            if name not in inputs:
                raise RuntimeError(f"{path}: no input {name!r} (inputs: {sorted(inputs)})")
            w = width(inputs[name])
            if w <= 0 or w % mult or (name == "goal_motion" and w != mult):
                raise RuntimeError(f"{path}: input {name} has shape {inputs[name].shape}; expected [B, "
                                   f"{'k x ' if name == 'obs_history' else ''}{mult}]")
        static = {}
        for name, node in inputs.items():
            if name in ("obs_history", "goal_motion"):
                continue
            if name in sc.inputs:
                value = sc.inputs[name]
                if list(value.shape) != list(node.shape):
                    raise RuntimeError(f"{path}: input {name} is {node.shape}, {sc.path} gives {list(value.shape)}")
                static[name] = value
            elif name in HUMAN_INPUTS:
                shape = [d if isinstance(d, int) else 1 for d in node.shape]
                static[name] = np.zeros(shape, dtype=bool if node.type == "tensor(bool)" else np.float32)
            else:
                raise RuntimeError(f"{path}: input {name!r} {node.shape} is neither in {sc.path} `inputs` nor a known "
                                   "human-interface input")
        return static, width(inputs["obs_history"]) // PROPRIO_DIM

    # ------------------------------------------------------------------ reference
    def _tables(self, qpos: np.ndarray) -> dict:
        """What the goal reads of reference rows [N, 7 + 31]: canonical joint angles, torso pose, pelvis pose."""
        sc = self.sidecar
        root_quat = qnorm(qpos[:, 3:7])
        torso_pos, torso_quat = sc.anchor_pose(qpos[:, :3], root_quat, qpos[:, 7:])
        return {"q": sc.to_canonical(qpos[:, 7:]), "torso_pos": torso_pos, "torso_quat": torso_quat,
                "root_pos": qpos[:, :3].copy(), "root_quat": root_quat}

    def _check_rows(self, qpos, rows: int | None, what: str) -> np.ndarray:
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != 7 + X2.nj or (rows is not None and len(qpos) != rows) or len(qpos) < 2:
            want = f"[{'T' if rows is None else rows}, {7 + X2.nj}]"
            raise ValueError(f"{what}: expected reference rows {want} (root xyz, quaternion wxyz, 31 X2 joints), "
                             f"got {qpos.shape}")
        return qpos

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        ref = self._check_rows(ref_qpos, None, "set_reference")
        self.ref = self._tables(ref)
        # joint velocities do not depend on where the reference stands: computed once, as the training data's
        self.ref["qd"] = self.sidecar.to_canonical_delta(np.gradient(ref[:, 7:], self.control_dt, axis=0))

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """The torso and pelvis poses of the moved reference (vectorised waist kinematics, about 0.3 ms per 1000
        frames); the joint tables of set_reference stay."""
        ref = self._check_rows(ref_aligned, len(self.ref["q"]), "align")
        self.ref.update({k: v for k, v in self._tables(ref).items() if k != "q"})

    def reset(self, reading: dict) -> None:
        self.frames = None
        self.last_action = np.zeros(NUM_CANON)

    # ------------------------------------------------------------------ policy
    def observation(self, reading: dict) -> np.ndarray:
        """Push one proprioception frame; the history, oldest frame first [H x 93] (obs.proprio_frame, obs.History)."""
        sc = self.sidecar
        quat = qnorm(reading["root_quat"])
        frame = np.concatenate((
            sc.to_canonical(np.asarray(reading["q"], dtype=np.float64)) - sc.to_canonical(sc.default_q),
            sc.to_canonical_delta(np.asarray(reading["qd"], dtype=np.float64)),
            np.asarray(reading["root_angvel_local"], dtype=np.float64),
            _rotate_inverse(quat, _DOWN),
            self.last_action)).astype(np.float32)
        if self.frames is None:
            self.frames = np.repeat(frame[None], self.history_len, axis=0)
        else:
            self.frames = np.concatenate((self.frames[1:], frame[None]), axis=0)
        return self.frames.reshape(-1)

    def goal(self, tables: dict, rows: np.ndarray, reading: dict) -> np.ndarray:
        """The motion goal [670] of the K reference rows `rows` of `tables` (obs.goal_motion, anchor "reference")."""
        sc = self.sidecar
        quat = qnorm(reading["root_quat"])
        robot_torso = qmul(quat, sc.tree(np.asarray(reading["q"], dtype=np.float64))[0][sc.fk_anchor])
        first = rows[0]
        origin = np.array([tables["root_pos"][first, 0], tables["root_pos"][first, 1], 0.0])
        anchor_pos = _rotate_inverse(_yaw_quat(tables["root_quat"][first])[None], tables["torso_pos"][rows] - origin)
        anchor_rel = qmul(_inverse(robot_torso)[None], tables["torso_quat"][rows])
        return np.concatenate((tables["q"][rows], tables["qd"][rows], anchor_pos, _rot6d(anchor_rel)),
                              axis=-1).reshape(-1).astype(np.float32)

    def inputs(self, frame: int, reading: dict) -> tuple[np.ndarray, np.ndarray]:
        """(obs_history, goal_motion) for reference frame `frame` of the clip; advances the history."""
        rows = np.minimum(frame + REFERENCE_LEAD + np.arange(GOAL_K), len(self.ref["q"]) - 1)
        return self.observation(reading), self.goal(self.ref, rows, reading)

    def window_inputs(self, window: np.ndarray, reading: dict) -> tuple[np.ndarray, np.ndarray]:
        """(obs_history, goal_motion) for a rolling reference window; advances the history."""
        win = self._check_rows(window, 2 + self.lookahead, "act_window")
        tables = self._tables(win)
        qd = np.zeros_like(win[:, 7:])
        qd[1:-1] = (win[2:, 7:] - win[:-2, 7:]) / (2.0 * self.control_dt)
        tables["qd"] = self.sidecar.to_canonical_delta(qd)
        return self.observation(reading), self.goal(tables, 1 + REFERENCE_LEAD + np.arange(GOAL_K), reading)

    def policy(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Run the network; joint position targets in robot order (Robot.targets)."""
        feeds = {"obs_history": obs[None], "goal_motion": goal[None], **self.static_feeds}
        action = self.session.run(["action_motion"], feeds)[0][0].astype(np.float64)
        if not np.isfinite(action).all():
            raise RuntimeError("non-finite MorphMimic action")
        self.last_action = action
        return self.sidecar.targets(action)

    def act(self, frame: int, reading: dict) -> np.ndarray:
        return self.policy(*self.inputs(frame, reading))

    def act_window(self, window: np.ndarray, reading: dict) -> np.ndarray:
        """Targets from a rolling reference window instead of a clip: rows [frame - 1, frame, frame + 1 ..
        frame + lookahead] ([13, 7 + 31], 50 Hz, turned to the robot's heading by the caller).  Row 1 is the
        current frame; the goal is rows 2 .. 11 with central-difference velocities, as act() on a clip."""
        return self.policy(*self.window_inputs(window, reading))

    def describe(self) -> dict:
        sc = self.sidecar
        kp, kd = agibot_gains()
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        return {**super().describe(), "model": str(self.model_path), "model_sha256": digest, "sidecar": str(sc.path),
                "checkpoint": sc.facts, "model_xml": str(self.scene_xml), "hardware_variant": self.variant,
                "agibot_gains": bool(np.allclose(sc.kp, kp) and np.allclose(sc.kd, kd)),
                "trained_effort_limit": sc.effort_limit.tolist(), "motor_limits_as_trained": self.trained_limits,
                "torso_offset_vs_checkpoint_m": self.anchor_offset, "history_frames": self.history_len,
                "lookahead": self.lookahead, "stand": self.stand, "action_offset": sc.default_q.tolist()}


def cut_to_motion(policy_onnx: Path) -> Path:
    """Write policy_motion.onnx next to an exported policy.onnx: the graph cut down to the output action_motion and
    the inputs it reads, the way the upstream policy node cuts it at every start (policy_node.pruned).  onnxruntime
    evaluates a whole graph whatever output is asked for, so the cut graph answers faster.  Needs `onnx`."""
    import onnx
    import onnx.utils
    model = onnx.load(policy_onnx)
    producer = {t: node for node in model.graph.node for t in node.output}
    read, todo = set(), ["action_motion"]
    while todo:
        t = todo.pop()
        if t not in read:
            read.add(t)
            todo.extend(producer[t].input if t in producer else ())
    inputs = [i.name for i in model.graph.input if i.name in read]
    out = Path(policy_onnx).with_name(MOTION_GRAPH)
    out.write_bytes(onnx.utils.Extractor(model).extract_model(inputs, ["action_motion"]).SerializeToString())
    return out


def main() -> int:
    """Check a checkpoint before a run:  python -m retone_deploy.trackers.morphmimic_x2 <folder or onnx> [--cut]"""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("model", help="export folder (policy.onnx + x2.json) or an ONNX file")
    ap.add_argument("--model-xml", default=None, help=f"{sorted(MODEL_XML)} or an MJCF path")
    ap.add_argument("--cut", action="store_true", help=f"first write {MOTION_GRAPH} next to policy.onnx (needs onnx)")
    a = ap.parse_args()
    if a.cut:
        print("wrote", cut_to_motion(Path(a.model) / "policy.onnx" if Path(a.model).is_dir() else Path(a.model)))
    tracker = MorphMimicX2Tracker(model=a.model, model_xml=a.model_xml)
    info = tracker.describe()
    for key in ("model", "model_sha256", "sidecar", "checkpoint", "model_xml", "agibot_gains", "motor_limits_as_trained",
                "torso_offset_vs_checkpoint_m", "history_frames"):
        print(f"{key:30s} {info[key]}")
    for key in ("kp", "kd", "tau_max"):
        print(f"{key:30s} {getattr(tracker, key).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
