"""SuperMimic* : the CuboiLeo third-party reproduction (release e8-boneseed-100k), NOT author weights.

The reproduction is a simulation release (mjlab) without real-robot code, so "official settings" are
its training-time control interface (src/supermimic/envs/tracking_env_cfg.py @ ba610534):
  * actuators / gains: mjlab asset_zoo G1 (get_g1_robot_cfg): kp = armature (2 pi 10)^2,
    kd = 4 armature (2 pi 10), reflected rotor inertia per actuator class, ankles and waist
    roll / pitch = two 5020 actuators (x2); hip pitch in the 7520_14 class;
  * action: JointPositionAction, scale = G1_ACTION_SCALE = 0.25 effort / kp, default offset,
    no target clipping; decimation 4 x 5 ms;
  * observation: proprioception only (q - default, dq, pelvis gyro, projected gravity, last action),
    10-frame history, plus 10 future reference frames (tone/supermimic_policy.py).
"""
from __future__ import annotations

import json

import numpy as np

from retone_deploy.paths import asset
from retone_deploy.robots.g1 import G1
from retone_deploy.trackers.base import CANONICAL_JOINTS, EFFORT, Tracker, nominal_from_names

_W = 10 * 2 * 3.1415926535
_ROTOR = {"5020": ((.139e-4, .017e-4, .169e-4), (1 + 46 / 18, 1 + 56 / 16)),
          "7520_14": ((.489e-4, .098e-4, .533e-4), (4.5, 1 + 48 / 22)),
          "7520_22": ((.489e-4, .109e-4, .738e-4), (4.5, 5)),
          "4010": ((.068e-4, 0., 0.), (5, 5))}
_ARM = {k: r[0] * (g[0] * g[1]) ** 2 + r[1] * g[1] ** 2 + r[2] for k, (r, g) in _ROTOR.items()}


def mjlab_g1_table():
    """(kp, kd, effort, action_scale, default) of the mjlab G1 actuator config, canonical order."""
    kp, kd, eff, scale, q0 = [], [], [], [], []
    for name in CANONICAL_JOINTS:
        fam = name.replace("left_", "").replace("right_", "").replace("_joint", "")
        if fam in ("hip_pitch", "hip_yaw", "waist_yaw"):
            typ = "7520_14"
        elif fam in ("hip_roll", "knee"):
            typ = "7520_22"
        elif fam in ("wrist_pitch", "wrist_yaw"):
            typ = "4010"
        else:
            typ = "5020"
        mult = 2 if fam in ("ankle_pitch", "ankle_roll", "waist_pitch", "waist_roll") else 1
        inertia = _ARM[typ] * mult
        k = inertia * _W * _W
        limit = EFFORT[typ] * mult
        default = {"hip_pitch": -.312, "knee": .669, "ankle_pitch": -.363, "elbow": .6, "shoulder_pitch": .2}.get(fam, 0.)
        if fam == "shoulder_roll":
            default = .2 if name.startswith("left") else -.2
        kp.append(k); kd.append(4 * inertia * _W); eff.append(limit); scale.append(.25 * limit / k); q0.append(default)
    return tuple(np.asarray(v, dtype=np.float64) for v in (kp, kd, eff, scale, q0))


class SuperMimicTracker(Tracker):
    name = "supermimic"
    label = "SuperMimic* (CuboiLeo reproduction, original PD; not author weights)"
    robot = G1
    sim_dt = 0.005
    lookahead = 10                                   # goal features of frames frame + 1 .. frame + 10
    clip_targets = False

    def __init__(self, device: str = "cpu"):
        import mujoco
        from benchmark_scalebfm_variants import recompute_qvel
        from tone.onboard import gyro_site_rotation
        from tone.supermimic_policy import History, Policy, goal_features
        xml = asset("supermimic", "g1_scene.xml")
        cfg = json.loads(asset("supermimic", "config.json").read_text())
        if cfg["joint_names"] != list(CANONICAL_JOINTS):
            raise RuntimeError("SuperMimic model joint order is not canonical")
        model = mujoco.MjModel.from_xml_path(str(xml))
        self.control_dt, self.sim_dt = float(cfg["control_dt"]), float(cfg["sim_dt"])
        kp, kd, eff, scale, q0 = mjlab_g1_table()
        for key, ours in (("kp", kp), ("kd", kd), ("effort_limit", eff), ("action_scale", scale), ("default_joint_pos", q0)):
            if not np.allclose(np.asarray(cfg[key], dtype=np.float64), ours, rtol=1e-9, atol=1e-12):
                raise RuntimeError(f"SuperMimic {key} in config.json differs from the mjlab G1 table")
        self.kp, self.kd, self.tau_max, self.scale, self.default_q = kp, kd, eff, scale, q0
        self.kp_adapter, self.kd_adapter = kp.copy(), kd.copy()
        self.scene_xml = xml
        self.nominal = nominal_from_names(mujoco, model)
        self.q_lower, self.q_upper = self.joint_limits()
        _, self.gyro_R = gyro_site_rotation(mujoco, model, "imu_ang_vel")
        self.policy = Policy(path=asset("supermimic", "policy.pt"), device=device)
        self._History, self._goal_features, self._recompute_qvel = History, goal_features, recompute_qvel
        self.goals = None
        self.history = None

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        ref = np.asarray(ref_qpos, dtype=np.float64)
        vel = self._recompute_qvel(self.nominal.model, ref, self.control_dt)
        self.goals = self._goal_features(ref, vel, self.default_q)

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """Goal features (joint state, gravity, body-frame and heading-frame velocities, height) are heading-free."""

    def reset(self, reading: dict) -> None:
        self.history = self._History(self.default_q)

    def act(self, frame: int, reading: dict) -> np.ndarray:
        T = len(self.goals)
        observation = self.history.observation(
            np.asarray(reading["q"], dtype=np.float64), np.asarray(reading["qd"], dtype=np.float64),
            self.gyro_R.T @ np.asarray(reading["root_angvel_local"], dtype=np.float64),
            np.asarray(reading["root_quat"], dtype=np.float64))
        goal = self.goals[np.minimum(frame + 1 + np.arange(10), T - 1)].reshape(-1)
        action = self.policy(observation[None], goal[None])[0]
        if not np.isfinite(action).all():
            raise RuntimeError("non-finite SuperMimic action")
        self.history.action = action
        return self.default_q + self.scale * action       # upstream does not clamp position targets
