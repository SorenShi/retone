"""AgiBot Lingxi X2 Ultra, new version ("-N" on the nameplate, 31 DoF): the vendor's low-level interface (HAL)
as this package uses it.  Every fact about names, orders, topics and limits lives here and nowhere else.

Sources (AimDK X2 documentation v1.1.0 and the public SDK / extras of the same release):
  * joint control page (5.1.9): topics /aima/hal/joint/{leg,waist,arm,head}/{command,state}, the index order
    inside each topic, state rates (leg / waist / arm 500 Hz, head 333 Hz; the vendor's simulator and the RL
    extra say 1000 Hz, so the rate is measured, never assumed), and the warning that the command topics have
    NO time-out: "发送端停止下发命令后，机器人不会自动清零或进入安全状态".
  * sensor page (5.4.1): /aima/hal/imu/torso/state is the PELVIS ("胯部") IMU, /aima/hal/imu/chest/state the
    one in the torso; both carry frame_id "base_link" and a header stamp that is the robot's receive time.
  * X2_URDF-v1.4.0 / X2-Ultra.xml: joint ranges, torque limits, the IMU position (site imu_0).
  * x2_rl_deploy (vendor C++ controller): stop command = stiffness 0, damping 5.0, everything else 0; the
    per-joint example gains; buttons of the /joy gamepad.
  * mc-rl/x2_deploy_pkg/deploy_x2.py (vendor Python controller, validated by the vendor on a robot): command
    publishers RELIABLE, state subscriptions BEST_EFFORT.

Robot order of this package = leg + waist + arm + head (31 joints): `JOINTS`.
"""
from __future__ import annotations

import numpy as np

from retone_deploy.robots.base import RobotSpec

GROUPS = ("leg", "waist", "arm", "head")
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
GROUP_JOINTS = {
    "leg": tuple(f"{side}_{j}_joint" for side in ("left", "right") for j in _LEG),
    "waist": ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"),
    "arm": tuple(f"{side}_{j}_joint" for side in ("left", "right") for j in _ARM),
    "head": ("head_yaw_joint", "head_pitch_joint"),
}
JOINTS = tuple(j for g in GROUPS for j in GROUP_JOINTS[g])
NJ = len(JOINTS)                                   # 31
GROUP_SLICE = {}
_at = 0
for _g in GROUPS:
    GROUP_SLICE[_g] = slice(_at, _at + len(GROUP_JOINTS[_g]))
    _at += len(GROUP_JOINTS[_g])


def state_topic(group: str) -> str:
    return f"/aima/hal/joint/{group}/state"


def command_topic(group: str) -> str:
    return f"/aima/hal/joint/{group}/command"


COMMAND_TOPICS = tuple(command_topic(g) for g in GROUPS)
IMU_TOPIC = "/aima/hal/imu/torso/state"            # the pelvis IMU, whatever its name says
IMU_CHEST_TOPIC = "/aima/hal/imu/chest/state"
PMU_TOPIC = "/aima/hal/pmu/state"                  # battery, 1 Hz
SYSTEM_STATE_TOPIC = "/aima/sm/system_state"       # SmSystemState, 1 Hz
MC_STATE_TOPIC = "/aima/mc/common/state"           # published by the native motion controller while it runs
JOY_TOPIC = "/joy"                                 # sensor_msgs/Joy of a gamepad on the development PC (ros-humble-joy)
SRV_GET_SYSTEM_STATE = "/aimdk_5Fmsgs/srv/GetSystemState"
SRV_MIGRATE_SYSTEM_STATE = "/aimdk_5Fmsgs/srv/MigrateSystemState"
SRV_GET_MC_ACTION = "/aimdk_5Fmsgs/srv/GetMcAction"
SRV_SET_MC_ACTION = "/aimdk_5Fmsgs/srv/SetMcAction"

# Our own topics (std_msgs/String): the bridge's heartbeat, the guard's status, the fake robot's marker.
HEARTBEAT_TOPIC = "/retone/x2/heartbeat"
GUARD_TOPIC = "/retone/x2/guard"
FAKE_TOPIC = "/retone/x2/fake"
NODE_BRIDGE = "retone_x2_bridge"                  # + "_<pid>": two bridges must see each other as two commanders
NODE_GUARD = "retone_x2_guard"
NODE_FAKE = "x2_hal_fake"                          # stands for the robot: not one of "our" (retone_x2_*) nodes
OUR_PREFIX = "retone_x2_"                          # every node of this package on the PC side


def bridge_node_name(pid: int) -> str:
    return f"{NODE_BRIDGE}_{pid}"


def is_bridge_node(name: str) -> bool:
    return name.startswith(NODE_BRIDGE + "_")

# Gamepad on the development PC, as joy_node reports a PS5 / Xbox pad.  The vendor's RL example uses
# buttons[0] (cross / A) = zero torque, buttons[1] (circle / B) = damping, buttons[3] (square / Y) = start.
# Here both of the vendor's "let go" buttons mean STOP and the vendor's start button means GO.
JOY_STOP_BUTTONS = (0, 1)
JOY_MARK_BUTTONS = (2,)                            # triangle / X: timestamp physical load events without stopping
JOY_GO_BUTTONS = (3,)

# The robot's own gamepad keeps talking to the motion-controller service after that controller was stopped
# (mc-rl/x2_config/deploy/rc_control_proxy.py).  It names the mode in McActionCommand.action_desc; the numeric
# McAction value is "no longer used since v0.8.2" (AimDK 5.1.1), older firmware may still send it.  Both are read.
MC_ACTION_STOP = (1, 2, 3, 4)                      # PASSIVE, SOFT_EMERGENCY_STOP, DAMPING, ZERO_TORQUE
MC_ACTION_GO = (100, 200)                          # JOINT_DEFAULT (L2+X), STAND_DEFAULT (R2+X)
MC_ACTION_DAMPING = 3
MC_STOP_NAMES = ("PASSIVE_DEFAULT", "DAMPING_DEFAULT", "ZERO_TORQUE_DEFAULT", "SOFT_EMERGENCY_STOP")
MC_GO_NAMES = ("JOINT_DEFAULT", "STAND_DEFAULT")

STOP_KD = 5.0                                      # legacy uniform stop damping from x2_rl_deploy C++ DampingDefault()
# Per-joint stop damping measured directly from native mc_ros2_node DAMPING_DEFAULT on X2 Ultra -N (firmware v1.1.1):
# uniform 5.0 overdrives small head (0.01 / 0.50) and wrist pitch/roll (1.0) motors into violent vibration.
STOP_KD_JOINTS = np.array(
    [9.0, 8.0, 8.0, 8.0, 7.5, 3.0] * 2
    + [5.0, 5.0, 5.0]
    + [4.0, 5.0, 3.0, 3.0, 3.0, 1.0, 1.0] * 2
    + [0.01, 0.50]
)
# Documented rates per stream; a measured rate must be within RATE_TOLERANCE of one of them.
DOCUMENTED_HZ = {"leg": (500.0, 1000.0), "waist": (500.0, 1000.0), "arm": (500.0, 1000.0),
                 "head": (333.0, 500.0, 1000.0), "imu": (500.0,)}
RATE_TOLERANCE = 0.15

IMU_POS = (0.0239465, -0.000228682, 0.04171)       # site imu_0 in the pelvis frame (X2-Ultra.xml v1.4.0), m


def _both(left: dict, mirror: tuple = ()) -> list:
    """Per-leg / per-arm [lo, hi] table -> left then right; joints in `mirror` have mirrored ranges on the right."""
    names = list(left)
    right = [(-left[n][1], -left[n][0]) if n in mirror else left[n] for n in names]
    return [left[n] for n in names] + right


# Joint ranges (rad) and torque limits (N m) of X2-Ultra.xml v1.4.0, robot order.
_RANGE = (
    _both({"hip_pitch": (-2.705260, 2.556907), "hip_roll": (-0.235619, 2.905973), "hip_yaw": (-1.858775925, 3.604104925),
           "knee": (0.0, 2.408554), "ankle_pitch": (-0.802851, 0.453786), "ankle_roll": (-0.2967059728, 0.2967059728)},
          mirror=("hip_roll", "hip_yaw"))
    + [(-3.429572, 2.120575), (-0.314159, 0.314159), (-0.488692, 0.488692)]
    + _both({"shoulder_pitch": (-3.080506, 2.033309), "shoulder_roll": (-0.061087, 3.045600),
             "shoulder_yaw": (-2.556907, 2.556907), "elbow": (-2.356194, 0.0), "wrist_yaw": (-2.556907, 2.556907),
             "wrist_pitch": (-0.523599, 0.523599), "wrist_roll": (-1.509710, 0.724312)},
            mirror=("shoulder_roll", "wrist_roll"))
    + [(-0.488692, 0.488692), (-0.401425, 0.488692)]
)
Q_LOWER = np.array([r[0] for r in _RANGE])
Q_UPPER = np.array([r[1] for r in _RANGE])
TAU_LIMIT = np.array([120.0, 120.0, 120.0, 120.0, 60.0, 36.0] * 2 + [120.0, 36.0, 36.0]
                     + [60.0, 60.0, 36.0, 36.0, 36.0, 6.0, 6.0] * 2 + [3.13125, 2.0])

# The vendor's example gains for position control of single joints (examples "joint motor control" and
# x2_rl_deploy robot_model.h): the low gains the jog tool and the hold-in-place phases use.
HOLD_KP = np.array([40.0, 40.0, 30.0, 80.0, 40.0, 20.0] * 2 + [20.0] * 3 + [20.0] * 14 + [20.0] * 2)
HOLD_KD = np.array([4.0, 4.0, 3.0, 8.0, 4.0, 2.0] * 2 + [4.0] * 3 + [2.0] * 14 + [2.0] * 2)
# Stiffness of the ONE joint being jogged: the hold gains, except the waist.  On the hoist (harness on the torso) a waist
# joint swings the whole lower body, about 20 kg hanging some 0.4 m below it (~80 N m/rad of gravity stiffness), so kp 20
# moves it by a fifth of the command.  There the vendor's stand-up gains are used (mc-rl x2_config/joint_gains.yaml,
# standup_gains, measured on the robot: waist yaw 150, pitch 300, roll 300).
JOG_KP = HOLD_KP.copy()
JOG_KP[12:15] = (150.0, 300.0, 300.0)

# Largest stiffness / damping the bridge passes on (robot order): 4 times the largest value any source known here
# uses for the joint (vendor RL gains: hips 100-120, knee 150, ankles 40, waist 40-200, arms 50, wrists 20, head 20;
# vendor stand-up gains: waist 150-300, wrist yaw 50; vendor damping table: up to 9), at least 20 for damping (the
# stop command is 5 everywhere).  A command above them is a bug, not a gain: the bridge stops the robot.
KP_CAP = np.array([480.0, 400.0, 400.0, 600.0, 160.0, 160.0] * 2 + [600.0, 1200.0, 1200.0]
                  + [200.0, 200.0, 200.0, 200.0, 200.0, 80.0, 80.0] * 2 + [80.0, 80.0])
KD_CAP = np.array([36.0, 32.0, 32.0, 32.0, 30.0, 20.0] * 2 + [20.0] * 3 + [20.0] * 14 + [20.0] * 2)

# Nominal standing configuration of the vendor's simulator (x2_rl_deploy_mujoco/.../model_info/default.yaml).
STAND_Q = np.array([-0.24, 0.0, 0.0, 0.45, -0.21, 0.0] * 2 + [0.0] * 3
                   + [0.196, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 2 + [0.0, 0.0])

# What the operator should SEE when a joint moves in its positive direction (right-hand rule about the joint
# axis of the URDF; robot frame: x forward, y left, z up).  The jog tool prints these.
POSITIVE_MOTION = {
    "hip_pitch": "the thigh swings BACKWARD (the knee moves behind the body)",
    "hip_roll": "the whole leg swings to the robot's LEFT ({side} leg: {roll})",
    "hip_yaw": "the leg turns about its long axis, toes to the robot's LEFT ({side} leg: toes {yaw})",
    "knee": "the knee BENDS, the shank moves backward",
    "ankle_pitch": "the toes point DOWN",
    "ankle_roll": "the LEFT edge of the foot rises ({side} foot: its {edge} edge)",
    "waist_yaw": "the upper body turns to the robot's LEFT (counter-clockwise seen from above)",
    "waist_pitch": "the upper body leans FORWARD",
    "waist_roll": "the upper body leans to the robot's RIGHT",
    "shoulder_pitch": "the arm swings BACKWARD",
    "shoulder_roll": "the arm swings to the robot's LEFT ({side} arm: {roll})",
    "shoulder_yaw": "the upper arm turns about its long axis, counter-clockwise seen from above",
    "elbow": "the elbow STRAIGHTENS, the forearm swings backward (negative = it bends, forearm forward / up)",
    "wrist_yaw": "the hand turns about the forearm axis, counter-clockwise seen from above",
    "wrist_pitch": "the hand swings BACKWARD about the wrist",
    "wrist_roll": "the hand tilts to the robot's LEFT",
    "head_yaw": "the head turns to the robot's LEFT",
    "head_pitch": "the head nods DOWN",
}


def describe_positive(joint: str) -> str:
    """One sentence: what is seen when `joint` moves in its positive direction."""
    base = joint[:-len("_joint")]
    side = "left" if base.startswith("left_") else "right" if base.startswith("right_") else ""
    key = base[len(side) + 1:] if side else base
    left = side == "left"
    return POSITIVE_MOTION[key].format(
        side=side, roll="away from the body" if left else "towards / across the body",
        yaw="outward" if left else "inward", edge="outer" if left else "inner")


# IMU mounting hypotheses the read-only check can name.  `imu_rotation` = R_body_sensor: the sensor axes written
# in the pelvis frame, i.e. v_body = R @ v_sensor.  The URDF v1.4.0 mounts the pelvis IMU link with
# rpy = (-pi, 0, 0): if the HAL publishes raw sensor axes, the rotation is "rx180"; if it publishes in
# base_link (the frame_id it reports), it is "identity".  Only the robot can tell: check.py measures it.
IMU_ROTATIONS = {
    "identity": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "rx180": ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    "ry180": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "rz180": ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "rz90": ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "rz-90": ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}


def imu_rotation_matrix(value) -> np.ndarray:
    """`imu_rotation` option -> 3x3 R_body_sensor.  Accepts None (identity), a name of IMU_ROTATIONS, nine
    numbers (row-major) or a 3x3 array; refuses anything that is not a proper rotation."""
    if value is None:
        return np.eye(3)
    if isinstance(value, str):
        if value in IMU_ROTATIONS:
            return np.array(IMU_ROTATIONS[value])
        value = [float(x) for x in value.replace(",", " ").split()]
    R = np.asarray(value, dtype=np.float64).reshape(3, 3)
    if not (np.allclose(R @ R.T, np.eye(3), atol=1e-6) and abs(np.linalg.det(R) - 1.0) < 1e-6):
        raise ValueError(f"imu_rotation is not a rotation matrix: {R.tolist()}")
    return R


def nearest_axis_rotation(R: np.ndarray):
    """The signed axis permutation closest to R and the angle (rad) between the two."""
    best, best_angle = None, np.inf
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                for sz in (1.0, -1.0):
                    C = np.zeros((3, 3))
                    C[0, perm[0]], C[1, perm[1]], C[2, perm[2]] = sx, sy, sz
                    if np.linalg.det(C) < 0:
                        continue
                    angle = float(np.arccos(np.clip((np.trace(C.T @ R) - 1.0) / 2.0, -1.0, 1.0)))
                    if angle < best_angle:
                        best, best_angle = C, angle
    return best, best_angle


def rotation_name(R: np.ndarray) -> str:
    for name, M in IMU_ROTATIONS.items():
        if np.allclose(R, np.array(M), atol=1e-6):
            return name
    return " ".join(f"{x:g}" for x in np.round(R, 6).ravel())


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z)."""
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2.0
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i], q[1 + j], q[1 + k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def resolve_spec(spec: RobotSpec | None = None) -> RobotSpec:
    """The spec a back-end works with: the one passed in, else `retone_deploy.robots.x2.X2` (imported only here, so
    that the read-only tools do not need it).  It must describe THIS interface: 31 joints in HAL order and a stop
    command that damps; anything else is refused, because a different order would send every command to the
    wrong joint."""
    if spec is None:
        from retone_deploy.robots.x2 import X2 as spec
    if tuple(spec.joints) != JOINTS:
        wrong = [f"{i}: {a} != {b}" for i, (a, b) in enumerate(zip(spec.joints, JOINTS)) if a != b]
        raise ValueError(f"RobotSpec {spec.name!r} is not in HAL order (leg + waist + arm + head, {NJ} joints): "
                         f"{len(spec.joints)} joints, first differences {wrong[:4]}")
    kd_arr = np.full(NJ, float(spec.damping_kd)) if np.ndim(spec.damping_kd) == 0 else np.asarray(spec.damping_kd, dtype=np.float64)
    if kd_arr.shape != (NJ,) or not (np.all(kd_arr > 0.0) and np.all(kd_arr <= KD_CAP)):
        raise ValueError(f"RobotSpec {spec.name!r}: damping_kd {spec.damping_kd} is not a valid stop command for this robot")
    return spec
