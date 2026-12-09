"""AgiBot Lingxi X2 Ultra, 31 DoF (29 body joints + a 2-DoF head), low level over ROS 2 (AimDK HAL).

One spec for both hardware generations: the older "X2 Ultra" (vendor model X2_URDF-v1.3.0, on which the released
MorphMimic policy was trained) and the "X2 Ultra -N" (X2_URDF-v1.4.0: stronger ankle / arm drives, 36 N m waist
pitch / roll, about 45 kg).  They share joint names, joint order and kinematics; what differs (torque limits, joint
ranges, masses) lives in the MJCF a tracker is given (`model_xml=`), not here.

Where each value comes from
  joints       the hinge order of the vendor MJCFs (v1.3.0 x2_ultra.xml, v1.4.0 X2-Ultra.xml) = the order of the HAL
               topics /aima/hal/joint/{leg,waist,arm,head} concatenated (AimDK "joint control" page).  Note waist
               yaw, PITCH, roll and wrist YAW, pitch, roll: not the 29-joint adapter order, which is matched by name.
  imu_pos      site imu_0 on the pelvis (identity orientation) in every X2 MJCF; the pelvis IMU is the HAL topic
               /aima/hal/imu/torso/state ("torso" = the hip IMU in the vendor's naming; the other one is "chest").
  feet         the bodies that carry the 12 foot contact spheres in every X2 MJCF.
  damping_kd   the stop command, per joint (hal.STOP_KD_JOINTS): the damping of the native motion controller's
               DAMPING_DEFAULT (mc_ros2_node), read on the X2 Ultra -N, firmware v1.1.1: legs 9 / 8 /
               8 / 8 / 7.5 / 3, waist 5, arms 4 / 5 / 3 / 3 / 3 / 1 / 1, head 0.01 / 0.5.  The uniform 5.0 of
               x2_rl_deploy's DampingDefault() (hal.STOP_KD) made the small head and wrist motors vibrate hard.
  state_hz     joint state and IMU topics are published at 500 Hz (head joints 333 Hz), AimDK interface pages.

The adapter's 29 joints are found by NAME inside the 31 (RobotSpec.adapter_index); the head stays outside it.
"""
from __future__ import annotations

from retone_deploy.robots.base import RobotSpec
from retone_deploy.robots.x2 import hal as _hal

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
X2_JOINTS = tuple(f"{name}_joint" for name in (
    *(f"left_{j}" for j in _LEG), *(f"right_{j}" for j in _LEG),
    "waist_yaw", "waist_pitch", "waist_roll",
    *(f"left_{j}" for j in _ARM), *(f"right_{j}" for j in _ARM),
    "head_yaw", "head_pitch"))

X2 = RobotSpec(
    name="x2",
    label="AgiBot X2 Ultra (31 DoF)",
    joints=X2_JOINTS,
    imu_pos=(0.0239465, -0.000228682, 0.04171),
    root_body="pelvis",
    feet=("left_ankle_roll_link", "right_ankle_roll_link"),
    groups={
        "all": tuple(range(31)), "legs": tuple(range(12)), "left_leg": tuple(range(6)), "right_leg": tuple(range(6, 12)),
        "knees": (3, 9), "hips": (0, 1, 2, 6, 7, 8), "ankles": (4, 5, 10, 11), "waist": (12, 13, 14),
        "arms": tuple(range(15, 29)), "head": (29, 30),
    },
    damping_kd=tuple(float(x) for x in _hal.STOP_KD_JOINTS),
    go_button="square on the PC gamepad",       # robots/x2/hal.py JOY_GO_BUTTONS / JOY_STOP_BUTTONS
    stop_button="cross or circle on the PC gamepad (or s in the guard's terminal)",
    state_hz=500.0,
)


def make_backend(kind: str, tracker, *, fake: bool = False, torque_scale=None, control_dt: float = 0.02,
                 iface=None, domain: int = 0, release_mode: bool = True, republish_hz=None, **options):
    """kind "real": the robot, or the fake robot (`retone-deploy fake-robot --robot x2`), over ROS 2 (ros2.py).

    The ROS 2 graph is chosen by the environment (ROS_DOMAIN_ID, RMW_IMPLEMENTATION, the robot's DDS profile;
    docs/X2.md), not by `iface` / `domain`; the bridge re-publishes at the HAL state rate and taking over from the
    native motion controller is a separate step (`retone-deploy mode --robot x2 --take`), so `release_mode` and
    `republish_hz` do not apply either.  options: further X2Ros2 arguments (imu_rotation, python, ...)."""
    if kind != "real":
        raise ValueError(f"unknown X2 back-end {kind!r}")
    from retone_deploy.robots.x2.ros2 import X2Ros2
    return X2Ros2(X2, real=not fake, control_dt=control_dt, torque_scale=torque_scale, **options)
