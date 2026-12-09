"""Unitree G1, 29 DoF (EDU, waist free: mode_machine 5 / 11 / 13 / 15 / 18), low level over DDS.

The G1 motor order is the order the ReTone adapter was trained in, so robot order == adapter order.
"""
from __future__ import annotations

from retone_deploy.robots.base import ADAPTER_JOINTS, RobotSpec

G1 = RobotSpec(
    name="g1",
    label="Unitree G1 (29 DoF)",
    joints=ADAPTER_JOINTS,
    imu_pos=(0.04525, 0.0, -0.08339),            # site imu_in_pelvis of the Unitree G1 MJCF
    root_body="pelvis",
    feet=("left_ankle_roll_link", "right_ankle_roll_link"),
    groups={
        "all": tuple(range(29)), "legs": tuple(range(12)), "left_leg": tuple(range(6)), "right_leg": tuple(range(6, 12)),
        "knees": (3, 9), "hips": (0, 1, 2, 6, 7, 8), "ankles": (4, 5, 10, 11), "waist": (12, 13, 14),
        "arms": tuple(range(15, 29)),
    },
    damping_kd=8.0,                              # official SONIC stop command
    go_button="Start on the remote",             # not A: L1+A is the damping combo of older firmware
    stop_button="B (or Select) on the remote",
    state_hz=500.0,                              # rt/lowstate: 500 Hz on older firmware, about 1 kHz on newer
)


def make_backend(kind: str, tracker, *, fake: bool = False, **options):
    """kind "real": the robot over DDS, or the fake robot (`retone-deploy fake-robot --robot g1`), which runs on a DDS
    domain other than 0.  options: iface, domain, release_mode, republish_hz, torque_scale, control_dt."""
    if kind != "real":
        raise ValueError(f"unknown G1 back-end {kind!r}")
    if bool(fake) != (int(options.get("domain", 0)) != 0):
        raise ValueError("the fake G1 runs on a DDS domain other than 0, the robot on domain 0")
    from retone_deploy.robots.g1.dds import G1Dds
    return G1Dds(**options)
