"""Contracts between the control loop and a robot.

    RobotSpec     what a robot is: joint order, IMU position, feet, joint groups, stop command
    Command       one low-level command per joint: tau = kp (q - q_m) - kd dq_m + tau   (PD runs in the drive)
    FramePacket   the sensor readings of one 20 ms control period
    Remote        the two operator buttons the control loop cares about (go / stop)
    Robot         the back-end protocol: simulation, a fake robot on the network, the real robot

Two joint orders exist and are never mixed implicitly:

    robot order    `RobotSpec.joints` (nj entries): commands, sensor packets, tracker tables and targets
    adapter order  `RobotSpec.adapter_joints` (29 entries, the order ReTone was trained in): the onboard
                   estimator's torque quantities and everything the ReTone adapter reads or writes

On the Unitree G1 the two are identical.  A robot with extra joints (the AgiBot X2 has a 2-DoF head) keeps
them outside the adapter: `RobotSpec.adapter_index` maps adapter joint i to its robot index and the extra
joints always run at the tracker's own gains.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

G_W = np.array([0.0, 0.0, -9.81])

# The 29 joints of the ReTone adapter in its training ("canonical") order = Unitree G1 29-DoF motor order.
ADAPTER_JOINTS = (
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
N_ADAPTER = len(ADAPTER_JOINTS)


class CommsError(RuntimeError):
    """The link to the robot is not what the control loop needs (no state stream, wrong mode, refused command)."""


@dataclass(frozen=True)
class RobotSpec:
    name: str                                   # "g1", "x2": the key in retone_deploy.catalog.ROBOTS
    label: str
    joints: tuple                               # robot order (every back-end of this robot, every tracker table)
    imu_pos: tuple                              # IMU position in the root-body frame, axes aligned with it (m)
    root_body: str = "pelvis"
    feet: tuple = ("left_ankle_roll_link", "right_ankle_roll_link")      # foot bodies of the MuJoCo models
    groups: dict = field(default_factory=dict)  # named joint groups in robot order ("legs", "waist", "arms", ...)
    damping_kd: float | tuple = 8.0             # stop command: kp = 0, kd = damping_kd (scalar or per-joint tuple)
    go_button: str = "Start"                    # what the operator presses for Remote.go / Remote.stop (shown in the
    stop_button: str = "STOP"                   # runner's instructions; the back-end maps the real buttons)
    adapter_joints: tuple = ADAPTER_JOINTS
    state_hz: float = 500.0                     # nominal rate of the state stream of the real robot

    @property
    def nj(self) -> int:
        return len(self.joints)

    def index(self, joint: str) -> int:
        return self.joints.index(joint)

    @property
    def adapter_index(self) -> np.ndarray:
        """Robot index of every adapter joint (length 29)."""
        return np.asarray([self.joints.index(j) for j in self.adapter_joints], dtype=np.int64)

    @property
    def adapter_is_identity(self) -> bool:
        return tuple(self.joints) == tuple(self.adapter_joints)

    def group(self, name: str) -> tuple:
        if name not in self.groups:
            raise KeyError(f"robot {self.name!r} has no joint group {name!r}; choose from {sorted(self.groups)}")
        return tuple(self.groups[name])

    def to_adapter(self, x_robot: np.ndarray) -> np.ndarray:
        """A per-joint array in robot order -> adapter order (29)."""
        x = np.asarray(x_robot)
        return x if self.adapter_is_identity else x[..., self.adapter_index]

    def from_adapter(self, x_adapter: np.ndarray, fill) -> np.ndarray:
        """A per-joint array in adapter order -> robot order; joints outside the adapter take `fill`
        (a scalar or an array in robot order)."""
        x = np.asarray(x_adapter, dtype=np.float64)
        if self.adapter_is_identity:
            return x
        out = np.array(np.broadcast_to(np.asarray(fill, dtype=np.float64), (self.nj,)), dtype=np.float64, copy=True)
        out[self.adapter_index] = x
        return out

    def damping(self) -> "Command":
        return Command.damping(self.nj, self.damping_kd)


@dataclass
class Command:
    """One low-level command (robot order).  Drive-side law: tau = kp (q - q_m) + kd (0 - dq_m) + tau."""
    q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray

    def copy(self) -> "Command":
        return Command(self.q.copy(), self.kp.copy(), self.kd.copy(), self.tau.copy())

    @staticmethod
    def damping(nj: int, kd: float | tuple | np.ndarray = 8.0) -> "Command":
        """Stop command: no position loop, velocity damping only (kd = 8 is the official SONIC stop on the G1)."""
        arr = np.full(nj, float(kd)) if np.ndim(kd) == 0 else np.asarray(kd, dtype=np.float64).copy()
        if arr.shape != (nj,):
            raise ValueError(f"damping kd shape {arr.shape}, expected ({nj},)")
        return Command(np.zeros(nj), np.zeros(nj), arr, np.zeros(nj))


@dataclass
class Remote:
    """What the operator's controller says, reduced to what the control loop acts on.

    Every back-end maps its own buttons: G1 remote Start / A -> go, B / Select -> stop."""
    go: bool = False
    stop: bool = False
    buttons: int = 0                            # raw key mask of the robot's own controller (tools, logs)
    axes: tuple = (0.0, 0.0, 0.0, 0.0)          # lx, ly, rx, ry


@dataclass
class FramePacket:
    """Sensor readings aggregated over one control period (robot order)."""
    t: float                      # robot / sim time of the newest sample (s)
    q: np.ndarray                 # newest joint positions (rad)
    dq: np.ndarray                # newest joint velocities (rad/s)
    quat: np.ndarray              # newest root attitude (w, x, y, z), body to world
    gyro: np.ndarray              # newest root angular velocity, body frame (rad/s)
    tau: np.ndarray               # period-mean drive torque estimate (N m)
    dv_world: np.ndarray          # gravity-compensated delta-velocity of the root origin over the period (m/s)
    acc_body: np.ndarray          # period-mean specific force, body frame (m/s^2)
    n_samples: int                # state samples merged into this packet
    remote: Remote = field(default_factory=Remote)
    temperature: float = 0.0      # hottest motor (deg C), 0 when unknown
    motor_error: int = 0          # OR of the motor error flags
    age_s: float = 0.0            # wall-clock age of the newest sample when the packet was handed over
    tick: int = 0                 # robot clock of the newest sample (back-end units), 0 when unknown


@runtime_checkable
class Robot(Protocol):
    """A robot back-end.  The control loop calls, per control period:  pkt = read_frame();  write(cmd, ...).

    Attributes
        spec       RobotSpec
        lockstep   True for a simulation that advances inside read_frame(): no operator, no wall clock
        real       True only for the physical robot (logs go to logs/, the operator is asked before moving)
    Optional diagnostics read by the runner with getattr: missed_frames, rx_gaps, max_rx_gap, lost_samples,
    estop, events, truth() (simulation ground truth).
    """
    spec: RobotSpec
    lockstep: bool
    real: bool

    def start(self) -> None:
        """Connect / reset.  May be called once per trial on the same object."""

    def stop(self, damping: bool = True) -> None:
        """End of a trial: after this only the stop command may reach the drives until the next write()."""

    def read_frame(self) -> FramePacket:
        """Block until the next control period closes; raises CommsError when the state stream stops."""

    def write(self, cmd: Command, delay_s: float = 0.0, not_before_s: float = 0.0) -> None:
        """Send a command.  It reaches the drives no earlier than `not_before_s` after the sensor sample that
        closed the packet it answers (the tracker's official command timing), plus `delay_s` of injected
        transport latency (experiment conditions).  With both zero it leaves immediately."""

    def set_accel_bias(self, bias_body: np.ndarray) -> None:
        """Accelerometer bias measured while standing still (subtracted from then on)."""

    def describe(self) -> dict:
        """Back-end facts for the trial log (interface, domain, measured state rate, ...)."""
