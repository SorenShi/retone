"""Hardware input contract, independent of a simulator or robot-state labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tone.onboard import G_W, quat_to_matrix


@dataclass(frozen=True)
class SensorPacket:
    """Joint arrays are in model order. Attitude is wxyz, acceleration m/s².

    specific_force_body is the accelerometer's specific force, transformed to
    the base origin if the IMU is offset. torque is motor current times the
    nominal torque constant (or the drive's equivalently calibrated tau_est).
    Reference previews and q_target are planned commands, provided separately.
    """
    q: np.ndarray
    qd: np.ndarray
    attitude_wxyz: np.ndarray
    gyro_body: np.ndarray
    specific_force_body: np.ndarray
    torque: np.ndarray
    timestamp_s: float

    @classmethod
    def from_g1_low_state(cls, message, timestamp_s, joint_indices=tuple(range(29))):
        """Decode Unitree LowState without importing the DDS transport.

        Indices map the firmware motor order to the estimator's model order.
        IMU axes/extrinsics must match the model base; for an offset IMU,
        correct its acceleration to the base origin before calling update.
        The caller supplies a synchronized monotonic timestamp in seconds.
        """
        indices = tuple(joint_indices)
        if len(indices) != 29 or len(set(indices)) != 29 or min(indices) < 0:
            raise ValueError("Expected 29 distinct nonnegative motor indices")
        motors = [message.motor_state[i] for i in indices]
        imu = message.imu_state
        return cls(np.array([m.q for m in motors]), np.array([m.dq for m in motors]),
                   np.array(imu.quaternion), np.array(imu.gyroscope),
                   np.array(imu.accelerometer), np.array([m.tau_est for m in motors]),
                   float(timestamp_s))


class SensorAdapter:
    """Feeds the same nominal-model estimator used during training."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.previous_time = None

    def update(self, packet: SensorPacket) -> dict:
        if not np.isfinite(packet.timestamp_s):
            raise ValueError("Nonfinite sensor timestamp")
        dt = self.estimator.dt
        if self.previous_time is not None:
            elapsed = packet.timestamp_s - self.previous_time
            if elapsed <= 0 or abs(elapsed - dt) > 0.25 * dt:
                raise ValueError("Sensor packet must be synchronized to the control period")
        accel = np.asarray(packet.specific_force_body, dtype=float)
        if accel.shape != (3,) or not np.isfinite(accel).all():
            raise ValueError("Invalid IMU acceleration")
        dv = (quat_to_matrix(packet.attitude_wxyz) @ accel + G_W) * dt
        self.estimator.update(np.asarray(packet.q), np.asarray(packet.qd),
                              np.asarray(packet.attitude_wxyz), np.asarray(packet.gyro_body),
                              np.asarray(packet.torque), dv)
        self.previous_time = packet.timestamp_s
        return {k: np.array(v, copy=True) for k, v in self.estimator.read.items()}
