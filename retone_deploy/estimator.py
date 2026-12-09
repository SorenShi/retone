"""Onboard state estimator on hardware: the benchmark's OnboardSensing fed with real sensor packets.

tone.onboard.OnboardSensing.update() is the code path the adapters were trained with (shared sensing):
a 3-state Kalman filter for the base velocity (IMU delta-velocity predict, leg-odometry correct), a
quasi-static foot-wrench estimate, base position by odometry with the height from the stance legs
("kin"), and the generalized-momentum observer on the tracker's nominal model, integrating the measured
drive torque.  Nothing here is re-implemented; this module only owns the index bookkeeping between three joint
orders: the robot's (sensor packets, tracker), the adapter's (the 29 joints ReTone was trained on: the estimator's
torque quantities) and the tracker's nominal-model order ("env").  On the Unitree G1 the first two coincide.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from retone_deploy.robots.base import FramePacket, RobotSpec


@dataclass
class NominalModel:
    """The tracker's nominal MuJoCo model and where its joints live."""
    mujoco: Any
    model: Any
    nq: int
    nv: int
    joint_qvel_ids: np.ndarray        # nv indices of the 29 adapter joints, env (actuator) order
    canon_of_env: np.ndarray          # adapter joint j -> env index


class HardwareEstimator:
    def __init__(self, nominal: NominalModel, tau_max: np.ndarray, robot: RobotSpec, dt: float = 0.02,
                 observer_gain: float = 10.0):
        """tau_max: the torque limits of the adapter's plant (Tracker.adapter_tau_max), robot order; update() does
        not read them (they scale the SIMULATED drive-torque errors only)."""
        from retone_deploy.paths import check_runtime, use_runtime
        use_runtime(robot.name)
        from tone.onboard import LEVELS, OnboardSensing
        self.nominal = nominal
        self.robot = robot
        self.canon = np.asarray(nominal.canon_of_env, dtype=np.int64)
        # The level only parameterises the SIMULATED sensor errors (OnboardSensing.step / first); update(), the
        # only method called here, reads none of them.
        self.sensing = OnboardSensing(nominal.mujoco, nominal.model, nominal.nq, nominal.nv, nominal.joint_qvel_ids,
                                      nominal.canon_of_env, dt, LEVELS["D1"], 0,
                                      np.asarray(robot.to_adapter(tau_max), dtype=np.float64),
                                      gain=float(observer_gain), mdot=True, odom=True, pos="kin")
        check_runtime(robot.name)            # tone.onboard and the impedance.observer it imports: this robot's build
        self.dt = float(dt)
        self.frames = 0

    def to_env(self, x_robot: np.ndarray) -> np.ndarray:
        """A per-joint array in robot order -> the nominal model's order (adapter joints only)."""
        out = np.empty(len(self.canon)); out[self.canon] = np.asarray(self.robot.to_adapter(x_robot), dtype=np.float64)
        return out

    def reset(self, v0_world: np.ndarray | None = None) -> None:
        sn = self.sensing
        sn.obsv.reset()
        sn.hist = []; sn.prev_meas = None; sn.v_prev_true = None
        sn.init_velocity(np.zeros(3) if v0_world is None else v0_world)
        sn.p = np.array([0.0, 0.0, 0.8])
        sn.read = None
        self.frames = 0

    def update(self, pkt: FramePacket) -> dict[str, np.ndarray]:
        """Returns the readings the tracker and the adapter consume: "q", "qd" in robot order, the torque quantities
        "tau_prev", "tau_ext_hat" in adapter order, root attitude / velocity / position, foot forces."""
        sn = self.sensing
        out = sn.update(self.to_env(pkt.q), self.to_env(pkt.dq), pkt.quat, pkt.gyro, self.to_env(pkt.tau), pkt.dv_world)
        self.frames += 1
        read = {k: np.array(v, dtype=np.float64, copy=True) for k, v in sn.read.items()}
        if not self.robot.adapter_is_identity:        # the estimator saw the adapter joints only; the tracker reads them all
            read["q"] = np.array(pkt.q, dtype=np.float64, copy=True)
            read["qd"] = np.array(pkt.dq, dtype=np.float64, copy=True)
        read["base_ext_hat"] = np.asarray(out["base_hat"], dtype=np.float64).copy()
        read["contact_weight"] = np.asarray(sn.last.get("w", [0.0, 0.0]), dtype=np.float64)
        return read
