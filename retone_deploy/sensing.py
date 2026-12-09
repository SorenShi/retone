"""Aggregation of the high-rate state stream into one packet per control period.

The onboard estimator of the benchmark (tone.onboard.OnboardSensing.update) expects, per 20 ms frame,
  * the newest encoders / attitude / gyro,
  * the FRAME-MEAN drive torque (motor current x nominal torque constant = Unitree tau_est),
  * the gravity-compensated delta-velocity of the root-body ORIGIN over the frame, world frame.
The IMU does not sit at the root origin (G1: 9.5 cm from the pelvis origin), so its specific force is moved there:
  a_origin = a_imu - alpha x r - omega x (omega x r);  the alpha term integrates to (d omega) x r exactly.

Two ways in, same arithmetic:
  push()        one sample at a time (the simulated robot, which produces its samples inside the control loop);
  push_block()  all samples of a control period at once, vectorised (a real state stream at 500-1000 Hz: the
                receiving thread only collects the messages, the control loop aggregates them in one go).
"""
from __future__ import annotations

import numpy as np

from retone_deploy.mathx import qmat, qnorm
from retone_deploy.robots.base import G_W, FramePacket, Remote

MAX_SAMPLE_DT = 0.05          # a longer step between two samples is a drop-out or a clock reset, not a sample period


class FrameAggregator:
    def __init__(self, nj: int, imu_pos, acc_bias: np.ndarray | None = None, torque_scale: np.ndarray | None = None):
        self.nj = int(nj)
        self.r = np.asarray(imu_pos, dtype=np.float64)
        self.acc_bias = np.zeros(3) if acc_bias is None else np.asarray(acc_bias, dtype=np.float64)
        self.torque_scale = np.ones(self.nj) if torque_scale is None else np.asarray(torque_scale, dtype=np.float64)
        self.restart()

    def restart(self) -> None:
        """Forget the stream so far (a new trial on the same connection); the accelerometer bias is kept."""
        self._t_prev = None
        self._gyro_frame_start = None
        self._last = None
        self._reset_acc()

    def _reset_acc(self) -> None:
        self._n = 0
        self._tau_sum = np.zeros(self.nj)
        self._dv = np.zeros(3)
        self._acc_sum = np.zeros(3)

    def push(self, t: float, q, dq, quat, gyro, acc, tau, remote: Remote | None = None,
             temperature: float = 0.0, motor_error: int = 0, nominal_dt: float = 0.002) -> None:
        """One state sample.  t is the sample time in seconds (robot clock or simulation time)."""
        q = np.asarray(q, dtype=np.float64); dq = np.asarray(dq, dtype=np.float64)
        quat = qnorm(np.asarray(quat, dtype=np.float64)); gyro = np.asarray(gyro, dtype=np.float64)
        acc = np.asarray(acc, dtype=np.float64) - self.acc_bias
        tau = np.asarray(tau, dtype=np.float64) * self.torque_scale
        dt = nominal_dt if self._t_prev is None else float(t - self._t_prev)
        if not (0.0 < dt < MAX_SAMPLE_DT):  # dropped samples / clock reset: fall back to the nominal period
            dt = nominal_dt
        self._t_prev = float(t)
        if self._gyro_frame_start is None:
            self._gyro_frame_start = gyro.copy()
        a_origin = acc - np.cross(gyro, np.cross(gyro, self.r))
        self._dv += (qmat(quat) @ a_origin + G_W) * dt
        self._tau_sum += tau
        self._acc_sum += acc
        self._n += 1
        self._last = (float(t), q, dq, quat, gyro, remote or Remote(), float(temperature), int(motor_error))

    def push_block(self, t, q, dq, quat, gyro, acc, tau, remote: Remote | None = None, temperature: float = 0.0,
                   motor_error: int = 0, nominal_dt: float = 0.002, span: float | None = None) -> None:
        """All samples of one control period at once: t [n], quat [n, 4], gyro / acc [n, 3], tau [n, nj]; q, dq,
        remote, temperature and motor_error belong to the newest sample (the only one the packet reports).

        span = robot-clock time the block covers (s).  When given, every sample stands for span / n: a stream
        faster than its own clock resolution (1042 Hz with a millisecond tick) has consecutive samples with the
        same time stamp, and per-sample differences would not add up to the period.  Without it the step of each
        sample is the difference of the time stamps, as in push()."""
        t = np.asarray(t, dtype=np.float64)
        n = len(t)
        q = np.asarray(q, dtype=np.float64); dq = np.asarray(dq, dtype=np.float64)
        quat = qnorm(np.asarray(quat, dtype=np.float64)); gyro = np.asarray(gyro, dtype=np.float64)
        acc = np.asarray(acc, dtype=np.float64) - self.acc_bias
        tau = np.asarray(tau, dtype=np.float64) * self.torque_scale
        if span is not None and 0.0 < span / n < MAX_SAMPLE_DT:
            dt = np.full(n, float(span) / n)
        else:
            first = nominal_dt if self._t_prev is None else float(t[0] - self._t_prev)
            dt = np.concatenate([[first], np.diff(t)])
            dt[~((dt > 0.0) & (dt < MAX_SAMPLE_DT))] = nominal_dt
        self._t_prev = float(t[-1])
        if self._gyro_frame_start is None:
            self._gyro_frame_start = gyro[0].copy()
        a_origin = acc - np.cross(gyro, np.cross(gyro, self.r))
        w, u = quat[:, :1], quat[:, 1:]                       # rotate by each sample's attitude: v + 2 w (u x v) + 2 u x (u x v)
        uxa = np.cross(u, a_origin)
        a_world = a_origin + 2.0 * (w * uxa + np.cross(u, uxa))
        self._dv += ((a_world + G_W) * dt[:, None]).sum(axis=0)
        self._tau_sum += tau.sum(axis=0)
        self._acc_sum += acc.sum(axis=0)
        self._n += n
        self._last = (float(t[-1]), q, dq, quat[-1], gyro[-1], remote or Remote(), float(temperature), int(motor_error))

    @property
    def samples(self) -> int:
        return self._n

    def pop(self, age_s: float = 0.0) -> FramePacket:
        """Close the current control period and return its packet."""
        if self._last is None or self._n == 0:
            raise RuntimeError("no state sample in this control period")
        t, q, dq, quat, gyro, remote, temp, err = self._last
        dv = self._dv - qmat(quat) @ np.cross(gyro - self._gyro_frame_start, self.r)
        pkt = FramePacket(t=t, q=q.copy(), dq=dq.copy(), quat=quat.copy(), gyro=gyro.copy(),
                          tau=self._tau_sum / self._n, dv_world=dv, acc_body=self._acc_sum / self._n,
                          n_samples=self._n, remote=remote, temperature=temp, motor_error=err, age_s=age_s)
        self._gyro_frame_start = gyro.copy()
        self._reset_acc()
        return pkt
