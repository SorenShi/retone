"""NVIDIA GEAR-SONIC (released encoder + decoder ONNX) with the official deployment settings.

Source of every constant: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp
(GR00T-WholeBodyControl @ 6733128a).  The observation assembly follows g1_deploy_onnx_ref.cpp with
policy/release/observation_config.yaml (encoder 1762 in mode 0 "g1", decoder 994), as re-implemented and
validated in the paper's simulation benchmark; the policy class below is that code.

Official facts this file relies on:
  * kp/kd = armature (2 pi 10)^2, 4 armature (2 pi 10); hip PITCH is assigned the 7520_22 class
    ("old is 7520_14 new is 7520_22"): 99.098 / 6.309 instead of 40.179 / 2.558; ankles and waist
    roll/pitch are doubled 5020.  Gains are identical in INIT, WAIT_FOR_CONTROL and CONTROL.
  * q_target = default + action_scale * action; no clipping, no filter, dq = 0, tau = 0.
  * 50 Hz policy, command re-published at 500 Hz (zero-order hold).
  * base attitude / angular velocity: pelvis IMU of LowState, used as-is.
  * heading: delta = heading(base quat) * heading(ref root quat)^-1 captured when control starts.
The ReTone adapter for SONIC was fitted on the formula table (hip pitch 40.179 / 2.558; its base table
restores the stiffness), so kp_adapter / kd_adapter differ from the official kp / kd at hip pitch only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from retone_deploy.estimator import NominalModel
from retone_deploy.mathx import heading_quat, qconj, qmat, qmul
from retone_deploy.paths import asset
from retone_deploy.robots.g1 import G1
from retone_deploy.trackers.base import CANONICAL_JOINTS, KD, KP, Tracker

SIM_DT = 0.005
NUM_JOINTS = 29
_S22, _S14, _S50, _S50X2, _S40 = 99.09842778, 40.17923847, 14.25062310, 28.50124620, 16.77832748
_D22, _D14, _D50, _D50X2, _D40 = 6.30880185, 2.55788977, 0.90722284, 1.81444569, 1.06814150
# hardware (motor) order, transcribed from policy_parameters.hpp kps / kds / default_angles / g1_action_scale
KPS_MU = np.array([_S22, _S22, _S14, _S22, _S50X2, _S50X2, _S22, _S22, _S14, _S22, _S50X2, _S50X2,
                   _S14, _S50X2, _S50X2,
                   _S50, _S50, _S50, _S50, _S50, _S40, _S40, _S50, _S50, _S50, _S50, _S50, _S40, _S40])
KDS_MU = np.array([_D22, _D22, _D14, _D22, _D50X2, _D50X2, _D22, _D22, _D14, _D22, _D50X2, _D50X2,
                   _D14, _D50X2, _D50X2,
                   _D50, _D50, _D50, _D50, _D50, _D40, _D40, _D50, _D50, _D50, _D50, _D50, _D40, _D40])
DEFAULT_ANGLES_MU = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
                              0.0, 0.0, 0.0,
                              0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
_SC_HIP, _SC_YAW, _SC_50, _SC_40 = 0.25 * 139.0 / _S22, 0.25 * 88.0 / _S14, 0.25 * 25.0 / _S50, 0.25 * 5.0 / _S40
ACTION_SCALE_MU = np.array([_SC_HIP, _SC_HIP, _SC_YAW, _SC_HIP, _SC_50, _SC_50,
                            _SC_HIP, _SC_HIP, _SC_YAW, _SC_HIP, _SC_50, _SC_50,
                            _SC_YAW, _SC_50, _SC_50,
                            _SC_50, _SC_50, _SC_50, _SC_50, _SC_50, _SC_40, _SC_40,
                            _SC_50, _SC_50, _SC_50, _SC_50, _SC_50, _SC_40, _SC_40])
ISAAC_OF_MU = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
                        11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28], dtype=np.int64)
MU_OF_ISAAC = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                        16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28], dtype=np.int64)
DEFAULT_ANGLES_ISAAC = DEFAULT_ANGLES_MU[MU_OF_ISAAC]
EXPECTED_TAU_MU = np.array([88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50,
                            25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5], dtype=np.float64)
ENC_DIM, DEC_DIM, HIST_LEN, FUT_FRAMES, FUT_STEP = 1762, 994, 10, 10, 5
OFF_JPOS, OFF_JVEL, OFF_ANCHOR = 4, 294, 601

# consistency of the transcription with the published formula
assert abs(_S22 - KP["7520_22"]) < 1e-6 and abs(_S14 - KP["7520_14"]) < 1e-6 and abs(_D22 - KD["7520_22"]) < 1e-6
assert abs(_S50X2 - 2 * KP["5020"]) < 1e-6 and abs(_S40 - KP["4010"]) < 1e-6


def _central_diff(series: np.ndarray, dt: float) -> np.ndarray:
    out = np.empty_like(series)
    if len(series) < 2:
        out[:] = 0.0
        return out
    out[1:-1] = (series[2:] - series[:-2]) / (2.0 * dt)
    out[0] = (series[1] - series[0]) / dt
    out[-1] = (series[-1] - series[-2]) / dt
    return out


class SonicPolicy:
    """Encoder + decoder ONNX pair with the C++ deploy's observation assembly."""

    def __init__(self, encoder_path: Path, decoder_path: Path, threads: int = 1):
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        self.encoder = onnxruntime.InferenceSession(str(encoder_path), sess_options=opts, providers=providers)
        self.decoder = onnxruntime.InferenceSession(str(decoder_path), sess_options=opts, providers=providers)
        enc_in, dec_in = self.encoder.get_inputs()[0], self.decoder.get_inputs()[0]
        if int(enc_in.shape[-1]) != ENC_DIM or int(dec_in.shape[-1]) != DEC_DIM:
            raise RuntimeError(f"not the released SONIC layout: encoder {enc_in.shape}, decoder {dec_in.shape}")
        self.enc_name, self.dec_name = enc_in.name, dec_in.name

    def reset(self, q_isaac, dq_isaac, ang_vel_local, base_quat) -> None:
        gravity = qmat(base_quat).T @ np.array([0.0, 0.0, -1.0])
        self.hist_ang_vel = [np.array(ang_vel_local, dtype=np.float64)] * HIST_LEN
        self.hist_q = [(np.asarray(q_isaac) - DEFAULT_ANGLES_ISAAC).copy()] * HIST_LEN
        self.hist_dq = [np.array(dq_isaac, dtype=np.float64)] * HIST_LEN
        self.hist_action = [np.zeros(NUM_JOINTS)] * HIST_LEN
        self.hist_gravity = [gravity.copy()] * HIST_LEN
        self.prev_raw_action = np.zeros(NUM_JOINTS)

    def push_state(self, q_isaac, dq_isaac, ang_vel_local, base_quat) -> None:
        gravity = qmat(base_quat).T @ np.array([0.0, 0.0, -1.0])
        for buf, value in ((self.hist_ang_vel, np.array(ang_vel_local, dtype=np.float64)),
                           (self.hist_q, (np.asarray(q_isaac) - DEFAULT_ANGLES_ISAAC).copy()),
                           (self.hist_dq, np.array(dq_isaac, dtype=np.float64)),
                           (self.hist_action, self.prev_raw_action.copy()),
                           (self.hist_gravity, gravity.copy())):
            buf.pop(0)
            buf.append(value)

    def act(self, frame: int, motion: dict, base_quat, delta_heading) -> np.ndarray:
        total = len(motion["joint_pos_isaac"])
        fut = np.minimum(frame + FUT_STEP * np.arange(FUT_FRAMES), total - 1)
        enc = np.zeros(ENC_DIM, dtype=np.float32)
        enc[OFF_JPOS:OFF_JPOS + 290] = motion["joint_pos_isaac"][fut].reshape(-1)
        enc[OFF_JVEL:OFF_JVEL + 290] = motion["joint_vel_isaac"][fut].reshape(-1)
        base_conj = qconj(base_quat)
        for k, fi in enumerate(fut):
            rot = qmat(qmul(base_conj, qmul(delta_heading, motion["root_quat"][fi])))
            enc[OFF_ANCHOR + 6 * k:OFF_ANCHOR + 6 * k + 6] = (rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1],
                                                             rot[2, 0], rot[2, 1])
        tokens = self.encoder.run(None, {self.enc_name: enc[None, :]})[0].reshape(-1)
        dec = np.zeros(DEC_DIM, dtype=np.float32)
        dec[0:64] = tokens
        dec[64:94] = np.concatenate(self.hist_ang_vel)
        dec[94:384] = np.concatenate(self.hist_q)
        dec[384:674] = np.concatenate(self.hist_dq)
        dec[674:964] = np.concatenate(self.hist_action)
        dec[964:994] = np.concatenate(self.hist_gravity)
        raw = self.decoder.run(None, {self.dec_name: dec[None, :]})[0].reshape(-1)[:NUM_JOINTS]
        self.prev_raw_action = raw.astype(np.float64).copy()
        return DEFAULT_ANGLES_MU + raw[ISAAC_OF_MU].astype(np.float64) * ACTION_SCALE_MU


class SonicTracker(Tracker):
    name = "sonic"
    label = "SONIC (official release, vendor PD)"
    robot = G1
    sim_dt = SIM_DT
    lookahead = FUT_STEP * (FUT_FRAMES - 1)          # the encoder reads 10 reference frames, 5 apart
    clip_targets = False

    def __init__(self, device: str = "cpu", threads: int = 1):
        import mujoco
        scene = asset("sonic", "scene", "scene_29dof_mujoco.xml")
        model = mujoco.MjModel.from_xml_path(str(scene))
        model.opt.timestep = SIM_DT
        if model.nq != 36 or model.nu != NUM_JOINTS:
            raise RuntimeError(f"unexpected SONIC scene layout nq={model.nq} nu={model.nu}")
        tau_max_mu = np.asarray(model.actuator_ctrlrange[:, 1], dtype=np.float64)
        if not np.allclose(tau_max_mu, EXPECTED_TAU_MU):
            raise RuntimeError(f"ctrlrange mismatch: {tau_max_mu}")
        names_mu = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[a][0]))
                    for a in range(model.nu)]
        index = {n: i for i, n in enumerate(names_mu)}
        self.mu_of_can = np.asarray([index[n] for n in CANONICAL_JOINTS], dtype=np.int64)   # canonical j -> motor index
        self.scene_xml = scene
        self.kp = KPS_MU[self.mu_of_can].copy()
        self.kd = KDS_MU[self.mu_of_can].copy()
        self.tau_max = tau_max_mu[self.mu_of_can].copy()
        self.default_q = DEFAULT_ANGLES_MU[self.mu_of_can].copy()
        self.kp_adapter, self.kd_adapter = self.kp.copy(), self.kd.copy()
        for j in (0, 6):                                    # the plant the adapter was fitted on
            assert CANONICAL_JOINTS[j].endswith("hip_pitch_joint")
            self.kp_adapter[j], self.kd_adapter[j] = 40.17923847, 2.55788977
        self.nominal = NominalModel(mujoco, model, 36, 35, np.arange(6, 35), self.mu_of_can)
        self.q_lower, self.q_upper = self.joint_limits()
        self.policy = SonicPolicy(asset("sonic", "model_encoder.onnx"), asset("sonic", "model_decoder.onnx"), threads)
        self.motion = None
        self.delta_heading = np.array([1.0, 0.0, 0.0, 0.0])

    def _mu(self, x_can: np.ndarray) -> np.ndarray:
        out = np.zeros(NUM_JOINTS); out[self.mu_of_can] = np.asarray(x_can, dtype=np.float64)
        return out

    def set_reference(self, ref_qpos: np.ndarray) -> None:
        ref = np.asarray(ref_qpos, dtype=np.float64)
        dof_mu = np.zeros((len(ref), NUM_JOINTS)); dof_mu[:, self.mu_of_can] = ref[:, 7:]
        jpos = dof_mu[:, MU_OF_ISAAC]
        self.motion = {"joint_pos_isaac": jpos.astype(np.float32),
                       "joint_vel_isaac": _central_diff(jpos, self.control_dt).astype(np.float32),
                       "root_quat": self._continuous(ref[:, 3:7])}

    @staticmethod
    def _continuous(quats: np.ndarray) -> np.ndarray:
        """Remove sign flips between consecutive quaternions (same rule as the benchmark, applied sequentially)."""
        q = np.array(quats, dtype=np.float64, copy=True)
        for t in range(1, len(q)):
            if np.dot(q[t], q[t - 1]) < 0.0:
                q[t] = -q[t]
        return q

    def align(self, ref_aligned: np.ndarray, reading: dict) -> None:
        """Official heading capture: heading(base quat) * heading(reference root quat)^-1."""
        self.motion["root_quat"] = self._continuous(np.asarray(ref_aligned, dtype=np.float64)[:, 3:7])
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        self.delta_heading = qmul(heading_quat(quat), qconj(heading_quat(self.motion["root_quat"][0])))

    def reset(self, reading: dict) -> None:
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        self.policy.reset(self._mu(reading["q"])[MU_OF_ISAAC], self._mu(reading["qd"])[MU_OF_ISAAC],
                          np.asarray(reading["root_angvel_local"], dtype=np.float64), quat)

    def act(self, frame: int, reading: dict) -> np.ndarray:
        quat = np.asarray(reading["root_quat"], dtype=np.float64)
        self.policy.push_state(self._mu(reading["q"])[MU_OF_ISAAC], self._mu(reading["qd"])[MU_OF_ISAAC],
                               np.asarray(reading["root_angvel_local"], dtype=np.float64), quat)
        return self.policy.act(frame, self.motion, quat, self.delta_heading)[self.mu_of_can]
