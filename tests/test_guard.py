"""Oscillation guard (safety.py), offline.

Replays position targets through the guard exactly as the control loop feeds them (every frame of the stand
phases, then every frame of the trial) and checks that it trips on the period-2 oscillation ScaleBFM produced on a
real G1 when its commands were sent without the official one-period delay, and on nothing else.

Your own trial logs can be replayed too: name their folders in RETONE_GUARD_LOGS (separated by the path
separator); the guard must stay silent on all of them:   RETONE_GUARD_LOGS=logs pytest tests/test_guard.py
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from retone_deploy.robots.g1 import G1
from retone_deploy.safety import Safety, SafetyLimits

EXTRA = [Path(p).expanduser() for p in os.environ.get("RETONE_GUARD_LOGS", "").split(os.pathsep) if p]
WAIST_ROLL = G1.index("waist_roll_joint")
# Waist-roll position target of ScaleBFM on the robot, consecutive 20 ms frames (rad); the other joints were quiet.
ROBOT_PATTERN = [-0.064, -0.130, -0.012, -0.189, +0.056, -0.267, +0.028, -0.206, +0.053, -0.114,
                 +0.065, -0.112, +0.093, -0.120, +0.082, -0.207, +0.019, -0.166, +0.022, -0.176]
# Official ScaleBFM table (trackers/scalebfm.py): waist yaw 100 / 88 N m, waist roll and pitch 300 / 50 N m.
SCALEBFM_KP = np.array([40.18, 99.1, 40.18, 99.1, 28.5, 28.5] * 2 + [100.0, 300.0, 300.0] + [14.25, 14.25, 14.25, 14.25, 14.25, 16.78, 16.78] * 2)
SCALEBFM_TAU = np.array([88.0, 139.0, 88.0, 139.0, 50.0, 50.0] * 2 + [88.0, 50.0, 50.0] + [25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0] * 2)


def guard(kp, tau_max, limits=None) -> Safety:
    nj = len(kp)
    tracker = SimpleNamespace(robot=G1, kp=np.asarray(kp, dtype=np.float64), kd=np.ones(nj), kp_adapter=np.asarray(kp, dtype=np.float64),
                              kd_adapter=np.ones(nj), tau_max=np.asarray(tau_max, dtype=np.float64),
                              q_lower=np.full(nj, -3.0), q_upper=np.full(nj, 3.0))
    return Safety(tracker, limits)


def replay(safety: Safety, targets) -> tuple:
    """(first frame at which the guard trips or None, its reason)."""
    for k, q in enumerate(targets):
        why = safety.oscillation(q)
        if why is not None:
            return k, why
    return None, None


def trial_logs(folder: Path) -> list:
    return sorted(p for p in folder.rglob("*.npz") if p.with_suffix(".json").exists())


def replay_log(npz: Path):
    meta = json.loads(npz.with_suffix(".json").read_text())
    safety = guard(meta["tracker"]["kp"], meta["tracker"]["tau_max"])
    with np.load(npz) as z:
        parts = [np.asarray(z[k], dtype=np.float64) for k in ("stand_q_target", "q_target") if k in z.files and len(z[k])]
    frame, why = replay(safety, np.concatenate(parts)) if parts else (None, None)
    return frame, why, safety.osc_run_max


def test_guard_trips_on_the_oscillation_seen_on_the_robot_within_0p4_s():
    targets = np.tile(np.zeros(G1.nj), (len(ROBOT_PATTERN), 1))
    targets[:, WAIST_ROLL] = ROBOT_PATTERN
    frame, why = replay(guard(SCALEBFM_KP, SCALEBFM_TAU), targets)
    assert why == "abort:oscillation:waist_roll_joint"
    assert frame is not None and frame * 0.02 <= 0.4, frame
    # the same pattern after a long quiet stand, and continuing: still the waist roll, still at once
    lead = np.zeros((200, G1.nj)); lead[:, 3] = np.linspace(0.0, 0.6, 200)             # a knee moving smoothly
    frame2, why2 = replay(guard(SCALEBFM_KP, SCALEBFM_TAU), np.concatenate([lead, targets]))
    assert why2 == why and frame2 - 200 == frame


def test_guard_ignores_what_is_not_a_violent_period_two_oscillation():
    t = np.arange(400) * 0.02
    quiet = guard(SCALEBFM_KP, SCALEBFM_TAU)
    smooth = np.zeros((400, G1.nj)); smooth[:, WAIST_ROLL] = 0.3 * np.sin(2 * np.pi * 3.0 * t)       # a fast, large, smooth swing
    assert replay(quiet, smooth) == (None, None) and quiet.osc_run_max == 0
    small = np.zeros((400, G1.nj)); small[:, WAIST_ROLL] = 0.01 * (-1.0) ** np.arange(400)           # chatter of 3 N m steps
    assert replay(guard(SCALEBFM_KP, SCALEBFM_TAU), small) == (None, None)
    wrist = np.zeros((400, G1.nj)); wrist[:, G1.index("left_wrist_roll_joint")] = 0.06 * (-1.0) ** np.arange(400)
    assert replay(guard(SCALEBFM_KP, SCALEBFM_TAU), wrist) == (None, None)                           # 0.12 rad steps, 1.7 N m
    burst = np.zeros((400, G1.nj)); burst[100:105, WAIST_ROLL] = [0.1, -0.1, 0.1, -0.1, 0.1]          # five reversals, then quiet
    assert replay(guard(SCALEBFM_KP, SCALEBFM_TAU), burst) == (None, None)
    off = SafetyLimits(osc_flips=10 ** 9)
    loud = np.zeros((400, G1.nj)); loud[:, WAIST_ROLL] = 0.1 * (-1.0) ** np.arange(400)
    assert replay(guard(SCALEBFM_KP, SCALEBFM_TAU, off), loud) == (None, None)
    frame, why = replay(guard(SCALEBFM_KP, SCALEBFM_TAU), loud)
    assert why == "abort:oscillation:waist_roll_joint" and frame == SafetyLimits().osc_flips + 1


@pytest.mark.skipif(not EXTRA, reason="RETONE_GUARD_LOGS names no further log folders")
def test_guard_is_silent_on_further_logs():
    for folder in EXTRA:
        logs = trial_logs(folder)
        assert logs, f"no trial logs under {folder}"
        for npz in logs:
            frame, why, _ = replay_log(npz)
            assert why is None, f"{npz}: {why} at frame {frame}"
