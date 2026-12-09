"""Read-only robot check: listens to rt/lowstate, sends NOTHING.  First thing to run on the robot.

    retone-deploy check --robot g1 --iface en8 [--seconds 5]

Reports the LowState rate and jitter, the hardware variant (mode_machine: degrees of freedom, waist lock, hip
gearing), whether anybody else is publishing rt/lowcmd (the built-in controller outside debug mode, or another
program on the robot's computer), the pelvis IMU (attitude, gyro, |accelerometer|), joint positions against the
stand pose, tau_est statistics, motor temperatures / error flags and the remote-controller buttons, and says
explicitly what is outside the expected range.

It also checks the encoding of LowState on the wire against what the control loop's raw decoder reads
(robots/g1/dds.py, `decode="raw"`): every received sample is decoded by the SDK, as this report needs, and the
bytes of the first samples (then of every 50th) are read the control loop's way and compared.  If they differ,
the report says so and the control loop must run with `--robot-option decode=sdk`.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from retone_deploy.mathx import qmat, tilt_error
from retone_deploy.robots.g1 import G1
from retone_deploy.robots.g1.dds import TOPIC_CMD, TOPIC_STATE, key_mask, layout_mismatch, raw_topic_type
from retone_deploy.trackers.base import DEFAULT_ANGLES

NJ = G1.nj

# unitree_ros/robots/g1_description/README.md: mode_machine -> (description, usable for 29-DoF whole-body tracking,
# hip-pitch gear ratio).  The app shows the same number under Device > Data > Robot > Machine Type.
MODE_MACHINE = {
    1: ("23 DoF (deprecated revision)", False, 14.3), 2: ("29 DoF (deprecated revision)", True, 14.3),
    3: ("29 DoF, WAIST LOCKED (deprecated revision)", False, 14.3), 4: ("23 DoF", False, 14.3),
    5: ("29 DoF, waist free, wrist motor 4010", True, 14.3), 6: ("29 DoF, WAIST LOCKED", False, 14.3),
    9: ("dual arm (no legs)", False, 0.0), 10: ("23 DoF", False, 22.5),
    11: ("29 DoF, waist free, wrist motor 4010", True, 22.5), 12: ("29 DoF, WAIST LOCKED", False, 22.5),
    13: ("29 DoF, waist free, wrist motor 5010", True, 14.3), 14: ("29 DoF, WAIST LOCKED", False, 14.3),
    15: ("29 DoF, waist free, wrist motor 5010", True, 22.5), 16: ("29 DoF, WAIST LOCKED", False, 22.5),
    18: ("29 DoF, waist free, wrist motor 5010", True, 22.5), 23: ("G1+ (31 DoF)", False, 14.3),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="retone-deploy check --robot g1", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args(argv)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    if a.iface:
        ChannelFactoryInitialize(a.domain, a.iface)
    else:
        ChannelFactoryInitialize(a.domain)
    rows = []
    layout = {"checked": 0, "mismatch": None, "size": None, "header": None, "errors": []}

    def on_state(sample):
        data = sample.data
        try:
            msg = LowState_.deserialize(data)            # the SDK's decoding, as the robot's DDS reader does it
        except Exception as exc:
            layout["errors"].append(repr(exc))
            return
        if layout["size"] is None:
            layout["size"], layout["header"] = len(data), bytes(data[:4]).hex()
        if layout["mismatch"] is None and (layout["checked"] < 50 or len(rows) % 50 == 0):
            layout["mismatch"] = layout_mismatch(data, msg)      # the control loop's raw decoding of the same bytes
            layout["checked"] += 1
        ms = msg.motor_state
        rows.append((time.monotonic(), int(msg.tick), int(msg.mode_machine), int(msg.mode_pr),
                     [ms[i].q for i in range(NJ)], [ms[i].dq for i in range(NJ)], [ms[i].tau_est for i in range(NJ)],
                     list(msg.imu_state.quaternion), list(msg.imu_state.gyroscope), list(msg.imu_state.accelerometer),
                     max(max(ms[i].temperature) for i in range(NJ)), max(int(ms[i].motorstate) for i in range(NJ)),
                     key_mask(msg.wireless_remote)))

    sub = ChannelSubscriber(TOPIC_STATE, raw_topic_type(LowState_))
    sub.Init(on_state, 10)
    foreign = []                                   # this tool sends nothing: every LowCmd seen here is somebody else's
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    sub_cmd = ChannelSubscriber(TOPIC_CMD, LowCmd_)
    sub_cmd.Init(lambda msg: foreign.append(max(float(msg.motor_cmd[i].kp) for i in range(NJ))), 10)
    print(f"listening to {TOPIC_STATE} for {a.seconds:.0f} s (press buttons on the remote to test them) ...")
    time.sleep(a.seconds)
    if layout["errors"] and len(rows) < 10:
        print(f"FAIL: LowState arrives but the SDK cannot decode it ({layout['errors'][0]}): another firmware / message "
              "definition than unitree_sdk2py's unitree_hg LowState_. Do not run.")
        return 1
    if len(rows) < 10:
        print("FAIL: no LowState received. Check the cable, the interface name (ifconfig), and that the laptop has an "
              "address in 192.168.123.0/24 (e.g. 192.168.123.222).")
        return 1
    t = np.array([r[0] for r in rows]); tick = np.array([r[1] for r in rows], dtype=np.int64)
    q = np.array([r[4] for r in rows]); dq = np.array([r[5] for r in rows]); tau = np.array([r[6] for r in rows])
    quat = np.array([r[7] for r in rows]); gyro = np.array([r[8] for r in rows]); acc = np.array([r[9] for r in rows])
    dt = np.diff(t)
    rate = (len(t) - 1) / (t[-1] - t[0])
    problems = []
    per_msg = (tick[-1] - tick[0]) / (len(tick) - 1)                 # mean: above 1 kHz consecutive messages share a tick
    tick_ms = abs(per_msg * rate / 1000.0 - 1.0) < 0.1
    print(f"LowState: {len(rows)} msgs, {rate:.1f} Hz, arrival dt mean/p99/max {dt.mean() * 1e3:.2f}/{np.percentile(dt, 99) * 1e3:.2f}/"
          f"{dt.max() * 1e3:.2f} ms; tick increment per message {per_msg:.2f} "
          f"(tick is {'milliseconds: control periods will follow the robot clock' if tick_ms else 'NOT milliseconds: control periods will be counted in samples'})")
    if layout["mismatch"] is None:
        print(f"LowState encoding: {layout['size']} bytes, header {layout['header']}; the control loop's raw decoder reads "
              f"{layout['checked']} checked samples exactly as the SDK does (decode=raw is fine)")
    else:
        problems.append(f"LowState encoding: {layout['mismatch']}. The control loop's default (raw) decoder would refuse "
                        "this robot: run trials with --robot-option decode=sdk")
    if not (450 < rate < 550 or 900 < rate < 1150):
        problems.append(f"LowState rate {rate:.0f} Hz (expected ~500 or ~1000)")
    if dt.max() > 0.02:
        problems.append(f"gaps up to {dt.max() * 1e3:.0f} ms in the LowState stream (Wi-Fi? busy laptop?)")
    mm, mode_pr = rows[-1][2], rows[-1][3]
    desc, usable, hip_gear = MODE_MACHINE.get(mm, ("unknown variant", None, 0.0))
    print(f"mode_machine {mm}: {desc}" + (f", hip-pitch gear ratio {hip_gear}" if hip_gear else "") + f";  mode_pr {mode_pr}")
    if usable is False:
        problems.append(f"mode_machine {mm} ({desc}): the trackers need a 29-DoF robot with the waist roll/pitch joints "
                        "FREE. Do not run; ask for the waist lock to be removed and the machine type to be switched")
    elif usable is None:
        problems.append(f"mode_machine {mm} is not in the table of unitree_ros (new variant?): confirm with the robot's "
                        "owner that it is a 29-DoF G1 with a free waist before running")
    elif hip_gear:
        other = "SONIC (released gains assume the 22.5 hip-pitch gearing)" if hip_gear < 20 else \
            "ScaleBFM and SuperMimic* (trained for the 14.3 hip-pitch gearing)"
        print(f"   note: on this variant the hip-pitch actuator differs from the one assumed by {other}; that is the "
              "robot as it is, and applies to every arm alike - report mode_machine in the paper")
    if mode_pr != 0:
        problems.append(f"LowState mode_pr = {mode_pr}: ankle/waist are reported in motor (A/B) space, we assume pitch/roll")
    if foreign:
        active = sum(k > 0 for k in foreign)
        problems.append(f"somebody else is publishing rt/lowcmd ({len(foreign) / a.seconds:.0f} msgs/s, "
                        f"{active} of them with non-zero gains): the built-in controller is still active (press L2+R2 "
                        "for debug mode, robot on the hoist) or another program runs on the robot's computer. "
                        "Two command sources fight - do not start a trial")
    else:
        print("rt/lowcmd: nobody else is publishing (robot is in debug mode / no other controller)")
    qn = np.linalg.norm(quat, axis=1)
    g_meas = np.linalg.norm(acc, axis=1).mean()
    R = qmat(quat[-1])
    print(f"IMU: |quat| {qn.mean():.4f}, tilt from upright {np.degrees(tilt_error(quat[-1], [1, 0, 0, 0])):.1f} deg, "
          f"gyro mean {np.round(gyro.mean(0), 3)} std {np.round(gyro.std(0), 4)} rad/s, |acc| {g_meas:.3f} m/s^2, "
          f"R*acc = {np.round(R @ acc.mean(0), 2)} (expect ~[0, 0, 9.81] at rest)")
    if abs(qn.mean() - 1) > 1e-2:
        problems.append("IMU quaternion is not unit length")
    if abs(g_meas - 9.81) > 0.6 and np.abs(gyro).max() < 0.2:
        problems.append(f"|accelerometer| = {g_meas:.2f} at rest")
    if abs((R @ acc.mean(0))[2] - 9.81) > 1.0 and np.abs(gyro).max() < 0.2:
        problems.append("accelerometer and attitude disagree about gravity (frame convention?)")
    print("joint                         q [rad]   q-stand   dq std   tau_est mean/std [N m]")
    for i, n in enumerate(G1.joints):
        print(f"  {i:2d} {n[:-6]:24s} {q[-1, i]:8.3f} {q[-1, i] - DEFAULT_ANGLES[i]:8.3f} {dq[:, i].std():8.4f} "
              f"{tau[:, i].mean():8.2f} {tau[:, i].std():6.3f}")
    if not np.isfinite(q).all() or np.abs(q).max() > 3.5:
        problems.append("implausible joint positions")
    print(f"hottest motor {max(r[10] for r in rows)} C; motor error flags {max(r[11] for r in rows)}; "
          f"remote buttons seen (bitmask) {np.bitwise_or.reduce([r[12] for r in rows]):#06x}")
    if max(r[11] for r in rows):
        problems.append("a motor reports an error state")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  - " + p)
        return 2
    print("\nOK: LowState stream looks as expected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
