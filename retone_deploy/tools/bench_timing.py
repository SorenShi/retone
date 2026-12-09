"""Timing of one control period on THIS computer (no robot): estimator + tracker + adapter.

    python -m retone_deploy.tools.bench_timing            # all trackers, official gains and ReTone
    python -m retone_deploy.tools.bench_timing --frames 1500

Runs complete simulated trials and reports per-frame compute time.  The control period is 20 ms and the
paper's benchmark assumes a zero-delay command; keep the 99th percentile well below ~8 ms (the remaining
latency is the same with and without ReTone).  Run it on battery AND on mains: macOS throttles differently.
"""
from __future__ import annotations

import argparse
import platform
import tempfile
import time
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trackers", nargs="+", default=None, help="default: every tracker whose assets are installed")
    ap.add_argument("--modes", nargs="+", default=["original", "retone"], choices=("original", "retone"))
    ap.add_argument("--frames", type=int, default=600)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from retone_deploy import catalog
    from retone_deploy.impedance import Impedance
    from retone_deploy.logger import TrialLog
    from retone_deploy.reference import Timeline, build_trial_reference, stand_height_of, stand_pose
    from retone_deploy.robots.sim import SimRobot
    from retone_deploy.runner import Operator, RunOptions, TrialRunner
    from retone_deploy.safety import Safety
    from retone_deploy.shift import ShiftInjector, make_condition
    print(f"{platform.platform()}  python {platform.python_version()}  torch {torch.__version__}")
    print(f"{'tracker':11s} {'gains':9s} {'estim.':>7s} {'tracker':>8s} {'adapter':>8s} {'total mean':>11s} {'p99':>6s} {'max':>6s}  [ms]")
    worst = 0.0
    for name in a.trackers or [t for t in catalog.TRACKERS if catalog.availability(t)["assets"]]:
        tracker = catalog.make_tracker(name)
        robot = tracker.robot
        height = stand_height_of(tracker.nominal.mujoco, tracker.nominal.model, tracker.default_q, robot.joints, robot.feet)
        window = np.repeat(stand_pose(tracker.default_q, height)[None], a.frames, axis=0)
        window[:, 7 + robot.group("arms")[0]] += 0.4 * np.sin(np.linspace(0, 12 * np.pi, a.frames))      # wave an arm
        ref = build_trial_reference(window, tracker.default_q, height, Timeline(window=a.frames, stand=50, tail=25))
        for mode in a.modes:
            if mode == "retone" and not catalog.availability(name)["retone"]:
                continue
            log = TrialLog(None, "bench")
            runner = TrialRunner(SimRobot(tracker, seed=0, stand_height=height), tracker, Impedance(tracker, mode == "retone"),
                                 ShiftInjector(make_condition("nominal", robot)), ref, Safety(tracker), log,
                                 RunOptions(auto_go=True, print_every=0), Operator(False, quiet=True))
            t0 = time.perf_counter()
            runner.run()
            arr = {k: np.stack(v) for k, v in log.rows.items()}
            tot = arr["ms_total"][5:]
            print(f"{name:11s} {mode:9s} {arr['ms_est'][5:].mean():7.2f} {arr['ms_tracker'][5:].mean():8.2f} {arr['ms_arm'][5:].mean():8.2f} "
                  f"{tot.mean():11.2f} {np.percentile(tot, 99):6.2f} {tot.max():6.2f}   ({time.perf_counter() - t0:.1f} s wall)")
            worst = max(worst, float(np.percentile(tot, 99)))
    print(f"\nworst p99 {worst:.1f} ms -> {'OK' if worst < 8.0 else 'TOO SLOW: close other applications / plug in the charger'}"
          f"  (estimator + tracker + adapter; DDS I/O adds well under 1 ms)")
    return 0 if worst < 8.0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
