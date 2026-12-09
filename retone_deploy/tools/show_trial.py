"""Print what happened in one trial log (read-only): outcome, hand-over, timing, and what the adapter commanded.

    python -m retone_deploy.tools.show_trial                 # the newest trial (logs/ = real robot, logs_sim/ = simulation)
    python -m retone_deploy.tools.show_trial logs/<date>/<name>.npz

For a ReTone trial it prints the commanded stiffness multiplier per limb: on an unperturbed robot the legs should
sit roughly between 0.8 and 1.8 and must not pin at 1/3 or 3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from retone_deploy import catalog
from retone_deploy.paths import LOGS, SIM_LOGS


def gmean(x: np.ndarray) -> float:
    return float(np.exp(np.mean(np.log(np.clip(x, 1e-6, None)))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=None, help=".npz of a trial (default: the newest under logs/ and logs_sim/)")
    a = ap.parse_args()
    if a.log is None:
        files = [p for root in (LOGS, SIM_LOGS) for p in root.rglob("*.npz")
                 if "rehearsal" not in p.parts and "preflight" not in p.parts and "selection_work" not in p.parts]
        if not files:
            print(f"no trial logs under {LOGS} or {SIM_LOGS}")
            return 1
        path = max(files, key=lambda p: p.stat().st_mtime)
    else:
        path = Path(a.log)
    meta = json.loads(path.with_suffix(".json").read_text())
    o = meta.get("outcome", {})
    print(path)
    arm = meta.get("arm", {})
    print(f"  {meta.get('tracker', {}).get('name', '?')} | {arm.get('arm', '?')} | condition {meta.get('shift', {}).get('name', '?')} | "
          f"motion {meta.get('motion', {}).get('key', '?')} | robot {meta.get('robot', 'g1')} | back-end {meta.get('backend')}")
    print(f"  outcome: {'SUCCESS' if o.get('success') else 'FAIL'}  status={o.get('status')}  reason={o.get('reason') or '-'}  "
          f"window {100 * o.get('completion', 0):.0f}%  label={o.get('operator_label', '-')} {o.get('operator_note', '')}")
    if meta.get("handover"):
        h = meta["handover"]
        print(f"  hand-over: legs carried {100 * h['legs_load']:.0f}% of the weight, by {h['by']}, after {h['hold_s']:.1f} s of HOLD")
    for s in meta.get("stance", [])[:1]:
        if "hip_pitch_torque_L_minus_R" in s:
            print(f"  stance at the start: hip-pitch torque L-R {s['hip_pitch_torque_L_minus_R']:+.1f} N m "
                  f"(|.| > 25 means the feet were staggered)")
    if meta.get("sim_preview"):
        sp = meta["sim_preview"]
        print(f"  simulation said: {'completes' if sp['success'] else 'FAILS (' + str(sp['reason']) + ')'}, window {100 * sp['completion']:.0f}%")
    print(f"  compute per step mean/p99/max {o.get('compute_ms_mean', 0):.1f}/{o.get('compute_ms_p99', 0):.1f}/{o.get('compute_ms_max', 0):.1f} ms, "
          f"overruns {o.get('overruns')}, missed frames {o.get('missed_frames')}, lost samples {o.get('lost_samples')}, "
          f"e-stop {o.get('estop')}, command clips {o.get('command_clips')}, longest run of large target reversals "
          f"{o.get('target_reversals_max', '-')}")
    for e in o.get("robot_events", [])[:5]:
        print(f"  robot event: {e}")
    d = np.load(path, allow_pickle=True)
    if "s" not in d.files or len(d["s"]) == 0:
        print("  (the scored timeline did not start: no adapter data)")
        return 0
    phase = d["phase"] if "phase" in d.files else np.full(len(d["s"]), 2)
    win = phase == 2
    if not win.any():
        win = np.ones(len(phase), dtype=bool)
    if "temperature" in d.files:
        print(f"  hottest motor during the trial: {float(np.max(d['temperature'])):.0f} C")
    if meta.get("event_marks"):
        marks = ", ".join(f"#{e['id']} {e['tag']}@{e['t_motion']:.2f}s" for e in meta["event_marks"])
        print(f"  event marks: {marks}")
    if meta.get("withdrawal"):
        w = meta["withdrawal"]
        print(f"  supervisor withdrawal: t={w['t_motion']:.2f}s ({w['reason']}, kp_scale={w['kp_scale_legs']:.2f}, rho={w['rho_legs']:.2f})")
    groups = catalog.robot_spec(meta.get("robot", "g1")).groups
    s, ff = d["s"][win], d["tau_ff"][win]
    v_s = d["v_s"][win] if "v_s" in d.files else None
    if "gate" in d.files:
        g_arr = d["gate"][win]
        print(f"  tone gate: mean {float(np.mean(g_arr)):.2f}  max {float(np.max(g_arr)):.2f}  open(>0.5) {100 * float(np.mean(g_arr > 0.5)):.0f}%")
    print("  commanded stiffness multiplier during the scored window:")
    for g in ("legs", "waist", "arms"):
        if g not in groups:
            continue
        idx = list(groups[g])
        per_frame = np.exp(np.mean(np.log(np.clip(s[:, idx], 1e-6, None)), axis=1))
        v_str = f"  desired v {gmean(v_s[:, idx]):.2f}" if v_s is not None else ""
        print(f"    {g:5s} mean {gmean(s[:, idx]):.2f}{v_str}   range over time {per_frame.min():.2f}..{per_frame.max():.2f}   "
              f"single joints {s[:, idx].min():.2f}..{s[:, idx].max():.2f}   feed-forward rms {float(np.sqrt(np.mean(ff[:, idx] ** 2))):.1f} N m")
    if "tau" in d.files and "shift" in d.files and meta.get("tracker", {}).get("tau_max"):
        tmax = np.asarray(meta["tracker"]["tau_max"], dtype=np.float64)
        rho1 = np.asarray((meta.get("shift") or {}).get("strength", np.ones_like(tmax)), dtype=np.float64)
        if len(rho1) == len(tmax):
            rho = 1.0 + d["shift"][win][:, None] * (rho1[None, :] - 1.0)
            tau_real = np.abs(d["tau"][win])
            cap = rho * tmax[None, :]
            legs_i = list(groups.get("legs", range(len(tmax))))
            over = tau_real[:, legs_i] > cap[:, legs_i]
            peak = float(np.max(tau_real[:, legs_i] / np.maximum(cap[:, legs_i], 1e-6)))
            print(f"  torque audit (legs): peak |tau|/(rho*tau_max) {peak:.2f}, frames exceeding rho*tau_max {100 * float(np.mean(np.any(over, axis=1))):.1f}%")
    pinned = float(np.mean((s < 0.34) | (s > 2.99)))
    if pinned > 0.2:
        print(f"    !! {100 * pinned:.0f}% of the joint-frames sit at the limits 1/3 or 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
