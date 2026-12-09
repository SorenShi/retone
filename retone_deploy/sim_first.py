"""`--sim-first`: simulate a trial in MuJoCo before the robot is commanded.

Same tracker, gains, motion, protocol and success rule as the hardware run, in a separate process, with the loop
delay of a typical control computer.  The operator sees what the simulation predicts and only then decides whether
to run the trial on the robot.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from retone_deploy.deployment import trial_name
from retone_deploy.paths import ROOT, SIM_LOGS


def sim_preview(mode: str, tracker: str, retone: bool | str, cond: str, motion: str, rep: int, trial_id: str,
                forward: list, hands_kg: float = 0.0, loop_delay_ms: float = 8.0, loop_jitter_ms: float = 3.0) -> dict | None:
    """Run this very trial in MuJoCo, in a separate process.

    mode       "view" (viewer, real time) or "headless" (result only, about 7 s)
    forward    the command-line flags of the hardware run that also apply to a simulated one (cli.shared_flags)
    hands_kg   mass at each wrist if the robot wears hands that the model does not have
    The child process keeps the viewer (macOS needs mjpython for it) and its model state away from the hardware
    loop.  Returns what the simulation predicts, or None when it produced no result."""
    from retone_deploy.impedance import normalize_mode
    arm = normalize_mode(retone)
    out = SIM_LOGS / time.strftime("%Y%m%d") / trial_name(tracker, arm, cond, motion, rep, trial_id)
    if hands_kg > 0 and "hands:" not in cond:
        cond = f"{cond}+hands:{hands_kg:g}"
    exe = sys.executable
    if mode == "view" and sys.platform == "darwin":
        mjpython = Path(sys.executable).parent / "mjpython"
        if mjpython.exists():
            exe = str(mjpython)
        else:
            print("   (mjpython not found next to python: simulating without the viewer)")
            mode = "headless"
    cmd = [exe, "-m", "retone_deploy", "run", "--backend", "sim", "--tracker", tracker, "--cond", cond,
           "--motion", motion, "--rep", str(rep), "--seed", str(rep), "--loop-delay-ms", f"{loop_delay_ms:g}",
           "--loop-jitter-ms", f"{loop_jitter_ms:g}", "--out", str(out)] + list(forward)
    if arm == "retone":
        cmd.append("--retone")
    if mode == "view":
        cmd += ["--viewer", "--realtime"]
    print(f"   SIM FIRST ({'viewer, real time' if mode == 'view' else 'headless'}): {tracker} | "
          f"{arm} | {cond} | {motion}")
    try:
        subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=180)
    except subprocess.TimeoutExpired:
        print("   SIM  did not finish within 180 s")
        return None
    metas = sorted(out.glob("*.json"))
    outcome = (json.loads(metas[-1].read_text()).get("outcome") if metas else None)
    if not outcome:
        print("   SIM  produced no result (run the same trial with --backend sim to see why)")
        return None
    flag = "completes" if outcome["success"] else f"FAILS ({outcome['reason'] or outcome['status']})"
    end_note = f"  [return-to-stand: {outcome['end_stand_reason']}]" if outcome.get("end_stand_reason") else ""
    print(f"   SIM  predicts: {flag}, window {outcome['completion'] * 100:.0f}%{end_note}")
    return {"success": bool(outcome["success"]), "status": outcome["status"], "reason": outcome["reason"],
            "end_stand_reason": outcome.get("end_stand_reason", ""),
            "completion": float(outcome["completion"]), "cond": cond, "log": str(metas[-1])}
