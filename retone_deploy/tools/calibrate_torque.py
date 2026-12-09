"""Drive-torque telemetry check: is tau_est = (what the PD law commanded)?  Uses a NOMINAL log at the official gains.

    python -m retone_deploy.tools.calibrate_torque logs/<date>/<nominal original trial>.npz [--write calib/torque_scale.json]

ReTone reads the drive torque (K_t,nom x current = Unitree tau_est) against the torque its own command
predicts.  On the nominal robot the two must agree; this tool regresses, per joint,
    tau_est[k]  ~  c_j * ( kp[k-1] (q*[k-1] - q_mid) - kd[k-1] dq_mid + tau_ff[k-1] )
over the whole trial (q_mid, dq_mid = means of the two frame ends) and reports the slope c_j, the
correlation and the offset.  c_j within about 0.85-1.15 is inside what the adapters were trained for
(torque scale error up to +-10 %, offset 2 % tau_max, one frame of delay at the held-out level).
With --write, 1 / c_j (joints with enough excitation only, limited to 0.7-1.4) is stored and can be
applied with `--torque-scale`; do this only if a joint is clearly off, and use the same file with and without ReTone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from retone_deploy import catalog


def regress(z: dict, lag: int = 1):
    q, dq, tau = (np.asarray(z[k], dtype=np.float64) for k in ("q", "dq", "tau"))
    qt, kp, kd, tff = (np.asarray(z[k], dtype=np.float64) for k in ("q_target", "kp_sent", "kd_sent", "tau_sent"))
    n = len(q)
    a, b = slice(lag, n), slice(0, n - lag)
    q_mid = 0.5 * (q[a] + q[b]); dq_mid = 0.5 * (dq[a] + dq[b])
    pred = kp[b] * (qt[b] - q_mid) - kd[b] * dq_mid + tff[b]
    meas = tau[a]
    slope = np.sum(pred * meas, axis=0) / np.maximum(np.sum(pred * pred, axis=0), 1e-9)
    corr = np.array([np.corrcoef(pred[:, j], meas[:, j])[0, 1] if pred[:, j].std() > 1e-6 else np.nan
                     for j in range(pred.shape[1])])
    offset = np.mean(meas - slope * pred, axis=0)
    return slope, corr, offset, np.sqrt(np.mean(pred * pred, axis=0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--write", type=Path, default=None)
    a = ap.parse_args()
    meta = json.loads(a.log.with_suffix(".json").read_text())
    tau_max = np.asarray(meta["tracker"]["tau_max"], dtype=np.float64)
    if not np.allclose(meta["shift"]["strength"], 1.0) or not np.allclose(meta["shift"]["kp_scale"], 1.0):
        print("this log has an injected shift; use a nominal trial")
        return 1
    with np.load(a.log) as f:
        z = {k: f[k] for k in f.files}
    best = None
    for lag in (1, 2):                       # lag 2 = the telemetry is one control period late
        res = regress(z, lag)
        score = np.nanmean(res[1])
        if best is None or score > best[0] + 0.02:
            best = (score, lag, res)
    _, lag, (slope, corr, offset, rms) = best
    print(f"best alignment: telemetry lags the command by {lag} frame(s) ({'as modelled' if lag == 1 else 'ONE FRAME LATE: the held-out D3 condition'})")
    print("joint                          slope   corr   offset/tau_max   excitation rms [N m]")
    joints = catalog.robot_spec(meta.get("robot", "g1")).joints
    scale = np.ones(len(joints))
    flagged = []
    for j, name in enumerate(joints):
        excited = rms[j] > 0.03 * tau_max[j] and np.isfinite(corr[j]) and corr[j] > 0.8
        mark = ""
        if excited:
            scale[j] = float(np.clip(1.0 / slope[j], 0.7, 1.4))
            if not 0.85 <= slope[j] <= 1.15:
                mark = "  <-- outside 0.85-1.15"; flagged.append(name)
        else:
            mark = "  (too little excitation to judge)"
        print(f"  {j:2d} {name[:-6]:24s} {slope[j]:6.2f} {corr[j]:6.2f} {offset[j] / tau_max[j]:10.3f} {rms[j]:14.2f}{mark}")
    print(f"\n{len(flagged)} joint(s) outside the trained telemetry range" + (": " + ", ".join(flagged) if flagged else ""))
    if a.write:
        a.write.parent.mkdir(parents=True, exist_ok=True)
        a.write.write_text(json.dumps({"scale": scale.tolist(), "source": a.log.name, "lag_frames": lag}, indent=1))
        print(f"wrote {a.write}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
