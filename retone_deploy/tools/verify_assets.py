"""Check the asset bundle (checksums) and load every installed model once; prints the official gain tables.

    python -m retone_deploy.tools.verify_assets            # every tracker whose files are present
    python -m retone_deploy.tools.verify_assets --trackers sonic hgpt

The assets come in parts (scripts/fetch_assets.sh), each with a manifest assets/manifests/<part>.json.  A machine
may hold only some parts (a G1 laptop does not need the X2 files): what is absent is reported, not counted as
corrupt; what is present must match.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from retone_deploy.paths import ASSETS

EXPECTED = {   # the released checkpoints of the trackers (upstream release files) and of the X2 adapter
    "sonic/model_encoder.onnx": "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3",
    "sonic/model_decoder.onnx": "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed",
    "scalebfm/model_22200.pt": "88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3",
    "supermimic/policy.pt": "6c21d43596debf92f081fd5e48a3832a1e93cbde5631e1f7f4df72c40a2488bd",
    "holomotion/model_16200.onnx": "2aabb53bd86b1860dd07b24d02710f4b988f9c201655becb45a2378604599ad7",
    "hgpt/pns_wo_priv216_trans.onnx": "82313c76869ca796395abf80ee4288cced424d25087e74e32f9ec739ff59c853",
    "retone/morphmimic_x2/retone_s1.pt": "777716eaa5bd63c6d564e35e0d905f957ab8dac0bae8514aa1e34e42de54b8e6",
}


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_entries(path) -> dict:
    """{relative path: sha256} of one manifest."""
    files = json.loads(path.read_text())["files"]
    if isinstance(files, list):
        return {f["path"]: f["sha256"] for f in files}
    return {rel: (v["sha256"] if isinstance(v, dict) else v) for rel, v in files.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trackers", nargs="+", default=None, help="default: every tracker whose files are present")
    a = ap.parse_args(argv)
    from retone_deploy import catalog
    from retone_deploy.impedance import Impedance, retone_problem

    bad, checked, absent = [], 0, {}
    manifests = sorted((ASSETS / "manifests").glob("*.json"))
    if not manifests:
        print(f"no manifests in {ASSETS / 'manifests'}: run scripts/fetch_assets.sh (docs/ASSETS.md)")
        return 1
    for path in manifests:
        name = path.name
        entries = manifest_entries(path)
        missing = [rel for rel in entries if not (ASSETS / rel).exists()]
        if missing and len(missing) == len(entries):
            absent[name] = f"none of its {len(entries)} files installed"
            continue
        bad += [f"{rel} (missing)" for rel in missing]
        for rel, digest in entries.items():
            if (ASSETS / rel).exists():
                checked += 1
                if sha(ASSETS / rel) != digest:
                    bad.append(f"{rel} (checksum)")
    for rel, digest in EXPECTED.items():
        if (ASSETS / rel).exists() and sha(ASSETS / rel) != digest:
            bad.append(rel + " (differs from the released checkpoint)")
    for name, why in absent.items():
        print(f"  {name}: {why}")
    if bad:
        print("CORRUPT OR MISSING:\n  " + "\n  ".join(bad))
        return 1
    print(f"{checked} files match their manifests; installed tracker weights match the released checkpoints")

    np.set_printoptions(precision=2, suppress=True, linewidth=160)
    names = a.trackers or [n for n in catalog.TRACKERS if catalog.availability(n)["assets"]]
    for name in names:
        t = catalog.make_tracker(name)
        print(f"\n{name}: {t.label}  (robot {t.robot.name})\n  kp (official)  {t.kp}\n  kd (official)  {t.kd}\n"
              f"  tau_max        {t.tau_max}")
        if not np.allclose(t.kp, t.kp_adapter):
            print(f"  kp (ReTone K0) {t.kp_adapter}   <- differs from the official table (see the tracker's docstring)")
        if name == "scalebfm":
            print(f"  official deployment metadata cross-check: {'PASSED' if t.official_metadata_checked else 'skipped (JSON not downloaded)'}")
        problem = retone_problem(name, t.robot.name)
        if problem is None:
            retone = Impedance(t, retone=True)
            print(f"  ReTone checkpoint {retone.info['checkpoint']}  sha256 {str(retone.info.get('sha256'))[:16]}")
        else:
            print(f"  ReTone: not available ({problem.split(':')[0]})")
        print(f"  command timing: a command reaches the drives no earlier than {1e3 * t.command_latency_s:.0f} ms after its sample")
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
