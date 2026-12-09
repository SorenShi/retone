"""Locations of vendored code and model assets."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
ASSETS = Path(os.environ.get("RETONE_DEPLOY_ASSETS", str(ROOT / "assets"))).expanduser()
LOGS = Path(os.environ.get("RETONE_DEPLOY_LOGS", str(ROOT / "logs"))).expanduser()
SIM_LOGS = LOGS.parent / (LOGS.name + "_sim")      # "simulate first" previews; kept apart from hardware logs


def is_real_robot(meta: dict) -> bool:
    """Was this trial log recorded on a real robot?  Simulated trials and rehearsals against a fake robot must
    never count as hardware results or as "done".  Logs since 1.0 say so themselves ("real_robot"); older logs are
    recognised by their back-end "g1" on DDS domain 0."""
    if "real_robot" in meta:
        return bool(meta["real_robot"])
    if meta.get("backend") != "g1":
        return False
    if "dds_domain" in meta:
        return int(meta["dds_domain"]) == 0
    argv = [str(x) for x in meta.get("argv", [])]            # logs written before the field existed
    for i, x in enumerate(argv[:-1]):
        if x == "--domain":
            try:
                return int(argv[i + 1]) == 0
            except ValueError:
                return False
    return not any(x.startswith("--domain=") and x != "--domain=0" for x in argv)


# robot -> its build of the ReTone run-time (packages `tone` and `impedance`: onboard estimator, adapter).  vendor/
# itself is the Unitree G1 build and also holds G1-only tracker code (sonic_capture_v3), so it stays on sys.path.
RUNTIMES = {"g1": VENDOR, "x2": VENDOR / "retone_x2"}
_RUNTIME_PACKAGES = ("tone", "impedance")


def inject_vendor() -> None:
    entry = str(VENDOR)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def runtime_of(robot: str) -> Path:
    try:
        return RUNTIMES[robot]
    except KeyError:
        raise ValueError(f"no build of the onboard estimator / ReTone run-time for robot {robot!r} "
                         f"(retone_deploy/paths.py RUNTIMES: {sorted(RUNTIMES)})") from None


def use_runtime(robot: str) -> Path:
    """Make `import tone` / `import impedance` load `robot`'s build of the run-time.  The builds share package
    names; a build of another robot that is already imported is unloaded (objects made from it keep working, new
    imports get this robot's).  A process drives one robot, so on a robot this is a no-op after the first call."""
    root = runtime_of(robot)
    missing = [p for p in _RUNTIME_PACKAGES if not (root / p / "__init__.py").is_file()]
    if missing:          # vendor/ stays on sys.path: without this check the G1 build would be imported instead
        raise RuntimeError(f"the {robot} build of the run-time is incomplete: {root} has no package {missing} "
                           f"(an incomplete copy of this checkout?)")
    inject_vendor()
    others = [str(p) for p in RUNTIMES.values() if p != root and p != VENDOR]
    sys.path[:] = [p for p in sys.path if p not in others]
    if root != VENDOR:
        if str(root) in sys.path:
            sys.path.remove(str(root))
        sys.path.insert(0, str(root))
    elif sys.path.index(str(VENDOR)) != 0:
        sys.path.remove(str(VENDOR))
        sys.path.insert(0, str(VENDOR))
    for name in _RUNTIME_PACKAGES:
        module = sys.modules.get(name)
        where = getattr(module, "__file__", None) if module is not None else None
        if module is not None and (where is None or Path(where).resolve().parent.parent != root.resolve()):
            for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[key]
    import importlib
    importlib.invalidate_caches()
    return root


def check_runtime(robot: str) -> None:
    """After importing tone / impedance: they really are `robot`'s build (raises otherwise)."""
    root = runtime_of(robot).resolve()
    for name in _RUNTIME_PACKAGES:
        module = sys.modules.get(name)
        where = getattr(module, "__file__", None)
        if module is not None and (where is None or Path(where).resolve().parent.parent != root):
            raise RuntimeError(f"`{name}` was imported from {where}, not from the {robot} build {root}")


def keep_awake() -> None:
    """macOS: hold a power assertion for the life of this process (idle sleep, display sleep, disk sleep).
    A laptop that naps for a moment stalls the control loop; the default idle-sleep timer can be one minute."""
    import subprocess
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            print("WARNING: could not start caffeinate; make sure the Mac cannot go to sleep", flush=True)


def asset(*parts: str) -> Path:
    path = ASSETS.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing asset {path}. Run scripts/fetch_assets.sh (or set RETONE_DEPLOY_ASSETS).")
    return path
