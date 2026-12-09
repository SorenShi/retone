"""What this installation can run: the robots and the trackers, by name.

Nothing heavy is imported here.  An entry only says where the code lives; it is loaded when it is used.

Adding a robot:    a package retone_deploy/robots/<name>/ whose __init__ defines the `RobotSpec` and
                   `make_backend(kind, tracker, **options)` (kind "real"; "sim" is the generic
                   retone_deploy.robots.sim.SimRobot and needs nothing from the robot package), optionally
                   the modules `check` (read-only link check), `fake` (a simulated robot speaking the real
                   wire protocol), `jog` (move one joint at a time), `guard` (independent stop process) and `mode`
                   (take / hand back low-level control), each with `main(argv) -> int`.  Then one line below:
                       register_robot("x2", "retone_deploy.robots.x2:X2", "AgiBot X2", motions="motions_x2.json")
                   `motions` is the robot's motion registry in experiments/ (keys accepted by --motion).
Adding a tracker:  a `Tracker` subclass (retone_deploy/trackers/base.py) with `robot = <its RobotSpec>`.  Then
                       register_tracker("holomotion", "x2", "retone_deploy.trackers.holomotion:HoloMotionTracker",
                                        "HoloMotion (official release)", assets=("holomotion/policy.onnx",))
                   `assets` lists files under the asset directory without which the tracker cannot load (used by
                   `retone-deploy list` only).  A ReTone adapter for it is assets/retone/<tracker name>/.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass

from retone_deploy.paths import ASSETS, ROOT


@dataclass(frozen=True)
class RobotEntry:
    name: str
    spec: str                     # "module:ATTRIBUTE" of the RobotSpec; the module is the robot's package
    label: str
    motions: str = "motions.json"  # motion registry of this robot, in experiments/

    @property
    def package(self) -> str:
        return self.spec.split(":")[0]


@dataclass(frozen=True)
class TrackerEntry:
    name: str
    robot: str                    # key of ROBOTS
    factory: str                  # "module:Class" of the Tracker subclass
    label: str
    assets: tuple = ()            # files under the asset directory the tracker needs


ROBOTS: dict[str, RobotEntry] = {}
TRACKERS: dict[str, TrackerEntry] = {}


def register_robot(name: str, spec: str, label: str, motions: str = "motions.json") -> None:
    ROBOTS[name] = RobotEntry(name, spec, label, motions)


def register_tracker(name: str, robot: str, factory: str, label: str, assets: tuple = ()) -> None:
    if robot not in ROBOTS:
        raise KeyError(f"tracker {name!r}: unknown robot {robot!r}; register the robot first")
    TRACKERS[name] = TrackerEntry(name, robot, factory, label, tuple(assets))


def _load(path: str):
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)


def tracker_entry(name: str) -> TrackerEntry:
    if name not in TRACKERS:
        raise KeyError(f"unknown tracker {name!r}; choose from {sorted(TRACKERS)}")
    return TRACKERS[name]


def robot_entry(name: str) -> RobotEntry:
    if name not in ROBOTS:
        raise KeyError(f"unknown robot {name!r}; choose from {sorted(ROBOTS)}")
    return ROBOTS[name]


def robot_spec(name: str):
    """The RobotSpec of a registered robot."""
    return _load(robot_entry(name).spec)


def motion_registry(robot: str):
    """Path of the robot's motion registry (experiments/<file>)."""
    return ROOT / "experiments" / robot_entry(robot).motions


def make_tracker(name: str, **options):
    """Load a tracker (models and all).  options go to its constructor (device=..., root_mode=...)."""
    from retone_deploy.paths import use_runtime
    entry = tracker_entry(name)
    use_runtime(entry.robot)            # the robot's build of the onboard estimator / ReTone run-time (paths.py)
    return _load(entry.factory)(**options)


def make_backend(robot: str, kind: str, tracker, **options):
    """The robot's own back-end of the given kind ("real")."""
    return importlib.import_module(robot_entry(robot).package).make_backend(kind, tracker, **options)


def robot_tool(robot: str, tool: str):
    """main(argv) of a robot's `check` or `fake` module."""
    try:
        module = importlib.import_module(f"{robot_entry(robot).package}.{tool}")
    except ModuleNotFoundError as exc:
        if exc.name != f"{robot_entry(robot).package}.{tool}":
            raise
        raise KeyError(f"robot {robot!r} has no {tool!r} tool") from None
    return module.main


def availability(name: str) -> dict:
    """Can this tracker run here?  {"assets": bool, "missing": [files], "retone": bool (adapter and run-time
    installed), "retone_problem": why not (or None)}."""
    from retone_deploy.impedance import retone_problem
    entry = tracker_entry(name)
    missing = [f for f in entry.assets if not (ASSETS / f).exists()]
    problem = retone_problem(name, entry.robot)
    return {"assets": not missing, "missing": missing, "retone": problem is None, "retone_problem": problem}


register_robot("g1", "retone_deploy.robots.g1:G1", "Unitree G1 (29 DoF)", motions="motions.json")
register_robot("x2", "retone_deploy.robots.x2:X2", "AgiBot X2 Ultra (31 DoF)", motions="motions_x2.json")

register_tracker("sonic", "g1", "retone_deploy.trackers.sonic:SonicTracker", "SONIC (official release, vendor PD)",
                 assets=("sonic/model_encoder.onnx", "sonic/model_decoder.onnx", "sonic/scene/scene_29dof_mujoco.xml"))
register_tracker("scalebfm", "g1", "retone_deploy.trackers.scalebfm:ScaleBFMTracker",
                 "ScaleBFM-M (official release, original PD)",
                 assets=("scalebfm/model_22200.pt", "scalebfm/humanoid_transformer.py", "scalebfm/g1_29dof/g1_29dof.xml"))
register_tracker("supermimic", "g1", "retone_deploy.trackers.supermimic:SuperMimicTracker",
                 "SuperMimic* (CuboiLeo reproduction, original PD; not author weights)",
                 assets=("supermimic/policy.pt", "supermimic/g1_scene.xml", "supermimic/config.json"))
register_tracker("holomotion", "g1", "retone_deploy.trackers.holomotion:HoloMotionTracker",
                 "HoloMotion v1.4.1 (official release model_16200, ONNX metadata PD)",
                 assets=("holomotion/model_16200.onnx", "holomotion/scene/scene_29dof.xml"))
register_tracker("hgpt", "g1", "retone_deploy.trackers.hgpt:HgptTracker",
                 "HumanoidGPT (official release pns_wo_priv216_trans, original PD)",
                 assets=("hgpt/pns_wo_priv216_trans.onnx", "hgpt/scene/scene_mjx_track.xml"))
register_tracker("morphmimic_x2", "x2", "retone_deploy.trackers.morphmimic_x2:MorphMimicX2Tracker",
                 "MorphMimic (released unified policy, AgiBot RL PD) on the X2 Ultra",
                 assets=("x2/morphmimic/policy_motion.onnx", "x2/morphmimic/x2.json",
                         "x2/ultra/morphmimic_x2.xml", "x2/ultra_n/x2_ultra_n.xml"))
