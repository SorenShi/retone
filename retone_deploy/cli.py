"""Command line (`retone-deploy ...` = `python -m retone_deploy ...`).

  retone-deploy list                                          robots, trackers, which have assets / a ReTone adapter
  retone-deploy run --tracker sonic --motion M01              simulation, the tracker's official gains
  retone-deploy run --tracker sonic --motion M01 --retone     simulation, ReTone underneath
  retone-deploy run --tracker sonic --motion M01 --retone --cond weak:legs:0.5      simulation, weakened leg motors
  retone-deploy run --tracker sonic --motion M01 --retone --real --iface en8        the Unitree G1 (docs/G1.md)
  retone-deploy run --tracker morphmimic_x2 --motion X04 --retone --real            the AgiBot X2 (docs/X2.md)
  retone-deploy run --tracker morphmimic_x2 --motion X04 --real --fake              a fake X2 (rehearsal)
  retone-deploy check --robot g1 --iface en8                  read-only link check (never commands)
  retone-deploy fake-robot --robot g1 [--state-hz 1042]       a simulated robot speaking the real wire protocol
  retone-deploy guard | jog | mode --robot x2 ...             X2: stop process, one-joint test, take / hand back control

The robot is implied by the tracker.  Back-ends: `sim` (default) = MuJoCo plant in lock-step, `real` (`--real`) =
the robot (with `--fake`: a fake robot speaking its wire protocol).  With `--real --sim-first` the trial is first
run in MuJoCo (same code, same settings, with a viewer), its result is shown, and only then are you asked whether
to run it on the robot.
`--cond` (a simulated hardware shift: weak motors, latency, payload, ...) is a simulation feature; on the real
robot nothing is injected and the option is refused.
`check`, `fake-robot`, `guard`, `jog` and `mode` hand everything after `--robot <name>` to the robot's own tool
(`retone-deploy check --robot x2 --help` shows its options).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from retone_deploy import catalog

ROBOT_TOOLS = {"check": "check", "fake-robot": "fake", "guard": "guard", "jog": "jog", "mode": "mode"}  # -> module


def key_value(text: str) -> tuple:
    """KEY=VALUE; VALUE is read as JSON when it parses (numbers, true / false, lists), else kept as text."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def add_run_options(p) -> None:
    g = p.add_argument_group("back-end")
    g.add_argument("--backend", choices=("sim", "real"), default="sim")
    g.add_argument("--real", action="store_const", const="real", dest="backend", help="short for --backend real")
    g.add_argument("--fake", action="store_true",
                   help="with --real: a fake robot (`retone-deploy fake-robot --robot ...`) instead of the robot")
    g = p.add_argument_group("the robot (--real)")
    g.add_argument("--iface", default=None, help="G1: network interface connected to the robot (e.g. en8)")
    g.add_argument("--domain", type=int, default=None,
                   help="G1: DDS domain, 0 = the robot (default), anything else = a fake robot (--fake: 1)")
    g.add_argument("--no-release-mode", action="store_true",
                   help="G1: the robot was put in debug mode by hand (L2+R2): verify that no built-in mode is active "
                        "instead of asking the robot to release it")
    g.add_argument("--imu-rotation", default=None,
                   help="X2: orientation of the pelvis IMU data in the pelvis frame, as found by `retone-deploy check "
                        "--robot x2 --tilt` (identity, rx180, ...)")
    g.add_argument("--robot-option", action="append", type=key_value, default=[], metavar="KEY=VALUE",
                   help="further argument of the robot's back-end (repeatable), e.g. python=/usr/bin/python3")
    g.add_argument("--manual-handover", action="store_true",
                   help="the policy takes over from the PD stand only on Start / Enter (default: also by itself when "
                        "the legs carry --handover-load of the weight)")
    g.add_argument("--handover-load", type=float, default=0.35,
                   help="fraction of the weight on the legs at which the policy takes over from the PD stand")
    g.add_argument("--republish-hz", type=float, default=100.0,
                   help="G1: how often the newest command is re-sent between control steps (official SONIC: 500)")
    g.add_argument("--torque-scale", default=None, help="JSON from tools/calibrate_torque.py")
    g.add_argument("--yes", action="store_true", help="do not ask for the typed 'go' before the robot is commanded")
    g.add_argument("--unattended", action="store_true",
                   help="no operator prompts; refused on the real robot (rehearsals against a fake robot only)")
    g.add_argument("--sim-first", nargs="?", const="view", default=None, choices=("view", "headless"),
                   help="simulate the trial in MuJoCo before running it on the robot "
                        "(view = with the viewer in real time, headless = result only, about 7 s)")
    g.add_argument("--sim-hands-kg", type=float, default=0.0,
                   help="--sim-first: mass added at each wrist in the simulation (0.7 if the robot wears Dex3 hands)")
    g.add_argument("--sim-loop-delay-ms", type=float, default=8.0, help="--sim-first: emulated loop delay")
    g.add_argument("--sim-loop-jitter-ms", type=float, default=3.0)
    g = p.add_argument_group("the simulated robot (--backend sim)")
    g.add_argument("--noise", default="D1", choices=("none", "D1", "D2"), help="simulated sensor errors")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--loop-delay-ms", type=float, default=0.0,
                   help="time between a sensor packet and the command computed from it reaching the drivers")
    g.add_argument("--loop-jitter-ms", type=float, default=0.0, help="uniform +- jitter on the loop delay")
    g.add_argument("--viewer", action="store_true", help="MuJoCo viewer (macOS: run with mjpython)")
    g.add_argument("--realtime", action="store_true", help="pace the simulation to wall-clock time")
    g = p.add_argument_group("tracker, ReTone, protocol")
    g.add_argument("--model", default=None,
                   help="the tracker's weights instead of the released ones, e.g. a newly trained MorphMimic checkpoint "
                        "folder (policy.onnx + x2.json); trackers that accept it say so in their module docstring")
    g.add_argument("--tracker-option", action="append", type=key_value, default=[], metavar="KEY=VALUE",
                   help="further constructor argument of the tracker (repeatable), e.g. model_xml=ultra_n (X2), "
                        "root_mode=official (HGPT), threads=2")
    g.add_argument("--device", default="cpu")
    g.add_argument("--scalebfm-root", choices=("ref", "odom"), default="ref",
                   help="ScaleBFM root position: 'ref' = official reference forcing, 'odom' = onboard odometry")
    g.add_argument("--command-latency-ms", type=float, default=None,
                   help="override the tracker's official command timing: a command reaches the drives no earlier than "
                        "this after the sensor sample it answers (default: the tracker's own value; ScaleBFM 20, others 0)")
    g.add_argument("--kappa-max", type=float, default=3.0, help="operator cap on ReTone's stiffness multiplier")
    g.add_argument("--ff-scale", type=float, default=1.0, help="scale on ReTone's feed-forward torque")
    g.add_argument("--stand-s", type=float, default=3.0, help="hold of the first frame before the scored window")
    g.add_argument("--blend-s", type=float, default=1.5, help="move from the stand pose to the first frame")
    g.add_argument("--return-blend-s", type=float, default=1.5,
                   help="smooth return from the last frame back to the stand pose after the trial (0 = hold last frame)")
    g.add_argument("--frames", type=int, default=0, help="window length in frames (default: registry value or 600)")
    g.add_argument("--rot-fall", type=float, default=1.0)
    g.add_argument("--tilt-fall", type=float, default=0.8)
    g.add_argument("--z-fall", type=float, default=0.25)
    g.add_argument("--out", default=None, help="log directory")


def tracker_options(a, tracker: str) -> dict:
    options = dict(a.tracker_option)
    if a.model is not None:
        options["model"] = a.model
    if tracker == "scalebfm":
        options.setdefault("root_mode", a.scalebfm_root)
    return options


def shared_flags(a) -> list:
    """The flags of a hardware run that apply unchanged to its `--sim-first` simulation."""
    flags = ["--scalebfm-root", a.scalebfm_root, "--stand-s", str(a.stand_s), "--blend-s", str(a.blend_s),
             "--return-blend-s", str(a.return_blend_s),
             "--frames", str(a.frames), "--kappa-max", str(a.kappa_max), "--ff-scale", str(a.ff_scale),
             "--rot-fall", str(a.rot_fall), "--tilt-fall", str(a.tilt_fall), "--z-fall", str(a.z_fall),
             "--device", a.device]
    if a.command_latency_ms is not None:
        flags += ["--command-latency-ms", str(a.command_latency_ms)]
    if a.model is not None:
        flags += ["--model", a.model]
    for key, value in a.tracker_option:
        flags += ["--tracker-option", f"{key}={json.dumps(value)}"]
    return flags


def robot_options(a) -> dict:
    options = dict(a.robot_option)
    if a.imu_rotation is not None:
        options["imu_rotation"] = a.imu_rotation
    return options


def domain_of(a, tracker: str) -> int:
    """G1: the DDS domain (--fake without --domain: 1).  Other robots: 0 (their graph is set by the environment)."""
    if a.domain is not None:
        return a.domain
    return 1 if (a.fake and catalog.tracker_entry(tracker).robot == "g1") else 0


def make_deployment(a, tracker: str, retone: bool | str = False, log_root: Path | None = None):
    from retone_deploy.deployment import Deployment
    from retone_deploy.safety import SafetyLimits
    try:
        return Deployment(
            tracker, retone, a.backend, fake=True if a.fake else None, iface=a.iface, domain=domain_of(a, tracker),
            release_mode=not a.no_release_mode, republish_hz=a.republish_hz, torque_scale=a.torque_scale,
            robot_options=robot_options(a), unattended=a.unattended,
            manual_handover=a.manual_handover, handover_load=a.handover_load, noise=a.noise, seed=a.seed,
            loop_delay_ms=a.loop_delay_ms, loop_jitter_ms=a.loop_jitter_ms,
            viewer=a.viewer, realtime=a.realtime, device=a.device,
            tracker_options=tracker_options(a, tracker),
            kappa_max=a.kappa_max, ff_scale=a.ff_scale, command_latency_ms=a.command_latency_ms,
            stand_s=a.stand_s, blend_s=a.blend_s, return_blend_s=a.return_blend_s,
            limits=SafetyLimits(rot_fall=a.rot_fall, tilt_fall=a.tilt_fall, z_fall=a.z_fall),
            log_root=log_root)
    except (ValueError, KeyError) as exc:
        raise SystemExit(str(exc.args[0] if exc.args else exc)) from None


def preview_of(a):
    """The `--sim-first` simulation as a function of (tracker, mode, cond, motion, rep); None when not asked for."""
    if a.backend != "real" or not a.sim_first:
        return None
    from retone_deploy.sim_first import sim_preview
    return lambda tracker, mode, cond, motion, rep: sim_preview(
        a.sim_first, tracker, mode, cond, motion, rep, "", shared_flags(a), hands_kg=a.sim_hands_kg,
        loop_delay_ms=a.sim_loop_delay_ms, loop_jitter_ms=a.sim_loop_jitter_ms)


def cmd_list(a) -> int:
    print("robots")
    for name, r in catalog.ROBOTS.items():
        tools = [cmd for cmd, module in ROBOT_TOOLS.items() if importlib.util.find_spec(f"{r.package}.{module}")]
        print(f"  {name:12s} {r.label:28s} motions: experiments/{r.motions:18s} tools: {', '.join(tools) or '-'}")
    print("trackers")
    for name, t in catalog.TRACKERS.items():
        av = catalog.availability(name)
        assets = "assets ok" if av["assets"] else f"ASSETS MISSING ({', '.join(av['missing'])})"
        print(f"  {name:14s} robot {t.robot:4s} {assets:12s} ReTone {'yes' if av['retone'] else 'no ':3s}  {t.label}")
    if a.verbose:
        for name in catalog.TRACKERS:
            problem = catalog.availability(name)["retone_problem"]
            if problem:
                print(f"\n  {name}: no ReTone: {problem}")
    return 0


def cmd_run(a) -> int:
    from retone_deploy.deployment import keyboard, summary_line
    mode = "retone" if a.retone else "original"
    hardware = a.backend == "real" and not a.unattended
    dep = make_deployment(a, a.tracker, mode, Path(a.out) if a.out else None)
    if dep.is_real_robot and a.cond != "nominal":
        raise SystemExit(f"--cond {a.cond}: hardware shifts are a simulation feature (also available on a fake robot, "
                         "--real --fake); nothing is injected on the real robot.  Drop --cond to run on the robot.")
    preview = preview_of(a)
    predicted = preview(a.tracker, mode, a.cond, a.motion, a.rep) if preview else None
    if hardware and not a.yes:
        print(f"About to run on the REAL ROBOT: {a.tracker} / {mode} / {a.motion}. "
              f"Robot hung on the hoist, area clear, STOP within reach ({dep.tracker.robot.stop_button})?")
        if keyboard().ask("type 'go' to continue: ").strip().lower() != "go":
            return 1
    outcome = dep.run(a.motion, a.cond, mode=mode, rep=a.rep, frames=a.frames,
                      meta=({"sim_preview": predicted} if predicted is not None else None))
    print(summary_line(outcome))
    if interrupted():
        return 130
    if hardware:
        dep.label(outcome)
    print(f"log: {dep.last_log.dir / (dep.last_log.name + '.npz')}")
    return 0 if outcome["status"] in ("completed", "fell") else 2


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ROBOT_TOOLS:           # the robot's own tool parses the rest
        head = argparse.ArgumentParser(prog=f"retone-deploy {argv[0]}", add_help=False)
        head.add_argument("--robot", required=True, choices=sorted(catalog.ROBOTS))
        a, rest = head.parse_known_args(argv[1:])
        try:
            tool = catalog.robot_tool(a.robot, ROBOT_TOOLS[argv[0]])
        except KeyError as exc:
            raise SystemExit(str(exc.args[0])) from None
        return int(tool(rest))
    parser = argparse.ArgumentParser(prog="retone-deploy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="robots and trackers of this installation")
    ls.add_argument("-v", "--verbose", action="store_true", help="also say why ReTone is not available")
    ls.set_defaults(func=cmd_list)
    r = sub.add_parser("run", help="one trial")
    r.add_argument("--tracker", required=True, choices=sorted(catalog.TRACKERS))
    r.add_argument("--motion", required=True,
                   help="key of the robot's motion registry (G1: experiments/motions.json, X2: motions_x2.json) or "
                        "file.npz[:start[:frames]]")
    r.add_argument("--retone", action="store_true", help="ReTone underneath the tracker (default: its official gains)")
    r.add_argument("--cond", default="nominal",
                   help="simulation / fake robot only: a hardware shift to try ReTone against, e.g. weak:legs:0.5, "
                        "lat:20, payload:4 (shift.py; combine with +)")
    r.add_argument("--rep", type=int, default=1, help="repetition number (names the log)")
    add_run_options(r)
    r.set_defaults(func=cmd_run)
    for name in ROBOT_TOOLS:                      # listed in --help; dispatched above
        sub.add_parser(name, help="the robot's own tool; `retone-deploy %s --robot <robot> --help`" % name)
    a = parser.parse_args(argv)
    from retone_deploy.paths import keep_awake
    keep_awake()
    stop_on_signals()
    return int(a.func(a))


def stop_on_signals() -> None:
    """Ctrl-C, a `kill` (SIGTERM) or a closed terminal (SIGHUP) stops the robot, saves the log and ends the program
    (interrupts.py); at exit every robot connection of this process is stopped once more."""
    import atexit

    from retone_deploy import interrupts
    from retone_deploy.deployment import close_backends
    interrupts.install()
    atexit.register(close_backends)


def interrupted() -> bool:
    from retone_deploy import interrupts
    if interrupts.requested is None:
        return False
    print(f"interrupted ({interrupts.requested}): the robot was sent the stop command and the log was saved; exiting")
    return True


if __name__ == "__main__":
    raise SystemExit(main())
