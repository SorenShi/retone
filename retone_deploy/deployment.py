"""The `Deployment` facade: one object = one tracker on one back-end; run() = one trial.

    from retone_deploy import Deployment

    outcome = Deployment(tracker="sonic", retone=True, backend="sim").run(motion="M01")

    robot = Deployment(tracker="sonic", retone=True, backend="real", iface="en8")     # the real G1
    robot.run(motion="M01")                                  # walks the operator through the phases (runner.py)
    robot.run(motion="M02", retone=False)                    # the same tracker with its official gains

    x2 = Deployment(tracker="morphmimic_x2", backend="real", robot_options={"imu_rotation": "identity"})   # the X2
    x2.run(motion="X04")

Switching the model is one argument (`tracker`, a name of retone_deploy.catalog.TRACKERS; the robot follows from
it), ReTone on / off is one argument (`retone`).  The tracker's models stay loaded between runs, and so does the
connection to a real robot.  run() returns the outcome dictionary that is also stored in the trial log.

A Deployment does not ask "are you sure?" before commanding a real robot; the command line does (cli.py).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from retone_deploy import catalog
from retone_deploy.paths import LOGS, SIM_LOGS

BACKENDS = ("sim", "real")
_keyboard = None
_real_backends: dict = {}           # one connection per (robot, interface, domain) and process: DDS allows no more


def close_backends() -> None:
    """Stop every robot connection of this process (sends the stop command; at exit, after a signal)."""
    from retone_deploy.interrupts import deferred
    with deferred():
        for robot in list(_real_backends.values()):
            try:
                robot.stop(damping=True)
            except BaseException:
                pass
            close = getattr(robot, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException:
                    pass
        _real_backends.clear()


def keyboard():
    """The one keyboard reader of this process (every prompt goes through it)."""
    global _keyboard
    from retone_deploy.runner import Operator
    if _keyboard is None:
        _keyboard = Operator(interactive=True)
    return _keyboard


def trial_name(tracker: str, mode: str, cond: str, motion: str, rep: int = 1, trial_id: str = "") -> str:
    """{id__}{tracker}__{original|retone}__{cond}__{motion}__r{rep}__{HHMMSS}"""
    def safe(text: str) -> str:
        return text.replace(":", "-").replace("+", "_").replace("@", "at")
    head = f"{safe(trial_id).replace('/', '_')}__" if trial_id else ""
    return f"{head}{tracker}__{mode}__{safe(cond)}__{motion.split('/')[-1].split(':')[0]}__r{rep}__{time.strftime('%H%M%S')}"


def summary_line(outcome: dict) -> str:
    flag = "SUCCESS" if outcome["success"] else "FAIL"
    end_note = f"  end_stand={outcome['end_stand_reason']}" if outcome.get("end_stand_reason") else ""
    return (f"{flag}  status={outcome['status']} reason={outcome['reason'] or '-'}  window {outcome['completion'] * 100:.0f}%  "
            f"compute mean/p99/max {outcome['compute_ms_mean']:.1f}/{outcome['compute_ms_p99']:.1f}/"
            f"{outcome['compute_ms_max']:.1f} ms  overruns {outcome['overruns']}  clips {outcome['command_clips']}"
            f"  lost samples {outcome.get('lost_samples', 0)}  missed frames {outcome.get('missed_frames', 0)}{end_note}")


class Deployment:
    def __init__(self, tracker: str, retone: bool | str = False, backend: str = "sim", *,
                 mode: str | None = None,
                 # the real robot, or a fake robot speaking its wire protocol
                 fake: bool | None = None, iface: str | None = None, domain: int = 0, release_mode: bool = True,
                 republish_hz: float = 100.0, torque_scale=None, robot_options: dict | None = None,
                 unattended: bool = False, manual_handover: bool = False, handover_load: float = 0.35,
                 # the simulated robot
                 noise: str = "D1", seed: int = 0, loop_delay_ms: float = 0.0, loop_jitter_ms: float = 0.0,
                 loose_joints=(), viewer: bool = False, realtime: bool = False, sat_500hz: bool = False,
                 # tracker and adapter
                 device: str = "cpu", tracker_options: dict | None = None, kappa_max: float = 3.0, ff_scale: float = 1.0,
                 command_latency_ms: float | None = None, emulate_torque_limit: bool = False,
                 # protocol
                 stand_s: float = 3.0, blend_s: float = 1.5, return_blend_s: float = 1.5, limits=None,
                 log_root: str | Path | None = None,
                 withdraw_tilt_deg: float | None = None, withdraw_z_m: float | None = None,
                 withdraw_leg_err_rad: float | None = None, quiet: bool = False):
        """
        tracker             name in catalog.TRACKERS (decides the robot)
        retone              default for run(): ReTone underneath (True) or the tracker's official gains (False)
        backend             "sim" = MuJoCo in lock-step, "real" = the robot

        fake                talk to a fake robot (a simulation speaking the robot's wire protocol, `retone-deploy
                            fake-robot`) instead of the robot.  None: G1 -> DDS domain != 0; other robots -> False
        iface, domain       G1: network interface to the robot; DDS domain (0 = the robot, anything else = a fake robot)
        release_mode        G1: ask the robot to release its built-in motion mode (False: only verify debug mode)
        republish_hz        G1: how often the newest command is re-sent between control steps
        torque_scale        per-joint scale on the drive-torque telemetry (array, or JSON file of tools/calibrate_torque)
        robot_options       further arguments of the robot's back-end, e.g. X2: {"imu_rotation": "rx180"}
                            (retone_deploy/robots/<robot>/ make_backend)
        unattended          no operator prompts; refused on the real robot (rehearsals against a fake robot only)
        manual_handover     the policy takes over from the PD stand only on GO / Enter (some trackers always do:
                            Tracker.auto_handover)
        handover_load       fraction of the weight on the legs at which the policy takes over by itself

        noise, seed         simulated sensor errors ("none" | "D1" | "D2") and their seed
        loop_delay_ms, loop_jitter_ms   simulated time between a sensor packet and its command reaching the drives
        loose_joints        simulated drives with free play: "joint:k:c:backlash" strings (robots/sim.py)
        viewer, realtime    MuJoCo viewer; pace the simulation to the wall clock

        device              torch device of the tracker
        tracker_options     further constructor arguments of the tracker, e.g. {"root_mode": "odom"} for ScaleBFM
        kappa_max, ff_scale operator caps on ReTone: stiffness multiplier <= kappa_max, feed-forward x ff_scale
        command_latency_ms  None = the tracker's official command timing (Tracker.command_latency_s); a number
                            overrides it (0 = commands leave as soon as they are computed)

        stand_s, blend_s    hold of the first frame before the scored window; move from the stand pose to it
        return_blend_s      smooth return from the last frame back to the stand pose after the trial (0 = hold last frame)
        limits              safety.SafetyLimits (None = defaults)
        log_root            where trial logs go; default logs/<date> for the real robot, logs_sim/sim/<date> for
                            simulation, logs_sim/fake_robot/<date> for a fake robot
        quiet               do not print the phase messages (simulation / unattended)
        """
        if backend not in BACKENDS:
            raise ValueError(f"unknown back-end {backend!r}; choose from {BACKENDS}")
        from retone_deploy.impedance import normalize_mode
        self.entry = catalog.tracker_entry(tracker)
        self.mode = normalize_mode(retone, mode)
        self.tracker_name, self.retone, self.backend = tracker, (self.mode == "retone"), backend
        self.iface, self.domain = iface, int(domain)
        if self.entry.robot != "g1" and (iface is not None or self.domain != 0):
            raise ValueError("--iface / --domain are G1 options; the X2's ROS 2 graph is set by ROS_DOMAIN_ID and the "
                             "robot's DDS profile in the environment (docs/X2.md)")
        if self.entry.robot == "g1":                  # the G1's fake robot is told apart by its DDS domain
            if fake is None:
                fake = self.domain != 0
            elif bool(fake) != (self.domain != 0):
                raise ValueError("a fake G1 runs on a DDS domain other than 0 and the real one on domain 0: "
                                 "pass --domain 1 for the fake robot")
        self.fake = bool(fake)
        self.robot_options = dict(robot_options or {})
        self.is_real_robot = backend == "real" and not self.fake
        if unattended and self.is_real_robot:
            raise ValueError("unattended runs are only allowed against a fake robot")
        if self.mode != "original":
            from retone_deploy.impedance import retone_problem
            problem = retone_problem(tracker, self.entry.robot)
            if problem is not None:
                raise ValueError(problem)
        self.release_mode, self.republish_hz = bool(release_mode), float(republish_hz)
        if isinstance(torque_scale, (str, Path)):
            torque_scale = json.loads(Path(torque_scale).read_text())["scale"]
        self.torque_scale = None if torque_scale is None else np.asarray(torque_scale, dtype=np.float64)
        self.unattended, self.manual_handover, self.handover_load = bool(unattended), bool(manual_handover), float(handover_load)
        self.noise, self.seed = noise, int(seed)
        self.loop_delay_ms, self.loop_jitter_ms = float(loop_delay_ms), float(loop_jitter_ms)
        self.loose_joints, self.viewer, self.realtime = tuple(loose_joints), bool(viewer), bool(realtime)
        self.sat_500hz = bool(sat_500hz)
        self.device, self.tracker_options = device, dict(tracker_options or {})
        self.kappa_max, self.ff_scale = float(kappa_max), float(ff_scale)
        self.command_latency_ms = None if command_latency_ms is None else float(command_latency_ms)
        self.emulate_torque_limit = bool(emulate_torque_limit)
        self.stand_s, self.blend_s = float(stand_s), float(blend_s)
        self.return_blend_s = float(return_blend_s)
        if self.return_blend_s < 0.0:
            raise ValueError(f"return_blend_s must be >= 0, got {self.return_blend_s}")
        self.limits = limits
        self.log_root = None if log_root is None else Path(log_root)
        self.withdraw_tilt_deg = withdraw_tilt_deg
        self.withdraw_z_m = withdraw_z_m
        self.withdraw_leg_err_rad = withdraw_leg_err_rad
        self.quiet = bool(quiet)
        self._tracker = None
        self._stand_height = None
        self.last_log = None                # TrialLog of the last run (its .dir / .name locate the files)

    # ------------------------------------------------------------------ parts
    @property
    def tracker(self):
        """The tracker object (loaded on first use, kept for the life of the Deployment)."""
        if self._tracker is None:
            self._tracker = catalog.make_tracker(self.tracker_name, device=self.device, **self.tracker_options)
        return self._tracker

    @property
    def stand_height(self) -> float:
        if self._stand_height is None:
            from retone_deploy.reference import stand_height_of
            t = self.tracker
            self._stand_height = stand_height_of(t.nominal.mujoco, t.nominal.model, t.default_q, t.robot.joints, t.robot.feet)
        return self._stand_height

    def default_log_dir(self) -> Path:
        """logs/ holds real-robot trials only; simulated runs and fake-robot rehearsals go to logs_sim/."""
        if self.log_root is not None:
            return self.log_root
        if self.is_real_robot:
            return LOGS / time.strftime("%Y%m%d")
        return SIM_LOGS / ("sim" if self.backend == "sim" else "fake_robot") / time.strftime("%Y%m%d")

    def _robot(self, shift, realtime: bool = False):
        if self.backend == "sim":
            from retone_deploy.robots.sim import SimRobot
            return SimRobot(self.tracker, noise=self.noise, seed=self.seed, loads=shift.plant_loads(),
                            scheduled_loads=shift.scheduled_loads,
                            stand_height=self.stand_height, floor_tc_ms=shift.floor_tc_ms, viewer=self.viewer,
                            loop_delay_ms=self.loop_delay_ms, loop_jitter_ms=self.loop_jitter_ms,
                            realtime=self.realtime or realtime, loose_joints=self.loose_joints,
                            sat_500hz=self.sat_500hz)
        key = (self.entry.robot, self.fake, self.iface, self.domain)
        if key not in _real_backends:
            _real_backends[key] = catalog.make_backend(
                self.entry.robot, "real", self.tracker, fake=self.fake, iface=self.iface, domain=self.domain,
                release_mode=self.release_mode, torque_scale=self.torque_scale, republish_hz=self.republish_hz,
                control_dt=self.tracker.control_dt, **self.robot_options)
        return _real_backends[key]

    @property
    def auto_handover(self) -> bool:
        """May the policy take over from the PD stand by itself (attended runs)?"""
        return not self.manual_handover and bool(getattr(self.tracker, "auto_handover", True))

    def _options(self):
        from retone_deploy.runner import Operator, RunOptions
        latency = None if self.command_latency_ms is None else self.command_latency_ms / 1000.0
        wd = dict(withdraw_tilt_deg=self.withdraw_tilt_deg, withdraw_z_m=self.withdraw_z_m,
                  withdraw_leg_err_rad=self.withdraw_leg_err_rad)
        if self.backend == "sim":
            return RunOptions(auto_go=True, policy_stand_s=1.0, print_every=0, command_latency_s=latency, **wd), \
                Operator(interactive=False, quiet=self.quiet)
        if self.unattended:
            return RunOptions(auto_go=True, settle_s=2.0, policy_stand_s=5.0, end_hold_s=1.0, calibrate_accel=True,
                              auto_go_load=self.handover_load, command_latency_s=latency, **wd), \
                Operator(interactive=False, quiet=self.quiet)
        return RunOptions(auto_go=False, settle_s=2.0, policy_stand_s=3.0, end_hold_s=1.0,
                          auto_handover=self.auto_handover, auto_go_load=self.handover_load,
                          command_latency_s=latency, **wd), keyboard()

    # ------------------------------------------------------------------ one trial
    def run(self, motion: str, cond: str = "nominal", *, retone: bool | str | None = None, mode: str | None = None,
            rep: int = 1, trial_id: str = "", frames: int = 0, log_dir: str | Path | None = None, save: bool = True,
            meta: dict | None = None) -> dict:
        """One trial.

        motion     key of the robot's motion registry (experiments/motions.json for the G1, motions_x2.json for
                   the X2), or a path to a motion file ("file.npz[:start[:frames]]")
        cond       simulated hardware shift, see shift.make_condition ("nominal", "weak:legs:0.4", "lat:20", ...);
                   simulation and fake robots only: refused on the real robot
        retone     override the Deployment's default for this trial (bool or 'original' | 'retone')
        mode       explicit impedance mode ('original' | 'retone'), overrides `retone`
        rep, trial_id   repetition number and an optional id; both only name the log
        frames     length of the scored window in frames (default: the registry value, else 600)
        log_dir    directory for this trial's log (default: default_log_dir())
        save       False: write nothing; the log stays in memory (self.last_log.rows / .meta)
        meta       extra entries for the log's JSON
        """
        from retone_deploy.impedance import Impedance, normalize_mode
        from retone_deploy.logger import TrialLog
        from retone_deploy.reference import Timeline, build_trial_reference, load_window, motion_entry
        from retone_deploy.runner import TrialRunner
        from retone_deploy.safety import Safety, SafetyLimits
        from retone_deploy.shift import ShiftInjector, make_condition

        eff_mode = normalize_mode(self.mode if retone is None else retone, mode)
        if self.is_real_robot and cond != "nominal":
            raise ValueError(f"cond {cond!r}: hardware shifts are a simulation feature; nothing is injected on the "
                             "real robot (run it with cond=\"nominal\")")
        tracker = self.tracker
        spec = tracker.robot
        shift = make_condition(cond, spec)
        if self.emulate_torque_limit:
            shift.emulate_torque_limit = True
        entry = motion_entry(motion, catalog.motion_registry(spec.name))
        n_frames = frames or entry.get("n_frames")          # None: a motion file is used to its end
        window = load_window(entry["path"], spec.nj, int(entry.get("start_frame", 0)), n_frames)
        timeline = Timeline(lead=int(round(self.blend_s * 50)), stand=int(round(self.stand_s * 50)),
                            window=len(window), return_blend=int(round(self.return_blend_s * 50)))
        reference = build_trial_reference(window, tracker.default_q, self.stand_height, timeline, motion=entry["key"],
                                          start_frame=int(entry.get("start_frame", 0)))
        impedance = Impedance(tracker, mode=eff_mode, kappa_max=self.kappa_max, ff_scale=self.ff_scale)
        limits = self.limits or SafetyLimits()
        robot = self._robot(shift)
        options, operator = self._options()
        name = trial_name(self.tracker_name, impedance.name, cond, motion, rep, trial_id)
        log = TrialLog((Path(log_dir) if log_dir is not None else self.default_log_dir()) if save else None, name)
        log.meta.update(trial=name, tracker=tracker.describe(), arm=impedance.info, shift=shift.to_dict(), motion=entry,
                        timeline=vars(timeline), robot=spec.name, backend=self.backend, real_robot=bool(robot.real),
                        seed=self.seed, noise=(self.noise if self.backend == "sim" else "hardware"),
                        safety=limits.to_dict(), tracker_options=self.tracker_options, stand_height=self.stand_height,
                        argv=sys.argv, payload_kg=shift.payload_kg, strapped=shift.operator_loads())
        log.meta.update(meta or {})
        self.last_log = log
        return TrialRunner(robot, tracker, impedance,
                           ShiftInjector(shift, emulate_torque_limit=self.emulate_torque_limit),
                           reference, Safety(tracker, limits), log, options, operator).run()

    def label(self, outcome: dict) -> None:
        """Real robot: ask the operator for a verdict on the trial just run and store it next to the automatic one."""
        print("   label this trial: [Enter]=agree  f=fell/caught by hoist  a=operator assisted  i=invalid (redo)  + optional note")
        text = keyboard().ask("   > ").strip()
        label = {"": "auto", "f": "fall", "a": "assisted", "i": "invalid"}.get(text[:1].lower() if text else "", "note")
        outcome["operator_label"] = label
        outcome["operator_note"] = text[1:].strip() if label != "note" else text
        if label in ("fall", "assisted"):
            outcome["success"] = False
        self.last_log.save(outcome)
