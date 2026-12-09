#!/usr/bin/env python
"""Rehearsal of the AgiBot X2 back-end against the fake robot: everything that can be proven without the robot.
Nothing here can reach a real robot: it SETS ROS_LOCALHOST_ONLY=1 and a private ROS_DOMAIN_ID (--domain, default 77)
for itself and everything it starts, whatever the calling shell has exported (the operator's shell will have the
robot's domain), and the back-end is opened with real=False, which requires the fake robot's marker topic.

    source /opt/ros/humble/setup.bash; source ros2_ws/install/local_setup.bash        (scripts/setup_x2_ros2.sh)
    python scripts/rehearse_x2.py                 # everything, about 12 minutes
    python scripts/rehearse_x2.py --only A,C      # some parts
    python scripts/rehearse_x2.py --out /tmp/x2   # keep logs and the JSON summary there

Parts (each starts its own fake robot and, where the back-end runs, its own guard):
  A  check.py: passes on the healthy fake robot; names the fault for a missing topic, a stopped IMU, a wrong
     array length, swapped joint names, a joint group in a protective state, a position outside its range, a
     foreign publisher on a command topic, the native controller running (then mode.py takes control and the
     check passes), an upside-down IMU frame, and - with the tilt test - an IMU frame rotated about the
     vertical and a world-to-body quaternion.
  B  the back-end without any policy: start, 500 frames of holding the stand pose with PD through write(),
     stop.  Control period, samples per packet, control-side cost of read_frame() + write(), bridge CPU, and
     the command latency the fake robot measures (from the state sample a command answers to its arrival)
     for not_before_s = 0 / 0.02 and delay_s = 0.02.
  C  every safety layer, judged from the fake robot's log of what its motors received: control loop stalled, killed
     (SIGKILL) or hung up (SIGHUP to its process group, as when the terminal closes); bridge killed or sent SIGTERM
     while the loop writes; operator stops while the loop is stuck (PC gamepad, the robot's gamepad by number, by
     name and with an unknown mode, the guard's key); stop() with a delayed command pending; state streams stopping;
     a second commander appearing (bridge and guard must both stand down), and the bridge's next start() while it is
     still there (refused, nothing published); garbage on our own status topics; the guard quitting while it watches
     (the bridge must stop the trial); a STOP pressed during the start-up examination (refused); one GO press held for
     1 s and one shorter than a control period (exactly two GO edges, as the runner counts them); a second program of
     ours starting while one runs (the newcomer is refused, the running one is not disturbed); an idle native motion
     controller that still serves the gamepad's mode service (refused).
  D  jog.py for all 31 joints: the joint that moves in the simulation is the named one, with the commanded sign.
  E  B again while the control process burns about 8 ms of CPU per period (numpy + pure Python, like policy
     inference with its pre- and post-processing).
The fake robot puts 30 us of noise on its time stamps throughout, so B and E also show that the control periods do
not depend on exact stamps.

Exit code 0 when every part that ran passed.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = sys.executable
MOD = "retone_deploy.robots.x2."
MARKER_KP = 33.0              # stiffness of the command that must never arrive (part C, late command)


# =============================================================================================== clients
def burn(ms: float, state: dict) -> None:
    """About `ms` of CPU in the calling thread: half in numpy, half in the interpreter (which holds the lock)."""
    import numpy as np
    if "a" not in state:
        state["a"] = np.random.default_rng(0).standard_normal((160, 160))
    end = time.perf_counter() + ms * 1e-3
    half = time.perf_counter() + ms * 0.5e-3
    a = state["a"]
    while time.perf_counter() < half:
        a = np.tanh(a @ state["a"] * 0.01)
    x = 0.0
    while time.perf_counter() < end:
        for i in range(200):
            x += i * 1e-9
    state["x"] = x


def proc_cpu(pid: int) -> float:
    """CPU seconds (user + system) a process has used so far."""
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def client_loop(a) -> int:
    """The control loop of the rehearsal: holds the stand pose through the back-end; scenario switches for part C."""
    import numpy as np

    from retone_deploy.robots.base import Command, CommsError
    from retone_deploy.robots.x2 import hal
    from retone_deploy.robots.x2.ros2 import X2Ros2
    if a.die_on_hup:                                     # a control program that does not handle a hang-up at all
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
    robot = X2Ros2(real=False, watchdog_s=a.watchdog, imu_rotation=a.imu_rotation)
    out = {"ok": False}
    rows = []
    state = {}
    go_edges, prev_go = 0, False
    try:
        print(f"STARTING {time.monotonic():.6f}", flush=True)
        robot.start()
        print(f"BRIDGE_PID {robot._proc.pid}", flush=True)
        print(f"PGID {os.getpgid(0)} {os.getpgid(robot._proc.pid)}", flush=True)
        out["describe"] = robot.describe()
        q0 = None
        cpu0 = t_cpu0 = None
        for k in range(a.frames):
            c0 = time.thread_time()
            pkt = robot.read_frame()
            c1, w1 = time.thread_time(), time.monotonic()
            if q0 is None:
                q0 = pkt.q.copy()
            if a.load_ms > 0:
                burn(a.load_ms, state)
            ramp = min(1.0, k / 50.0)
            cmd = Command(q0 + ramp * (hal.STAND_Q - q0), hal.HOLD_KP * ramp, hal.HOLD_KD * min(1.0, 4.0 * ramp), np.zeros(hal.NJ))
            c2, w2 = time.thread_time(), time.perf_counter()
            robot.write(cmd, delay_s=a.delay, not_before_s=a.not_before)
            c3, w3 = time.thread_time(), time.perf_counter()
            rows.append((pkt.t, w1, pkt.n_samples, pkt.age_s, c1 - c0, c3 - c2, w3 - w2))
            if pkt.remote.go and not prev_go:             # counted the way runner.Operator counts them
                go_edges += 1
                print(f"GO_EDGE {time.monotonic():.6f} {go_edges}", flush=True)
            prev_go = pkt.remote.go
            if k == 60:                                   # steady state from here on
                cpu0, t_cpu0 = proc_cpu(robot._proc.pid), time.monotonic()
                print(f"WINDOW_START {time.monotonic():.6f}", flush=True)
            if pkt.remote.stop or robot.estop:
                print(f"ESTOP {time.monotonic():.6f} {robot.estop}", flush=True)
                out["estop"] = robot.estop
                break
            if a.stall_at and k == a.stall_at:
                print(f"STALL {time.monotonic():.6f}", flush=True)
                time.sleep(a.stall)
                print(f"STALL_END {time.monotonic():.6f}", flush=True)
            if a.late_at and k == a.late_at:
                marker = Command(pkt.q.copy(), np.full(hal.NJ, MARKER_KP), hal.HOLD_KD.copy(), np.zeros(hal.NJ))
                robot.write(marker, delay_s=0.3)          # still waiting in the bridge when stop() arrives
                robot.stop()
                print(f"STOPPED {time.monotonic():.6f}", flush=True)
                time.sleep(1.2)
                break
        if cpu0 is not None:
            span = time.monotonic() - t_cpu0
            out["bridge_cpu_percent"] = 100.0 * (proc_cpu(robot._proc.pid) - cpu0) / span
            print(f"WINDOW_END {time.monotonic():.6f}", flush=True)
        out["ok"] = True
        out["go_edges"] = go_edges
        if a.restart_after_estop and out.get("estop"):
            robot.stop()
            time.sleep(1.5)
            print(f"RESTART {time.monotonic():.6f}", flush=True)
            try:
                robot.start()
                print(f"RESTARTED {time.monotonic():.6f}", flush=True)
            except CommsError as exc:
                print(f"RESTART_REFUSED {time.monotonic():.6f}", flush=True)
                out["restart_error"] = str(exc)
            time.sleep(1.5)
    except CommsError as exc:
        print(f"COMMS_ERROR {time.monotonic():.6f} {str(exc).splitlines()[0]}", flush=True)
        out["comms_error"] = str(exc)
    finally:
        robot.stop()
        time.sleep(a.linger)
        out["events"] = list(robot.events)
        out["missed_frames"], out["lost_samples"], out["rx_gaps"] = robot.missed_frames, robot.lost_samples, robot.rx_gaps
        robot.close()
    r = np.asarray(rows[60:]) if len(rows) > 80 else None
    if r is not None:
        per_robot, per_wall = np.diff(r[:, 0]) * 1e3, np.diff(r[:, 1]) * 1e3
        pct = lambda x, p: float(np.percentile(x, p))    # noqa: E731
        out.update(period_robot_ms=[float(per_robot.mean()), pct(per_robot, 99), float(per_robot.max())],
                   period_wall_ms=[float(per_wall.mean()), pct(per_wall, 99), float(per_wall.max())],
                   samples=[float(r[:, 2].mean()), int(r[:, 2].min()), int(r[:, 2].max())],
                   age_ms=[float(r[:, 3].mean() * 1e3), pct(r[:, 3], 99) * 1e3],
                   read_cpu_us=[float(r[:, 4].mean() * 1e6), pct(r[:, 4], 99) * 1e6],
                   write_cpu_us=[float(r[:, 5].mean() * 1e6), pct(r[:, 5], 99) * 1e6],
                   write_wall_us=[float(r[:, 6].mean() * 1e6), pct(r[:, 6], 99) * 1e6],
                   cost_cpu_us=[float((r[:, 4] + r[:, 5]).mean() * 1e6), pct(r[:, 4] + r[:, 5], 99) * 1e6], frames=len(r))
    print("RESULT " + json.dumps(out), flush=True)
    return 0


def client_rc(a) -> int:
    """The robot's own gamepad as the bridge sees it: its remote-control process asks the motion controller for damping."""
    from retone_deploy.robots.x2 import hal, wire
    rclpy = wire.ros_init()
    from aimdk_msgs.srv import SetMcAction
    node = rclpy.create_node("soc0_rc_stand_in")
    client = node.create_client(SetMcAction, hal.SRV_SET_MC_ACTION)
    if not client.wait_for_service(timeout_sec=5.0):
        print("RC no service")
        return 1
    request = SetMcAction.Request()
    request.source = "rc"
    request.command.action.value = a.rc_value
    request.command.action_desc = a.rc_desc
    print(f"RC_CALL {time.monotonic():.6f} value={a.rc_value} desc={a.rc_desc!r}", flush=True)
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
    print(f"RC_DONE {future.done() and future.result().response.status.value}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


def client_joy(a) -> int:
    """A gamepad on /joy as joy_node publishes it: a message on every change and the same state again at 20 Hz.
    --joy-presses "delay:hold,..." presses --joy-button for `hold` s, `delay` s after the line starting with --wait-key
    appeared in --wait-file."""
    from retone_deploy.robots.x2 import hal, wire
    rclpy = wire.ros_init()
    from sensor_msgs.msg import Joy
    node = rclpy.create_node("joy_node")
    pub = node.create_publisher(Joy, hal.JOY_TOPIC, wire.qos(reliable=False, depth=10))
    pressed = [False]

    def send():
        msg = Joy()
        msg.axes, msg.buttons = [0.0] * 6, [0] * 12
        if pressed[0]:
            msg.buttons[a.joy_button] = 1
        pub.publish(msg)

    def idle(until):
        while time.monotonic() < until:
            send()
            time.sleep(max(0.0, min(0.05, until - time.monotonic())))

    path = Path(a.wait_file)
    while not (path.exists() and any(line.startswith(a.wait_key + " ") for line in path.read_text(errors="replace").splitlines())):
        idle(time.monotonic() + 0.05)
    t_ref = time.monotonic()
    for item in a.joy_presses.split(","):
        delay, hold = map(float, item.split(":"))
        idle(t_ref + delay)
        pressed[0] = True
        t0 = time.monotonic()
        idle(t0 + hold) if hold >= 0.05 else (send(), time.sleep(hold))
        pressed[0] = False
        send()
        print(f"PRESS {t0:.6f} {time.monotonic() - t0:.3f}", flush=True)
    idle(time.monotonic() + 1.0)
    wire.ros_shutdown(rclpy, node)
    return 0


def client_garbage(a) -> int:
    """Malformed messages on our own topics (empty, not JSON, JSON of the wrong shape) for a few seconds."""
    from retone_deploy.robots.x2 import hal, wire
    rclpy = wire.ros_init()
    from std_msgs.msg import String
    node = rclpy.create_node("garbage_writer")
    pubs = [node.create_publisher(String, hal.GUARD_TOPIC, wire.qos(reliable=True, depth=1, latched=True)),
            node.create_publisher(String, hal.HEARTBEAT_TOPIC, wire.qos(reliable=False, depth=1))]
    print(f"GARBAGE {time.monotonic():.6f}", flush=True)
    end = time.monotonic() + 3.0
    k = 0
    while time.monotonic() < end:
        for pub in pubs:
            pub.publish(String(data=("", "tripped", "{not json", "[1, 2]", '{"state": "tripped"}', " ")[k % 6]))
        k += 1
        time.sleep(0.02)
    print(f"GARBAGE_END {time.monotonic():.6f} {k}", flush=True)
    wire.ros_shutdown(rclpy, node)
    return 0


# =============================================================================================== stage
class Stage:
    """The processes of one scene: a fake robot, optionally a guard, clients.  Everything is stopped by handle."""

    def __init__(self, out: Path, name: str):
        self.dir = out / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.procs = []
        self.fake = self.guard = None
        self.fake_log = self.dir / "fake.jsonl"

    def _spawn(self, args, log_name, **kw):
        log = open(self.dir / log_name, "w")
        proc = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **kw)
        self.procs.append(proc)
        return proc

    def _wait_text(self, log_name: str, text: str, timeout: float = 30.0) -> bool:
        end = time.monotonic() + timeout
        path = self.dir / log_name
        while time.monotonic() < end:
            if path.exists() and text in path.read_text(errors="replace"):
                return True
            time.sleep(0.1)
        return False

    def start_fake(self, *args) -> None:
        self.fake = self._spawn([PY, "-u", "-m", MOD + "fake", "--log", str(self.fake_log), *args], "fake.log", stdin=subprocess.DEVNULL)
        if not self._wait_text("fake.log", "waiting for commands"):
            raise RuntimeError(f"the fake robot did not start: {(self.dir / 'fake.log').read_text()[-800:]}")
        time.sleep(1.0)

    def start_guard(self) -> None:
        self.guard = self._spawn([PY, "-u", "-m", MOD + "guard", "--print-every", "3"], "guard.log", stdin=subprocess.PIPE)
        if not self._wait_text("guard.log", "ready on ROS domain"):
            raise RuntimeError("the guard did not start")

    def client(self, name: str, *args, log: str = "client.log", wait: bool = True, timeout: float = 120.0, session: bool = False):
        """session=True: the client in a process group of its own, as a job in a terminal (for the hang-up test)."""
        proc = self._spawn([PY, "-u", str(Path(__file__).resolve()), "--client", name, *map(str, args)], log, stdin=subprocess.DEVNULL,
                           start_new_session=session)
        if wait:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
        return proc

    def tool(self, module: str, *args, log: str, timeout: float = 120.0, stdin=subprocess.DEVNULL) -> tuple:
        proc = self._spawn([PY, "-u", "-m", MOD + module, *map(str, args)], log, stdin=stdin)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return proc.returncode, (self.dir / log).read_text(errors="replace")

    def text(self, log_name: str) -> str:
        path = self.dir / log_name
        return path.read_text(errors="replace") if path.exists() else ""

    def mark(self, log_name: str, key: str):
        """Value(s) after `key` on the first line that starts with it, or None."""
        for line in self.text(log_name).splitlines():
            if line.startswith(key + " "):
                return line[len(key) + 1:]
        return None

    def result(self, log_name: str = "client.log") -> dict:
        raw = self.mark(log_name, "RESULT")
        return json.loads(raw) if raw else {}

    def events(self) -> list:
        out = []
        if self.fake_log.exists():
            for line in self.fake_log.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def close(self) -> None:
        for proc in reversed(self.procs):
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)          # every process here turns it into a clean exit
        end = time.monotonic() + 5.0
        for proc in self.procs:
            try:
                proc.wait(timeout=max(0.1, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
        time.sleep(0.5)


class Report:
    def __init__(self):
        self.items = []

    def add(self, part: str, name: str, ok: bool, detail: str = "", **data) -> bool:
        self.items.append({"part": part, "name": name, "ok": bool(ok), "detail": detail, **data})
        print(f"  [{'PASS' if ok else 'FAIL'}] {part} {name}" + (f": {detail}" if detail else ""), flush=True)
        return bool(ok)


def classes(events: list, after: float = 0.0, group: str = "leg") -> list:
    return [(e["mono"], e["cls"], e.get("kp_max", 0.0)) for e in events if e.get("ev") == "cls" and e["group"] == group and e["mono"] >= after]


def first_stop(events: list, after: float):
    """When, after `after`, the last of the four joint groups switched to the stop command (None: not all did)."""
    times = []
    for g in ("leg", "waist", "arm", "head"):
        hits = [t for t, cls, _ in classes(events, after, g) if cls == "stop"]
        if not hits:
            return None
        times.append(hits[0])
    return max(times)


def only_stop_after(events: list, t: float) -> bool:
    """After `t` no group received anything but the stop command."""
    for e in events:
        if e.get("ev") == "cls" and e["mono"] > t and e["cls"] != "stop":
            return False
        if e.get("ev") == "rate" and e["mono"] > t + 1.1 and any(c["active"] or c["other"] or c["passive"] for c in e["classes"].values()):
            return False
    return True


def stop_rate(events: list, t: float):
    """Command rate per group and largest gap in the full second(s) of stop commands after `t`."""
    rates = [e for e in events if e.get("ev") == "rate" and e["mono"] > t + 1.1]
    if not rates:
        return None
    return min(min(e["hz"].values()) for e in rates[:2]), max(max(e["max_gap_ms"].values()) for e in rates[:2])


# =============================================================================================== parts
def part_a(rep: Report, out: Path) -> None:
    print("A  check.py against the fake robot", flush=True)
    cases = [  # (name, fake arguments, check arguments, expected exit code, text that must appear)
        ("healthy", [], [], 0, "OK: everything low-level control needs"),
        ("missing topic (waist)", ["--fault", "drop:waist"], [], 2, "/aima/hal/joint/waist/state: no messages"),
        ("IMU stopped", ["--fault", "drop:imu"], [], 2, "/aima/hal/imu/torso/state: no messages"),
        ("wrong array length (arm: 13)", ["--fault", "length:arm:13"], [], 2, "arrays of [13] joints, expected 14"),
        ("joint names in another order", ["--fault", "names:leg"], [], 2, "joint names disagree with the index order"),
        ("joint group in a protective state", ["--fault", "error:leg:1"], [], 2, "DomainErrorState DAMPING"),
        ("position outside its range", ["--fault", "range:left_knee_joint"], [], 2, "outside the joint ranges"),
        ("... accepted with --override range", ["--fault", "range:left_knee_joint"], ["--override", "range"], 0, "OVERRIDDEN (range)"),
        ("DomainErrorState 7 means 'no state': a warning only", ["--fault", "error:leg:7"], [], 0, "values other than 1-4"),
        ("HAL subscribes RELIABLE: best-effort commands would not arrive", ["--command-qos", "reliable"], [], 2,
         "would reach no subscription"),
        ("... and RELIABLE commands would", ["--command-qos", "reliable"], ["--reliable-commands"], 0, "OK: everything"),
        ("foreign publisher on a command topic", ["--fault", "foreign"], [], 2, "another node is commanding the motors"),
        ("upside-down IMU frame (rx180)", ["--fault", "imu:rx180"], [], 2, "gravity is not along +z of the pelvis frame"),
        ("upside-down IMU frame, imu_rotation rx180 given", ["--fault", "imu:rx180"], ["--imu-rotation", "rx180"], 0, "OK: everything"),
        ("tilt test, healthy", ["--tilt-at", "8"], ["--tilt", "--no-prompt", "--tilt-seconds", "8"], 0, "OK: imu_rotation = identity is right"),
        ("tilt test, IMU frame rotated about the vertical (rz90)", ["--fault", "imu:rz90", "--tilt-at", "8"],
         ["--tilt", "--no-prompt", "--tilt-seconds", "8"], 2, "the measurement says imu_rotation = rz90"),
        ("tilt test, upside-down frame identified", ["--fault", "imu:rx180", "--tilt-at", "8"],
         ["--tilt", "--no-prompt", "--tilt-seconds", "8"], 2, "the measurement says imu_rotation = rx180"),
        ("tilt test, world-to-body quaternion", ["--fault", "imu-inverse", "--tilt-at", "8"],
         ["--tilt", "--no-prompt", "--tilt-seconds", "8"], 2, "the quaternion is not"),
    ]
    for i, (name, fake_args, check_args, code, needle) in enumerate(cases):
        st = Stage(out, f"A{i:02d}")
        try:
            st.start_fake(*fake_args)
            rc, text = st.tool("check", "--seconds", "3", "--fake", *check_args, log="check.log")
            problems = [line.strip()[2:120] for line in text.splitlines() if line.strip().startswith("- ")]
            rep.add("A", name, rc == code and needle in text, f"exit {rc}" + (f"; {problems[0]} ..." if problems else ""))
        finally:
            st.close()
    st = Stage(out, "A_mc")
    try:
        st.start_fake("--mc")
        rc, text = st.tool("check", "--seconds", "3", "--fake", log="check1.log")
        rep.add("A", "native controller running", rc == 2 and "another node is commanding the motors" in text and "mode --take" in text,
                f"exit {rc}; check names the publisher and says how to take control")
        rc, text = st.tool("mode", log="mode_dry.log")
        rep.add("A", "mode.py dry run reports it", rc == 3 and "low-level control is NOT possible" in text and "Business" in text, f"exit {rc}")
        rc, text = st.tool("mode", "--take", "--yes", log="mode_take.log", timeout=60)
        rep.add("A", "mode.py --take (Develop_MC)", rc == 0 and "OK: Develop_MC" in text, f"exit {rc}")
        rc, text = st.tool("check", "--seconds", "3", "--fake", log="check2.log")
        rep.add("A", "check passes after --take", rc == 0, f"exit {rc}")
        rc, text = st.tool("mode", "--release", "--yes", log="mode_release.log", timeout=60)
        rc2, text2 = st.tool("check", "--seconds", "3", "--fake", log="check3.log")
        rep.add("A", "mode.py --release gives control back", rc == 0 and rc2 == 2, f"exit {rc}; check afterwards exit {rc2}")
    finally:
        st.close()


def latency(events: list, t0: float, t1: float) -> list:
    out = []
    for e in events:
        if e.get("ev") == "rate" and t0 + 1.0 < e["mono"] <= t1:
            out += e["lat_wall_ms"]
    return out


def loop_run(rep: Report, out: Path, part: str, name: str, load_ms: float, not_before: float, delay: float, frames: int = 560) -> dict:
    import numpy as np
    st = Stage(out, name)
    try:
        st.start_guard()
        st.start_fake()
        st.client("loop", "--frames", frames, "--load-ms", load_ms, "--not-before", not_before, "--delay", delay, timeout=90)
        r = st.result()
        t0, t1 = st.mark("client.log", "WINDOW_START"), st.mark("client.log", "WINDOW_END")
        lat = latency(st.events(), float(t0), float(t1)) if t0 and t1 else []
        if not r.get("ok") or "period_robot_ms" not in r or len(lat) < 50:
            rep.add(part, name, False, f"the loop did not complete: {r.get('comms_error') or st.text('client.log')[-300:]}")
            return {}
        lat = np.asarray(lat)
        r["latency_ms"] = [float(lat.mean()), float(np.percentile(lat, 50)), float(np.percentile(lat, 99)), float(lat.max())]
        want = 1e3 * (not_before + delay)
        floor = max(1e3 * not_before, load_ms) + 1e3 * delay
        pr, pw, c = r["period_robot_ms"], r["period_wall_ms"], r["cost_cpu_us"]
        ok = (abs(pr[0] - 20.0) < 0.05 and pr[2] <= 22.6 and pw[1] < 27.0 and c[0] < 300.0 and c[1] < 1000.0
              and r["samples"][1] == r["samples"][2]
              and floor - 0.5 <= r["latency_ms"][1] <= floor + 4.0 and r["latency_ms"][2] <= floor + 9.0 and not r.get("estop"))
        rep.add(part, name, ok,
                f"period robot clock {pr[0]:.3f}/{pr[1]:.2f}/{pr[2]:.2f} ms (mean/p99/max), wall {pw[0]:.2f}/{pw[1]:.2f}/{pw[2]:.2f} ms; "
                f"samples/packet {r['samples'][0]:.2f} [{r['samples'][1]}..{r['samples'][2]}]; read_frame+write CPU {c[0]:.0f}/{c[1]:.0f} us "
                f"(mean/p99), write wall {r['write_wall_us'][0]:.0f}/{r['write_wall_us'][1]:.0f} us; command latency "
                f"{r['latency_ms'][0]:.2f}/{r['latency_ms'][1]:.2f}/{r['latency_ms'][2]:.2f}/{r['latency_ms'][3]:.2f} ms (mean/p50/p99/max, "
                f"requested >= {want:.0f}); bridge CPU {r['bridge_cpu_percent']:.1f} %; missed {r['missed_frames']}, lost {r['lost_samples']}",
                data={k: r[k] for k in ("period_robot_ms", "period_wall_ms", "samples", "cost_cpu_us", "read_cpu_us", "write_cpu_us",
                                        "write_wall_us", "latency_ms", "bridge_cpu_percent", "missed_frames", "lost_samples", "age_ms")})
        return r
    finally:
        st.close()


def part_b(rep: Report, out: Path, part: str = "B", load_ms: float = 0.0) -> None:
    print(f"{part}  the back-end loop" + (f" with {load_ms:.0f} ms of CPU load per period in the control process" if load_ms else ""), flush=True)
    for not_before, delay in ((0.0, 0.0), (0.02, 0.0), (0.0, 0.02)):
        loop_run(rep, out, part, f"{part}_nb{int(not_before * 1e3)}_d{int(delay * 1e3)}", load_ms, not_before, delay)


def need(st: Stage, key: str, log: str = "client.log") -> str:
    """The value of a mark the client must have printed; a client that never got there fails its scene."""
    raw = st.mark(log, key)
    if raw is None:
        raise RuntimeError(f"the client never printed {key}: {st.mark(log, 'COMMS_ERROR') or st.text(log)[-300:]}")
    return raw


def part_c(rep: Report, out: Path) -> None:
    print("C  safety layers (what the fake robot's motors received)", flush=True)

    def scene(name: str, fake_args=(), guard: bool = True) -> Stage:
        st = Stage(out, name)
        if guard:
            st.start_guard()
        st.start_fake(*fake_args)
        return st

    # C1: the control loop stalls for 1 s -> the bridge's watchdog
    st = scene("C1_stall")
    try:
        st.client("loop", "--frames", 400, "--stall-at", 150, "--stall", 1.0, timeout=60)
        ev, t_stall = st.events(), float(need(st, "STALL"))
        t_stop = first_stop(ev, t_stall)
        dt = None if t_stop is None else t_stop - t_stall
        rate = stop_rate(ev, t_stop or 1e18)
        rep.add("C", "control loop stalls 1 s -> stop command", dt is not None and dt <= 0.150 + 0.020 + 0.010 and only_stop_after(ev, t_stop)
                and "control_loop_watchdog" in st.text("client.log"),
                f"all four groups on the stop command {1e3 * (dt or 0):.0f} ms after the last write (limit 150 + 20 ms); afterwards only "
                f"stop commands" + (f", {rate[0]:.0f} Hz, largest gap {rate[1]:.1f} ms" if rate else ""))
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C2: the control process is killed -> the bridge notices at once, stops, leaves
    st = scene("C2_kill_control")
    try:
        proc = st.client("loop", "--frames", 2000, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        bridge_pid = int(need(st, "BRIDGE_PID"))
        time.sleep(1.0)
        t_kill = time.monotonic()
        proc.send_signal(signal.SIGKILL)
        time.sleep(2.5)
        ev = st.events()
        t_stop = first_stop(ev, t_kill - 0.005)
        gone = not Path(f"/proc/{bridge_pid}").exists()
        guard_text = st.text("guard.log")
        rep.add("C", "control process killed (SIGKILL) -> bridge stops", t_stop is not None and t_stop - t_kill < 0.05 and only_stop_after(ev, t_stop)
                and gone and "released the robot on purpose" in guard_text and "TRIPPED" not in guard_text,
                f"stop command {1e3 * ((t_stop or 0) - t_kill):.1f} ms after the kill; bridge left by itself: {gone}; guard: "
                f"{'saw the release, did not trip' if 'TRIPPED' not in guard_text else 'tripped'}")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C3: the bridge is killed -> the guard
    st = scene("C3_kill_bridge")
    try:
        st.client("loop", "--frames", 2000, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        bridge_pid = int(need(st, "BRIDGE_PID"))
        time.sleep(1.0)
        t_kill = time.monotonic()
        os.kill(bridge_pid, signal.SIGKILL)
        time.sleep(3.0)
        ev = st.events()
        t_stop = first_stop(ev, t_kill - 0.005)
        rate = stop_rate(ev, t_stop or 1e18)
        guard_text = st.text("guard.log")
        rep.add("C", "bridge killed (SIGKILL) -> guard stops", t_stop is not None and t_stop - t_kill < 0.100 + 0.030 and only_stop_after(ev, t_stop)
                and "TRIPPED (heartbeat lost" in guard_text and rate is not None and rate[0] > 450,
                f"stop command {1e3 * ((t_stop or 0) - t_kill):.0f} ms after the kill (guard time-out 100 ms); then "
                + (f"{rate[0]:.0f} Hz stop commands from the guard, largest gap {rate[1]:.1f} ms" if rate else "no rate"))
        rep.add("C", "... and the control loop is told", "COMMS_ERROR" in st.text("client.log") and "bridge process" in st.text("client.log"),
                (st.mark("client.log", "COMMS_ERROR") or "")[18:110])
        # a new session takes over from the tripped guard
        st.client("loop", "--frames", 150, log="client2.log", timeout=60)
        r2 = st.result("client2.log")
        if not r2.get("ok"):                              # the first attempt may meet the guard still tripped: it hands over
            st.client("loop", "--frames", 150, log="client2.log", timeout=60)
            r2 = st.result("client2.log")
        rep.add("C", "... a new session takes over from the tripped guard", bool(r2.get("ok")) and "handing over" in st.text("guard.log"),
                "guard handed over, loop ran" if r2.get("ok") else str(r2.get("comms_error"))[:200])
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C4: operator stops while the control loop is stuck (watchdog out of the way: 30 s)
    st = scene("C4_gamepad", ["--press-stop-after", "4.0"])
    try:
        st.client("loop", "--frames", 2000, "--watchdog", 30, "--stall-at", 120, "--stall", 4.0, timeout=60)
        ev = st.events()
        press = [e["mono"] for e in ev if e.get("ev") == "joy" and any(e["buttons"])]
        t_stall, t_end = float(need(st, "STALL")), float(need(st, "STALL_END"))
        t_stop = first_stop(ev, press[0] - 0.005) if press else None
        rep.add("C", "gamepad STOP on /joy while the control loop is stuck", bool(press) and t_stop is not None and t_stall < press[0] < t_end
                and t_stop - press[0] < 0.030 and only_stop_after(ev, t_stop) and "gamepad_stop" in st.text("client.log"),
                f"button pressed {(press[0] - t_stall if press else 0):.1f} s into a 4 s stall; stop command {1e3 * ((t_stop or 0) - (press[0] if press else 0)):.1f} ms later")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()
    for tag, label, value, desc in (("value", "by number only (older firmware)", 3, ""),
                                    ("name", "by name only (AimDK v1.1: action_desc, value 0)", 0, "DAMPING_DEFAULT"),
                                    ("unknown", "an unknown mode name (LOCOMOTION_DEFAULT) also stops", 0, "LOCOMOTION_DEFAULT")):
        st = scene(f"C4_robot_gamepad_{tag}")
        try:
            st.client("loop", "--frames", 2000, "--watchdog", 30, "--stall-at", 120, "--stall", 4.0, wait=False)
            st._wait_text("client.log", "STALL", 30)
            time.sleep(0.5)
            st.client("rc", "--rc-value", value, "--rc-desc", desc, log="rc.log", timeout=20)
            time.sleep(1.5)
            ev, t_call = st.events(), float(need(st, "RC_CALL", "rc.log").split()[0])
            t_stop = first_stop(ev, t_call - 0.005)
            rep.add("C", f"robot's own gamepad {label}, control loop stuck", t_stop is not None and t_stop - t_call < 0.2
                    and only_stop_after(ev, t_stop) and "RC_DONE 1" in st.text("rc.log") and "robot_gamepad_stop" in st.text("client.log"),
                    f"stop command {1e3 * ((t_stop or 0) - t_call):.0f} ms after the service call")
        except Exception as exc:
            rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
        finally:
            st.close()
    st = scene("C4_guard_key")
    try:
        st.client("loop", "--frames", 2000, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        time.sleep(0.5)
        t_key = time.monotonic()
        st.guard.stdin.write(b"s")
        st.guard.stdin.flush()
        time.sleep(2.0)
        ev = st.events()
        t_stop = first_stop(ev, t_key - 0.005)
        rep.add("C", "operator key in the guard's terminal", t_stop is not None and t_stop - t_key < 0.05 and only_stop_after(ev, t_stop + 0.05)
                and "guard_tripped" in st.text("client.log") and "TRIPPED (operator key)" in st.text("guard.log"),
                f"stop command {1e3 * ((t_stop or 0) - t_key):.1f} ms after the key; the bridge followed (guard_tripped)")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C5: stop() while a command is still waiting for its release time
    st = scene("C5_late_command")
    try:
        st.client("loop", "--frames", 400, "--late-at", 150, timeout=60)
        ev, t_stopped = st.events(), float(need(st, "STOPPED"))
        t_stop = first_stop(ev, t_stopped - 0.05)
        marker = [e for e in ev if e.get("ev") == "cls" and abs(e.get("kp_max", 0.0) - MARKER_KP) < 1e-6]
        rep.add("C", "stop() followed by a late delayed command", t_stop is not None and t_stop <= t_stopped + 0.005 and not marker
                and only_stop_after(ev, t_stop),
                f"stop command at the drives {1e3 * ((t_stop or 0) - t_stopped):+.1f} ms relative to stop() returning; the delayed command "
                f"(kp {MARKER_KP:.0f}, due 300 ms later) arrived {len(marker)} times; only stop commands afterwards")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C6: the state stream stops
    for label, fault, needle in (("every state stream stops", "freeze@9", "state stream stopped"), ("the IMU stream stops", "drop:imu@9", "imu/torso/state")):
        st = scene("C6_" + fault.split("@")[0].replace(":", "_"), ["--fault", fault])
        try:
            st.client("loop", "--frames", 2000, timeout=60)
            ev = st.events()
            t_fault = next(e["mono"] for e in ev if e.get("ev") == "start") + 9.0
            t_stop = first_stop(ev, t_fault)
            raw = st.mark("client.log", "COMMS_ERROR")
            t_err = float(raw.split()[0]) if raw else None
            guard_text = st.text("guard.log")
            # with every stream dead the bridge cannot confirm that its stop arrived: it must leave the robot to the guard
            handed = ("TRIPPED (heartbeat lost" in guard_text) if fault.startswith("freeze") else ("released the robot on purpose" in guard_text)
            rep.add("C", f"{label} -> CommsError and stop command", t_stop is not None and t_stop - t_fault < 0.100 + 0.040 and t_err is not None
                    and t_err - t_fault < 0.35 and needle in raw and only_stop_after(ev, t_stop) and handed,
                    f"stop command {1e3 * ((t_stop or 0) - t_fault):.0f} ms after the stream stopped (time-out 100 ms); read_frame raised "
                    f"{1e3 * ((t_err or 0) - t_fault):.0f} ms after: {raw.split(' ', 1)[1][:60] if raw else None}; at the bridge's exit "
                    + ("the guard took over (no 'released' without a live stream)" if fault.startswith("freeze") else
                       "the bridge released the robot to the guard (leg stream alive)"))
        except Exception as exc:
            rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
        finally:
            st.close()


    # C7: the operator's terminal closes: SIGHUP to the control process's process group (a program that does not handle it)
    st = scene("C7_hangup")
    try:
        proc = st.client("loop", "--frames", 3000, "--die-on-hup", wait=False, session=True)
        st._wait_text("client.log", "WINDOW_START", 30)
        pg_client, pg_bridge = map(int, need(st, "PGID").split())
        bridge_pid = int(need(st, "BRIDGE_PID"))
        time.sleep(1.0)
        t_hup = time.monotonic()
        os.killpg(proc.pid, signal.SIGHUP)
        time.sleep(0.3)
        bridge_alive = Path(f"/proc/{bridge_pid}").exists()
        time.sleep(2.5)
        ev, guard_text = st.events(), st.text("guard.log")
        t_stop = first_stop(ev, t_hup - 0.005)
        rep.add("C", "terminal closed: SIGHUP to the control process group", pg_client != pg_bridge and bridge_alive and t_stop is not None
                and t_stop - t_hup < 0.05 and only_stop_after(ev, t_stop) and not Path(f"/proc/{bridge_pid}").exists()
                and "released the robot on purpose" in guard_text and "TRIPPED" not in guard_text,
                f"bridge in its own process group ({pg_bridge} vs {pg_client}), alive 0.3 s after the hang-up: {bridge_alive}; stop command "
                f"{1e3 * ((t_stop or 0) - t_hup):.1f} ms after it; the bridge then released the robot and left; guard did not trip")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C8: SIGTERM to the bridge alone while the control loop keeps writing
    st = scene("C8_term_bridge")
    try:
        st.client("loop", "--frames", 3000, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        bridge_pid = int(need(st, "BRIDGE_PID"))
        time.sleep(1.0)
        t_term = time.monotonic()
        os.kill(bridge_pid, signal.SIGTERM)
        time.sleep(3.0)
        ev, guard_text = st.events(), st.text("guard.log")
        t_stop = first_stop(ev, t_term - 0.005)
        raw = st.mark("client.log", "COMMS_ERROR") or ""
        rep.add("C", "SIGTERM to the bridge while the loop writes", t_stop is not None and t_stop - t_term < 0.05 and only_stop_after(ev, t_stop)
                and "SIGTERM" in raw and "released the robot on purpose" in guard_text and "TRIPPED" not in guard_text,
                f"stop command {1e3 * ((t_stop or 0) - t_term):.1f} ms after the signal; afterwards only stop commands although the loop kept "
                f"writing; the loop was told ({raw[18:80]}); bridge released, guard did not trip")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C9: a second commander appears while the bridge commands: the bridge stops, yields, and the guard stands down with it
    st = scene("C9_yield", ["--fault", "foreign@14"])
    try:
        st.client("loop", "--frames", 3000, "--linger", 3, timeout=90)
        ev, guard_text, client_text = st.events(), st.text("guard.log"), st.text("client.log")
        t_foreign = next(e["mono"] for e in ev if e.get("ev") == "start") + 14.0
        t_stop = first_stop(ev, t_foreign)
        quiet = [e for e in ev if e.get("ev") == "rate" and e["mono"] > (t_stop or 1e18) + 1.6]
        silent = bool(quiet) and all(e["hz"]["waist"] == 0 and e["hz"]["arm"] == 0 and e["hz"]["head"] == 0 for e in quiet)
        rep.add("C", "second commander appears: bridge stops, yields; guard stands down", t_stop is not None and t_stop - t_foreign < 1.5
                and "leaving the topics to it" in client_text and "stands down too" in guard_text and "TRIPPED" not in guard_text and silent,
                f"stop command {1e3 * ((t_stop or 0) - t_foreign):.0f} ms after the other node appeared (graph checked every 0.5 s, twice); then "
                f"neither bridge nor guard published on waist / arm / head ({len(quiet)} s checked); guard did not trip")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C10: garbage on our own status topics must not end or confuse the bridge or the guard
    st = scene("C10_garbage")
    try:
        st.client("loop", "--frames", 600, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        st.client("garbage", log="garbage.log", timeout=20)
        time.sleep(1.0)
        st._wait_text("client.log", "RESULT", 30)
        r, guard_alive = st.result(), st.guard.poll() is None
        slow = [e for e in r.get("events", ()) if e.startswith("slow bridge loop pass")]
        rep.add("C", "garbage on our status topics", r.get("ok") and not r.get("estop") and guard_alive and "GARBAGE_END" in st.text("garbage.log"),
                f"loop ran {r.get('frames')} steady frames, stop: {r.get('estop')}, guard still running: {guard_alive}"
                + (f"; {slow[-1]}" if slow else ""))
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()


    # C11: GO on the PC gamepad: one press held 1 s and one shorter than a control period are exactly two GO edges
    st = scene("C11_go_edges", ["--no-joy"])
    try:
        st.client("loop", "--frames", 450, wait=False)
        st.client("joy", "--joy-button", hal_go_button(), "--joy-presses", "1.0:1.0,3.0:0.008", "--wait-file", st.dir / "client.log",
                  "--wait-key", "WINDOW_START", log="joy.log", timeout=30)
        st._wait_text("client.log", "RESULT", 30)
        r = st.result()
        rep.add("C", "GO on the PC gamepad: a 1 s press and an 8 ms press", r.get("ok") and r.get("go_edges") == 2 and not r.get("estop"),
                f"{r.get('go_edges')} GO edges for 2 presses (joy_node repeating the held button at 20 Hz)")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C12: STOP pressed during the start-up examination: the start is refused and nothing is published
    st = scene("C12_stop_in_examination", ["--no-joy"])
    try:
        st.client("loop", "--frames", 300, wait=False)
        st.client("joy", "--joy-button", hal_stop_button(), "--joy-presses", "0.8:0.15", "--wait-file", st.dir / "client.log",
                  "--wait-key", "STARTING", log="joy.log", timeout=30)
        st._wait_text("client.log", "RESULT", 30)
        r, ev = st.result(), st.events()
        sent = [e for e in ev if e.get("ev") == "cls"]
        rep.add("C", "STOP pressed during the start-up examination", "stop came in during the start-up examination" in (r.get("comms_error") or "")
                and not sent and "BRIDGE_PID" not in st.text("client.log"),
                f"start() refused ({(r.get('comms_error') or '').splitlines()[-1][2:90] if r.get('comms_error') else None}); commands the "
                f"fake received: {len(sent)}")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C13: the guard quits (q) while it watches a running trial: the bridge stops the trial at once
    st = scene("C13_guard_quits")
    try:
        st.client("loop", "--frames", 2000, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        time.sleep(1.0)
        t_quit = time.monotonic()
        st.guard.stdin.write(b"q")
        st.guard.stdin.flush()
        st._wait_text("client.log", "RESULT", 30)
        ev, client_text = st.events(), st.text("client.log")
        t_stop = first_stop(ev, t_quit - 0.005)
        rep.add("C", "the guard quits while watching", t_stop is not None and t_stop - t_quit < 0.05 and only_stop_after(ev, t_stop)
                and "the guard quit" in client_text and "guard_tripped (quit)" in client_text,
                f"stop command {1e3 * ((t_stop or 0) - t_quit):.1f} ms after the key; from then on only stop commands; the control loop "
                "got a CommsError ('the guard quit')")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C14: after yielding to another commander, the next start() while it is still there is refused and publishes nothing
    st = scene("C14_yield_restart", ["--fault", "foreign@14"])
    try:
        st.client("loop", "--frames", 3000, "--restart-after-estop", timeout=90)
        ev, r = st.events(), st.result()
        t_restart = float(need(st, "RESTART"))
        after = [e for e in ev if e.get("ev") == "rate" and e["mono"] > t_restart + 0.05]
        silent = bool(after) and all(e["hz"]["waist"] == 0 and e["hz"]["arm"] == 0 and e["hz"]["head"] == 0 for e in after)
        rep.add("C", "start() again while the other commander is still there", "RESTART_REFUSED" in st.text("client.log") and silent
                and "another node is commanding" in (r.get("restart_error") or ""),
                f"refused ({(r.get('restart_error') or '').splitlines()[1][2:70] if r.get('restart_error') else None}); waist / arm / head "
                f"commands after the restart attempt: none ({len(after)} s checked)")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C15: a second program of ours starts while one runs: the newcomer is refused, the running one is not disturbed
    st = scene("C15_second_program")
    try:
        st.client("loop", "--frames", 900, wait=False)
        st._wait_text("client.log", "WINDOW_START", 30)
        time.sleep(1.0)
        st.client("loop", "--frames", 100, log="client2.log", timeout=40)
        st._wait_text("client.log", "RESULT", 40)
        r1, r2 = st.result(), st.result("client2.log")
        rep.add("C", "a second program of ours while one runs", r1.get("ok") and not r1.get("estop") and r1.get("frames", 0) > 700
                and "another program of ours already commands" in (r2.get("comms_error") or ""),
                f"the newcomer was refused; the running loop went on undisturbed ({r1.get('frames')} steady frames, stop: {r1.get('estop')})")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()

    # C16: the native controller is alive but idle (serves SetMcAction, publishes nothing): refused
    st = scene("C16_idle_native_controller", ["--mc-idle"])
    try:
        st.client("loop", "--frames", 100, timeout=40)
        r, ev = st.result(), st.events()
        rep.add("C", "an idle native controller still serving the gamepad's mode service", "still serves SetMcAction" in (r.get("comms_error") or "")
                and not [e for e in ev if e.get("ev") == "cls"], "start() refused, nothing published")
    except Exception as exc:
        rep.add("C", st.dir.name, False, f"{type(exc).__name__}: {exc}")
    finally:
        st.close()


def hal_go_button() -> int:
    from retone_deploy.robots.x2 import hal
    return hal.JOY_GO_BUTTONS[0]


def hal_stop_button() -> int:
    from retone_deploy.robots.x2 import hal
    return hal.JOY_STOP_BUTTONS[-1]


def part_d(rep: Report, out: Path) -> None:
    import numpy as np
    print("D  jog.py for every joint (judged from the simulation's own joint angles)", flush=True)
    st = Stage(out, "D_jog")
    try:
        st.start_guard()
        st.start_fake()
        rc, text = st.tool("jog", "--fake", "--all", "--yes", "--cycles", "2", "--freq", "1.0", "--json", st.dir / "jog.json", log="jog.log", timeout=420)
        results = json.loads((st.dir / "jog.json").read_text())["results"] if (st.dir / "jog.json").exists() else []
        ev = st.events()
        joints = next(e["joints"] for e in ev if e.get("ev") == "start")
        truth = [(e["mono"], e["q"]) for e in ev if e.get("ev") == "truth"]
        tt, qq = np.asarray([t for t, _ in truth]), np.asarray([q for _, q in truth])
        bad = []
        for r in results:
            sel = (tt >= r["t0_mono"]) & (tt <= r["t1_mono"])
            if sel.sum() < 10:
                bad.append(f"{r['joint']}: no ground truth")
                continue
            q = qq[sel] - qq[sel][0]
            peak = np.abs(q).max(axis=0)
            moved = joints[int(np.argmax(peak))]
            t = tt[sel] - r["t0_mono"] - 0.05                       # the joint follows the command a few periods later
            want = np.sin(2.0 * np.pi * r["freq"] * t)
            j = joints.index(r["joint"])
            corr = float(want @ q[:, j] / (np.linalg.norm(want) * np.linalg.norm(q[:, j]) + 1e-12))
            if moved != r["joint"] or corr < 0.6 or not r["state_ok"]:
                bad.append(f"{r['joint']}: simulation moved {moved}, correlation {corr:+.2f}, jog's own verdict {r['state_ok']}")
        rep.add("D", "jog: named joint moves, commanded sign, all 31 joints", rc == 0 and len(results) == 31 and not bad,
                f"{len(results)} joints jogged, jog exit {rc}" + (f"; wrong: {bad}" if bad else "; in the simulation each time the named "
                                                                   "joint moved most and in phase with the command"))
    finally:
        st.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="A,B,C,D,E", help="parts to run, e.g. A,C")
    ap.add_argument("--out", default=None, help="directory for the logs and summary.json (default: a temporary one)")
    ap.add_argument("--client", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--frames", type=int, default=560, help=argparse.SUPPRESS)
    ap.add_argument("--load-ms", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--not-before", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--delay", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--watchdog", type=float, default=0.15, help=argparse.SUPPRESS)
    ap.add_argument("--stall-at", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--stall", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--late-at", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--linger", type=float, default=0.3, help=argparse.SUPPRESS)
    ap.add_argument("--imu-rotation", default="identity", help=argparse.SUPPRESS)
    ap.add_argument("--die-on-hup", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rc-value", type=int, default=3, help=argparse.SUPPRESS)
    ap.add_argument("--rc-desc", default="DAMPING_DEFAULT", help=argparse.SUPPRESS)
    ap.add_argument("--restart-after-estop", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--joy-button", type=int, default=3, help=argparse.SUPPRESS)
    ap.add_argument("--joy-presses", default="1.0:0.15", help=argparse.SUPPRESS)
    ap.add_argument("--wait-file", default="", help=argparse.SUPPRESS)
    ap.add_argument("--wait-key", default="WINDOW_START", help=argparse.SUPPRESS)
    ap.add_argument("--domain", type=int, default=77, help="the private ROS_DOMAIN_ID of the rehearsal (never 0)")
    a = ap.parse_args()
    if not a.client:
        if a.domain == 0:
            print("refusing to run on ROS domain 0")
            return 2
        # Whatever the calling shell exported (the robot's domain, a robot-wide DDS profile): the rehearsal and everything
        # it starts talk on a private domain, on this PC only.
        os.environ["ROS_DOMAIN_ID"] = str(a.domain)
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
        os.environ.pop("CYCLONEDDS_URI", None)
    elif os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        print("a rehearsal client must be started by the rehearsal (ROS_LOCALHOST_ONLY=1)")
        return 2
    from retone_deploy.robots.x2.wire import interrupt_on_signals
    interrupt_on_signals()                                # stages close their processes on Ctrl-C / SIGTERM too
    if a.client:
        return {"loop": client_loop, "rc": client_rc, "garbage": client_garbage, "joy": client_joy}[a.client](a)
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="rehearse_x2_"))
    out.mkdir(parents=True, exist_ok=True)
    rep = Report()
    parts = [p.strip().upper() for p in a.only.split(",") if p.strip()]
    t0 = time.monotonic()
    print(f"rehearsal of the X2 back-end on ROS domain {os.environ['ROS_DOMAIN_ID']} (localhost only); logs in {out}", flush=True)
    for part in parts:
        try:
            if part == "A":
                part_a(rep, out)
            elif part == "B":
                part_b(rep, out)
            elif part == "C":
                part_c(rep, out)
            elif part == "D":
                part_d(rep, out)
            elif part == "E":
                part_b(rep, out, part="E", load_ms=8.0)
        except Exception as exc:
            rep.add(part, "the part itself", False, f"{type(exc).__name__}: {exc}")
    failed = [i for i in rep.items if not i["ok"]]
    (out / "summary.json").write_text(json.dumps({"items": rep.items, "seconds": time.monotonic() - t0}, indent=1))
    print(f"\n{len(rep.items) - len(failed)} of {len(rep.items)} checks passed in {time.monotonic() - t0:.0f} s"
          + ("" if not failed else "; FAILED: " + "; ".join(f"{i['part']} {i['name']}" for i in failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
