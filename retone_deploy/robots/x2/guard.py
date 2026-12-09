"""The X2 guard: a small independent process that sends the stop command when the bridge can no longer.

Why it exists.  The X2's low-level interface has no time-out: "发送端停止下发命令后，机器人不会自动清零或进入安全状态"
- when the commanding process stops, the last command stays active.  The bridge covers a stuck or dead
control loop; the guard covers a stuck or dead BRIDGE (a crash, a kill, an exception in rclpy, a deadlock).

    terminal 1 (first, on the PC wired to the robot, left running for the whole session):
        python -m retone_deploy.robots.x2.guard

Run it in a local terminal of that PC.  It survives the terminal being closed or an SSH link dropping (it ignores
SIGHUP and then writes to the log file it names at start), but after that its keys are gone.

What it does
  * listens to the bridge's heartbeat (/retone/x2/heartbeat, JSON every 10 ms: session, state idle / active /
    yielded / released, the bridge's node name and the vendor nodes it was told to tolerate);
  * WATCHING: once a bridge reports "active" (it publishes commands), every heartbeat of that session keeps the guard
    calm; a gap longer than --timeout (100 ms) TRIPS it: it publishes the stop command (stiffness 0, damping 5,
    everything else 0) on the four command topics at 500 Hz and keeps doing so until
        - a NEW bridge session shows up (its start-up check waits for the hand-over, then commands itself),
        - the operator presses r (release) in this terminal, or quits,
        - somebody else starts publishing on the command topics (the native controller was restarted): the guard
          goes silent instead of fighting it and says so;
  * YIELDED: the bridge reported that another node commands the robot and that it went silent; the guard stands
    down with it (it neither trips on the bridge's silence nor fights the other commander);
  * "released": the bridge sent the stop command itself, saw the robot's state stream alive meanwhile, and left on
    purpose - the guard goes idle.  A bridge that leaves without saying so (killed, crashed, cable out at exit)
    trips the guard;
  * s or the space bar trips it by hand at any time (the bridge of the session sees that and stops as well).  The
    key is refused while a node that is neither ours nor tolerated publishes on the command topics: the native
    controller is in charge then, and its own gamepad / e-stop is the way to stop it;
  * quitting (q, Ctrl-C, SIGTERM) while WATCHING first tells the bridge (status "tripped", reason "quit": the bridge
    stops the robot and ends the trial), then sends the stop command for 0.6 s: a guard that goes away must not leave
    a robot it was watching without a stop, nor a trial running on unguarded;
  * it publishes its status on /retone/x2/guard (JSON: state, session, QoS of its publishers and how many
    robot-side subscriptions they reach); the bridge refuses to start without a healthy guard of the same QoS.

What it cannot do: it runs on the same PC as the bridge.  If the whole PC freezes, loses power, or the cable to
the robot is unplugged, nothing here reaches the robot and the last command stays active.  For that case the
operator relies on the robot's own emergency stop (the wireless e-stop remote cuts the joint power) and on the
hoist.  Its publishers are created at start, so that the robot's HAL has matched them long before they are
needed; they stay silent unless the guard is tripped.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import signal
import sys
import tempfile
import time

from retone_deploy.robots.x2 import hal, wire

STATUS_S = 0.2
QUIT_STOP_S = 0.6


class Keys:
    """Single key presses from the terminal without blocking (a pipe works too: one character per read)."""

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin is not None and not sys.stdin.closed else None
        self.tty_fd, self.saved = None, None
        if self.fd is not None and os.isatty(self.fd):
            import termios
            import tty
            self.tty_fd, self.saved = self.fd, termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)                      # keeps Ctrl-C and output processing

    def get(self) -> str:
        """The next key, or '' when none is waiting."""
        if self.fd is None:
            return ""
        try:
            if not select.select([self.fd], [], [], 0)[0]:
                return ""
            data = os.read(self.fd, 1)
        except (OSError, ValueError):
            self.fd = None
            return ""
        if not data:                                    # end of a pipe, or the terminal is gone
            self.fd = None
            return ""
        return data.decode(errors="replace")

    def restore(self) -> None:
        if self.saved is not None:
            try:
                import termios
                termios.tcsetattr(self.tty_fd, termios.TCSADRAIN, self.saved)
            except (OSError, ValueError):
                pass
            self.saved = None


class Guard:
    def __init__(self, a, rclpy):
        from aimdk_msgs.msg import JointCommandArray, JointStateArray
        from std_msgs.msg import String
        self.a, self.String = a, String
        self.node = rclpy.create_node(hal.NODE_GUARD)
        self.hb = wire.Polled(self.node, String, hal.HEARTBEAT_TOPIC, wire.qos(reliable=False, depth=10), raw=False)
        self.leg = wire.Polled(self.node, JointStateArray, hal.state_topic("leg"), wire.qos(reliable=False, depth=1))
        self.waiter = wire.Waiter(self.node, self.hb)
        self.status_pub = self.node.create_publisher(String, hal.GUARD_TOPIC, wire.qos(reliable=True, depth=1, latched=True))
        self.pub = [self.node.create_publisher(JointCommandArray, hal.command_topic(g), wire.command_qos(a.reliable_commands))
                    for g in hal.GROUPS]
        kd_vec = hal.STOP_KD_JOINTS if a.kd is None else [float(a.kd)] * hal.NJ
        self.payload = [wire.JointCommandWriter(hal.GROUP_JOINTS[g]).pack(
            *([[0.0] * len(hal.GROUP_JOINTS[g])] * 2), list(kd_vec[hal.GROUP_SLICE[g]]), [0.0] * len(hal.GROUP_JOINTS[g])) for g in hal.GROUPS]
        self.state, self.session, self.reason = "idle", "-", "-"
        self.engaged = None                 # the heartbeat of the bridge session being watched (a dict)
        self.last_hb = 0.0
        self.last_leg = 0.0
        self.sent = 0
        self.foreign_seen = 0
        self.reach = {}
        self.next_pub = self.next_status = self.next_graph = self.next_line = 0.0

    def say(self, text: str) -> None:
        wire.say(f"[x2 guard {time.strftime('%H:%M:%S')}] {text}")

    def tolerated(self) -> tuple:
        """Nodes that may publish on the command topics without counting as another commander."""
        extra = tuple(self.a.allow_quiet_publisher)
        if self.engaged is not None:
            extra += (str(self.engaged.get("node", "")),) + tuple(self.engaged.get("allow") or ())
        return (hal.NODE_GUARD,) + extra

    def foreign(self) -> dict:
        return wire.foreign_command_publishers(self.node, self.tolerated())

    def status(self, now: float) -> None:
        self.next_status = now + STATUS_S
        self.status_pub.publish(self.String(data=json.dumps({
            "state": self.state, "session": self.session, "reason": self.reason, "reliable": bool(self.a.reliable_commands),
            "reach": self.reach, "allow": list(self.a.allow_quiet_publisher), "pid": os.getpid()})))

    def set(self, state: str, session: str, reason: str, now: float) -> None:
        self.state, self.session, self.reason = state, session, reason
        self.status(now)

    def trip(self, reason: str, now: float) -> None:
        if self.state == "tripped":
            return
        self.set("tripped", self.engaged.get("session", "-") if self.engaged else "-", reason, now)
        self.sent, self.next_pub = 0, now
        self.say(f"TRIPPED ({reason.replace('_', ' ')}): publishing the stop command at 500 Hz. r = release, q = quit")

    def publish_stop(self) -> None:
        for pub, payload in zip(self.pub, self.payload):
            pub.publish(payload)
        self.sent += 1

    def heartbeats(self, now: float) -> None:
        while True:
            msg = self.hb.take()
            if msg is None:
                return
            hb = wire.parse_json(msg.data)
            if hb is None or "session" not in hb:
                continue
            session, state = str(hb["session"]), str(hb.get("state", ""))
            mine = self.engaged is not None and self.engaged.get("session") == session
            if self.state == "tripped":
                if session != self.session:
                    self.say(f"a new bridge session ({session}) is here: handing over, the guard is silent again")
                    self.engaged = None
                    self.set("idle", "-", "-", now)
                else:
                    continue                             # the tripped session came back to life: stay tripped
            if state == "active" and (self.state == "idle" or not mine):
                if self.state in ("watching", "yielded") and not mine:
                    continue                             # a second bridge: the one being watched keeps the guard
                self.engaged = hb
                self.say(f"watching bridge session {session} (node {hb.get('node')}); time-out {1e3 * self.a.timeout:.0f} ms")
                self.set("watching", session, "-", now)
                self.last_hb = now
            elif mine:
                self.engaged = hb
                self.last_hb = now                       # ANY heartbeat of the engaged session keeps the guard calm
                if state == "yielded" and self.state != "yielded":
                    self.say(f"bridge session {session} left the command topics to another node: the guard stands down too")
                    self.set("yielded", session, "another commander", now)
                elif state == "active" and self.state == "yielded":
                    self.set("watching", session, "-", now)
                elif state == "released":
                    self.say(f"bridge session {session} released the robot on purpose (stop command sent, state stream alive)")
                    self.engaged = None
                    self.set("idle", "-", "-", now)

    def step(self, now: float, key: str) -> bool:
        """One pass; False to quit."""
        self.heartbeats(now)
        if self.leg.take_newest()[0] is not None:
            self.last_leg = now
        if self.state == "watching" and now - self.last_hb > self.a.timeout:
            self.trip(f"heartbeat_lost_{1e3 * (now - self.last_hb):.0f}ms", now)
        elif self.state == "yielded" and now - self.last_hb > 1.0:
            self.say("the bridge that yielded has left; the guard is idle")
            self.engaged = None
            self.set("idle", "-", "-", now)
        if key in ("s", "S", " "):
            others = self.foreign()
            if others:
                self.say(f"NOT tripping: another node commands the robot ({others}). Stop it with the robot's own gamepad "
                         "(L2+R2+Create = damping, L1+R1+Create = zero torque) or the e-stop remote")
            else:
                self.trip("operator_key", now)
        elif key in ("r", "R") and self.state == "tripped":
            self.engaged = None
            self.set("idle", "-", "-", now)
            self.say("released by the operator: the guard is silent; the robot keeps the stop command until somebody commands it")
        elif key in ("q", "Q", "\x03"):
            return False
        if self.state == "tripped" and now >= self.next_pub:
            self.next_pub = now + 0.002 if now - self.next_pub > 0.002 else self.next_pub + 0.002
            self.publish_stop()
        if now >= self.next_graph:
            self.next_graph = now + 0.5
            self.reach = wire.command_reach(self.node, self.a.reliable_commands)
            if self.state == "tripped":
                self.foreign_seen = self.foreign_seen + 1 if self.foreign() else 0
                if self.foreign_seen >= 2:               # twice in a row: a node that has just joined is nameless for a moment
                    others = self.foreign()
                    self.engaged = None
                    self.set("idle", "-", "-", now)
                    self.say(f"another node now publishes on the command topics ({others}): the guard goes silent instead "
                             "of fighting it")
        if now >= self.next_status:
            self.status(now)
        if now >= self.next_line:
            self.next_line = now + self.a.print_every
            link = "state stream alive" if now - self.last_leg < 0.5 else "NO joint state from the robot"
            extra = f", {self.sent} stop commands sent" if self.state == "tripped" else ""
            self.say(f"{self.state}{'' if self.session == '-' else ' ' + self.session}{extra}; {link}. s / space = stop now, q = quit")
        return True

    def quit(self) -> None:
        """Leaving while watching a bridge: tell it first (a "tripped" status with reason "quit": the bridge stops the robot
        and its control loop gets a CommsError, so that nothing commands on unguarded), then send the stop command for
        QUIT_STOP_S."""
        if self.state == "watching":
            self.say(f"quitting while watching session {self.session}: the bridge is told to stop, and the stop command is sent "
                     f"for {QUIT_STOP_S:.1f} s")
            self.set("tripped", self.session, "quit", time.monotonic())
            end = time.monotonic() + QUIT_STOP_S
            while time.monotonic() < end:
                self.publish_stop()
                time.sleep(0.002)
        elif self.state == "tripped":
            self.say("quitting while tripped: the robot keeps the stop command (the last one it received)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=0.1, help="heartbeat gap (s) that trips the guard")
    ap.add_argument("--kd", type=float, default=None, help="override uniform damping of the stop command (default: native per-joint DAMPING_DEFAULT)")
    ap.add_argument("--reliable-commands", action="store_true", help="publish RELIABLE (as the bridge, when it needs that)")
    ap.add_argument("--print-every", type=float, default=10.0, help="seconds between status lines")
    ap.add_argument("--allow-quiet-publisher", action="append", default=[], metavar="NODE",
                    help="the same vendor node(s) given to check / the back-end (a running bridge also sends its own list)")
    ap.add_argument("--log", default=os.path.join(tempfile.gettempdir(), f"retone_x2_guard_{os.getpid()}.log"),
                    help="where the output goes if this terminal is closed")
    a = ap.parse_args(argv)
    wire.interrupt_on_signals()
    # A closed terminal / dropped SSH link must not end the guard: it keeps watching and writes to its log file.
    signal.signal(signal.SIGHUP, lambda *_: wire.mute_output(a.log))
    rclpy = wire.ros_init()
    wire.self_test()
    guard = Guard(a, rclpy)
    keys = Keys()
    guard.say(f"ready on ROS domain {os.environ.get('ROS_DOMAIN_ID', '0')}: waiting for a bridge. Keys: s / space = stop now, "
              f"r = release after a trip, q = quit. If this terminal closes, the guard keeps running and writes to {a.log}. "
              "Not covered: this PC freezing or the cable coming out - keep the robot's e-stop remote in hand")
    try:
        while True:
            guard.waiter.wait(0.002 if guard.state != "tripped" else 0.001)
            if not guard.step(time.monotonic(), keys.get()):
                break
    except KeyboardInterrupt:
        pass
    finally:
        keys.restore()
        guard.quit()
        wire.ros_shutdown(rclpy, guard.node)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
