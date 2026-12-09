"""Take / give back low-level control of an AgiBot X2 through the vendor's system-state services.

    python -m retone_deploy.robots.x2.mode              # dry run: report who controls the robot, change nothing
    python -m retone_deploy.robots.x2.mode --take       # system state -> Develop_MC (native motion control stopped)
    python -m retone_deploy.robots.x2.mode --release    # system state -> Ready (-> Business): native control back

Background (AimDK documentation 5.6 "系统模式与开发者模式").  The robot runs in a system mode; "Develop_MC"
stops the vendor's motion controller ("停用智元原生运动控制 ... 开发者可以直接给ethercat模块发送数据进行机器人全身控制").
The request is asynchronous: MigrateSystemState only says that the migration was accepted; it is complete
when GetSystemState reports the target state with status IN_READY (seconds to tens of seconds).  "完成开发后，
务必将机器切换回Ready 状态，或者整机重启".  The vendor's own RL deployment uses the other way, on the robot's
motion-control computer: `aima em stop-app mc` (back: `aima em start-app mc`); this tool prints both.

The dry run asks GetSystemState and GetMcAction (services on the robot are known to answer slowly or not
at all across computers, so every call is retried and the 1 Hz topic /aima/sm/system_state is read as
well) and looks at who publishes on the four command topics.  That last fact is what the bridge goes by:
nobody but our own nodes may publish there.

WHEN THE MOTION CONTROLLER STOPS, the joints keep the last command it sent.  Take control only with the
robot hanging on the hoist and switched to damping (gamepad L2+R2+Create) or zero torque (L1+R1+Create).
--take refuses when the controller reports a standing or walking mode.  After --take the robot's gamepad
no longer stops the robot through its controller (the bridge answers its damping request instead, see
bridge.py), so the hoist and the e-stop remote are the operator's means.
"""
from __future__ import annotations

import argparse
import time

from retone_deploy.robots.x2 import hal, wire

SAFE_ACTIONS = ("PASSIVE_DEFAULT", "DAMPING_DEFAULT")
ALTERNATIVE = ("the vendor's alternative, on the robot's motion-control computer: `ssh <user>@10.0.1.40 'aima em get-app mc'` shows "
               "the controller, `aima em stop-app mc` stops it, `aima em start-app mc` brings it back (a reboot does too)")


class Client:
    def __init__(self, rclpy):
        from aimdk_msgs.msg import SmSystemState
        from aimdk_msgs.srv import GetMcAction, GetSystemState, MigrateSystemState
        self.rclpy = rclpy
        self.node = rclpy.create_node("retone_x2_mode")
        self.types = (GetSystemState, MigrateSystemState, GetMcAction)
        self.get_state = self.node.create_client(GetSystemState, hal.SRV_GET_SYSTEM_STATE)
        self.migrate = self.node.create_client(MigrateSystemState, hal.SRV_MIGRATE_SYSTEM_STATE)
        self.get_action = self.node.create_client(GetMcAction, hal.SRV_GET_MC_ACTION)
        self.heard = None                     # newest /aima/sm/system_state (this node is spun, so a plain callback)
        self.node.create_subscription(SmSystemState, hal.SYSTEM_STATE_TOPIC, lambda msg: setattr(self, "heard", msg),
                                      wire.qos(reliable=False, depth=5))

    def call(self, client, request, attempts: int = 3, timeout: float = 4.0):
        """A service call with retries; None when the service is absent or silent."""
        for _ in range(attempts):
            if not client.wait_for_service(timeout_sec=1.5):
                continue
            future = client.call_async(request)
            self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
            if future.done() and future.exception() is None:
                return future.result()
            future.cancel()
        return None

    def _stamped(self, request):
        now = self.node.get_clock().now().to_msg()
        header = request.header if hasattr(request, "header") else request.request
        header.header.stamp = now
        return request

    def system_state(self):
        """(state name, status value, source) or None."""
        r = self.call(self.get_state, self._stamped(self.types[0].Request()))
        if r is not None and r.cur_state:
            return r.cur_state, int(r.curr_status.value), "service"
        self.heard = None
        end = time.monotonic() + 2.5
        while time.monotonic() < end and self.heard is None:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return None if self.heard is None else (self.heard.cur_state, int(self.heard.cur_status.value), "topic")

    def mc_action(self):
        r = self.call(self.get_action, self._stamped(self.types[2].Request()), attempts=2, timeout=3.0)
        return None if r is None else (r.info.action_desc or str(r.info.current_action.value))

    def commanders(self) -> dict:
        """Publishers on the command topics other than the guard (a bridge of ours counts: it commands)."""
        return wire.foreign_command_publishers(self.node, (hal.NODE_GUARD,))

    def guard_state(self):
        """The guard's status, or None when no guard is heard within 1 s."""
        from std_msgs.msg import String
        got = []
        sub = self.node.create_subscription(String, hal.GUARD_TOPIC, lambda m: got.append(m.data),
                                            wire.qos(reliable=True, depth=1, latched=True))
        end = time.monotonic() + 1.0
        while time.monotonic() < end and not got:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        self.node.destroy_subscription(sub)
        return wire.parse_json(got[-1]) if got else None

    def report(self) -> tuple:
        state = self.system_state()
        action = self.mc_action()
        others = self.commanders()
        mc_alive = self.node.count_publishers(hal.MC_STATE_TOPIC)
        print("system state: " + (f"{state[0]} (status {state[1]}{'' if state[1] == 1 else ', not ready'}; from the {state[2]})"
                                  if state else "no answer from GetSystemState and nothing on " + hal.SYSTEM_STATE_TOPIC))
        print("native motion controller: " + (f"answers, mode {action}" if action else "its mode service does not answer")
              + (f"; publishes its state on {hal.MC_STATE_TOPIC}" if mc_alive else "; no state topic"))
        if others:
            print("command topics: published by " + "; ".join(f"{t}: {n}" for t, n in others.items()))
            print("=> low-level control is NOT possible now: another node commands the motors.")
        else:
            print("command topics: nobody but our own nodes publishes")
            print("=> low-level control is possible" + ("" if state and state[0] == "Develop_MC" else
                                                        " (the controller seems stopped although the system state is not Develop_MC: "
                                                        "`aima em stop-app mc`?)"))
        return state, action, others


def migrate(client: Client, target: str, timeout: float) -> bool:
    """One MigrateSystemState request (it is not idempotent: a repeated request may start a second migration), then
    polling the state.  A request that got no answer may still have been accepted, so the state is polled anyway."""
    r = client.call(client.migrate, _with_state(client, target), attempts=1, timeout=8.0)
    if r is None:
        print(f"MigrateSystemState did not answer; it may still have been accepted - watching the system state. {ALTERNATIVE}")
    elif int(r.header.status.value) != 1:
        print(f"FAIL: the robot refused the migration to {target}: {r.header.message or 'status ' + str(r.header.status.value)}")
        return False
    else:
        print(f"migration to {target} accepted{' (' + r.header.message + ')' if r.header.message else ''}; waiting for it to complete ...",
              flush=True)
    done = (target,) if target != "Ready" else ("Ready", "Business")            # Ready moves on to Business by itself
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        time.sleep(1.0)
        state = client.system_state()
        if state is None:
            continue
        print(f"   {state[0]} (status {state[1]})", flush=True)
        if state[0] in done and state[1] == 1:
            return True
    print(f"FAIL: the system state did not reach {target} within {timeout:.0f} s")
    return False


def _with_state(client: Client, target: str):
    request = client._stamped(client.types[1].Request())
    request.state = target
    return request


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--take", action="store_true", help="stop the native motion controller (system state Develop_MC)")
    what.add_argument("--release", action="store_true", help="give control back (system state Ready)")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--force", action="store_true", help="--take although the controller's mode is unknown or not damping / zero torque")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for the migration")
    a = ap.parse_args(argv)
    rclpy = wire.ros_init()
    client = Client(rclpy)
    time.sleep(1.5)                                   # discovery
    try:
        state, action, others = client.report()
        if not (a.take or a.release):
            print(f"(dry run: nothing was changed.  --take / --release switch the system state; {ALTERNATIVE})")
            return 0 if not others else 3
        if a.take:
            if state and state[0] == "Develop_MC" and state[1] == 1 and not others:
                print("already in Develop_MC: nothing to do")
                return 0
            if action not in SAFE_ACTIONS and not a.force:
                print(f"REFUSED: the motion controller's mode is {action or 'unknown'}, not damping / zero torque. Stopping it now leaves "
                      "the joints on its last command. Hang the robot on the hoist, press L2+R2+Create (damping) on its gamepad, and "
                      "run this again (--force overrides when the mode service does not answer and you have checked by hand).")
                return 2
            if not a.yes and input("The robot hangs on the hoist, is in damping / zero torque, and nobody is within reach? "
                                   "Type 'take' to stop its motion controller: ").strip().lower() != "take":
                return 1
            if not migrate(client, "Develop_MC", a.timeout):
                return 2
            end = time.monotonic() + 10.0
            while client.commanders() and time.monotonic() < end:
                time.sleep(0.5)
            others = client.commanders()
            if others:
                print(f"FAIL: the state is Develop_MC but the command topics are still published by {others}")
                return 2
            print("OK: Develop_MC, nobody publishes on the command topics. Low-level control is ours; the joints keep the "
                  "controller's last command until the first one of ours. Give control back with --release or a reboot.")
            return 0
        bridges = sorted({n for names in others.values() for n in names if hal.is_bridge_node(n)})
        if bridges:
            print(f"REFUSED: a bridge of ours still publishes on the command topics ({bridges}): end that program first")
            return 2
        guard = client.guard_state()
        if guard is not None and guard.get("state") in ("tripped", "watching"):
            print(f"REFUSED: the guard is {guard.get('state')} (it would send the stop command next to the native controller): "
                  "press r in its terminal or quit it first")
            return 2
        if state and state[0] in ("Ready", "Business") and state[1] == 1:
            print(f"already in {state[0]}: native controller is active")
            return 0
        if not a.yes and input("No program of ours is commanding the robot any more (the bridge has left)? Type 'release': "
                               ).strip().lower() != "release":
            return 1
        if not migrate(client, "Ready", a.timeout):
            return 2
        print("OK: the native system is back (use the robot's gamepad as usual).")
        return 0
    finally:
        client.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
