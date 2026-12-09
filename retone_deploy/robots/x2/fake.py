"""A fake AgiBot X2 on ROS 2: a MuJoCo plant that speaks the vendor's low-level HAL topics, in real time.

Purpose: rehearse the REAL back-end (bridge, guard, checks, jog) on the development PC before anybody stands
in front of the robot.  What a real X2 with its motion controller stopped offers, and nothing more:

  * /aima/hal/joint/{leg,waist,arm,head}/state (aimdk_msgs/JointStateArray, 500 Hz, head 333 Hz) and
    /aima/hal/imu/{torso,chest}/state (sensor_msgs/Imu, 500 Hz), BEST_EFFORT + TRANSIENT_LOCAL;
  * /aima/hal/joint/*/command: the LATEST command of each group is applied by a drive-side PD law
    (tau = stiffness (position - q) + damping (velocity - dq) + effort, clipped to the joint's torque limit)
    on every 1 ms physics step.  There is NO watchdog, faithfully: when the commanding process dies, the
    last command stays active.  Before the first command the joints are free (the robot hangs limp);
  * /aima/hal/pmu/state and /aima/sm/system_state at 1 Hz, the GetSystemState / MigrateSystemState services,
    and with --mc a stand-in for the native motion controller (a node "mc" that publishes zero-torque commands
    on the four command topics until the system state is migrated to Develop_MC).

    terminal 1:  python -m retone_deploy.robots.x2.guard
    terminal 2:  python -m retone_deploy.robots.x2.fake
    terminal 3:  python -m retone_deploy.robots.x2.check            (read-only)
                 python -m retone_deploy.robots.x2.jog --fake --joint left_knee_joint

Run it with ROS_LOCALHOST_ONLY=1 and a private ROS_DOMAIN_ID so that it can never talk to a robot; it also
announces itself on /retone/x2/fake, and the bridge refuses a fake robot when it was asked for the real one
(and the other way round).

Model: the vendor's MuJoCo description of the X2 Ultra "-N" (model/X2-Ultra.xml = X2_URDF v1.4.0, unchanged)
plus a floor; another XML can be given with --xml.  When the vendor's STL meshes are not next to the XML the
visual meshes are dropped and the seven collision meshes are replaced by capsules / boxes (masses and inertias
are explicit in the XML, so the dynamics do not change).

A virtual hoist (a 1 m rope to the shoulder line, pulling only along the rope) carries the robot.  With
--lower-after S it is lowered S seconds after the first command with gains.  The fake robot can also play the
operator: --press-go-every / --press-stop-after press the gamepad buttons on /joy, --rehoist lifts the robot
back after 2 s of the stop command, --tilt-at tilts the hanging robot forward by hand (for the IMU frame check).

Faults for rehearsals (--fault NAME[@SECONDS], repeatable; without @ from the start):
    drop:<leg|waist|arm|head|imu>   that stream stops          freeze            every stream stops
    length:<group>:<n>              wrong array length          names:<group>     two joint names swapped
    foreign                         a second node publishes on the leg command topic
    imu:<rx180|ry180|rz180|rz90|rz-90>   the IMU data is in a rotated sensor frame
    imu-inverse                     the quaternion is world-to-body
    error:<group>:<value>           DomainErrorState            joint-error:<group>   a joint error code
    range:<joint>                   that joint reports a position 1 rad beyond its limit
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from retone_deploy.mathx import qmat, qmul, qnorm
from retone_deploy.robots.x2 import hal, wire

MODEL_XML = Path(__file__).resolve().parent / "model" / "X2-Ultra.xml"
# Stand-ins for the collision meshes of the vendor model (link frame): used only when the STL files are absent.
MESH_STANDINS = {
    "left_knee_link": dict(type="capsule", fromto="0 0 -0.03 -0.01 0 -0.25", size="0.04"),
    "right_knee_link": dict(type="capsule", fromto="0 0 -0.03 -0.01 0 -0.25", size="0.04"),
    "torso_link": dict(type="box", pos="0 0 0.14", size="0.08 0.10 0.13"),      # ends below the neck: the head must stay free
    "left_elbow_link": dict(type="capsule", fromto="0 0 -0.02 -0.014 0 -0.11", size="0.035"),
    "right_elbow_link": dict(type="capsule", fromto="0 0 -0.02 -0.014 0 -0.11", size="0.035"),
    "left_wrist_roll_link": dict(type="sphere", pos="0 0 -0.07", size="0.04"),
    "right_wrist_roll_link": dict(type="sphere", pos="0 0 -0.07", size="0.04"),
}
NOISE = dict(q=0.0005, dq=0.02, gyro=0.01, att=0.005, tau=0.01, acc=0.003)      # the D1 sensor errors of sim.py
CLASSES = ("passive", "stop", "active", "other")


def load_model(mujoco, xml_path):
    """The X2 MJCF with a floor.  Visual meshes are dropped and collision meshes replaced when the STL files
    are missing; the mesh directory is made absolute so that the XML can be compiled from a string."""
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    meshdir = xml_path.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    files = [m.get("file") for m in root.iter("mesh") if m.get("file")]
    have_meshes = bool(files) and all((meshdir / f).exists() for f in files)
    if have_meshes:
        compiler.set("meshdir", str(meshdir))
    else:
        for asset in root.findall("asset"):
            for mesh in asset.findall("mesh"):
                asset.remove(mesh)
        for default in root.iter("default"):
            for geom in default.findall("geom"):
                if geom.get("type") == "mesh":
                    del geom.attrib["type"]
        for body in root.iter("body"):
            for geom in body.findall("geom"):
                if geom.get("mesh") is None:
                    continue
                name = geom.get("mesh")
                if geom.get("class") == "collision":
                    if name not in MESH_STANDINS:
                        raise ValueError(f"{xml_path}: collision mesh {name!r} has no stand-in and its STL file is missing")
                    for key in ("mesh", "type", "pos", "quat"):
                        geom.attrib.pop(key, None)
                    geom.attrib.update(MESH_STANDINS[name])
                else:
                    body.remove(geom)
    world = root.find("worldbody")
    if not any(g.get("type") == "plane" for g in world.findall("geom")):
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", rgba="0.4 0.5 0.6 1")
        ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def cross3(a, b) -> np.ndarray:
    """a x b for 3-vectors; np.cross costs about 50 us a call, and the physics loop needs several per millisecond."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))


def parse_faults(items) -> list:
    """['drop:imu@3', 'foreign'] -> [(name, [args], start seconds)]."""
    out = []
    for item in items or ():
        spec, _, at = item.partition("@")
        name, *args = spec.split(":")
        known = ("drop", "freeze", "length", "names", "foreign", "imu", "imu-inverse", "error", "joint-error", "range")
        if name not in known:
            raise SystemExit(f"unknown fault {name!r}; known: {', '.join(known)}")
        out.append((name, args, float(at) if at else 0.0))
    return out


class FakeX2:
    def __init__(self, a, rclpy):
        import mujoco
        from aimdk_msgs.msg import JointCommandArray, JointStateArray, PmuState, SmSystemState
        from sensor_msgs.msg import Imu, Joy
        from std_msgs.msg import String
        self.mj, self.a, self.rclpy = mujoco, a, rclpy
        self.Joy, self.PmuState, self.SmSystemState, self.JointCommandArray = Joy, PmuState, SmSystemState, JointCommandArray
        self.model = load_model(mujoco, a.xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        self.dt = float(m.opt.timestep)
        self.qadr = np.asarray([int(m.joint(n).qposadr[0]) for n in hal.JOINTS])
        self.vadr = np.asarray([int(m.joint(n).dofadr[0]) for n in hal.JOINTS])
        act = {int(m.actuator_trnid[i][0]): i for i in range(m.nu)}
        self.act = np.asarray([act[int(m.joint(n).id)] for n in hal.JOINTS])
        self.tau_max = hal.TAU_LIMIT.copy()
        self._check_tables()
        self.pelvis = int(m.body("pelvis").id)
        self.torso = int(m.body("torso_link").id)
        self.r_imu = np.asarray(hal.IMU_POS)
        self.weight = float(sum(m.body_mass)) * 9.81
        self.stand_z = self._stand_height(hal.STAND_Q)
        # hanging: 20 cm above the floor (before the rope stretches by about 9 cm), joints nearly straight
        self.q_hang = np.clip(0.2 * hal.STAND_Q, hal.Q_LOWER + 0.02, hal.Q_UPPER - 0.02)
        d.qpos[:] = 0.0
        d.qpos[2], d.qpos[3] = self.stand_z + 0.20, 1.0
        d.qpos[self.qadr] = self.q_hang
        mujoco.mj_forward(m, d)
        self.qpos_hang = d.qpos.copy()
        self.rope_len = 1.0
        self.attach_local = np.array([0.0, 0.0, 0.35])
        attach = d.xpos[self.torso] + d.xmat[self.torso].reshape(3, 3) @ self.attach_local
        self.anchor = attach + np.array([0.0, 0.0, self.rope_len])
        self.anchor_z0 = float(self.anchor[2])
        self.hoist_on, self.tension, self.tension_prev = True, 1.0, 1.0
        self.slack_steps = self.load_steps = 0
        self.slack_t = self.loaded_t = self.damp_t = self.first_active_t = None
        self.cycle = 1
        self.rng = np.random.default_rng(a.seed)
        self.noise = NOISE if a.noise else {k: 0.0 for k in NOISE}
        # the latest command of every group, robot order; before the first one the joints are free
        self.cmd_q, self.cmd_dq, self.cmd_tau = np.zeros(hal.NJ), np.zeros(hal.NJ), np.zeros(hal.NJ)
        self.cmd_kp, self.cmd_kd = np.zeros(hal.NJ), np.zeros(hal.NJ)
        self.cls = {g: None for g in hal.GROUPS}              # class of the newest command per group
        self.cls_count = {g: dict.fromkeys(CLASSES, 0) for g in hal.GROUPS}
        self.cmd_count = dict.fromkeys(hal.GROUPS, 0)
        self.cmd_last = dict.fromkeys(hal.GROUPS, 0.0)
        self.cmd_gap = dict.fromkeys(hal.GROUPS, 0.0)
        self.bad_cmd = 0
        self.echo_seq = 0                                     # tick echoed by the newest leg command
        self.leg_sent = {}                                    # leg state sequence -> (wall time, sim time) of its publication
        self.lat_wall, self.lat_sim = [], []
        self._v_prev, self._w_prev = np.zeros(3), np.zeros(3)
        self._tau_acc, self._tau_n, self._tau_mean = np.zeros(hal.NJ), 0, np.zeros(hal.NJ)
        self._vel6 = np.zeros(6)
        self._rate, self._lat = dict.fromkeys(hal.GROUPS, 0.0), None      # for the status line
        self.t = 0.0
        self.faults = parse_faults(a.fault)
        self.buttons = [0] * 8
        self.log = open(a.log, "w") if a.log else None
        self.viewer = None
        if a.viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(m, d)

        # ---- ROS side
        self.node = rclpy.create_node(hal.NODE_FAKE)
        state_pub_qos = wire.qos(reliable=False, depth=10, latched=True)      # BEST_EFFORT + TRANSIENT_LOCAL, as documented
        self.state_pub = {g: self.node.create_publisher(JointStateArray, hal.state_topic(g), state_pub_qos) for g in hal.GROUPS}
        self.imu_pub = self.node.create_publisher(Imu, hal.IMU_TOPIC, state_pub_qos)
        self.chest_pub = self.node.create_publisher(Imu, hal.IMU_CHEST_TOPIC, state_pub_qos)
        self.cmd_sub = {g: wire.Polled(self.node, JointCommandArray, hal.command_topic(g),
                                       wire.qos(reliable=a.command_qos == "reliable", depth=10)) for g in hal.GROUPS}
        self.joy_pub = self.node.create_publisher(Joy, hal.JOY_TOPIC, wire.qos(reliable=True, depth=10))
        self.pmu_pub = self.node.create_publisher(PmuState, hal.PMU_TOPIC, wire.qos(reliable=False, depth=1, latched=True))
        self.sm_pub = self.node.create_publisher(SmSystemState, hal.SYSTEM_STATE_TOPIC, wire.qos(reliable=False, depth=1, latched=True))
        self.marker = self.node.create_publisher(String, hal.FAKE_TOPIC, wire.qos(reliable=True, depth=1, latched=True))
        self.marker.publish(String(data="fake X2 (MuJoCo)"))
        self.state_writer = {g: wire.JointStateWriter(self._names(g), "") for g in hal.GROUPS}
        self.imu_writer, self.chest_writer = wire.ImuWriter("base_link"), wire.ImuWriter("base_link")
        self.seq = dict.fromkeys(hal.GROUPS, 0)
        self.epoch_ns = time.time_ns()                        # the robot clock = this + simulation time
        self.joint_div = max(1, int(round(1.0 / (a.joint_hz * self.dt))))
        self.head_div = max(1, int(round(1.0 / (a.head_hz * self.dt))))
        self.imu_div = max(1, int(round(1.0 / (a.imu_hz * self.dt))))
        self.system_state = "Business" if a.mc else "Develop_MC"
        self.system_status = 1                                # IN_READY
        self.mc_node = self.mc_pubs = self.mc_state_pub = None
        self.intruder = None
        self._services()
        if a.mc_idle:
            self._start_mc(idle=True)
        elif a.mc:
            self._start_mc()

    # ------------------------------------------------------------------ model helpers
    def _check_tables(self) -> None:
        """hal.py's joint ranges and torque limits are those of this model (they are typed in there)."""
        m = self.model
        for i, name in enumerate(hal.JOINTS):
            lo, hi = m.jnt_range[m.joint(name).id]
            frc = float(m.actuator_ctrlrange[self.act[i]][1])
            if abs(lo - hal.Q_LOWER[i]) > 1e-6 or abs(hi - hal.Q_UPPER[i]) > 1e-6 or abs(frc - hal.TAU_LIMIT[i]) > 1e-6:
                raise SystemExit(f"{name}: model range [{lo}, {hi}] / torque {frc} differ from hal.py "
                                 f"[{hal.Q_LOWER[i]}, {hal.Q_UPPER[i]}] / {hal.TAU_LIMIT[i]} (another robot variant?)")

    def _stand_height(self, q) -> float:
        """Pelvis height at which the lowest foot contact sphere of the upright robot touches the floor."""
        mj, m = self.mj, self.model
        d = mj.MjData(m)
        d.qpos[:] = 0.0                                   # the model's own initial pose has the pelvis at 0.68 m
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = q
        mj.mj_forward(m, d)
        low = min(float(d.geom_xpos[g][2] - m.geom_size[g][0]) for g in range(m.ngeom)
                  if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g])
        return -low

    def _names(self, group: str) -> list:
        names = list(hal.GROUP_JOINTS[group])
        for name, args, _ in self.faults:
            if name == "names" and args and args[0] == group:
                names[0], names[1] = names[1], names[0]
        return names

    def _fault(self, name: str, now: float):
        """Arguments of the active fault `name` (None when it is not active)."""
        for n, args, at in self.faults:
            if n == name and now >= at:
                return args
        return None

    def _faults(self, name: str, now: float) -> list:
        return [args for n, args, at in self.faults if n == name and now >= at]

    def _event(self, **kw) -> None:
        if self.log is not None:
            kw["mono"] = time.monotonic()
            self.log.write(json.dumps(kw) + "\n")
            self.log.flush()

    # ------------------------------------------------------------------ services, native controller stand-in
    def _services(self) -> None:
        """System-state services (and, with --mc, the stand-in controller) on their own node, spun in a thread:
        they are called a few times per session, far from the physics loop's rate."""
        from aimdk_msgs.srv import GetMcAction, GetSystemState, MigrateSystemState
        self.svc_node = self.rclpy.create_node("x2_sm_fake")
        self._migrating = None

        def get_state(_request, response):
            response.header.status.value = 1
            response.cur_state = self.system_state
            response.curr_status.value = self.system_status
            return response

        def migrate(request, response):
            target = request.state
            if target not in ("Develop_MC", "Ready") or self.system_status != 1:
                response.header.status.value = 2
                response.header.message = f"cannot migrate to {target!r} now"
                return response
            response.header.status.value = 1
            if (target == "Develop_MC") == (self.system_state == "Develop_MC"):
                response.header.message = "already in target state, will skip"
                return response
            self.system_status = 2                        # IN_MOVE until the physics loop finishes the migration
            self._migrating = (target, time.monotonic() + 2.0)
            return response

        def get_action(_request, response):
            response.info.current_action.value = hal.MC_ACTION_DAMPING
            response.info.action_desc = "DAMPING_DEFAULT"
            response.info.status.value = 100
            return response

        self.svc_node.create_service(GetSystemState, hal.SRV_GET_SYSTEM_STATE, get_state)
        self.svc_node.create_service(MigrateSystemState, hal.SRV_MIGRATE_SYSTEM_STATE, migrate)
        self._get_action = (GetMcAction, get_action)
        from rclpy.executors import SingleThreadedExecutor
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.svc_node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def _start_mc(self, idle: bool = False) -> None:
        """The native motion controller as far as the HAL user can see it: a node named "mc" with publishers on
        the four command topics (it sends zero-torque commands), its state topic and its mode services.  idle: alive
        but not commanding (no command publishers), as after a failed or partial stop."""
        from aimdk_msgs.msg import McCommonState
        from aimdk_msgs.srv import SetMcAction
        self.mc_node = self.rclpy.create_node("mc")
        self.mc_pubs = None if idle else {g: self.mc_node.create_publisher(self.JointCommandArray, hal.command_topic(g), wire.command_qos())
                                          for g in hal.GROUPS}
        self.mc_state_pub = self.mc_node.create_publisher(McCommonState, hal.MC_STATE_TOPIC, wire.qos(reliable=False, depth=1))
        self.mc_bytes = {g: wire.JointCommandWriter(hal.GROUP_JOINTS[g]).pack(*([[0.0] * len(hal.GROUP_JOINTS[g])] * 4))
                         for g in hal.GROUPS}
        self.mc_service = self.mc_node.create_service(self._get_action[0], hal.SRV_GET_MC_ACTION, self._get_action[1])
        self.mc_set_service = self.mc_node.create_service(SetMcAction, hal.SRV_SET_MC_ACTION, self._set_action)
        self.executor.add_node(self.mc_node)
        self.McCommonState = McCommonState
        print("   [fake X2] native motion controller stand-in is running (node 'mc'"
              + (", idle: it does not publish commands)" if idle else " publishes on the command topics)"), flush=True)

    @staticmethod
    def _set_action(_request, response):
        response.response.status.value = 1
        return response

    def _stop_mc(self) -> None:
        self.executor.remove_node(self.mc_node)
        self.mc_node.destroy_node()
        self.mc_node = self.mc_pubs = self.mc_state_pub = None
        print("   [fake X2] native motion controller stand-in stopped", flush=True)

    def _system(self, now: float, step: int) -> None:
        """Low-rate housekeeping from the physics loop: migrations, 1 Hz topics, the stand-in controller."""
        if self._migrating is not None and now >= self._migrating[1]:
            target, self._migrating = self._migrating[0], None
            if target == "Develop_MC":
                if self.mc_node is not None:
                    self._stop_mc()
                self.system_state = "Develop_MC"
            else:
                if self.mc_node is None:
                    self._start_mc()
                self.system_state = "Business"                # Ready moves on to Business by itself
            self.system_status = 1
            print(f"   [fake X2] system state is now {self.system_state}", flush=True)
        if self.mc_pubs is not None and step % 2 == 0:
            for g in hal.GROUPS:
                self.mc_pubs[g].publish(self.mc_bytes[g])
            if step % 100 == 0:
                self.mc_state_pub.publish(self.McCommonState())
        if step % 1000 == 0:
            sm = self.SmSystemState()
            sm.cur_state, sm.cur_status.value = self.system_state, self.system_status
            self.sm_pub.publish(sm)
            pmu = self.PmuState()
            pmu.battery_remaining_capacity_percentage, pmu.battery_voltage, pmu.battery_temperature = 80, 50.4, 31.0
            self.pmu_pub.publish(pmu)

    # ------------------------------------------------------------------ commands
    def _take_commands(self, now: float) -> None:
        for g in hal.GROUPS:
            sub = self.cmd_sub[g]
            while True:
                buf = sub.take()
                if buf is None:
                    break
                try:
                    _, seq, _, pos, vel, eff, kp, kd, _ = wire.decode_joint_command(buf)
                except Exception:
                    self.bad_cmd += 1
                    continue
                sl = hal.GROUP_SLICE[g]
                if len(pos) != sl.stop - sl.start:
                    self.bad_cmd += 1                     # a real HAL cannot apply an array of the wrong length either
                    continue
                self.cmd_q[sl], self.cmd_dq[sl], self.cmd_tau[sl], self.cmd_kp[sl], self.cmd_kd[sl] = pos, vel, eff, kp, kd
                self.cmd_count[g] += 1
                if self.cmd_last[g]:
                    self.cmd_gap[g] = max(self.cmd_gap[g], now - self.cmd_last[g])
                self.cmd_last[g] = now
                kp_max, kd_max, kd_min, ff = max(kp), max(kd), min(kd), max(abs(x) for x in eff)
                cls = ("active" if kp_max > 0.0 else "passive" if kd_max == 0.0 and ff == 0.0
                       else "stop" if kd_min > 0.0 and ff == 0.0 else "other")
                self.cls_count[g][cls] += 1
                if cls != self.cls[g]:
                    self._event(ev="cls", sim=self.t, group=g, cls=cls, prev=self.cls[g], kp_max=kp_max, kd=kd_max)
                    self.cls[g] = cls
                if cls == "active" and self.first_active_t is None:
                    self.first_active_t = now
                if g == "leg" and seq and seq != self.echo_seq:
                    # first arrival of the answer to the sensor packet that closed with leg sample `seq`
                    self.echo_seq = seq
                    sent = self.leg_sent.get(seq)
                    if sent is not None:
                        self.lat_wall.append(1e3 * (now - sent[0]))
                        self.lat_sim.append(1e3 * (self.t - sent[1]))

    # ------------------------------------------------------------------ operator and hoist
    def _operator(self, now: float) -> None:
        """Scripted operator: gamepad buttons on /joy, tilting the hanging robot, lifting it back onto the hoist."""
        a = self.a
        buttons = [0] * 8
        ref = self.slack_t if self.slack_t is not None else (self.first_active_t if a.lower_after < 0 else None)
        if ref is not None:
            since = now - ref
            if a.press_go_every > 0 and since > 1.0 and (since % a.press_go_every) < 0.3:
                buttons[hal.JOY_GO_BUTTONS[0]] = 1
            if a.press_stop_after > 0 and self.cycle == a.press_stop_cycle and a.press_stop_after < since < a.press_stop_after + 0.3:
                buttons[hal.JOY_STOP_BUTTONS[-1]] = 1
        if a.joy and (buttons != self.buttons or int(self.t / self.dt) % 50 == 0):       # on change and at 20 Hz, like joy_node
            if buttons != self.buttons:
                self._event(ev="joy", sim=self.t, buttons=buttons)
            msg = self.Joy()
            msg.axes, msg.buttons = [0.0] * 6, buttons
            self.joy_pub.publish(msg)
        self.buttons = buttons
        stopped = self.first_active_t is not None and all(self.cls[g] in ("stop", "passive") for g in hal.GROUPS)
        self.damp_t = (self.damp_t or now) if stopped else None
        if a.rehoist and not self.hoist_on and self.damp_t is not None and now - self.damp_t > 2.0:
            d = self.data
            d.qpos[:], d.qvel[:] = self.qpos_hang, 0.0
            self.mj.mj_forward(self.model, d)
            self.anchor[2] = self.anchor_z0
            self.hoist_on, self.slack_steps, self.load_steps = True, 0, 0
            self.slack_t = self.loaded_t = self.damp_t = self.first_active_t = None
            self._v_prev[:], self._w_prev[:] = 0.0, 0.0
            self.cycle += 1
            self._event(ev="hoist", sim=self.t, what="rehoisted", cycle=self.cycle)
            print(f"   [fake X2] robot lifted back onto the hoist (cycle {self.cycle})", flush=True)

    def _tilt_target(self, now: float) -> float:
        """Forward pitch (rad) the operator's hands impose on the pelvis of the hanging robot right now."""
        if self.a.tilt_at <= 0:
            return 0.0
        x = (now - self.t_wall0 - self.a.tilt_at) / max(self.a.tilt_s, 1e-3)
        if not 0.0 < x < 1.0:
            return 0.0
        return math.radians(self.a.tilt_deg) * math.sin(math.pi * x) ** 2

    def _hoist(self, now: float) -> None:
        d, a = self.data, self.a
        d.xfrc_applied[self.torso] = 0.0
        d.xfrc_applied[self.pelvis] = 0.0
        self.tension_prev, self.tension = self.tension, 0.0
        if not self.hoist_on:
            return
        if a.lower_after >= 0 and self.first_active_t is not None and now - self.first_active_t > a.lower_after:
            self.anchor[2] -= a.lower_rate * self.dt                   # the operator lowers the robot
            self.slack_steps = self.slack_steps + 1 if self.tension_prev <= 0.0 else 0
            self.load_steps = self.load_steps + 1 if self.tension_prev < 0.15 * self.weight else 0
            if self.loaded_t is None and self.load_steps * self.dt > 0.2:
                self.loaded_t = now
                self._event(ev="hoist", sim=self.t, what="feet carry the robot")
                print(f"   [fake X2] feet carry the robot at t={self.t:.1f}s", flush=True)
            if self.slack_steps * self.dt > 0.5 or self.anchor_z0 - float(self.anchor[2]) > 0.40:
                self.hoist_on, self.slack_t = False, now
                self._event(ev="hoist", sim=self.t, what="slack")
                print(f"   [fake X2] hoist slack at t={self.t:.1f}s", flush=True)
                return
        R = d.xmat[self.torso].reshape(3, 3)
        arm = R @ self.attach_local
        rope = self.anchor - (d.xpos[self.torso] + arm)
        dist = float(np.linalg.norm(rope))
        if dist <= self.rope_len:                                       # a rope only pulls
            return
        u = rope / dist
        self.mj.mj_objectVelocity(self.model, d, self.mj.mjtObj.mjOBJ_BODY, self.torso, self._vel6, 0)     # world axes: rotation, translation
        v_attach = self._vel6[3:6] + cross3(self._vel6[0:3], arm)
        self.tension = max(0.0, 4000.0 * (dist - self.rope_len) - 300.0 * float(v_attach @ u))
        d.xfrc_applied[self.torso, 0:3] = self.tension * u
        lever = d.xpos[self.torso] + arm - d.xipos[self.torso]          # xfrc acts at the body's centre of mass
        d.xfrc_applied[self.torso, 3:6] = cross3(lever, self.tension * u)
        # While the rope carries weight the operator steadies the robot: a soft torque keeps the torso (the harness)
        # upright and facing forward.  For the IMU frame test (--tilt-at) the operator holds the hips instead and tilts
        # the pelvis forward by hand.
        if self.a.tilt_at > 0:
            body, Rb, k, c = self.pelvis, d.xmat[self.pelvis].reshape(3, 3), 400.0, 40.0
            w_world, pitch = Rb @ d.qvel[3:6], self._tilt_target(now)
        else:
            body, Rb, k, c = self.torso, R, 150.0, 15.0
            w_world, pitch = self._vel6[0:3], 0.0
        cp, sp = math.cos(pitch), math.sin(pitch)
        E = Rb @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]]).T
        rotvec = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        d.xfrc_applied[body, 3:6] += (-k * rotvec - c * w_world) * min(1.0, self.tension / 50.0)

    # ------------------------------------------------------------------ state publication
    def _publish_joints(self, group: str, now: float, stamp_ns: int, tau_mean) -> None:
        if self._fault("freeze", now) is not None or any(x and x[0] == group for x in self._faults("drop", now)):
            return
        a, d, sl, nz = self.a, self.data, hal.GROUP_SLICE[group], self.noise
        n = sl.stop - sl.start
        q = d.qpos[self.qadr[sl]] + nz["q"] * self.rng.standard_normal(n)
        dq = d.qvel[self.vadr[sl]] + nz["dq"] * self.rng.standard_normal(n)
        tau = tau_mean[sl] + nz["tau"] * self.tau_max[sl] * self.rng.standard_normal(n)
        for args in self._faults("range", now):
            if args and args[0] in hal.GROUP_JOINTS[group]:
                q[hal.GROUP_JOINTS[group].index(args[0])] = hal.Q_UPPER[hal.JOINTS.index(args[0])] + 1.0
        state = next((int(x[1]) for x in self._faults("error", now) if x and x[0] == group), 0)
        code = 0x21 if any(x and x[0] == group for x in self._faults("joint-error", now)) else 0
        self.seq[group] += 1
        seq = self.seq[group]
        writer = self.state_writer[group]
        length = next((int(x[1]) for x in self._faults("length", now) if x and x[0] == group), None)
        if length is not None:
            names = (self._names(group) + [f"extra_{i}_joint" for i in range(length)])[:length]
            pad = [0.0] * length
            writer = wire.JointStateWriter(names, "")
            q, dq, tau = (list(q) + pad)[:length], (list(dq) + pad)[:length], (list(tau) + pad)[:length]
        if a.stamp_jitter_us > 0:                                # time stamps are never exact: the bridge must not care
            stamp_ns += int(self.rng.normal(0.0, a.stamp_jitter_us * 1e3))
        buf = writer.pack(stamp_ns if a.stamps != "none" else 0, seq, stamp_ns if a.stamps == "meas" else 0, state, q, dq, tau, code)
        self.state_pub[group].publish(buf)
        if group == "leg":
            self.leg_sent[seq & 0xFFFFFFFF] = (time.monotonic(), self.t)
            if len(self.leg_sent) > 4096:
                for old in list(self.leg_sent)[:2048]:
                    del self.leg_sent[old]

    def _publish_imu(self, now: float, stamp_ns: int) -> None:
        if self._fault("freeze", now) is not None or any(x and x[0] == "imu" for x in self._faults("drop", now)):
            return
        d, nz, rng = self.data, self.noise, self.rng
        dt_s = self.dt * self.imu_div
        R = qmat(d.qpos[3:7])
        v, w = d.qvel[0:3].copy(), d.qvel[3:6].copy()
        # specific force at the IMU: finite differences of the root velocity (so that it integrates back exactly)
        # plus the lever-arm terms of the IMU position
        f = (R.T @ ((v - self._v_prev) / dt_s + np.array([0.0, 0.0, 9.81])) + cross3((w - self._w_prev) / dt_s, self.r_imu)
             + cross3(w, cross3(w, self.r_imu)) + nz["acc"] / math.sqrt(dt_s) * rng.standard_normal(3))
        self._v_prev, self._w_prev = v, w
        th = nz["att"] * rng.standard_normal(3)
        angle = float(np.linalg.norm(th))
        dq = np.array([1.0, 0.0, 0.0, 0.0]) if angle < 1e-12 else np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * th / angle])
        quat = qnorm(qmul(d.qpos[3:7], dq))                     # body to world, w x y z
        gyro = w + nz["gyro"] * rng.standard_normal(3)
        rot = self._fault("imu", now)
        if rot:                                                 # the data in a sensor frame: v_sensor = R_bs^T v_body
            R_bs = hal.imu_rotation_matrix(rot[0])
            f, gyro = R_bs.T @ f, R_bs.T @ gyro
            quat = hal.quat_from_matrix(qmat(quat) @ R_bs)              # sensor to world
        if self._fault("imu-inverse", now) is not None:
            quat = quat * np.array([1.0, -1.0, -1.0, -1.0])
        self.imu_pub.publish(self.imu_writer.pack(stamp_ns, (quat[1], quat[2], quat[3], quat[0]), gyro, f))
        # the chest IMU only has to exist (nothing here uses it): attitude and rate of the torso, gravity as acceleration
        Rt = d.xmat[self.torso].reshape(3, 3)
        qt = d.xquat[self.torso]
        self.mj.mj_objectVelocity(self.model, d, self.mj.mjtObj.mjOBJ_BODY, self.torso, self._vel6, 1)     # body axes
        self.chest_pub.publish(self.chest_writer.pack(stamp_ns, (qt[1], qt[2], qt[3], qt[0]), self._vel6[0:3],
                                                      Rt.T @ np.array([0.0, 0.0, 9.81])))

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        mj, m, d, a = self.mj, self.model, self.data, self.a
        waiter = wire.Waiter(self.node, self.cmd_sub["leg"])
        step = 0
        self.t_wall0 = time.monotonic()
        t0 = time.perf_counter()
        last_print = last_rate = last_truth = self.t_wall0
        self._event(ev="start", wall=time.time(), dt=self.dt, joint_hz=1.0 / (self.joint_div * self.dt),
                    faults=[f"{n}:{':'.join(x)}@{at}" for n, x, at in self.faults], joints=list(hal.JOINTS))
        while True:
            now = time.monotonic()
            self._take_commands(now)
            q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
            torque = np.clip(self.cmd_kp * (self.cmd_q - q) + self.cmd_kd * (self.cmd_dq - dq) + self.cmd_tau, -self.tau_max, self.tau_max)
            d.ctrl[self.act] = torque
            self._hoist(now)
            mj.mj_step(m, d)
            step += 1
            self.t = step * self.dt
            self._tau_acc += torque
            self._tau_n += 1
            stamp_ns = self.epoch_ns + int(round(self.t * 1e9))
            if step % self.joint_div == 0:
                self._tau_mean = self._tau_acc / self._tau_n            # what a drive reports: its mean torque since the last sample
                self._tau_acc[:], self._tau_n = 0.0, 0
                for g in ("leg", "waist", "arm"):
                    self._publish_joints(g, now - self.t_wall0, stamp_ns, self._tau_mean)
            if step % self.head_div == 0:
                self._publish_joints("head", now - self.t_wall0, stamp_ns, self._tau_mean)
            if step % self.imu_div == 0:
                self._publish_imu(now - self.t_wall0, stamp_ns)
            if step % 2 == 0:
                self._operator(now)
            self._system(now, step)
            if self.intruder is None and self._fault("foreign", now - self.t_wall0) is not None:
                self.intruder = self.rclpy.create_node("someone_else")
                self.intruder_pub = self.intruder.create_publisher(self.JointCommandArray, hal.command_topic("leg"), wire.command_qos())
                print("   [fake X2] fault: a second node now publishes on the leg command topic", flush=True)
            if self.intruder is not None and step % 20 == 0:
                self.intruder_pub.publish(wire.JointCommandWriter(hal.GROUP_JOINTS["leg"]).pack(*([[0.0] * 12] * 4)))
            if self.viewer is not None and step % 20 == 0:
                self.viewer.sync()
            if now - last_truth >= 0.05:
                last_truth = now
                self._event(ev="truth", sim=self.t, q=[round(float(x), 5) for x in d.qpos[self.qadr]], z=round(float(d.qpos[2]), 4),
                            quat=[round(float(x), 5) for x in d.qpos[3:7]])
            if now - last_rate >= 1.0:
                span, last_rate = now - last_rate, now
                self._event(ev="rate", sim=self.t, hz={g: round(self.cmd_count[g] / span, 1) for g in hal.GROUPS},
                            max_gap_ms={g: round(1e3 * self.cmd_gap[g], 2) for g in hal.GROUPS},
                            classes={g: dict(self.cls_count[g]) for g in hal.GROUPS}, cls=dict(self.cls),
                            lat_wall_ms=[round(x, 3) for x in self.lat_wall], lat_sim_ms=[round(x, 3) for x in self.lat_sim],
                            bad=self.bad_cmd)
                self._rate = {g: self.cmd_count[g] / span for g in hal.GROUPS}
                self._lat = (float(np.mean(self.lat_wall)), float(np.max(self.lat_wall))) if self.lat_wall else None
                self.lat_wall, self.lat_sim = [], []
                for g in hal.GROUPS:
                    self.cmd_count[g], self.cmd_gap[g] = 0, 0.0
                    self.cls_count[g] = dict.fromkeys(CLASSES, 0)
            if now - last_print > 2.0:
                last_print = now
                rate, lat = self._rate, self._lat
                print(f"   [fake X2] t={self.t:6.1f}s pelvis z={d.qpos[2]:.3f} hoist={'on' if self.hoist_on else 'off'} "
                      f"rope={self.tension:.0f}N cmd Hz leg/waist/arm/head={rate['leg']:.0f}/{rate['waist']:.0f}/{rate['arm']:.0f}/"
                      f"{rate['head']:.0f} class={'/'.join(str(self.cls[g]) for g in hal.GROUPS)} kp_max={float(np.max(self.cmd_kp)):.0f} "
                      f"loop {'-' if lat is None else f'{lat[0]:.1f}/{lat[1]:.1f}ms'} bad={self.bad_cmd} "
                      f"rt={self.t / (time.perf_counter() - t0):.2f}x", flush=True)
            if a.duration and self.t > a.duration:
                return
            lag = t0 + self.t - time.perf_counter()                       # real-time pacing; commands are timed on arrival
            if lag > 0:
                waiter.wait(lag)
                rest = t0 + self.t - time.perf_counter()
                if rest > 0:                                              # a leg command woke the wait early
                    self._take_commands(time.monotonic())
                    rest = t0 + self.t - time.perf_counter()
                    if rest > 0:
                        time.sleep(rest)
            elif lag < -0.05:
                print(f"   [fake X2] behind schedule by {-1e3 * lag:.0f} ms at t={self.t:.2f}s", flush=True)
                t0 = time.perf_counter() - self.t                         # do not try to catch up in a burst


def main(argv=None) -> int:
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", default=str(MODEL_XML), help="MuJoCo model of the robot (default: the vendor's X2 Ultra -N)")
    ap.add_argument("--joint-hz", type=float, default=500.0, help="leg / waist / arm state rate")
    ap.add_argument("--head-hz", type=float, default=333.0)
    ap.add_argument("--imu-hz", type=float, default=500.0)
    ap.add_argument("--stamps", default="meas", choices=("meas", "header", "none"),
                    help="which time stamps the state messages carry: header stamp and meas_stamp, header stamp only, none")
    ap.add_argument("--command-qos", default="best_effort", choices=("best_effort", "reliable"),
                    help="QoS of the HAL's command subscriptions (the documentation says BEST_EFFORT)")
    ap.add_argument("--stamp-jitter-us", type=float, default=30.0, help="standard deviation of the noise on the time stamps (us)")
    ap.add_argument("--no-noise", dest="noise", action="store_false", help="perfect sensors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lower-after", type=float, default=-1.0,
                    help="start lowering the hoist this long after the first command with gains (negative: the robot stays on the hoist)")
    ap.add_argument("--lower-rate", type=float, default=0.04, help="hoist lowering speed (m/s)")
    ap.add_argument("--press-go-every", type=float, default=0.0, help="scripted operator: the GO button every S seconds")
    ap.add_argument("--press-stop-after", type=float, default=0.0,
                    help="scripted operator: the STOP button T seconds after the hoist went slack (after the first command when the robot stays on the hoist)")
    ap.add_argument("--press-stop-cycle", type=int, default=1)
    ap.add_argument("--rehoist", action="store_true", help="lift the robot back onto the hoist after 2 s of the stop command")
    ap.add_argument("--no-joy", dest="joy", action="store_false", help="no gamepad: nothing is published on /joy")
    ap.add_argument("--tilt-at", type=float, default=0.0, help="scripted operator: tilt the hanging robot forward at this time (s)")
    ap.add_argument("--tilt-deg", type=float, default=20.0)
    ap.add_argument("--tilt-s", type=float, default=4.0, help="duration of the tilt (forward and back)")
    ap.add_argument("--mc", action="store_true", help="start with the native motion controller stand-in running (system state Business)")
    ap.add_argument("--mc-idle", action="store_true", help="a native controller stand-in that serves its services but does not publish commands")
    ap.add_argument("--fault", action="append", help="see the list above; repeatable")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--log", default=None, help="event log (JSON lines): command classes, rates, loop latency, ground truth")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args(argv)
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" and os.environ.get("X2_FAKE_ON_NETWORK") != "1":
        raise SystemExit("refusing to start a fake robot that could be heard on the network: export ROS_LOCALHOST_ONLY=1 "
                         "(and a private ROS_DOMAIN_ID); X2_FAKE_ON_NETWORK=1 overrides, for a second PC on an isolated cable")
    wire.interrupt_on_signals()
    rclpy = wire.ros_init()
    wire.self_test()
    robot = FakeX2(a, rclpy)
    print(f"fake X2 ({Path(a.xml).name}, dt {robot.dt * 1e3:.0f} ms, joints {1.0 / (robot.joint_div * robot.dt):.0f} Hz, head "
          f"{1.0 / (robot.head_div * robot.dt):.0f} Hz, IMU {1.0 / (robot.imu_div * robot.dt):.0f} Hz) on ROS domain "
          f"{os.environ.get('ROS_DOMAIN_ID', '0')}; system state {robot.system_state}; waiting for commands", flush=True)
    try:
        robot.run()
    except KeyboardInterrupt:
        pass
    finally:
        robot.executor.shutdown(timeout_sec=1.0)
        wire.ros_shutdown(rclpy, *(n for n in (robot.node, robot.svc_node, robot.mc_node, robot.intruder) if n is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
