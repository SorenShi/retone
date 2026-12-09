"""A fake G1 on DDS: MuJoCo plant that publishes rt/lowstate and obeys rt/lowcmd, in real time.

Purpose: rehearse the REAL back-end (retone_deploy.robots.g1.dds.G1Dds: DDS threads, CRC, command timing,
watchdog, operator flow) on the laptop before touching the robot.

    terminal 1:  retone-deploy fake-robot --robot g1 --tracker sonic --domain 1 --iface lo0 [--state-hz 1042]
    terminal 2:  retone-deploy run --real --domain 1 --iface lo0 --no-release-mode \
                     --tracker sonic --retone --cond weak:legs:0.4 --motion M01

(Linux loopback is `lo`, macOS `lo0`.)  Use a DDS domain other than 0 so that this can never talk to a robot.
A virtual hoist (a 1 m rope to the shoulder line, pulling only along the rope) carries the robot and is lowered
`--release-s` seconds after the first command, like the real stand-up procedure; `--viewer` shows the scene (macOS: mjpython).

What it reproduces of the real robot's interface: the LowState stream at `--state-hz` (500 = older firmware,
1042 = the rate measured on our G1) with a tick in whole milliseconds (at 1042 Hz some consecutive samples carry the same
tick, as on the robot), the CRC check on every LowCmd (a bad one is dropped silently), damped joints before the
first command (the firmware's debug mode), and the drive-side PD law on the newest command.  The physics step is
the state period or an integer fraction of it, never longer than the tracker's own simulation step.

For rehearsing a whole attended session the fake robot can also play the operator:
  --press-start-every S   once the hoist is slack, press Start on the "remote" every S seconds (each press confirms
                          the phase that is waiting: HOLD -> policy stand -> trial ... -> release)
  --press-b-after T       press B (the e-stop) T seconds after the hoist went slack, in cycle --press-b-cycle
  --rehoist               when the robot has been in damping for 2 s after a trial, lift it back onto the hoist
"""
from __future__ import annotations

import argparse
import math
import threading
import time

import numpy as np

from retone_deploy import catalog
from retone_deploy.mathx import qmat, qmul, qnorm
from retone_deploy.robots.g1 import G1, crc as fastcrc
from retone_deploy.robots.g1.dds import KEYS, TOPIC_CMD, TOPIC_STATE
from retone_deploy.robots.sim import NOISE, _small_rot, load_plant_model, soften_floor

NJ = G1.nj
IMU_POS = np.asarray(G1.imu_pos)
G1_TRACKERS = sorted(name for name, t in catalog.TRACKERS.items() if t.robot == G1.name)


class FakeG1:
    def __init__(self, a):
        import mujoco
        from retone_deploy.reference import stand_height_of
        from retone_deploy.shift import make_condition
        self.mj = mujoco
        tracker = catalog.make_tracker(a.tracker)
        physical = make_condition(a.cond, G1)      # only what is strapped on / under the robot; the client injects the rest
        self.model = load_plant_model(mujoco, tracker.scene_xml, physical.plant_loads())
        if physical.floor_tc_ms > 0:
            soften_floor(mujoco, self.model, physical.floor_tc_ms)
        # One state sample every 1 / state_hz; the physics step divides it and is no longer than the tracker's own.
        self.emit_every = max(1, math.ceil(1.0 / (a.state_hz * float(tracker.sim_dt)) - 1e-9))
        self.dt = 1.0 / (a.state_hz * self.emit_every)
        self.model.opt.timestep = self.dt
        self.data = mujoco.MjData(self.model)
        self.qadr = np.asarray([int(self.model.joint(n).qposadr[0]) for n in G1.joints])
        self.vadr = np.asarray([int(self.model.joint(n).dofadr[0]) for n in G1.joints])
        act = {int(self.model.actuator_trnid[i][0]): i for i in range(self.model.nu)}
        self.act = np.asarray([act[int(self.model.joint(n).id)] for n in G1.joints])
        self.tau_max = np.asarray(tracker.tau_max, dtype=np.float64)
        self.torso = int(self.model.body("torso_link").id)
        self.height = stand_height_of(mujoco, self.model, tracker.default_q, G1.joints, G1.feet)
        d = self.data
        d.qpos[:] = 0.0; d.qpos[2] = self.height + 0.10; d.qpos[3] = 1.0     # hanging 10 cm above the floor (before the rope stretches)
        d.qpos[self.qadr] = 0.3 * tracker.default_q
        mujoco.mj_forward(self.model, d)
        # Safety hoist: a 1 m rope from an overhead anchor to the shoulder line (30 cm above the torso origin).
        # It only pulls, along the rope, so the hanging robot is a pendulum as on a real gantry.
        self.rope_len = 1.0
        self.attach_local = np.array([0.0, 0.0, 0.30])
        attach = d.xpos[self.torso] + d.xmat[self.torso].reshape(3, 3) @ self.attach_local
        self.anchor = attach + np.array([0.0, 0.0, self.rope_len])
        self.anchor_z0 = float(self.anchor[2])
        self.hoist_on = True
        self.tension = self.tension_prev = 1.0
        self.slack_steps = 0
        self.lower_rate = float(a.lower_rate)                                  # m/s while being lowered
        self.release_s = float(a.release_s)
        self.first_cmd_t = None
        self.lv = NOISE[a.noise]
        self.rng = np.random.default_rng(a.seed)
        self.lock = threading.Lock()
        # Before the first command the robot is in the firmware's debug mode, whose joints are damped (kp 0, kd 8).
        self.q_des = np.zeros(NJ); self.kp = np.zeros(NJ); self.kd = np.full(NJ, 8.0); self.tau = np.zeros(NJ)
        # A real drive applies its damping at many kHz.  Here the PD law is evaluated once per physics step, and pure
        # damping on a light joint (a wrist: kd 8 on 0.01 kg m^2 at a 5 ms step) is numerically unstable as an
        # explicit torque.  Damping-only commands (kp = 0: idle and stop) are therefore applied as joint damping of
        # the model, which MuJoCo integrates implicitly.
        self.damp0 = np.asarray(self.model.dof_damping)[self.vadr].copy()
        self.n_cmd = 0; self.bad_crc = 0
        self.last_tick = 0; self.lat_ms = []; self.sim_ms = 0
        self._v_prev = np.zeros(3); self._w_prev = np.zeros(3)
        self.viewer = None
        if a.viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, d)
        self.qpos_hang = d.qpos.copy()
        self.cycle = 1                       # hoist cycles (one per trial of a session)
        self.slack_t = None                  # when the hoist went slack in this cycle
        self.loaded_t = None                 # when the feet took most of the weight (the operator's cue to press Start)
        self.load_steps = 0
        self.weight = float(sum(self.model.body_mass)) * 9.81
        self.damp_t = None                   # since when only damping commands arrive
        self.buttons = 0

    def _operator(self, a, now: float) -> None:
        """Scripted operator: remote buttons, and lifting the robot back onto the hoist between trials."""
        buttons = 0
        if self.slack_t is not None:
            # The policy takes over by itself when the feet carry the robot; the operator's Start confirms the phases
            # that wait for it afterwards (policy stand -> trial, and the release at the end).
            since = now - self.slack_t
            if a.press_start_every > 0 and since > 1.0 and (since % a.press_start_every) < 0.3:
                buttons |= 1 << KEYS["start"]
            if a.press_b_after > 0 and self.cycle == a.press_b_cycle and a.press_b_after < since < a.press_b_after + 0.3:
                buttons |= 1 << KEYS["B"]
        self.buttons = buttons
        with self.lock:
            damping = self.first_cmd_t is not None and float(np.max(self.kp)) == 0.0
        self.damp_t = (self.damp_t or now) if damping else None
        if a.rehoist and self.damp_t is not None and now - self.damp_t > 2.0:
            d = self.data
            d.qpos[:] = self.qpos_hang; d.qvel[:] = 0.0
            self.mj.mj_forward(self.model, d)
            self.anchor[2] = self.anchor_z0
            self.hoist_on, self.slack_steps, self.slack_t, self.damp_t = True, 0, None, None
            self.loaded_t, self.load_steps = None, 0
            with self.lock:
                self.first_cmd_t = None
            self._v_prev[:] = 0.0; self._w_prev[:] = 0.0
            self.cycle += 1
            print(f"   [fake G1] robot lifted back onto the hoist (cycle {self.cycle})", flush=True)

    def on_cmd(self, msg) -> None:
        if int(fastcrc.lowcmd_crc(msg)) != int(msg.crc):
            self.bad_crc += 1                      # a real robot silently drops such a command
            return
        mc = msg.motor_cmd
        tick = int(msg.reserve[0])
        if tick and tick != self.last_tick:      # first arrival of the answer to the sensor packet stamped `tick`
            self.last_tick = tick
            self.lat_ms.append(self.sim_ms - tick)
        with self.lock:
            for i in range(NJ):
                self.q_des[i] = mc[i].q; self.kp[i] = mc[i].kp; self.kd[i] = mc[i].kd; self.tau[i] = mc[i].tau
            self.n_cmd += 1
            if self.first_cmd_t is None and float(np.max(self.kp)) > 0:
                self.first_cmd_t = time.monotonic()
            self.cmd_seen = True

    def _latency(self) -> str:
        """Sensor-to-driver latency of the control loop since the last status line (simulated ms)."""
        lat, self.lat_ms = self.lat_ms, []
        if not lat:
            return "loop -"
        return f"loop {np.mean(lat):.0f}/{np.max(lat):.0f}ms"

    def run(self, pub, make_state, a) -> None:
        mj, m, d, lv, rng = self.mj, self.model, self.data, self.lv, self.rng
        step = 0
        t0 = time.perf_counter()
        tau_acc = np.zeros(NJ); tau_n = 0
        state = make_state()
        last_print = time.monotonic()
        while True:
            with self.lock:
                q_des, kp, kd, tau_ff = self.q_des.copy(), self.kp.copy(), self.kd.copy(), self.tau.copy()
            q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
            if not kp.any():
                m.dof_damping[self.vadr] = self.damp0 + kd
                torque = np.clip(tau_ff, -self.tau_max, self.tau_max)
            else:
                m.dof_damping[self.vadr] = self.damp0
                torque = np.clip(kp * (q_des - q) - kd * dq + tau_ff, -self.tau_max, self.tau_max)
            d.ctrl[self.act] = torque
            d.xfrc_applied[self.torso] = 0.0
            self.tension_prev = self.tension
            self.tension = 0.0
            if self.hoist_on:
                now = time.monotonic()
                if self.first_cmd_t is not None and now - self.first_cmd_t > self.release_s:
                    self.anchor[2] -= self.lower_rate * self.dt          # the operator lowers the robot
                    self.slack_steps = self.slack_steps + 1 if self.tension_prev <= 0.0 else 0
                    self.load_steps = self.load_steps + 1 if self.tension_prev < 0.15 * self.weight else 0
                    if self.loaded_t is None and self.load_steps * self.dt > 0.2:
                        self.loaded_t = time.monotonic()
                        print(f"   [fake G1] feet carry the robot at t={step * self.dt:.1f}s", flush=True)
                    lowered = self.anchor_z0 - float(self.anchor[2])
                    if self.slack_steps * self.dt > 0.5 or lowered > 0.40:     # slack for half a second (or paid out)
                        self.hoist_on = False
                        self.slack_t = time.monotonic()
                        print(f"   [fake G1] hoist slack at t={step * self.dt:.1f}s", flush=True)
                arm = d.xmat[self.torso].reshape(3, 3) @ self.attach_local
                rope = self.anchor - (d.xpos[self.torso] + arm)
                dist = float(np.linalg.norm(rope))
                if dist > self.rope_len:                                  # a rope only pulls
                    u = rope / dist
                    v_attach = d.qvel[0:3] + np.cross(d.xmat[self.torso].reshape(3, 3) @ d.qvel[3:6], arm)
                    tension = max(0.0, 4000.0 * (dist - self.rope_len) - 300.0 * float(v_attach @ u))
                    self.tension = tension
                    d.xfrc_applied[self.torso, 0:3] = tension * u
                    lever = d.xpos[self.torso] + arm - d.xipos[self.torso]         # xfrc acts at the body COM
                    # While the rope carries weight the operator also steadies the robot by hand: a soft restoring
                    # torque keeps the torso upright and facing forward, so that the feet come down side by side.
                    # (A robot set down twisted or staggered stands with its legs fighting each other.)
                    R = d.xmat[self.torso].reshape(3, 3)
                    rotvec = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
                    steady = -150.0 * rotvec - 15.0 * (R @ d.qvel[3:6])
                    d.xfrc_applied[self.torso, 3:6] = np.cross(lever, tension * u) + steady * min(1.0, tension / 50.0)
            mj.mj_step(m, d)
            step += 1
            tau_acc += torque; tau_n += 1
            if step % self.emit_every == 0:
                dt_s = self.dt * self.emit_every
                R = qmat(d.qpos[3:7]); v, w = d.qvel[0:3].copy(), d.qvel[3:6].copy()
                f = (R.T @ ((v - self._v_prev) / dt_s - np.array([0.0, 0.0, -9.81])) + np.cross((w - self._w_prev) / dt_s, IMU_POS)
                     + np.cross(w, np.cross(w, IMU_POS)) + lv["n_acc"] / np.sqrt(dt_s) * rng.standard_normal(3))
                self._v_prev, self._w_prev = v, w
                quat = qnorm(qmul(d.qpos[3:7], _small_rot(lv["s_a"] * rng.standard_normal(3))))
                self.sim_ms = int(step * self.dt * 1000.0 + 1e-6)         # the robot's tick: whole milliseconds
                state.tick = self.sim_ms & 0xFFFFFFFF
                state.mode_machine = 5
                imu = state.imu_state
                for k in range(4):
                    imu.quaternion[k] = float(quat[k])
                gyro = w + lv["s_g"] * rng.standard_normal(3)
                for k in range(3):
                    imu.gyroscope[k] = float(gyro[k]); imu.accelerometer[k] = float(f[k])
                qm = q + lv["s_q"] * rng.standard_normal(NJ); dqm = dq + lv["s_qd"] * rng.standard_normal(NJ)
                tm = tau_acc / max(tau_n, 1) + lv["s_tau"] * self.tau_max * rng.standard_normal(NJ)
                tau_acc[:] = 0.0; tau_n = 0
                ms = state.motor_state
                for i in range(NJ):
                    ms[i].q = float(qm[i]); ms[i].dq = float(dqm[i]); ms[i].tau_est = float(tm[i])
                self._operator(a, time.monotonic())
                state.wireless_remote[2] = self.buttons & 0xFF
                state.wireless_remote[3] = (self.buttons >> 8) & 0xFF
                pub.Write(state)
                if self.viewer is not None and step % (self.emit_every * 10) == 0:
                    self.viewer.sync()
            if time.monotonic() - last_print > 2.0:
                last_print = time.monotonic()
                yaw = float(np.degrees(np.arctan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]),
                                                  1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2))))
                print(f"   [fake G1] t={step * self.dt:6.1f}s pelvis z={d.qpos[2]:.3f} xy=({d.qpos[0]:+.2f},{d.qpos[1]:+.2f}) yaw={yaw:+4.0f} cmds={self.n_cmd} kp_max={float(np.max(self.kp)):.0f} bad_crc={self.bad_crc} "
                      f"hoist={'on' if self.hoist_on else 'off'} rope={self.tension:.0f}N {self._latency()} rt={step * self.dt / (time.perf_counter() - t0):.2f}x", flush=True)
            if a.duration and step * self.dt > a.duration:
                return
            lag = t0 + step * self.dt - time.perf_counter()               # real-time pacing
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.05:
                print(f"   [fake G1] behind schedule by {-1e3 * lag:.0f} ms at t={step * self.dt:.2f}s", flush=True)
                t0 = time.perf_counter() - step * self.dt                  # do not try to catch up in a burst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="retone-deploy fake-robot --robot g1", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracker", default="sonic", choices=G1_TRACKERS, help="whose scene / physics step")
    ap.add_argument("--domain", type=int, default=1)
    ap.add_argument("--iface", default=None)
    ap.add_argument("--state-hz", type=float, default=500.0,
                    help="rate of the LowState stream: 500 (older firmware) or 1042 (the rate measured on our G1)")
    ap.add_argument("--noise", default="D1", choices=tuple(NOISE))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond", default="nominal",
                    help="condition string of the trial: its PHYSICAL part (payload / hands / wrist / ankle / mat) is "
                         "built into the fake robot, e.g. wrist:2+hands:0.7; command-path shifts are ignored here")
    ap.add_argument("--release-s", type=float, default=4.0,
                    help="start lowering the hoist this long after the first command (the stand-up interpolation takes 3 s)")
    ap.add_argument("--lower-rate", type=float, default=0.04, help="hoist lowering speed (m/s)")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--press-start-every", type=float, default=0.0, help="scripted operator: Start every S seconds once the hoist is slack")
    ap.add_argument("--press-b-after", type=float, default=0.0, help="scripted operator: B (e-stop) T seconds after the hoist went slack")
    ap.add_argument("--press-b-cycle", type=int, default=1)
    ap.add_argument("--rehoist", action="store_true", help="lift the robot back onto the hoist after 2 s of damping (sessions)")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args(argv)
    if a.domain == 0:
        raise SystemExit("refusing to publish a fake robot on DDS domain 0 (the real robot's domain)")
    if not 50.0 <= a.state_hz <= 1200.0:
        raise SystemExit("--state-hz must be between 50 and 1200")
    from retone_deploy.paths import keep_awake
    keep_awake()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    if a.iface:
        ChannelFactoryInitialize(a.domain, a.iface)
    else:
        ChannelFactoryInitialize(a.domain)
    robot = FakeG1(a)
    pub = ChannelPublisher(TOPIC_STATE, LowState_)
    pub.Init()
    sub = ChannelSubscriber(TOPIC_CMD, LowCmd_)
    sub.Init(robot.on_cmd, 10)
    print(f"fake G1 ({a.tracker} scene, physics step {robot.dt * 1e3:.3f} ms, LowState {a.state_hz:g} Hz) on DDS domain "
          f"{a.domain}; waiting for commands", flush=True)
    robot.run(pub, unitree_hg_msg_dds__LowState_, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
