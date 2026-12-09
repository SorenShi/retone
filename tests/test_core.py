"""Unit tests that need no model assets (numpy only)."""
import math
import random

import numpy as np
import pytest

from retone_deploy import catalog
from retone_deploy.mathx import angle_between, qmat, qmul, tilt_error, yaw_of, yaw_quat
from retone_deploy.paths import is_real_robot
from retone_deploy.reference import Timeline, build_trial_reference, transform_qpos
from retone_deploy.robots.base import G_W, Command, FramePacket, Remote, Robot
from retone_deploy.robots.g1 import G1, crc
from retone_deploy.sensing import FrameAggregator
from retone_deploy.shift import DelayLine, ShiftInjector, make_condition

NJ = G1.nj
IMU_POS = np.asarray(G1.imu_pos)


def test_fast_crc_equals_sdk_bit_loop():
    random.seed(1)
    for _ in range(25):
        motors = [(1, random.uniform(-3, 3), 0.0, random.uniform(-60, 60), random.uniform(0, 300), random.uniform(0, 12), 0)
                  for _ in range(35)]
        packed = crc.pack_hg_lowcmd(0, random.randint(0, 9), motors)
        assert crc.crc32_words(packed) == crc.reference_crc(packed)


def test_condition_parser_matches_benchmark_definitions():
    soft = make_condition("soft:all:0.45", G1)
    assert np.allclose(soft.kp_scale, 0.45) and np.allclose(soft.kd_scale, math.sqrt(0.45))     # damping ratio kept
    weak = make_condition("weak:legs:0.4", G1)
    assert np.allclose(weak.strength[:12], 0.4) and np.allclose(weak.strength[12:], 1.0) and len(weak.strength) == NJ
    fault = make_condition("fault:legs:0.4@4.0", G1)
    assert fault.onset_s == 4.0 and fault.ramp_s == 0.0
    fade = make_condition("fade:legs:0.4@2-8", G1)
    assert fade.onset_s == 2.0 and fade.ramp_s == 6.0 and fade.strength[0] == 0.4
    inj = ShiftInjector(fade)
    assert inj.tick(1.0) == 0.0 and abs(inj.tick(5.0) - 0.5) < 1e-9 and abs(inj.rho[0] - 0.7) < 1e-9 and inj.tick(9.0) == 1.0
    mat = make_condition("mat:50", G1)
    assert mat.floor_tc_ms == 50.0 and mat.is_nominal and mat.operator_loads() == "soft mat under the feet"
    combo = make_condition("weak:legs:0.5+lat:30", G1)
    assert combo.cmd_latency_ms == 30.0 and combo.strength[0] == 0.5
    assert make_condition("nominal", G1).is_nominal and make_condition("payload:5", G1).payload_kg == 5.0
    with pytest.raises(KeyError):
        make_condition("weak:tail:0.5", G1)                     # joint groups are the robot's own


def test_strapped_weights_are_physical_loads_only():
    both = make_condition("wrist:2+hands:0.7", G1)
    assert both.is_nominal                                      # nothing is injected in the command path
    loads = {name: (body, kg) for name, body, _, kg in both.plant_loads()}
    assert loads["retone_wrist_left"] == ("left_wrist_yaw_link", 2.0) and loads["retone_wrist_right"][1] == 2.0
    assert loads["retone_hand_left"][1] == 0.7 and len(loads) == 4
    assert both.operator_loads() == "2 kg on the left wrist, 2 kg on the right wrist"     # the hands are not strapped on
    one = make_condition("weak:legs:0.5+wrist:right:3+ankle:1.5+payload:5", G1)
    assert [(ld["kind"], ld["side"], ld["kg"]) for ld in one.loads] == [("wrist", "right", 3.0), ("ankle", "left", 1.5),
                                                                       ("ankle", "right", 1.5)]
    assert one.operator_loads().startswith("5 kg backpack on the torso, 3 kg on the right wrist")
    assert one.family == "weak+wrist+ankle+payload" and not one.is_nominal
    for bad in ("wrist:middle:2", "wrist:0", "ankle:left:right:1"):
        with pytest.raises(ValueError):
            make_condition(bad, G1)


def test_strength_emulation_delivers_rho_times_the_law_and_reports_pre_loss_torque():
    inj = ShiftInjector(make_condition("weak:legs:0.4", G1))
    inj.tick(10.0)
    cmd = Command(np.full(NJ, 0.3), np.full(NJ, 50.0), np.full(NJ, 2.0), np.full(NJ, 4.0))
    sent = inj.apply(cmd)
    q, dq = np.full(NJ, 0.1), np.full(NJ, 0.5)
    law = cmd.kp * (cmd.q - q) - cmd.kd * dq + cmd.tau
    delivered = sent.kp * (sent.q - q) - sent.kd * dq + sent.tau
    assert np.allclose(delivered[:12], 0.4 * law[:12]) and np.allclose(delivered[12:], law[12:])
    assert np.allclose(inj.telemetry(delivered), law)           # what a current sensor upstream of the loss reports


def test_shift_ramp_and_onset():
    inj = ShiftInjector(make_condition("soft:all:0.5", G1))     # default: onset -2 s, 1 s ramp
    assert inj.tick(-3.0) == 0.0 and abs(inj.tick(-1.5) - 0.5) < 1e-9 and inj.tick(0.0) == 1.0
    fault = ShiftInjector(make_condition("fault:legs:0.4@4.0", G1))
    assert fault.tick(3.99) == 0.0 and fault.tick(4.0) == 1.0


def test_delay_line_releases_newest_due_command():
    line = DelayLine()
    cmds = [Command(np.full(NJ, float(i)), np.zeros(NJ), np.zeros(NJ), np.zeros(NJ)) for i in range(3)]
    for i, c in enumerate(cmds):
        line.push(0.02 * i + 0.03, c)                           # issued every 20 ms, 30 ms latency
    assert line.due(0.02) is None
    assert line.due(0.031).q[0] == 0.0
    assert line.due(0.071).q[0] == 2.0                          # 1 and 2 both due: the newest wins
    assert line.due(1.0) is None


def test_stop_command_and_remote_of_the_contract():
    stop = G1.damping()
    assert stop.q.shape == (NJ,) and not stop.kp.any() and np.all(stop.kd == G1.damping_kd) and not stop.tau.any()
    assert Command.damping(5, 3.0).kd.tolist() == [3.0] * 5
    assert Remote().go is False and Remote().stop is False
    assert set(G1.group("legs")) | set(G1.group("waist")) | set(G1.group("arms")) == set(range(NJ))
    assert G1.adapter_is_identity and G1.to_adapter(np.arange(NJ)).tolist() == list(range(NJ))


def _imu_stream(n, dt, seed=0):
    """A rigid body spinning about z and accelerating: samples of the offset IMU."""
    a_world = np.array([0.7, -0.3, 0.2])
    alpha = np.array([0.0, 0.0, 3.0])
    w0, yaw0 = np.array([0.0, 0.0, 1.5]), 0.3
    rows = []
    for k in range(-1, n):
        t = (k + 1) * dt
        w = w0 + alpha * t
        quat = yaw_quat(yaw0 + w0[2] * t + 0.5 * alpha[2] * t * t)
        f = qmat(quat).T @ (a_world - G_W) + np.cross(alpha, IMU_POS) + np.cross(w, np.cross(w, IMU_POS))
        rows.append((t, quat, w, f, np.full(NJ, float(k))))
    return a_world, rows


def test_aggregator_recovers_base_delta_velocity_with_lever_arm():
    """Integrating the IMU specific force (at the offset IMU) must return the delta-velocity of the root ORIGIN in
    the world frame."""
    agg = FrameAggregator(NJ, G1.imu_pos)
    dt, n = 0.002, 10
    a_world, rows = _imu_stream(n, dt)
    for k, (t, quat, w, f, tau) in enumerate(rows):             # one sample before the frame sets the gyro reference
        agg.push(t, np.zeros(NJ), np.zeros(NJ), quat, w, f, tau, nominal_dt=dt)
        if k == 0:
            agg.pop()
    pkt = agg.pop()
    assert pkt.n_samples == n
    assert np.allclose(pkt.dv_world, a_world * n * dt, atol=2e-4)
    assert np.allclose(pkt.tau, np.mean(np.arange(n)))          # frame-mean torque


def test_aggregator_block_equals_sample_by_sample():
    """push_block() (what the DDS back-end uses once per control period) is the arithmetic of push()."""
    rng = np.random.default_rng(3)
    scale, bias = rng.uniform(0.9, 1.1, NJ), np.array([0.01, 0.02, -0.03])
    one = FrameAggregator(NJ, G1.imu_pos, acc_bias=bias, torque_scale=scale)
    block = FrameAggregator(NJ, G1.imu_pos, acc_bias=bias, torque_scale=scale)
    t = 0.0
    for _ in range(3):
        n = 21
        ts = t + 0.001 * np.arange(1, n + 1); t = ts[-1]
        quat, gyro, acc, tau = rng.normal(size=(n, 4)), rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + [0, 0, 9.8], rng.normal(size=(n, NJ))
        q, dq = rng.normal(size=NJ), rng.normal(size=NJ)
        for i in range(n):
            one.push(ts[i], q, dq, quat[i], gyro[i], acc[i], tau[i], nominal_dt=0.001)
        block.push_block(ts, q, dq, quat, gyro, acc, tau, nominal_dt=0.001)
        a, b = one.pop(), block.pop()
        assert a.n_samples == b.n_samples == n and a.t == b.t
        for key in ("q", "dq", "quat", "gyro", "tau", "dv_world", "acc_body"):
            assert np.allclose(getattr(a, key), getattr(b, key), rtol=0, atol=1e-12), key


def test_aggregator_block_uses_the_robot_clock_span_when_samples_share_a_tick():
    """1042 Hz with a millisecond tick: 21 samples in 20 ms, some with equal time stamps.  Their steps must add up
    to the 20 ms of robot clock the period covers, not to 21 sample periods."""
    a_world, rows = _imu_stream(84, 0.02 / 21.0)
    agg = FrameAggregator(NJ, G1.imu_pos)
    first = rows[0]
    agg.push_block([first[0]], np.zeros(NJ), np.zeros(NJ), [first[1]], [first[2]], [first[3]], [first[4]], span=None)
    agg.pop()
    for p in range(4):
        blk = rows[1 + 21 * p: 1 + 21 * (p + 1)]
        ticks_s = [math.floor(1000.0 * r[0] + 1e-9) / 1000.0 for r in blk]            # what a ms tick says
        agg.push_block(ticks_s, np.zeros(NJ), np.zeros(NJ), [r[1] for r in blk], [r[2] for r in blk], [r[3] for r in blk],
                       [r[4] for r in blk], nominal_dt=1.0 / 1042.0, span=0.02)
        pkt = agg.pop()
        assert pkt.n_samples == 21 and np.allclose(pkt.dv_world, a_world * 0.02, atol=3e-4)


def test_reference_timeline_and_alignment():
    T = 600
    window = np.zeros((T, 36)); window[:, 3] = 1.0
    window[:, 0] = np.linspace(2.0, 2.5, T); window[:, 1] = 1.0; window[:, 2] = 0.78
    window[:, 3:7] = yaw_quat(0.9)
    window[:, 7 + 3] = 0.669 + 0.2 * np.sin(np.linspace(0, 6.28, T))
    default = np.zeros(29); default[3] = 0.669
    ref = build_trial_reference(window, default, 0.76, Timeline(window=T))
    tl = ref.timeline
    assert len(ref.qpos) == tl.total == 75 + 150 + 600 + 50
    assert np.allclose(ref.qpos[0, :2], 0.0) and abs(yaw_of(ref.qpos[0, 3:7])) < 1e-9          # starts at the origin, yaw 0
    assert np.allclose(ref.qpos[0, 7:], default) and abs(ref.qpos[0, 2] - 0.76) < 1e-12         # row 0: the stand pose
    assert np.allclose(ref.qpos[tl.lead:tl.window_start + 1], ref.qpos[tl.window_start])       # frame 0 held for the pre-roll
    assert np.allclose(ref.qpos[tl.window_start, 7:], window[0, 7:])
    assert np.allclose(ref.qpos[tl.window_end:], ref.qpos[tl.window_end - 1])                   # last frame held
    assert np.max(np.abs(np.diff(ref.qpos[:, 7:], axis=0))) < 0.02                              # no jump across the lead
    assert tl.phase(0) == "lead" and tl.phase(tl.lead) == "stand" and tl.phase(tl.window_start) == "window"
    assert tl.motion_time(tl.window_start) == 0.0 and tl.motion_time(tl.trial_start) == -3.0
    aligned = ref.aligned(1.2, np.array([0.5, -0.4]))
    assert abs(yaw_of(aligned[0, 3:7]) - 1.2) < 1e-9 and np.allclose(aligned[0, :2], [0.5, -0.4])
    d0 = np.linalg.norm(ref.qpos[tl.window_end - 1, :2] - ref.qpos[tl.window_start, :2])
    d1 = np.linalg.norm(aligned[tl.window_end - 1, :2] - aligned[tl.window_start, :2])
    assert abs(d0 - d1) < 1e-9 and abs(d0 - 0.5) < 1e-6                                         # rigid transform


def test_reference_follows_the_number_of_joints():
    window = np.zeros((40, 7 + 5)); window[:, 2] = 0.7; window[:, 3] = 1.0
    ref = build_trial_reference(window, np.zeros(5), 0.7, Timeline(lead=10, stand=5, window=40, tail=5))
    assert ref.qpos.shape == (60, 12)


def test_transform_and_angles():
    q = qmul(yaw_quat(0.5), np.array([math.cos(0.1), math.sin(0.1), 0.0, 0.0]))
    assert abs(tilt_error(q, yaw_quat(-1.0)) - 0.2) < 1e-9       # tilt ignores heading
    assert abs(angle_between(yaw_quat(0.3), yaw_quat(0.8)) - 0.5) < 1e-9
    out = transform_qpos(np.array([[1.0, 0.0, 0.7, 1.0, 0, 0, 0] + [0.0] * 29]), math.pi / 2, np.zeros(2), np.zeros(2))
    assert np.allclose(out[0, :2], [0.0, 1.0], atol=1e-12)


def _stub_tracker(**over):
    from types import SimpleNamespace
    base = dict(robot=G1, q_lower=np.full(NJ, -1.0), q_upper=np.full(NJ, 1.0), kp=np.full(NJ, 40.0),
                kp_adapter=np.full(NJ, 40.0), kd=np.full(NJ, 2.0), kd_adapter=np.full(NJ, 2.0), tau_max=np.full(NJ, 88.0))
    base.update(over)
    return SimpleNamespace(**base)


def test_safety_bounds_commands_and_detects_falls():
    from retone_deploy.safety import Safety
    s = Safety(_stub_tracker())
    out = s.sanitize(Command(np.full(NJ, 9.0), np.full(NJ, 1e4), np.full(NJ, 2.0), np.full(NJ, 80.0)))
    assert np.allclose(out.q, 4.0) and np.allclose(out.kp, 122.0) and np.allclose(out.tau, 44.0) and s.clip_count == 1
    full = Command(np.zeros(NJ), np.full(NJ, 120.0), np.full(NJ, 2.0 * np.sqrt(3.0) * 2.0), np.full(NJ, 44.0))
    s.sanitize(full)                                            # the corner of ReTone's command box passes untouched
    assert s.clip_count == 1
    with pytest.raises(FloatingPointError):
        s.sanitize(Command(np.full(NJ, np.nan), np.zeros(NJ), np.zeros(NJ), np.zeros(NJ)))
    pkt = FramePacket(0.0, np.zeros(NJ), np.zeros(NJ), yaw_quat(0.0), np.zeros(3), np.zeros(NJ), np.zeros(3), np.zeros(3), 10)
    ref = np.zeros(36); ref[2] = 0.78; ref[3] = 1.0
    ok = {"root_quat": yaw_quat(0.0), "root_pos_world": np.array([0, 0, 0.78]), "contact_weight": np.array([1.0, 1.0])}
    assert s.check(0, pkt, ok, ref, 3.0) is None
    tipped = dict(ok, root_quat=np.array([math.cos(0.45), math.sin(0.45), 0.0, 0.0]))      # 0.9 rad roll
    assert s.check(0, pkt, tipped, ref, 3.0) == "fall:tilt"
    low = dict(ok, root_pos_world=np.array([0, 0, 0.5]))
    assert s.check(0, pkt, low, ref, 3.0) == "fall:height"
    pkt.remote = Remote(stop=True)                              # the robot's stop button, whatever it is called
    assert s.check(0, pkt, ok, ref, 3.0) == "abort:operator_remote"
    pkt.remote = Remote(go=True)
    assert s.check(0, pkt, ok, ref, 3.0) is None
    pkt.dq = np.full(NJ, 31.0)
    assert s.check(0, pkt, ok, ref, 3.0).startswith("abort:joint_speed")


def test_real_robot_logs_are_recognised_old_and_new():
    assert is_real_robot({"backend": "g1", "dds_domain": 0})                     # logs written before the field existed
    assert not is_real_robot({"backend": "g1", "dds_domain": 1})                 # its rehearsals on the fake robot
    assert is_real_robot({"backend": "g1", "argv": ["cli", "run", "--iface", "en8"]})
    assert not is_real_robot({"backend": "g1", "argv": ["cli", "run", "--domain", "1"]})
    assert not is_real_robot({"backend": "sim"})
    assert is_real_robot({"backend": "real", "robot": "g1", "real_robot": True})         # logs since 1.0
    assert not is_real_robot({"backend": "real", "robot": "g1", "real_robot": False})    # a fake robot
    assert not is_real_robot({"backend": "sim", "robot": "g1", "real_robot": False})


def test_catalog_lists_trackers_without_loading_them():
    import subprocess
    import sys
    code = "import sys, retone_deploy.catalog; assert not {'torch', 'mujoco', 'onnxruntime'} & set(sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    g1_trackers = ("sonic", "scalebfm", "supermimic", "holomotion", "hgpt")
    assert set(g1_trackers) | {"morphmimic_x2"} <= set(catalog.TRACKERS)
    for name in g1_trackers + ("morphmimic_x2",):
        entry = catalog.tracker_entry(name)
        assert entry.robot == ("x2" if name.endswith("_x2") else "g1") and ":" in entry.factory and entry.label
        assert set(catalog.availability(name)) == {"assets", "missing", "retone", "retone_problem"}
    assert catalog.robot_spec("g1") is G1
    x2 = catalog.robot_spec("x2")
    assert x2.nj == 31 and x2.adapter_index.tolist() != list(range(29)) and len(set(x2.adapter_index)) == 29
    assert catalog.motion_registry("x2").name == "motions_x2.json" and catalog.motion_registry("x2").exists()
    problem = catalog.availability("morphmimic_x2")["retone_problem"]      # an X2 build exists (vendor/retone_x2)
    assert problem is None or "no ReTone adapter for 'morphmimic_x2' is installed" in problem
    with pytest.raises(KeyError):
        catalog.tracker_entry("nope")
    with pytest.raises(KeyError):
        catalog.register_tracker("x", "no_such_robot", "m:C", "label")
    catalog.register_robot("toy", "retone_deploy.robots.g1:G1", "a second name for the G1 spec")
    catalog.register_tracker("toy_tracker", "toy", "retone_deploy.trackers.sonic:SonicTracker", "registered by a test")
    try:
        assert catalog.TRACKERS["toy_tracker"].robot == "toy" and catalog.robot_spec("toy") is G1
    finally:
        del catalog.TRACKERS["toy_tracker"], catalog.ROBOTS["toy"]


def test_official_command_timing_is_declared_by_the_trackers():
    """ScaleBFM: one control period between a sensor sample and its command (official ScaleBridge loop)."""
    import ast
    from pathlib import Path
    from retone_deploy.trackers.base import Tracker
    assert Tracker.command_latency_s == 0.0 and Tracker.control_dt == 0.02
    tree = ast.parse((Path(catalog.__file__).parent / "trackers" / "scalebfm.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScaleBFMTracker")
    assigned = {t.id: ast.unparse(n.value) for n in cls.body if isinstance(n, ast.Assign) for t in n.targets}
    assert assigned["command_latency_s"] == "Tracker.control_dt"


def test_command_line_parses_the_documented_commands(capsys, tmp_path):
    from retone_deploy import cli
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "g1" in out and "x2" in out and "sonic" in out and "morphmimic_x2" in out and "ReTone" in out
    with pytest.raises(SystemExit):
        cli.main(["run", "--tracker", "sonic", "--motion", "M01", "--real", "--unattended"])   # refused on domain 0
    with pytest.raises(SystemExit):
        cli.main(["run", "--tracker", "sonic", "--motion", "M01", "--tone"])                   # original | retone only
    with pytest.raises(SystemExit, match="simulation feature"):                                  # no shift on the robot
        cli.main(["run", "--tracker", "sonic", "--motion", "M01", "--real", "--cond", "weak:legs:0.5"])
    catalog.register_robot("toy2", "retone_deploy.robots.g1:G1", "a robot without a ReTone run-time")
    catalog.register_tracker("toy2_tracker", "toy2", "retone_deploy.trackers.sonic:SonicTracker", "registered by a test")
    try:
        from retone_deploy.impedance import retone_problem
        assert "no ReTone run-time for the 'toy2' robot" in retone_problem("toy2_tracker", "toy2")
    finally:
        catalog.TRACKERS.pop("toy2_tracker", None)
        catalog.ROBOTS.pop("toy2", None)
    with pytest.raises(SystemExit, match="G1 options"):
        cli.main(["run", "--tracker", "morphmimic_x2", "--motion", "X04", "--real", "--fake", "--iface", "en8"])


def test_backends_satisfy_the_robot_protocol():
    from retone_deploy.robots.g1.dds import G1Dds
    from retone_deploy.robots.sim import SimRobot
    fake = G1Dds(iface=None, domain=1)
    assert isinstance(fake, Robot) and fake.real is False and fake.lockstep is False and fake.spec is G1
    assert G1Dds(domain=0).real is True
    for method in ("start", "stop", "read_frame", "write", "set_accel_bias", "describe"):
        assert callable(getattr(SimRobot, method))
    assert SimRobot.lockstep is True and SimRobot.real is False
