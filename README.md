# ReTone

**Adaptive joint impedance beneath frozen humanoid motion trackers.**

A motion tracker is trained with one fixed PD table and deployed with the same table, whatever the robot it lands on
is doing that day: a payload, tired or weak motors, a softer drive, a slower control loop. ReTone is a small adapter
that sits *underneath* a frozen tracker and retunes the joint impedance (stiffness, damping and a feed-forward
torque) every control step from what the robot itself measures. The tracker is not retrained, not fine-tuned and
does not know the adapter is there.

This repository runs released trackers with their **official gains** or with **ReTone underneath**, in simulation
and on the robot, with one flag between the two:

```bash
retone-deploy run --tracker sonic --motion M01              # the tracker as its authors deploy it
retone-deploy run --tracker sonic --motion M01 --retone     # the same tracker, ReTone underneath
```

[Project page](https://sorenshi.github.io/retone-project-page/) · [Live demo in the browser](https://sorenshi.github.io/retone-project-page/play/) · [Models on Hugging Face](https://huggingface.co/SorenShi/ReTone) ·
Paper: *Adapting Joint Impedance Beneath Frozen Humanoid Motion Trackers* (under review; the link will be added here)

## Release plan

- [x] Inference in simulation and deployment on the real robot (this repository): Unitree G1 and AgiBot X2 Ultra,
      six trackers, each with its ReTone adapter
- [x] The ReTone adapters and the reference motions ([Hugging Face](https://huggingface.co/SorenShi/ReTone))
- [x] Live demo: MuJoCo and the networks running in the browser ([project page](https://sorenshi.github.io/retone-project-page/play/))
- [ ] Training code for the adapters
- [ ] Teleoperation code

The training code and the teleoperation code will be released in this repository.

## Quick start (simulation, about a minute)

Python 3.10 to 3.12 on Linux, macOS or Windows; no GPU needed.

```bash
git clone https://github.com/SorenShi/retone.git && cd retone
pip install -e ".[retone]"                       # numpy, mujoco, onnxruntime, torch (CPU is enough)
bash scripts/fetch_assets.sh sonic               # SONIC + G1 motions + the ReTone adapters (115 MB, from Hugging Face)

retone-deploy run --tracker sonic --motion M01                               # official gains
retone-deploy run --tracker sonic --motion M01 --retone                      # ReTone underneath
retone-deploy run --tracker sonic --motion M01 --cond weak:legs:0.3          # leg motors deliver 30 % of their torque: falls
retone-deploy run --tracker sonic --motion M01 --cond weak:legs:0.3 --retone # the same robot with ReTone: completes
```

(Outcomes of the last two lines with the default seed; a simulated shift like this is the quickest way to see what
the adapter does. More conditions below.)

Add `--viewer --realtime` to watch (on macOS start it with `mjpython -m retone_deploy run ...`). Every run prints one
line (`SUCCESS` / `FAIL`, how much of the motion was completed, compute time per step) and writes a 50 Hz log;
`python -m retone_deploy.tools.show_trial` summarises the newest one, including the stiffness ReTone commanded per
limb.

From Python:

```python
from retone_deploy import Deployment

Deployment(tracker="sonic", retone=True, backend="sim").run(motion="M01")            # returns the outcome dict
Deployment(tracker="hgpt", retone=True, backend="sim").run(motion="M06", cond="payload:4")
Deployment(tracker="sonic", retone=True, backend="real", iface="en8").run(motion="M01")   # a Unitree G1
```

Switching the tracker is one argument (the robot follows from it); ReTone on or off is one argument.

## What is supported

| Robot | Tracker (`--tracker`) | Weights | Simulation | Fake robot¹ | Real robot |
|---|---|---|---|---|---|
| Unitree G1 (29 DoF) | `sonic` | SONIC, official release | ✓ | ✓ | ✓² |
| | `supermimic` | SuperMimic\*, independent reproduction (not the authors' weights) | ✓ | ✓ | ✓² |
| | `scalebfm` | ScaleBFM-M, official release | ✓ | ✓ | see ³ |
| | `holomotion` | HoloMotion v1.4.1, official release | ✓ | ✓ | not yet run |
| | `hgpt` | HumanoidGPT, official release | ✓ | ✓ | not yet run |
| AgiBot X2 Ultra (31 DoF) | `morphmimic_x2` | MorphMimic, released unified policy | ✓ | ✓ | ✓ |

Every tracker has a ReTone adapter (about 3 MB) and runs in both modes.

¹ A simulated robot that speaks the real wire protocol (DDS for the G1, ROS 2 / AimDK HAL for the X2), driven by the
real-robot back-end: the rehearsal before hardware.
² Run on a real G1, with and without ReTone, with an earlier revision of this code. The released G1 back-end
reproduces that revision's simulated trials array for array and passes the fake-robot rehearsals, but has not itself
been back on the robot. Start as [docs/G1.md](docs/G1.md) section 9 describes.
³ On a real G1 ScaleBFM's waist went into a self-oscillation when its commands were sent earlier than its official
deployment sends them. This repository uses the official command timing and has an oscillation guard; the fix is
verified in simulation and has not been re-run on the robot ([docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)).

## On the robot

ReTone is a drop-in layer: the same sensing, the same tracker inference, the same safety layer and the same trial
protocol run with and without it; the only thing that changes is the box that turns the tracker's joint targets into
`kp`, `kd` and feed-forward torque.

```
state stream 500–1042 Hz ─► FrameAggregator ─► HardwareEstimator ─► Tracker (official observations, gains, timing) ─► q*
                                                                         │
                                                                         ▼
                                                     Impedance: original | retone ─► kp, kd, tau_ff
                                                                         ▼
                                                     Safety.sanitize ─► Robot.write(command)
```

| Mode | What the motors receive |
|---|---|
| `original` (default) | the tracker's official PD table, unchanged, no feed-forward: the official deployment |
| `retone` (`--retone`) | kp = K0·κ, kd = D0·√κ·η, plus a feed-forward torque; κ within [1/3, 3] (`--kappa-max` caps it further) |

```bash
# Unitree G1 (macOS or Linux laptop, Ethernet, DDS) — docs/G1.md
retone-deploy check --robot g1 --iface en8                                    # read-only link check, never commands
bash scripts/rehearse_dds.sh sonic retone nominal M01                         # rehearsal against a fake G1
retone-deploy run --tracker sonic --motion M01 --retone --real --iface en8 --sim-first

# AgiBot X2 Ultra (Ubuntu 22.04, ROS 2 Humble) — docs/X2.md, docs/X2_CHECKLIST.md
retone-deploy guard --robot x2                                                # independent stop process, start it first
retone-deploy check --robot x2 --real [--tilt]                                # read-only check
retone-deploy mode --robot x2 [--take | --release]                            # take / hand back low-level control
retone-deploy run --tracker morphmimic_x2 --motion X04 --tracker-option model_xml=ultra_n --retone --real
```

`--sim-first` plays the trial in MuJoCo first and shows what it predicts before anything is sent to the robot.
`--cond` (the simulated hardware shifts below) is refused on a real robot: on hardware this code injects nothing.

**Safety.** This software commands joint-level torque-capable PD targets on a full-size humanoid. Keep the robot on
a hoist, keep a tested stop in your hand, start with the staged procedures in [docs/G1.md](docs/G1.md) and
[docs/X2.md](docs/X2.md), and read what software cannot catch (a frozen computer, a pulled cable). You run it at your
own risk.

## Trying a hardware shift in simulation

`--cond` changes the simulated robot behind the tracker's back; combine shifts with `+`.

| `--cond` | Meaning |
|---|---|
| `nominal` | nothing |
| `weak:<group>:<ρ>` | the motors of the group deliver ρ of the commanded torque |
| `fault:<group>:<ρ>@<t>` | the same, suddenly, t seconds into the motion |
| `fade:<group>:<ρ>@<t0>-<t1>` | torque fading to ρ between t0 and t1 (a motor heating up) |
| `soft:<group>:<k>` | a softer PD table: kp × k, kd × √k |
| `lat:<ms>` | every command delayed |
| `payload:<kg>` | a load on the torso |
| `wrist:<kg>`, `ankle:<kg>` (also `wrist:left:<kg>` ...) | weights at the wrists / above the ankles |
| `mat:<ms>` | a soft mat under the feet (contact time constant; 20 = the nominal hard floor) |

G1 groups: `all legs left_leg right_leg knees hips ankles waist arms`. Example:
`--cond payload:4+lat:20`.

## Official settings: where "original" comes from

| Tracker | kp / kd / action scale / default pose | Command timing | Notes |
|---|---|---|---|
| SONIC | `gear_sonic_deploy/.../policy_parameters.hpp` (GR00T-WholeBodyControl @6733128a), transcribed value by value and asserted against the formula | as soon as computed | hip pitch uses the 7520_22 motor class: 99.1 / 6.31 |
| ScaleBFM | ScaleTrack `robots/g1_29dof.py`, cross-checked against the official deployment metadata JSON at load time | one control period after the observation (20 ms) | targets clipped to 0.95 × joint range; root position by official reference forcing (`--scalebfm-root ref`) |
| SuperMimic\* | third-party reproduction (CuboiLeo, e8-boneseed-100k), mjlab G1 actuator configuration | as soon as computed | the reproduction has no hardware code; its training-time control interface is used |
| HoloMotion | the ONNX metadata of v1.4.1 `model_16200.onnx` (read and checked at load time) | as soon as computed | no observation history; memory lives in the KV cache |
| HumanoidGPT | Humanoid-GPT `tracking/constants.py` (KPs / KDs / TORQUE_LIMIT) | as soon as computed | 16-frame history; root position from odometry by default (`root_mode=official`: the official xy ≡ 0) |
| MorphMimic (X2) | the checkpoint's own `x2.json`, checked against the upstream source and AgiBot's official RL gains | as soon as computed | `model_xml=ultra` (the older Ultra the weights were trained on) or `ultra_n` (refreshed model, official URDF v1.4.0) |

Under SONIC, ReTone's base table K0 at the hip pitch is the formula value 40.2 / 2.56, as in its training; without
ReTone the official 99.1 / 6.31 is always used.

## Your own tracker

A tracker is one class (`retone_deploy/trackers/base.py`) and one line in `retone_deploy/catalog.py`; new weights for
a registered tracker need no code (`--model`). See [docs/ADD_A_TRACKER.md](docs/ADD_A_TRACKER.md). This release
contains the adapters and their run-time; the code that trains an adapter for a new tracker will follow (release plan
above).

## Layout

```
retone_deploy/
  cli.py              command line
  deployment.py       the Deployment facade: tracker + impedance + back-end + reference + safety + log + runner
  catalog.py          registry of robots and trackers
  impedance.py        original | retone
  runner.py           the phases of one trial (documented at the top of the file)
  estimator.py sensing.py safety.py reference.py shift.py logger.py
  robots/sim.py       MuJoCo back-end, generic over robots
  robots/g1/          Unitree G1: DDS back-end, fake robot, read-only check
  robots/x2/          AgiBot X2: ROS 2 bridge process, guard process, fake robot, check, jog, mode
  trackers/           sonic scalebfm supermimic holomotion hgpt morphmimic_x2
  tools/              verify_assets, bench_timing, show_trial, calibrate_torque
vendor/               the ReTone run-time, taken from the training code (checksummed): G1 and X2 builds
experiments/          motion registries: motions.json (G1), motions_x2.json (X2)
scripts/              fetch_assets, setup_g1, setup_x2_pc, rehearsals, preflight
docs/                 G1.md, X2.md, X2_CHECKLIST.md, ASSETS.md, ADD_A_TRACKER.md, TROUBLESHOOTING.md
tests/                pytest; the simulation tests need the assets
```

## Citation

```bibtex
@misc{retone2026,
  title  = {Adapting Joint Impedance Beneath Frozen Humanoid Motion Trackers},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```

## Licence and acknowledgements

Our code is released under the MIT License ([LICENSE](LICENSE)). The trackers, their weights and the robot models
belong to their authors and come under their own licences ([docs/ASSETS.md](docs/ASSETS.md)); `third_party/aimdk_msgs`
holds the interface definitions of AgiBot's AimDK, and the X2 Ultra model in `retone_deploy/robots/x2/model/` is
AgiBot's, under the Mulan PSL v2 (the licence text is next to it). We thank the authors of SONIC, ScaleBFM, SuperMimic and its reproduction, HoloMotion, HumanoidGPT and
MorphMimic for releasing their work.
