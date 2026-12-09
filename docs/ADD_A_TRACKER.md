# Adding a tracker, other weights, or a robot

For people who want to plug in their own motion-tracking policy (or newly trained weights).

## Other weights only

Registered trackers that accept a `model` argument (their module docstring says so) can be pointed at new files
without touching the code:

```bash
retone-deploy run --tracker morphmimic_x2 --motion X04 --model /path/to/checkpoint_dir      # policy.onnx + x2.json
retone-deploy run --tracker morphmimic_x2 --motion X04 --model ... --tracker-option model_xml=ultra_n
python -m retone_deploy.trackers.morphmimic_x2 /path/to/checkpoint_dir --model-xml ultra_n    # check only, runs nothing
```

Loading verifies the shapes of the ONNX inputs and outputs, joint names and order, the joint mapping (perm / sign /
offset), gains and torque limits against the chosen robot model, and refuses with the item that does not match.
Any other constructor argument goes through `--tracker-option KEY=VALUE` (the value is parsed as JSON: `threads=2`,
`root_mode=official`).

## Adding a tracker

1. Create a module in `retone_deploy/trackers/` with a subclass of `Tracker`
   ([`trackers/base.py`](../retone_deploy/trackers/base.py)). Its docstring names the source of every official number
   (repository, commit, file, line): the "original" mode of this repository must equal the official deployment.
2. Required attributes (every per-joint array in **robot order**, `robot.joints`):

   | Attribute | Meaning |
   |---|---|
   | `robot` | The robot it drives (a `RobotSpec`, e.g. `retone_deploy.robots.g1.G1`) |
   | `kp` `kd` `tau_max` | Gains and torque limits the official deployment really sends |
   | `default_q` | The official stand pose (used for standing up, hand-over and standing) |
   | `kp_adapter` `kd_adapter` | The base table K0 / D0 that ReTone multiplied in training (usually = kp / kd) |
   | `trained_tau_max` (optional) | Torque limits of the robot ReTone was trained on, only if they differ from `tau_max` (MorphMimic X2 runs on the refreshed model); the adapter's features and feed-forward bound use them |
   | `nominal` | Nominal MuJoCo model for the estimator: `nominal_from_names(mujoco, model, robot)` |
   | `scene_xml` | Scene loaded by the simulated back-end (needs a floor) |
   | `q_lower` `q_upper` | Joint ranges: `self.joint_limits()` |
   | `control_dt` `sim_dt` | Policy period (0.02) and the physics step it was trained with |
   | `command_latency_s` | How long after its observation a command reaches the motors in the official deployment (sent as soon as computed = 0; ScaleBFM = one period). Every back-end honours it |
   | `lookahead` | How many reference frames after the current one `act` reads |
   | `auto_handover` | Whether the leg-load estimate is reliable in its stand pose; if not, set False and the policy takes over only on the operator's GO |

3. Methods:

   | Method | Called | Contract |
   |---|---|---|
   | `set_reference(ref_qpos)` | Before the robot moves | `[T, 7 + nj]`: root position, root quaternion (w, x, y, z), joints (robot order), 50 Hz. Put slow precomputation here |
   | `align(ref_aligned, reading)` | When the policy takes over (inside the control loop) | The same reference translated and rotated about the vertical onto the robot. Must be fast |
   | `reset(reading)` | After `align` | Clear the history |
   | `act(frame, reading)` | Every 20 ms | Returns joint position targets (robot order) |

   `reading` is the estimator's output: `q`, `qd` (robot order), `root_quat` (w, x, y, z; pelvis IMU),
   `root_angvel_local` (body frame), `root_linvel_world`, `root_pos_world` (leg-inertial odometry), `foot_force`, and
   the torque quantities ReTone uses (adapter order). Do not read the wall clock and do not depend on the reference's
   absolute heading or position (on a robot the heading is arbitrary).

4. One line at the end of [`catalog.py`](../retone_deploy/catalog.py):

   ```python
   register_tracker("name", "g1", "retone_deploy.trackers.name:ClassName", "one line (the official release it is)",
                    assets=("name/model_file", "name/scene.xml"))      # `list` reports which of them are missing
   ```

5. Put the files in `assets/<name>/` and add the checkpoint's sha256 to `EXPECTED` in `tools/verify_assets.py`.
6. Verify, in this order:
   - **frame-by-frame, open loop, against the official implementation**: feed the same sequence of states to the
     official code and to your wrapper; observation vectors and joint targets should agree to about 1e-5;
   - closed loop in simulation: `retone-deploy run --tracker name --motion M01` and `M06`, also with
     `--loop-delay-ms 8 --loop-jitter-ms 3`;
   - the result does not depend on the robot's starting heading or position; two runs of the same object in a row
     give the same result;
   - time per step: `python -m retone_deploy.tools.bench_timing` (the p99 of tracker + estimator + ReTone must be far
     below the 20 ms period);
   - a rehearsal on the fake robot ([G1.md](G1.md) section 7, [X2.md](X2.md)).

## ReTone for it

The adapter's files go to `assets/retone/<tracker name>/`: `selected.json` (names the checkpoint), the actor
checkpoint, `calib.json`, `fm.pt`. The base table of its training must equal `kp_adapter` / `kd_adapter`.
The ReTone run-time (`vendor/tone`, `vendor/impedance`) is the training code itself and carries robot constants
(mass, the gain-formula table): there is one build per robot, G1 in `vendor/` and X2 in `vendor/retone_x2/`,
registered in `paths.RUNTIMES`. A robot without its own build cannot use ReTone; `--retone` is then refused with
the reason. Training code for new adapters is not part of this release.

## Adding a robot

1. Create the package `retone_deploy/robots/<name>/`; its `__init__.py` defines the `RobotSpec` (joint order = the
   hardware's order, IMU position, foot bodies, joint groups, the kd of the stop command, what the GO / STOP buttons
   are) and `make_backend(kind, tracker, *, fake, torque_scale, control_dt, **options)`.
2. The back-end implements the `Robot` protocol of [`robots/base.py`](../retone_deploy/robots/base.py): `start`,
   `stop`, `read_frame`, `write(cmd, delay_s, not_before_s)`, `set_accel_bias`, `describe`, and the attributes `spec`,
   `lockstep`, `real`. It delivers one `FramePacket` per 20 ms of robot clock. After a stop it may send only the stop
   command; when the connection is lost `read_frame` raises `CommsError`.
3. Optional tool modules (each with `main(argv)`; they appear on the command line by themselves): `check`
   (read-only check), `fake` (a fake robot speaking the real protocol), `guard`, `jog`, `mode`.
4. Register it in `catalog.py`: `register_robot("name", "retone_deploy.robots.name:SPEC", "label", motions="motions_name.json")`.
5. The simulated back-end `robots/sim.py` works for any `RobotSpec`; nothing to write.
6. The two joint orders are never mixed implicitly: robot order (`spec.joints`) and ReTone's 29 adapter joints
   (`spec.adapter_joints`, found in the robot by name); convert with `spec.to_adapter` / `spec.from_adapter`. Joints
   outside the adapter (the X2's head) always use the tracker's own gains.
