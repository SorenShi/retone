# AgiBot X2 Ultra: on-site checklist

Tick the items in order. If one does not match, stop and go back to the matching section of [X2.md](X2.md).

**How to stop, before anything else**: cross or circle on the PC gamepad is STOP; in the guard's terminal `s` stops
and `r` releases. If the computer freezes, loses power or the cable is pulled, software cannot stop the robot: only
the **e-stop remote** and the **hoist** help.

## 1 Before you leave: on the control PC, without the robot

- [ ] `bash scripts/setup_x2_pc.sh` has finished, and `retone-deploy list` shows `ReTone yes` in the `morphmimic_x2` line
- [ ] `python scripts/rehearse_x2.py`: everything PASS (about 15 minutes, private ROS domain on this PC only)
- [ ] Simulation: `retone-deploy run --tracker morphmimic_x2 --motion X04 --tracker-option model_xml=ultra_n`, twice, the
  second time with `--retone`; SUCCESS both times
- [ ] Fake X2: three new terminals, each first `export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1`, then in turn
  `retone-deploy guard --robot x2`, `retone-deploy fake-robot --robot x2 --lower-after 6 --press-go-every 3`,
  `retone-deploy run --tracker morphmimic_x2 --motion X04 --tracker-option model_xml=ultra_n --real --fake --retone`.
  It must say SUCCESS with `compute p99` far below 20 ms. **Close the three terminals afterwards.**
- [ ] Packed: e-stop remote (charged), PC gamepad, Ethernet cable, hoist, safety rope

## 2 On site: hang, connect

- [ ] Robot on the hoist, feet off the ground, battery above 50 %; wait about one minute after power-on
- [ ] E-stop remote paired, **pressed once**: the joints go limp; then released
- [ ] Cable in the development port on the back, fixed along the rope; interface `10.0.1.2/24` (no gateway);
  `ping 10.0.1.41` answers. Run nothing on 10.0.1.40 (PC1)
- [ ] `ssh agi@10.0.1.41 'cat /home/agi/.aima/env/bashrc'`: note `ROS_DOMAIN_ID`, and the Fast DDS profile if the robot uses one
- [ ] From now on, in every new terminal:

  ```bash
  source /opt/ros/humble/setup.bash; source ros2_ws/install/local_setup.bash; source .venv/bin/activate
  export ROS_DOMAIN_ID=<the robot's> RMW_IMPLEMENTATION=rmw_fastrtps_cpp     # never ROS_LOCALHOST_ONLY
  ```

## 3 Take control and check

| | Command / action | You should see |
|---|---|---|
| ☐ | Terminal 1: `retone-deploy guard --robot x2` | `ready on ROS domain <the robot's>`; this terminal stays open throughout |
| ☐ | Terminal 2: `ros2 run joy joy_node` | |
| ☐ | `retone-deploy check --robot x2 --real` | Streams at about 500 Hz (head 333 Hz); one problem only: the native motion controller is commanding |
| ☐ | Robot gamepad: L2 + R2 + Create together | The joints go limp |
| ☐ | `retone-deploy mode --robot x2 --take`, type `take` when asked | System state becomes `Develop_MC` |
| ☐ | `retone-deploy check --robot x2 --real` again; press the PC gamepad's keys meanwhile | Last line `OK`; square is GO, cross / circle is STOP |
| ☐ | `retone-deploy check --robot x2 --real --tilt`; after Enter push the robot 10–20° forward and let it return | Normally `imu_rotation = identity is right`. If it names `rx180` or similar, add `--imu-rotation rx180` to every command from now on and repeat until OK; if quaternion and accelerometer disagree, **stop** |
| ☐ | `retone-deploy jog --robot x2 --joint left_knee_joint`; when that is right, `retone-deploy jog --robot x2 --all` (about 5 minutes) | The named joint moves, in the announced direction; at the end `all as commanded` |
| ☐ | `retone-deploy jog --robot x2 --joint left_elbow_joint --cycles 20` three times, each with one way of stopping: PC gamepad STOP; the robot gamepad's damping keys; `s` in the guard (then `r`) | The joint goes limp at once every time. If the robot gamepad does not stop it, note that and use the other two |

## 4 Run X04: open up ReTone in stages, on the hoist

```bash
R="retone-deploy run --tracker morphmimic_x2 --motion X04 --tracker-option model_xml=ultra_n --real"   # append --imu-rotation ... if section 3 found one
```

| Stage | Command | Pass (before the next stage) |
|---|---|---|
| ☐ 1 | `$R` | SUCCESS with the official gains |
| ☐ 2 | `$R --retone --kappa-max 1.5 --ff-scale 0` | SUCCESS. Stiffness and damping only, at most 1.5× |
| ☐ 3 | `$R --retone --kappa-max 1.5` | SUCCESS and no shakier than stage 2. From here the feed-forward torque goes out in the HAL's `effort` field; if it gets worse go back to stage 2 and keep both logs |
| ☐ 4 | `$R --retone` | SUCCESS; the legs' stiffness multiplier sits roughly between 0.8 and 1.8 and does not stay at 1/3 or 3 |

**Every run**:

1. the robot stands up, hanging;
2. lower it until both feet are firmly down, press **square** to hand over to the policy (with less than about 17 %
   of the weight on the legs a second press within 3 s is required);
3. slacken the rope, step back, press **square**: the motion starts;
4. at the end **tighten the rope first**, then press **square**: the robot goes to damping.

**After every run**: `python -m retone_deploy.tools.show_trial`, and confirm:

- the result is SUCCESS and `compute p99` is far below 20 ms;
- overruns and clips are 0 and there is no robot event.

With `--retone` the start-up output must not contain a WARNING. A WARNING means other MorphMimic weights are loaded
than the ones the adapter was trained under.

## 5 Ending

- [ ] The robot hangs; the program has exited (damping)
- [ ] `retone-deploy mode --robot x2 --release` hands control back. If it fails, try in turn: `r` in the guard and
  again; `aima em start-app mc`; restart the robot
- [ ] `q` in the guard's terminal (only after the control program has ended)
- [ ] Take the logs under `logs/<date>/` with you (`.npz` + `.json`)
