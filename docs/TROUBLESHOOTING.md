# Troubleshooting

Each entry: what you see, why, what the code does about it, what you do. The G1 entries all happened on a real
robot.

## Unitree G1

**LowState arrives at about 1042 Hz, not 500 Hz**
- Seen: the read-only check reports about 1042 Hz.
- Why: newer firmware publishes `rt/lowstate` at about 1 kHz with `tick` in milliseconds.
- Now: both 500 Hz and about 1000 Hz are accepted; a control period closes every 20 ms of robot clock (counting
  messages is the fallback when `tick` is not in milliseconds).

**Inference is twice as slow on the robot as in simulation**
- Why: a 1 kHz Python callback competes with inference for the interpreter lock; an IDE was open on the control
  laptop.
- Now: state messages are received as raw bytes, each message does the minimum, and one period is aggregated in one
  go on the control thread; on a 1042 Hz fake robot the cost equals that at 500 Hz. Still close IDEs, screen
  recording and video calls on the control computer.
- If the raw byte layout does not match this computer's decoder (other firmware), the start-up self-check refuses
  and says so; `--robot-option decode=sdk` falls back to the SDK's decoder.

**ScaleBFM: the waist shakes violently after landing**
- Seen: as soon as the policy takes over, the waist-roll target flips sign every 20 ms (25 Hz), joint velocity up to
  ±19 rad/s; the operator presses B.
- Why: ScaleBFM's official waist gains are kp 300 / kd 5 and the policy feeds waist-roll velocity back strongly;
  the real waist drive has backlash, so the motor-side velocity spikes on every command change; a command sent
  10–12 ms after its sample puts the spike exactly on the next sample. The official ScaleBridge reads the next
  observation right after publishing a target and then sleeps: its commands trail the observation by one full
  period. With a loose waist joint the simulation reproduces it: commands that take effect 12–18 ms into the period
  shake, ≤ 10 ms or ≥ 20 ms do not.
- Now: ScaleBFM is sent with the official timing (`command_latency_s = 0.02`), and a general oscillation guard goes
  to damping when any joint target flips back and forth six frames in a row with a large amplitude
  (`abort:oscillation:<joint>`).
- Note: the fix has not been re-run on a robot. The first time, hand on B and eyes on the waist.

**The operator does not know what to press**
- Now: every waiting phase says what the robot is doing, what you do, and which key to press; at the end it says
  "tighten the rope first, then press Start".

**A demanding motion is unstable right after landing**
- Seen: the first frame of a motion is a deep lunge; taking over straight into it made the policy fight while still
  half-hanging.
- Now: after the hand-over the policy first balances on the stand pose; only after Start does it move to the first
  frame, in 1.5 s.

**The cable drops for a moment during a trial**
- Seen: `error:CommsError:LowState stream stopped`; DDS prints `ddsi_udp_conn_write ... failed`.
- Why: a loose USB-C network adapter.
- Now: the program damps and ends the trial. Reseat adapter and cable, label `i`, repeat.

**The control computer sleeps**
- The program prevents sleep while it runs, but a closed lid still sleeps. Lid open and on mains for the session.

**macOS receives nothing**
- The "Local Network" dialog of the first run must be allowed (System Settings → Privacy & Security → Local Network
  → enable Terminal).

**Handed over too early: the robot sinks and tips forward once the policy has it**
- Seen (fake G1): HGPT was handed over by a Start press with 19 % of the weight on the legs while the rope kept
  lowering; the policy did not hold. The same trial handed over automatically at 35 % or 60 % stood.
- Now: a GO with less than half the hand-over threshold on the legs answers "keep lowering; press again within 3 s
  to hand over".

**ScaleBFM's wrists stay bent in simulation**
- The elbow and wrist collision geometry of ScaleBFM's own XML overlaps by 2.2 cm at the zero pose, which pushes the
  wrist pitch to about ±82°. The deployment simulation excludes those two pairs; `RETONE_SIM_RAW_COLLISIONS=1`
  restores the original. The robot does not have this problem.

## Stopping and exiting

| Situation | Behaviour |
|---|---|
| Operator STOP (G1: B / Select; X2: PC gamepad cross / circle) | Damping at once, in every phase |
| Ctrl-C, closed terminal (SIGHUP), `kill` (SIGTERM) | Damping is sent and the log saved, then the program exits; a second Ctrl-C cannot interrupt this; at exit every robot connection is stopped once more |
| Control loop stuck for 150 ms | The back-end's watchdog sends damping by itself |
| `kill -9`, frozen computer, power cut, pulled cable | Beyond this process: the G1 keeps its last command (remote L2 + B, power off, safety rope); for the X2 see [X2.md](X2.md) |
| A stop raised by the back-end itself (watchdog, link error) | The log records the real reason (e.g. `abort:control_loop_watchdog`), not "operator pressed B" |

## Where the logs are

- Robot: `logs/<date>/`; simulation: `logs_sim/sim/<date>/`; fake robot: `logs_sim/fake_robot/<date>/`
  (`scripts/rehearse_dds.sh` writes to `logs/rehearsal/`); `--sim-first` previews: `logs_sim/<date>/<trial>/`.
  Every log's JSON says whether it was recorded on a real robot (`real_robot`).
- One `.npz` (50 Hz arrays) and one `.json` (configuration, outcome, what the back-end measured, the traceback on an
  error) per trial.
- `python -m retone_deploy.tools.show_trial [log]` prints what happened in a trial.
