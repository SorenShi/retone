"""Hardware shifts injected BELOW the tracker and the adapter (neither can see this module's configuration).
Every per-joint array here is in robot order; joint groups ("legs", "waist", ...) are the robot's own
(`RobotSpec.groups`).

The servo of the paper (Eq. 1):  tau = rho sat(kappa k_s K0 (q* - q) - sqrt(kappa) eta d_s D0 dq + tau_ff) - tau_L,
with command delay L_c on (q*, kappa, eta, tau_ff).  On a real G1 the following members of that family can
be produced exactly, in the command path between the controller and the motor drivers:

  kp_scale, kd_scale  "retuned / softer PD table": the gains reaching the drivers are k_s kp, d_s kd.
                      Physically real; the drive torque telemetry (tau_est) is the true torque.
  cmd_latency_ms      the whole command (q*, kp, kd, tau_ff) reaches the drivers this much later; the PD itself
                      still runs in the driver on fresh measurements.  Physically real (benchmark CommandDelay).
  strength (rho)      EMULATED torque-constant loss: the delivered law is rho (kp e - kd dq + tau_ff), obtained
                      by scaling kp, kd and tau_ff by rho.  A real loss sits after the current loop, so the drive
                      telemetry K_t,nom i_q reports the PRE-loss torque; the emulation therefore reports
                      tau_est / rho to every consumer (benchmark ActuatorModel: "the COMMANDED torque is what the
                      observer and the features see").  Position / velocity feedback is untouched.

Payloads are physical (strapped mass) and only recorded as metadata here; the simulated plant adds them
to the model (retone_deploy.robots.sim).  Besides the backpack these are wrist weights and ankle weights
(`wrist:` / `ankle:`), i.e. the benchmark's hand-held and ankle load worlds as an operator can strap them on.
"""
from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass, field

import numpy as np

from retone_deploy.robots.base import Command, RobotSpec

# Where a strapped weight sits in the simulated model: (body, offset in that body's frame [m]).  {side} = left | right.
# Default (G1): wrist_yaw_link is the distal wrist flange.
# X2: the wrist chain runs elbow -> wrist_yaw -> wrist_pitch -> wrist_roll along -z, and wrist pitch/roll are 6 N m;
# `forearm` straps above the wrist on wrist_yaw_link (loading the 36 N m elbow & 60 N m shoulder safely), while `wrist`
# sits at the distal wrist_roll_link.
LOAD_SITES = {
    "wrist": ("{side}_wrist_yaw_link", (0.03, 0.0, 0.0)),     # strap around the wrist flange, just behind the hand
    "forearm": ("{side}_elbow_link", (0.12, 0.0, 0.0)),       # strap around the forearm (G1)
    "ankle": ("{side}_knee_link", (0.0, 0.0, -0.25)),         # strap around the shank, just above the ankle
}
LOAD_SITES_BY_ROBOT = {
    "g1": LOAD_SITES,
    "x2": {
        "wrist": ("{side}_wrist_roll_link", (0.0, 0.0, -0.04)),   # distal wrist / hand on X2
        "forearm": ("{side}_wrist_yaw_link", (0.0, 0.0, -0.05)),  # mid-forearm (spares the 6 N m wrist pitch/roll)
        "ankle": ("{side}_knee_link", (0.0, 0.0, -0.22)),         # shank above the ankle
    },
}
SIDES = ("left", "right")


def _parse_timing(raw: str) -> tuple[float, float, float | None]:
    """Parse '<val>[@<t0>[-<t1>]]' -> (val, onset_s or nan, end_s or None)."""
    if "@" not in raw:
        return float(raw), math.nan, None
    val_s, at_s = raw.split("@", 1)
    if "-" in at_s:
        t0_s, t1_s = at_s.split("-", 1)
        t0, t1 = float(t0_s), float(t1_s)
        if not t1 > t0 >= 0.0:
            raise ValueError(f"{raw!r}: expected @<t0>-<t1> with 0 <= t0 < t1")
        return float(val_s), t0, t1
    t0 = float(at_s)
    if t0 < 0.0:
        raise ValueError(f"{raw!r}: onset time must be >= 0")
    return float(val_s), t0, None


@dataclass
class ShiftSpec:
    name: str = "nominal"
    kp_scale: list = field(default_factory=list)     # per joint, robot order (make_condition fills all four)
    kd_scale: list = field(default_factory=list)
    strength: list = field(default_factory=list)
    tau_limit_scale: list = field(default_factory=list)  # pure torque-limit derating l in (0, 1]
    emulate_torque_limit: bool = False               # if True, also enforce |tau| <= rho * l * tau_max
    cmd_latency_ms: float = 0.0
    onset_s: float = -2.0          # relative to the start of the test window (negative: during the hold of frame 0)
    ramp_s: float = 1.0            # linear ramp from nominal (0 = step, the benchmark's sudden fault)
    kp_onset_s: float | None = None    # optional per-channel timing (None => use onset_s / ramp_s)
    kp_ramp_s: float | None = None
    lat_onset_s: float | None = None
    lat_ramp_s: float | None = None
    limit_onset_s: float | None = None
    limit_ramp_s: float | None = None
    payload_kg: float = 0.0        # physical; metadata on hardware, added to the model in simulation (static if not scheduled)
    payload_body: str = "torso_link"
    payload_offset: list = field(default_factory=lambda: [-0.12, 0.0, 0.10])   # backpack: behind and above the torso origin
    payload_static: bool = True    # False when payload:<kg>@<t0> is scheduled mid-motion (not welded from boot)
    hand_mass_kg: float = 0.0      # extra mass at each wrist (dexterous hands on the real robot); physical, like payload
    loads: list = field(default_factory=list)   # static strapped weights: {"name", "kind", "side", "body", "offset", "kg"}
    scheduled_loads: list = field(default_factory=list)  # timed mid-motion loads: + start_s, end_s, rise_s, fall_s
    floor_tc_ms: float = 0.0       # soft mat under the feet (physical): contact time constant given to the simulated floor
    family: str = "nominal"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def plant_loads(self) -> list:
        """Static rigid masses welded to the simulated plant from boot: (name, body, offset, kg)."""
        out = []
        if self.payload_kg > 0 and self.payload_static:
            out.append(("retone_payload", self.payload_body, tuple(self.payload_offset), float(self.payload_kg)))
        if self.hand_mass_kg > 0:
            out += [(f"retone_hand_{side}", f"{side}_wrist_yaw_link", (0.10, 0.0, 0.0), float(self.hand_mass_kg))
                    for side in SIDES]
        out += [(ld["name"], ld["body"], tuple(ld["offset"]), float(ld["kg"])) for ld in self.loads]
        return out

    def operator_loads(self) -> str:
        """What the operator has to strap on or apply ('' if nothing).  The Dex3 hands (`hands:`) are part of
        the robot and are not listed."""
        parts = [f"{self.payload_kg:g} kg backpack on the torso"] if (self.payload_kg > 0 and self.payload_static) else []
        parts += [f"{ld['kg']:g} kg on the {ld['side']} {ld['kind']}" for ld in self.loads]
        for ld in self.scheduled_loads:
            where = "backpack on the torso" if ld["kind"] == "payload" else f"on the {ld['side']} {ld['kind']}"
            span = (f"apply at t={ld['start_s']:g}s, remove at t={ld['end_s']:g}s"
                    if ld.get("end_s") is not None else f"apply at t={ld['start_s']:g}s")
            parts.append(f"{ld['kg']:g} kg {where} ({span})")
        if self.floor_tc_ms > 0:
            parts.append("soft mat under the feet")
        return ", ".join(parts)

    @property
    def is_nominal(self) -> bool:
        lim_ok = (not self.tau_limit_scale) or np.allclose(self.tau_limit_scale, 1)
        return (np.allclose(self.kp_scale, 1) and np.allclose(self.kd_scale, 1) and np.allclose(self.strength, 1)
                and lim_ok and self.cmd_latency_ms == 0)


def make_condition(text: str, robot: RobotSpec) -> ShiftSpec:
    """Parse a condition string for `robot`; '+' combines.  <group> is one of robot.groups.  Grammar (benchmark
    family names):
         nominal
         soft:<group>:<k_s>[@<t0>[-<t1>]]     softer PD table, kp x k_s, kd x sqrt(k_s)        (rs_table_soft_*)
         weak:<group>:<rho>                   emulated strength loss from the start             (rs_weak_*)
         weaklim:<group>:<rho>                weakness + faithful rho * tau_max torque ceiling
         fault:<group>:<rho>@<t>              emulated sudden loss t seconds into the motion    (rs_fault_*)
         faultlim:<group>:<rho>@<t>           sudden fault + faithful rho * tau_max torque ceiling
         fade:<group>:<rho>@<t0>-<t1>         emulated gradual loss, linear from t0 to t1 s     (rs_drift_*)
         limit:<group>:<l>[@<t0>[-<t1>]]      pure torque-limit derating l * tau_max (P5)
         lat:<ms>[@<t0>]                      command latency (from start or step at t0)        (rs_cmd_latency_all)
         payload:<kg>[@<t0>[-<t1>]]           strapped back mass (static or step-applied at t0) (d_backpack-like)
         hands:<kg>                           mass added at each wrist (simulation of mounted dexterous hands)
         forearm:[<side>:]<kg>[@<t0>[-<t1>]]  forearm weight (recommended for X2: spares 6 N m wrists)
         wrist:[<side>:]<kg>[@<t0>[-<t1>]]    wrist weight, on both wrists or on one (left | right)
         ankle:[<side>:]<kg>[@<t0>[-<t1>]]    ankle weight, likewise
         mat:<ms>                             soft mat under the feet (physical)
       e.g.  weak:legs:0.4   lat:20@3.0   soft:right_leg:0.5+lat:20   faultlim:legs:0.6@4.0
             payload:4@2.0   forearm:right:1.5@2.0-9.0   limit:legs:0.7
    """
    nj = robot.nj
    sites = LOAD_SITES_BY_ROBOT.get(robot.name, LOAD_SITES)

    def _vec(group: str, value: float) -> np.ndarray:
        v = np.ones(nj); v[list(robot.group(group))] = value
        return v

    spec = ShiftSpec(name=text, kp_scale=[1.0] * nj, kd_scale=[1.0] * nj, strength=[1.0] * nj,
                     tau_limit_scale=[1.0] * nj)
    families = []
    for part in [p for p in text.split("+") if p]:
        tok = part.split(":")
        kind = tok[0]
        if kind == "nominal":
            continue
        if kind == "soft":
            g = tok[1]
            k, t0, t1 = _parse_timing(tok[2])
            spec.kp_scale = (np.asarray(spec.kp_scale) * _vec(g, k)).tolist()
            spec.kd_scale = (np.asarray(spec.kd_scale) * _vec(g, math.sqrt(k))).tolist()
            if not math.isnan(t0):
                spec.kp_onset_s = t0
                spec.kp_ramp_s = 0.0 if t1 is None else (t1 - t0)
        elif kind in ("weak", "weaklim"):
            spec.strength = (np.asarray(spec.strength) * _vec(tok[1], float(tok[2]))).tolist()
            if kind == "weaklim":
                spec.emulate_torque_limit = True
        elif kind in ("fault", "faultlim"):
            level, onset = tok[2].split("@")
            spec.strength = (np.asarray(spec.strength) * _vec(tok[1], float(level))).tolist()
            spec.onset_s = float(onset); spec.ramp_s = 0.0
            if kind == "faultlim":
                spec.emulate_torque_limit = True
        elif kind == "fade":
            level, span = tok[2].split("@")
            t0, t1 = (float(x) for x in span.split("-"))
            if not t1 > t0 >= 0:
                raise ValueError(f"{part!r}: expected fade:<group>:<rho>@<t0>-<t1> with 0 <= t0 < t1")
            spec.strength = (np.asarray(spec.strength) * _vec(tok[1], float(level))).tolist()
            spec.onset_s = t0; spec.ramp_s = t1 - t0
        elif kind == "limit":
            g = tok[1]
            lv, t0, t1 = _parse_timing(tok[2])
            if not 0.0 < lv <= 1.0:
                raise ValueError(f"{part!r}: torque-limit scale must be in (0, 1]")
            spec.tau_limit_scale = (np.asarray(spec.tau_limit_scale) * _vec(g, lv)).tolist()
            if not math.isnan(t0):
                spec.limit_onset_s = t0
                spec.limit_ramp_s = 0.0 if t1 is None else (t1 - t0)
        elif kind == "mat":
            spec.floor_tc_ms = float(tok[1])
            if spec.floor_tc_ms < 20.0:
                raise ValueError(f"{part!r}: the time constant must be at least 20 ms (the nominal floor)")
        elif kind == "lat":
            ms, t0, t1 = _parse_timing(tok[1])
            spec.cmd_latency_ms = float(ms)
            if not math.isnan(t0):
                spec.lat_onset_s = t0
                spec.lat_ramp_s = 0.0 if t1 is None else (t1 - t0)
        elif kind == "payload":
            kg, t0, t1 = _parse_timing(tok[1])
            if kg <= 0:
                raise ValueError(f"{part!r}: the mass must be positive")
            spec.payload_kg = float(kg)
            if math.isnan(t0):
                spec.payload_static = True
            else:
                spec.payload_static = False
                spec.scheduled_loads.append({
                    "name": "retone_payload", "kind": "payload", "side": "torso",
                    "body": spec.payload_body, "offset": list(spec.payload_offset),
                    "kg": float(kg), "start_s": float(t0), "end_s": t1, "rise_s": 0.15, "fall_s": 0.15,
                })
        elif kind == "hands":
            spec.hand_mass_kg = float(tok[1])
        elif kind in sites:
            if len(tok) not in (2, 3) or (len(tok) == 3 and tok[1] not in SIDES):
                raise ValueError(f"{part!r}: expected {kind}:<kg>[@<t0>[-<t1>]] or {kind}:left|right:<kg>[@<t0>[-<t1>]]")
            kg, t0, t1 = _parse_timing(tok[-1])
            if kg <= 0:
                raise ValueError(f"{part!r}: the mass must be positive")
            body, offset = sites[kind]
            for side in ((tok[1],) if len(tok) == 3 else SIDES):
                entry = {"name": f"retone_{kind}_{side}", "kind": kind, "side": side,
                         "body": body.format(side=side), "offset": list(offset), "kg": float(kg)}
                if math.isnan(t0):
                    spec.loads.append(entry)
                else:
                    entry.update(start_s=float(t0), end_s=t1, rise_s=0.15, fall_s=0.15)
                    spec.scheduled_loads.append(entry)
        else:
            raise ValueError(f"unknown condition component {part!r}")
        families.append(kind)
    spec.family = "+".join(families) if families else "nominal"
    return spec


def _channel_fraction(enabled: bool, t_motion: float, onset_s: float, ramp_s: float) -> float:
    if not enabled:
        return 0.0
    if ramp_s > 0:
        return min(max((t_motion - onset_s) / ramp_s, 0.0), 1.0)
    return 1.0 if t_motion >= onset_s - 1e-9 else 0.0


class ShiftInjector:
    """Applies the driver-side part of a ShiftSpec to outgoing commands and incoming torque telemetry."""

    def __init__(self, spec: ShiftSpec, emulate_torque_limit: bool = False):
        self.spec = spec
        self.kp1 = np.asarray(spec.kp_scale, dtype=np.float64)
        self.kd1 = np.asarray(spec.kd_scale, dtype=np.float64)
        self.rho1 = np.asarray(spec.strength, dtype=np.float64)
        self.lim1 = (np.asarray(spec.tau_limit_scale, dtype=np.float64)
                     if spec.tau_limit_scale else np.ones_like(self.rho1))
        if np.any(self.rho1 <= 0) or np.any(self.kp1 <= 0) or np.any(self.kd1 <= 0) or np.any(self.lim1 <= 0):
            raise ValueError("shift scales must be positive")
        self.emulate_torque_limit = bool(spec.emulate_torque_limit or emulate_torque_limit)
        self.lat1 = float(spec.cmd_latency_ms) / 1000.0
        self.fraction = 0.0
        self.kp_fraction = 0.0
        self.lat_fraction = 0.0
        self.limit_fraction = 0.0
        self.enabled = True

    def tick(self, t_motion: float) -> float:
        """Advance to motion time t (s, 0 = start of the test window); returns the primary active fraction in [0, 1]."""
        s = self.spec
        self.fraction = _channel_fraction(self.enabled, t_motion, s.onset_s, s.ramp_s)
        self.kp_fraction = _channel_fraction(
            self.enabled, t_motion,
            s.onset_s if s.kp_onset_s is None else s.kp_onset_s,
            s.ramp_s if s.kp_ramp_s is None else s.kp_ramp_s,
        )
        self.lat_fraction = _channel_fraction(
            self.enabled, t_motion,
            s.onset_s if s.lat_onset_s is None else s.lat_onset_s,
            s.ramp_s if s.lat_ramp_s is None else s.lat_ramp_s,
        )
        self.limit_fraction = _channel_fraction(
            self.enabled, t_motion,
            s.onset_s if s.limit_onset_s is None else s.limit_onset_s,
            s.ramp_s if s.limit_ramp_s is None else s.limit_ramp_s,
        )
        return self.fraction

    @property
    def rho(self) -> np.ndarray:
        return 1.0 + self.fraction * (self.rho1 - 1.0)

    @property
    def kp_effective_scale(self) -> np.ndarray:
        return 1.0 + self.kp_fraction * (self.kp1 - 1.0)

    @property
    def tau_limit_scale(self) -> np.ndarray:
        """Per-joint delivered torque limit scale relative to nominal tau_max."""
        lim = 1.0 + self.limit_fraction * (self.lim1 - 1.0)
        if self.emulate_torque_limit:
            lim = lim * self.rho
        return np.clip(lim, 0.05, 1.0)

    @property
    def latency_s(self) -> float:
        """Command latency: follows its own onset (default: global onset_s / ramp_s) and `enabled`."""
        return self.lat1 * self.lat_fraction

    def apply(self, cmd: Command) -> Command:
        ks = 1.0 + self.kp_fraction * (self.kp1 - 1.0)
        ds = 1.0 + self.kp_fraction * (self.kd1 - 1.0)
        rho = self.rho
        return Command(cmd.q.copy(), cmd.kp * ks * rho, cmd.kd * ds * rho, cmd.tau * rho)

    def telemetry(self, tau_est: np.ndarray) -> np.ndarray:
        """Drive torque as the (emulated) current sensor reports it: pre-loss."""
        return np.asarray(tau_est, dtype=np.float64) / self.rho


class DelayLine:
    """Commands waiting for their release time: push(t_release, cmd); due(t_now) returns the newest command whose
    release time has come, or None (the back-end keeps the previous command).  A real back-end pushes from the
    control loop and releases from its receive thread, hence the lock."""

    def __init__(self):
        self.queue: list[tuple[float, Command]] = []
        self.lock = threading.Lock()

    def push(self, t_release: float, cmd: Command) -> None:
        with self.lock:
            self.queue.append((float(t_release), cmd))

    def due(self, t_now: float) -> Command | None:
        out = None
        with self.lock:
            while self.queue and self.queue[0][0] <= t_now + 1e-9:
                out = self.queue.pop(0)[1]
        return out

    def clear(self) -> None:
        with self.lock:
            self.queue.clear()
