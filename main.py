"""Wave hello: your robot says hello in its own way, then goes back to rest. A gentle first app.

Each kind of robot waves the way its driver allows, small and slow:

- SO-101 and SO-100 arms: the arm rises, waves its wrist three times, then folds back to rest. Every
  move is streamed, one small step per tick, so no joint ever jumps: glides go at most 45 degrees a
  second and the wave peaks just under that. The app never aims at the folded rest pose itself. It
  glides back to where it started, held 10 degrees inside the arm's limits, then ends, and the
  arm's own slow fold to rest does the last part.
- Lynxmotion AL5D: from its home pose the forearm lifts 30 degrees, the wrist waves 20 degrees each
  way three times, then the arm goes back home. One timed move at a time, at most 25 degrees a second.
- Universal Robots arms, Franka Panda and FR3: the arm waves from where it stands. Only the last
  joint turns, the tool flange twisting 20 degrees each way twice, so the flange stays where it is.
  Then the arm goes back to the exact pose it started in.
- Kinova Gen3 (7 or 6 joints): the same, with the wrist bending 10 degrees each way (its last joint
  turns without end, so it is left alone).
- AgileX Piper (Piper, H, L, X) and UFACTORY xArm 5, 6, 7, Lite 6 and 850: the same as the UR arms, the
  last joint twisting 20 degrees each way twice, then back to the start pose.
- Pollen Reachy Mini: wiggles its antennas three times, tilts its head side to side twice, then goes back
  to the tilt, turn and antenna angles it started with, the head centred (every head move centres it). Asleep, it wakes up first and goes back to sleep at the end.
- Pepper: says hello with its own hello gesture, through NAOqi's animated speech.
- Unitree Go2: stands up, waves a front paw (the maker's own Hello trick), then lies down.
- Unitree G1 and R1: the maker's own wave gesture, standing in place.
- iRobot Create 2: shows HI, plays a short tune and wiggles about 15 degrees left and right on the spot.

The arms that take one blocking move at a time (UR, Franka, Kinova, Piper, xArm) and the robots whose
calls block (Reachy Mini, Pepper, Go2, G1, R1) get each call on a thread of its own, so ``loop()`` never blocks and a
Stop lands on any tick. The app opens no camera or microphone.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from monorobot.hal.rpc_protocol import StoppedByUser
from monorobot.sdk.app import App

log = logging.getLogger("wave-hello")

# --------------------------------------------------------------------------- the robots

UR_TYPES = frozenset(f"universal_robots_{m}" for m in ("ur3e", "ur5e", "ur10e", "ur16e", "ur20", "ur30",
                                                        "ur3", "ur5", "ur10"))
KINDS: dict[str, str] = {
    "hf_so101_follower": "so101",
    "hf_so100_follower": "so100",
    "lynxmotion_al5d": "al5d",
    **dict.fromkeys(sorted(UR_TYPES), "ur"),
    "agilex_piper": "piper",
    "agilex_piper_h": "piper",
    "agilex_piper_l": "piper",
    "agilex_piper_x": "piper",
    "ufactory_xarm5": "xarm5",
    "ufactory_xarm6": "xarm6",
    "ufactory_lite6": "xarm6",
    "ufactory_850": "xarm6",
    "ufactory_xarm7": "xarm7",
    "pollen_reachy_mini": "reachy",
    "kinova_gen3_7dof": "kinova7",
    "kinova_gen3_6dof": "kinova6",
    "franka_panda": "franka",
    "franka_fr3": "franka",
    "softbank_pepper": "pepper",
    "unitree_go2": "go2",
    "unitree_g1_29dof": "humanoid",
    "unitree_g1_23dof": "humanoid",
    "unitree_r1": "humanoid",
    "irobot_create2": "create2",
}
SO101 = frozenset({"hf_so101_follower", "sim_so101_follower"})


def kind_of(robot_type: str) -> str | None:
    """The kind of robot ``robot_type`` is, or None. A simulated type counts as the robot it stands in for."""
    if robot_type in KINDS:
        return KINDS[robot_type]
    try:
        from monorobot.detect.types import stands_in_for

        real = stands_in_for(robot_type)
    except Exception:  # noqa: BLE001 - an engine without simulated types
        real = None
    return KINDS.get(real) if real else None


# --------------------------------------------------------------------------- SO-101 and SO-100: streamed

JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# Where the arm says hello, in degrees.
HELLO_DEG: dict[str, float] = {
    "shoulder_pan": 0.0, "shoulder_lift": -40.0, "elbow_flex": 45.0, "wrist_flex": -15.0, "wrist_roll": 0.0,
}
# The wave, per joint: (amplitude in degrees, phase in periods) of a sine around HELLO_DEG.
# 15 degrees over PERIOD_S peaks at 43 degrees a second.
WAVE_DEG: dict[str, tuple[float, float]] = {"wrist_flex": (15.0, 0.0)}
PERIOD_S = 2.2
WAVES = 3
GRIPPER_OPEN = 0.6           # 0 closed, 1 open
GLIDE_DEG_PER_S = 45.0

# Every SO-101 target stays 10 degrees inside the follower's URDF limits, and the base turns at most
# 60 degrees either way. The SO-100's envelope is made the same way from the limits its driver reports.
ENVELOPE_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-60.0, 60.0),
    "shoulder_lift": (-90.0, 90.0),
    "elbow_flex": (-86.8, 86.8),
    "wrist_flex": (-85.0, 85.0),
    "wrist_roll": (-147.0, 152.0),
}
SO_MARGIN_DEG = 10.0
SO_PAN_DEG = 60.0

Envelope = list[tuple[float, float]]


def clip_to_envelope(joints_deg: Sequence[float], envelope: Envelope | None = None) -> list[float]:
    """The pose held inside ``envelope`` (the SO-101's ``ENVELOPE_DEG`` by default), joint by joint."""
    bounds = envelope if envelope is not None else [ENVELOPE_DEG[name] for name in JOINTS]
    return [min(max(float(v), lo), hi) for v, (lo, hi) in zip(joints_deg, bounds)]


def wave_pose(t: float) -> list[float]:
    """The arm's pose ``t`` seconds into the wave, in degrees."""
    pose = [HELLO_DEG[name] for name in JOINTS]
    for name, (amplitude, phase) in WAVE_DEG.items():
        pose[JOINTS.index(name)] += amplitude * math.sin(2.0 * math.pi * (t / PERIOD_S + phase))
    return pose


def limits_deg(robot: Any, robot_type: str) -> Envelope:
    """The joint limits the robot reports (its ``CAPABILITIES``), in degrees.

    A robot in its own process is a proxy, which carries no ``CAPABILITIES``: its adapter class does.
    """
    caps = getattr(robot, "CAPABILITIES", None)
    if not isinstance(caps, Mapping) or not caps.get("joint_limits_lo"):
        from monorobot.hal.registry import get_adapter_class

        caps = get_adapter_class(robot_type).CAPABILITIES
    lo, hi = caps.get("joint_limits_lo") or [], caps.get("joint_limits_hi") or []
    return [(math.degrees(float(a)), math.degrees(float(b))) for a, b in zip(lo, hi)]


def so100_envelope(limits: Envelope) -> Envelope:
    """10 degrees inside the SO-100's limits, and the base within 60 degrees either way."""
    if len(limits) < len(JOINTS):
        raise RuntimeError("Wave hello can't read this arm's joint limits.")
    out = [(lo + SO_MARGIN_DEG, hi - SO_MARGIN_DEG) for lo, hi in limits[: len(JOINTS)]]
    out[0] = (max(out[0][0], -SO_PAN_DEG), min(out[0][1], SO_PAN_DEG))
    return out


class Glide:
    """One target per tick from ``start_deg`` to ``goal_deg``, on a straight line in joint space.

    Lasts ``max(min_s, largest joint gap / max_deg_per_s)``, so no joint moves faster than
    ``max_deg_per_s``. The gripper, given as ``(from, to)``, ramps over the same ticks.
    """

    def __init__(
        self,
        start_deg: Sequence[float],
        goal_deg: Sequence[float],
        max_deg_per_s: float,
        rate_hz: float,
        min_s: float = 1.0,
        *,
        gripper: tuple[float, float] | None = None,
    ) -> None:
        self.start = [float(v) for v in start_deg]
        self.goal = [float(v) for v in goal_deg]
        gap = max(abs(g - s) for s, g in zip(self.start, self.goal))
        self.duration_s = max(min_s, gap / max_deg_per_s)
        self.ticks = max(1, math.ceil(self.duration_s * rate_hz - 1e-9))
        self.gripper = gripper
        self.i = 0

    @property
    def done(self) -> bool:
        return self.i >= self.ticks

    def next(self) -> tuple[list[float], float | None]:
        """The next target: ``(joints_deg, gripper)``, the gripper None when the glide has none."""
        self.i = min(self.i + 1, self.ticks)
        f = self.i / self.ticks
        joints = [s + (g - s) * f for s, g in zip(self.start, self.goal)]
        if self.gripper is None:
            return joints, None
        a, b = self.gripper
        return joints, a + (b - a) * f


class Wave:
    """Rise to the hello pose, wave, then glide back: one ``(joints_deg, gripper)`` target per tick.

    ``phase`` goes ``rise``, ``wave``, ``back``, then ``done``, when ``step()`` returns None.
    """

    def __init__(
        self,
        start_deg: Sequence[float],
        start_gripper: float,
        rate_hz: float,
        *,
        back_deg: Sequence[float],
        back_gripper: float,
    ) -> None:
        self.rate_hz = rate_hz
        self.back_deg = list(back_deg)
        self.back_gripper = back_gripper
        self.phase = "rise"
        self.wave_ticks = round(WAVES * PERIOD_S * rate_hz)
        self._i = 0
        self._last = list(start_deg)
        self._glide = Glide(start_deg, wave_pose(0.0), GLIDE_DEG_PER_S, rate_hz,
                            gripper=(start_gripper, GRIPPER_OPEN))

    def step(self) -> tuple[list[float], float] | None:
        if self.phase == "rise":
            if not self._glide.done:
                return self._keep(self._glide.next())
            self.phase = "wave"
        if self.phase == "wave":
            if self._i < self.wave_ticks:
                t = self._i / self.rate_hz
                self._i += 1
                return self._keep((wave_pose(t), GRIPPER_OPEN))
            self.phase = "back"
            self._glide = Glide(self._last, self.back_deg, GLIDE_DEG_PER_S, self.rate_hz,
                                gripper=(GRIPPER_OPEN, self.back_gripper))
        if self.phase == "back":
            if not self._glide.done:
                return self._keep(self._glide.next())
            self.phase = "done"
        return None

    def _keep(self, target: tuple[list[float], float | None]) -> tuple[list[float], float]:
        joints, gripper = target
        self._last = joints
        return joints, float(gripper if gripper is not None else GRIPPER_OPEN)


# --------------------------------------------------------------------------- steps: every other robot


class Mover:
    """Runs one blocking robot call at a time on a thread of its own, so ``loop()`` never waits for it."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self.result: Any = None
        self.error: BaseException | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, call: Callable[[], Any]) -> None:
        if self.busy:
            raise RuntimeError("one robot call at a time")
        self.result, self.error = None, None

        def run() -> None:
            try:
                self.result = call()
            except BaseException as exc:  # noqa: BLE001 - handed back to loop(), which raises it
                self.error = exc

        self._thread = threading.Thread(target=run, daemon=True, name="wave-hello-call")
        self._thread.start()

    def join(self, timeout_s: float) -> bool:
        """Wait for the call in flight; True when none is left running."""
        if self._thread is not None:
            self._thread.join(timeout_s)
        return not self.busy


@dataclass
class Step:
    """One step of a robot's hello.

    ``call`` runs on the ``Mover`` thread (a blocking call); ``now`` runs in ``loop()`` (a short one).
    Then the step holds for ``wait_s`` seconds. A step with ``needed`` whose call answers False ends
    the hello there. ``say`` is logged when the step starts.
    """

    phase: str
    call: Callable[[], Any] | None = None
    now: Callable[[], Any] | None = None
    wait_s: float = 0.0
    needed: bool = False
    say: str | None = None


class Steps:
    """The steps in order, one tick at a time. ``phase`` is the running step's, then ``done``.

    ``refused`` holds the phase of a needed call that answered False. A call that raised raises
    again in ``tick()``, so it ends the app as an exception in ``loop()`` does.
    """

    def __init__(self, steps: Sequence[Step], rate_hz: float, mover: Mover) -> None:
        self.steps = list(steps)
        self.rate_hz = float(rate_hz)
        self.mover = mover
        self.i = -1
        self.phase = "start"
        self.refused: str | None = None
        self._wait = 0
        self._calling = False

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def tick(self) -> bool:
        """Run this tick; False once every step is done, or a needed call was refused."""
        if self.done:
            return False
        if self._calling:
            if self.mover.busy:
                return True
            self._calling = False
            if self.mover.error is not None:
                raise self.mover.error
            if self.steps[self.i].needed and self.mover.result is False:
                return self._refuse()
        if self._wait > 0:
            self._wait -= 1
            return True
        self.i += 1
        if self.i >= len(self.steps):
            self.phase = "done"
            return False
        step = self.steps[self.i]
        self.phase = step.phase
        if step.say:
            log.info(step.say)
        self._wait = max(0, round(step.wait_s * self.rate_hz) - 1) if step.wait_s > 0 else 0
        if step.call is not None:
            self.mover.start(step.call)
            self._calling = True
        elif step.now is not None and step.now() is False and step.needed:
            return self._refuse()
        return True

    def _refuse(self) -> bool:
        self.refused = self.steps[self.i].phase
        self.phase = "done"
        return False


@dataclass(frozen=True)
class ArmWave:
    """How an arm that takes one blocking move at a time waves: which joint (0-based), how far each
    way in degrees, and the ``speed`` its driver's ``move_joints`` gets."""

    joint: int
    amplitude_deg: float
    speed: float


# UR: the last joint (wrist 3, a twist of the flange) at 0.1 of the slowest joint's top speed: at
# most 18 degrees a second (UR3e, UR5e and the CB3 arms), 12 on the UR10e, less on the larger ones.
# Franka Panda and FR3: the last joint (joint 7, a twist) at 0.6 of the driver's speed, which it
# multiplies by its ``dynamics`` setting of 0.1: about 9 degrees a second on the Panda.
# Kinova Gen3: the wrist bend (joint 6 of 7, joint 5 of 6) at 0.6 of the driver's cap, itself half
# the maker's top joint speed: about 15 degrees a second at the peak.
# Piper: the last joint (joint 6, a twist) at 10 % of the slowest joint's top speed, which the arm reports
# (at most 3 rad/s): at most 17 degrees a second.
# xArm and Lite 6, 850: the last joint (a twist) at 0.08 of the SDK's top joint speed, 4 rad/s, or of the
# lower one the control box reports: at most 18 degrees a second.
ARM_WAVES: dict[str, ArmWave] = {
    "piper": ArmWave(joint=5, amplitude_deg=20.0, speed=0.1),
    "xarm5": ArmWave(joint=4, amplitude_deg=20.0, speed=0.08),
    "xarm6": ArmWave(joint=5, amplitude_deg=20.0, speed=0.08),
    "xarm7": ArmWave(joint=6, amplitude_deg=20.0, speed=0.08),
    "ur": ArmWave(joint=5, amplitude_deg=20.0, speed=0.1),
    "franka": ArmWave(joint=6, amplitude_deg=20.0, speed=0.6),
    "kinova7": ArmWave(joint=5, amplitude_deg=10.0, speed=0.6),
    "kinova6": ArmWave(joint=4, amplitude_deg=10.0, speed=0.6),
}
ARM_SWINGS = 2               # out and back twice: +A, -A, +A, -A, then the start pose
LIMIT_MARGIN_DEG = 5.0       # the wave stays this far inside the joint's limits
START_SLACK_DEG = 1.0        # a joint this close past a limit at the start is held at the limit


def arm_wave_targets(start_deg: Sequence[float], wave: ArmWave, limits: Envelope) -> list[list[float]]:
    """The joint targets of the wave, in degrees, ending on the start pose.

    Only ``wave.joint`` moves. Its centre is where it starts, moved inward just enough that both
    swings stay ``LIMIT_MARGIN_DEG`` inside its limits. Every move sends every joint, and a driver
    refuses a target past a limit, so a joint up to ``START_SLACK_DEG`` past one (an arm resting on a
    bound, such as a Piper at its home pose, reads a hair either side of it) is held at that limit in
    every target, the last one too. Further past, the app does not start.
    """
    start = [float(v) for v in start_deg]
    if len(limits) < len(start) or len(limits) <= wave.joint:
        raise RuntimeError("Wave hello can't read this arm's joint limits.")
    for i, (v, (lo, hi)) in enumerate(zip(start, limits)):
        if not lo - START_SLACK_DEG <= v <= hi + START_SLACK_DEG:
            raise RuntimeError(f"Wave hello can't start: joint {i + 1} is at {v:.1f} degrees, outside the "
                               f"{lo:.1f} to {hi:.1f} its driver allows. Move it inside with the arm's own "
                               "tools first.")
        start[i] = min(max(v, lo), hi)
    lo, hi = limits[wave.joint]
    a = wave.amplitude_deg
    if hi - lo < 2 * (a + LIMIT_MARGIN_DEG):
        raise RuntimeError("Wave hello: this joint's range is too small to wave in.")
    centre = min(max(start[wave.joint], lo + LIMIT_MARGIN_DEG + a), hi - LIMIT_MARGIN_DEG - a)
    targets = []
    for side in [1.0, -1.0] * ARM_SWINGS:
        pose = list(start)
        pose[wave.joint] = centre + side * a
        targets.append(pose)
    targets.append(list(start))
    return targets


def arm_limits_deg(robot: Any, robot_type: str, kind: str) -> Envelope:
    """The limits every move of this arm is checked against, in degrees.

    A Piper narrows its declared limits to the ones the arm reports at connect, and refuses a move past
    them, so its own ``get_joint_limits()`` comes first. Every other arm: ``limits_deg``.
    """
    if kind == "piper":
        reader = getattr(robot, "get_joint_limits", None)
        reported = reader() if callable(reader) else None
        if isinstance(reported, Sequence) and reported and all(len(pair) == 2 for pair in reported):
            return [(math.degrees(float(lo)), math.degrees(float(hi))) for lo, hi in reported]
    return limits_deg(robot, robot_type)


# Reachy Mini: every move is the daemon's timed move (minimum jerk), so the peak speed is about 1.9
# times the average. The antennas swing 30 degrees each way of where they are, one way while the other
# goes the other; the head tilts (rolls) 15 degrees each way, keeping its pitch and yaw.
HEAD_ANTENNA_DEG = 30.0
HEAD_ANTENNA_DEG_S = 60.0    # average speed of an antenna swing: 60 degrees in 1 s, peaking near 113
HEAD_WIGGLES = 3
HEAD_ROLL_DEG = 15.0
HEAD_TILT_DEG_S = 25.0       # average speed of a head tilt: 30 degrees in 1.2 s, peaking near 47
HEAD_MIN_S = 0.5             # no head or antenna move shorter than this
MIN_JERK_PEAK = 1.875        # a minimum-jerk move peaks at this times its average speed
HEAD_SWINGS = 2
HEAD_MARGIN_DEG = 5.0


def antenna_targets(right_deg: float, left_deg: float, limit_deg: tuple[float, float]) -> list[tuple[float, float]]:
    """The antennas' targets, in degrees, ending where they started. Each swing stays ``HEAD_MARGIN_DEG``
    inside ``limit_deg``."""
    lo, hi = limit_deg[0] + HEAD_MARGIN_DEG, limit_deg[1] - HEAD_MARGIN_DEG
    a = HEAD_ANTENNA_DEG

    def inside(v: float) -> float:
        return min(max(v, lo), hi)

    out = [(inside(right_deg + side * a), inside(left_deg - side * a)) for side in [1.0, -1.0] * HEAD_WIGGLES]
    out.append((right_deg, left_deg))
    return out


def roll_targets(start_deg: float, limit_deg: tuple[float, float]) -> list[float]:
    """The head's roll targets, in degrees, ending on ``start_deg``. The centre is where the head starts,
    moved inward just enough that both swings stay ``HEAD_MARGIN_DEG`` inside ``limit_deg``."""
    lo, hi = limit_deg
    a = HEAD_ROLL_DEG
    if hi - lo < 2 * (a + HEAD_MARGIN_DEG):
        raise RuntimeError("Wave hello: the head's tilt range is too small to wave in.")
    centre = min(max(start_deg, lo + HEAD_MARGIN_DEG + a), hi - HEAD_MARGIN_DEG - a)
    return [centre + side * a for side in [1.0, -1.0] * HEAD_SWINGS] + [start_deg]


def move_seconds(gap_deg: float, avg_deg_s: float) -> float:
    """How long a timed move of ``gap_deg`` takes at ``avg_deg_s`` on average, at least ``HEAD_MIN_S``."""
    return max(HEAD_MIN_S, abs(gap_deg) / avg_deg_s)


def head_limits_deg(robot: Any, robot_type: str) -> dict[str, tuple[float, float]]:
    """The head's limits (``CAPABILITIES["head"]``), in degrees. A proxy carries none: its adapter class does."""
    caps = getattr(robot, "CAPABILITIES", None)
    if not isinstance(caps, Mapping) or not isinstance(caps.get("head"), Mapping):
        from monorobot.hal.registry import get_adapter_class

        caps = get_adapter_class(robot_type).CAPABILITIES
    head = caps["head"]
    return {key: (math.degrees(float(head[key][0])), math.degrees(float(head[key][1])))
            for key in ("roll", "pitch", "yaw", "antenna")}


# The AL5D: one timed move at a time (the arm has no position feedback). Degrees: base, shoulder,
# elbow, wrist. Its connect has just moved it home over 2 s, so the first move waits for that.
AL5D_HOME_DEG = (0.0, 90.0, -90.0, 0.0)
AL5D_SETTLE_S = 2.5
AL5D_LIFT_DEG = 30.0         # the forearm lifts this much (elbow from -90 to -60)
AL5D_WAVE_DEG = 20.0         # the wrist waves this far each way
AL5D_LIFT_MS = 1500          # 30 degrees in 1.5 s: 20 degrees a second
AL5D_SWING_MS = 1600         # 40 degrees in 1.6 s: 25 degrees a second
AL5D_HALF_MS = 800           # 20 degrees in 0.8 s
AL5D_WAVES = 3

# The Create 2 wiggles on the spot: 0.5 rad/s for 0.5 s is about 14 degrees.
CREATE_TURN_RAD_S = 0.5
CREATE_TURN_S = 0.5
CREATE_TUNE = [(72, 12), (76, 12), (79, 12), (84, 24)]     # C E G C, about one second

GO2_STAND_S = 3.0
GO2_TRICK_WAIT_S = 20.0      # under the 30 s an isolated call may take
GO2_LIE_S = 3.0

PEPPER_WORDS = "Hello! Nice to meet you."
SHUTDOWN_JOIN_S = 30.0
FRANKA_NEAR_DEG = 1.0        # a Franka move that ends this close to its target counts as there


def first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


class WaveHello(App):
    def setup(self) -> None:
        robot_type = self.config.robot.type
        self.kind = kind_of(robot_type)
        if self.kind is None:
            raise RuntimeError(f"Wave hello doesn't know this robot ({robot_type}).")
        self._done = False
        self.wave: Wave | None = None
        self.steps: Steps | None = None
        self.mover = Mover()
        self.start_deg: list[float] | None = None
        self.stood = False
        if self.kind in ("so101", "so100"):
            self._setup_stream(robot_type)
        else:
            self.steps = Steps(self._steps(robot_type), self.rate_hz, self.mover)

    def _setup_stream(self, robot_type: str) -> None:
        envelope = None if self.kind == "so101" else so100_envelope(limits_deg(self.robot, robot_type))
        start = [math.degrees(v) for v in self.robot.get_joint_positions()][: len(JOINTS)]
        gripper = min(1.0, max(0.0, float(self.robot.gripper_get_width())))
        self.wave = Wave(start, gripper, self.rate_hz, back_deg=clip_to_envelope(start, envelope),
                         back_gripper=gripper)
        log.info("Rising to say hello.")

    def _steps(self, robot_type: str) -> list[Step]:
        robot = self.robot
        if self.kind in ARM_WAVES:
            wave = ARM_WAVES[self.kind]
            read = [math.degrees(v) for v in robot.get_joint_positions()]
            targets = arm_wave_targets(read, wave, arm_limits_deg(robot, robot_type, self.kind))
            self.start_deg = list(targets[-1])      # where it starts, held inside the limits
            steps = []
            for i, pose in enumerate(targets):
                last = i == len(targets) - 1
                steps.append(Step("back" if last else "wave", call=self._move(pose, wave.speed), needed=True,
                                  say="Done, going back." if last else ("Waving." if i == 0 else None)))
            return steps
        if self.kind == "al5d":
            return self._al5d_steps()
        if self.kind == "reachy":
            return self._head_steps(robot_type)
        if self.kind == "pepper":
            return [Step("wave", call=self._pepper_hello, say="Saying hello.")]
        if self.kind == "go2":
            return [
                Step("stand", call=self._stand, needed=True, wait_s=GO2_STAND_S, say="Standing up."),
                Step("wave", call=lambda: robot.trick("hello"), needed=True, say="Waving hello."),
                Step("wave", call=lambda: robot.wait_for_action(timeout=GO2_TRICK_WAIT_S)),
                Step("back", call=self._sit, wait_s=GO2_LIE_S, say="Lying down."),
            ]
        if self.kind == "humanoid":
            return [Step("wave", call=lambda: robot.gesture("wave"), say="Waving hello.")]
        if self.kind == "create2":
            turn = CREATE_TURN_RAD_S
            return [
                Step("hello", now=lambda: robot.display("HI"), say="Saying hello."),
                Step("hello", now=lambda: robot.play_notes(CREATE_TUNE), wait_s=1.0),
                Step("wave", now=lambda: robot.move_base(0.0, 0.0, turn), wait_s=CREATE_TURN_S),
                Step("wave", now=lambda: robot.move_base(0.0, 0.0, -turn), wait_s=2 * CREATE_TURN_S),
                Step("wave", now=lambda: robot.move_base(0.0, 0.0, turn), wait_s=CREATE_TURN_S),
                Step("back", now=robot.stop_base, wait_s=0.5),
            ]
        raise RuntimeError(f"Wave hello doesn't know this robot ({robot_type}).")

    def _al5d_steps(self) -> list[Step]:
        home = list(AL5D_HOME_DEG)
        hello = [home[0], home[1], home[2] + AL5D_LIFT_DEG, home[3]]

        def wrist(offset: float) -> list[float]:
            return [hello[0], hello[1], hello[2], hello[3] + offset]

        steps = [Step("settle", wait_s=AL5D_SETTLE_S),
                 Step("rise", now=self._timed(hello, AL5D_LIFT_MS), wait_s=AL5D_LIFT_MS / 1000,
                      say="Rising to say hello.")]
        offsets = [AL5D_WAVE_DEG] + [-AL5D_WAVE_DEG, AL5D_WAVE_DEG] * AL5D_WAVES
        for i, offset in enumerate(offsets[:-1]):
            ms = AL5D_HALF_MS if i == 0 else AL5D_SWING_MS
            steps.append(Step("wave", now=self._timed(wrist(offset), ms), wait_s=ms / 1000,
                              say="Waving." if i == 0 else None))
        steps.append(Step("wave", now=self._timed(hello, AL5D_HALF_MS), wait_s=AL5D_HALF_MS / 1000))
        steps.append(Step("back", now=self._timed(home, AL5D_LIFT_MS), wait_s=AL5D_LIFT_MS / 1000,
                          say="Done, going back."))
        return steps

    def _head_steps(self, robot_type: str) -> list[Step]:
        """Reachy Mini. Awake: from the pose it is in, and back to it. Asleep (motors off): the daemon's own
        wake-up move first, and its sleep move at the end. The targets are worked out from the pose the head
        is in once it is awake, in the first wave step."""
        mode = self.robot.get_motor_mode()
        if mode not in ("enabled", "disabled"):
            raise RuntimeError(f"Wave hello can't move Reachy Mini while its motors are in {mode} mode. Turn "
                               "them on, or put the robot to sleep, in the maker's app first.")
        self.head_limits = head_limits_deg(self.robot, robot_type)
        self.head_start: dict[str, float] | None = None
        self.head_plan: list[Callable[[], Any]] = []
        self.woke = mode == "disabled"
        steps: list[Step] = []
        if self.woke:
            steps.append(Step("wake", call=self.robot.wake_up, needed=True, say="Waking up."))
        count = 2 * HEAD_WIGGLES + 1 + 2 * HEAD_SWINGS + 1
        for i in range(count):
            last = i == count - 1
            steps.append(Step("back" if last and not self.woke else "wave", call=self._head_call(i), needed=True,
                              say="Waving." if i == 0 else ("Done, going back." if last and not self.woke else None)))
        if self.woke:
            steps.append(Step("back", call=self.robot.sleep, say="Going back to sleep."))
        return steps

    def _head_call(self, i: int) -> Callable[[], Any]:
        def call() -> Any:
            if self.head_start is None:
                self._plan_head()
            return self.head_plan[i]()

        return call

    def _plan_head(self) -> None:
        """Read where the head is, then the moves: antennas, head tilts, each ending back where it started."""
        robot = self.robot
        pose = {k: float(v) for k, v in robot.get_head_pose().items()}
        limits = self.head_limits
        for key in ("roll", "pitch", "yaw"):
            lo, hi = limits[key]
            value = math.degrees(pose[key])
            # Every head move sends all three, and the driver refuses one past its limits: check before any move.
            if not lo <= value <= hi:
                raise RuntimeError(f"Wave hello can't start: Reachy Mini's head {key} is {value:.1f} degrees, outside "
                                   f"the {lo:.0f} to {hi:.0f} its driver allows. Wake it up or straighten its head "
                                   "in the maker's app first.")
        self.head_start = pose
        right, left = math.degrees(pose["right_antenna"]), math.degrees(pose["left_antenna"])
        plan: list[Callable[[], Any]] = []
        prev = (right, left)
        for r, l in antenna_targets(right, left, limits["antenna"]):
            s = move_seconds(max(abs(r - prev[0]), abs(l - prev[1])), HEAD_ANTENNA_DEG_S)
            plan.append(lambda r=r, l=l, s=s: robot.set_antennas(math.radians(r), math.radians(l), duration=s))
            prev = (r, l)
        before = math.degrees(pose["roll"])
        for roll in roll_targets(before, limits["roll"]):
            s = move_seconds(roll - before, HEAD_TILT_DEG_S)
            plan.append(lambda roll=roll, s=s: robot.move_head(math.radians(roll), pose["pitch"], pose["yaw"],
                                                              duration=s))
            before = roll
        self.head_plan = plan

    def _woken_and_left_awake(self, steps: Steps | None, mover: Mover | None) -> bool:
        """The app woke Reachy Mini (or began to: the wake-up turns the motors on first) and its sleep step never
        ran: a step was refused, raised, or answered False as Ctrl+C ended the app. Not after a Stop from the
        window, which the driver holds."""
        if not getattr(self, "woke", False) or steps is None or mover is None or steps.i < 0:
            return False
        if isinstance(mover.error, StoppedByUser):
            return False
        return steps.steps[min(steps.i, len(steps.steps) - 1)].phase != "back"

    def _head_back(self) -> None:
        """Stopped part way: back to sleep if the app woke it, else back to the pose it started in."""
        if self.woke:
            if self.steps is not None and self.steps.phase == "back":
                return                   # the sleep move was the one under way
            log.info("Stopped, going back to sleep.")
            self.robot.sleep()
            return
        start = getattr(self, "head_start", None)
        if start is None:
            return
        log.info("Stopped, going back.")
        # From wherever the stop left it: slow enough for the widest gap the hello can leave.
        antenna_s = move_seconds(2 * HEAD_ANTENNA_DEG, HEAD_ANTENNA_DEG_S)
        head_s = move_seconds(2 * HEAD_ROLL_DEG + 2 * (HEAD_ROLL_DEG + HEAD_MARGIN_DEG), HEAD_TILT_DEG_S)
        if self.robot.set_antennas(start["right_antenna"], start["left_antenna"], duration=antenna_s) is not False:
            self.robot.move_head(start["roll"], start["pitch"], start["yaw"], duration=head_s)

    def _stand(self) -> Any:
        answer = self.robot.stand()
        self.stood = self.stood or answer is not False
        return answer

    def _sit(self) -> Any:
        answer = self.robot.sit()
        if answer is not False:
            self.stood = False
        return answer

    def _move(self, pose_deg: list[float], speed: float) -> Callable[[], Any]:
        target = [math.radians(v) for v in pose_deg]

        def move() -> Any:
            answer = self.robot.move_joints(target, speed=speed)
            if answer is False and self.kind == "franka":
                return self._near_enough(pose_deg)
            return answer

        return move

    def _near_enough(self, pose_deg: list[float]) -> bool:
        """A Franka arm is compliant: its driver answers False when a move ends more than 0.01 rad from its
        target. Within ``FRANKA_NEAR_DEG`` of it the wave goes on, and says so."""
        now = [math.degrees(v) for v in self.robot.get_joint_positions()]
        off = max(abs(a - b) for a, b in zip(now, pose_deg))
        if off <= FRANKA_NEAR_DEG:
            log.info("The arm stopped %.2f degrees short of its target, as a compliant arm can; going on.", off)
            return True
        return False

    def _timed(self, pose_deg: list[float], duration_ms: int) -> Callable[[], Any]:
        target = [math.radians(v) for v in pose_deg]
        return lambda: self.robot.move_joints(target, duration_ms=duration_ms)

    def _pepper_hello(self) -> Any:
        """Pepper's hello gesture with the words; plain speech when its animated speech isn't there."""
        try:
            if self.robot.say(PEPPER_WORDS, gesture="hello"):
                return True
        except StoppedByUser:
            raise
        except Exception as exc:  # noqa: BLE001 - a Pepper without animated speech still says hello
            log.warning("Pepper's hello gesture didn't play (%s), so it just says hello.", first_line(exc))
        return self.robot.say(PEPPER_WORDS)

    @property
    def phase(self) -> str:
        if getattr(self, "wave", None) is not None:
            return self.wave.phase
        if getattr(self, "steps", None) is not None:
            return self.steps.phase
        return "setup"

    def loop(self) -> None:
        if self._done:
            return
        if self.wave is not None:
            self._stream()
        else:
            assert self.steps is not None
            if not self.steps.tick():
                if self.steps.refused is not None:
                    log.warning("The robot didn't take the %s step, so Wave hello ends here.", self.steps.refused)
                self._done = True
                self.finish()

    def _stream(self) -> None:
        assert self.wave is not None
        before = self.wave.phase
        target = self.wave.step()
        if self.wave.phase != before:
            if self.wave.phase == "wave":
                log.info("Waving.")
            elif self.wave.phase == "back":
                log.info("Done, going back.")
        if target is None:
            self._done = True
            self.finish()
            return
        joints, gripper = target
        self.robot.send_teleop_action([math.radians(v) for v in joints], gripper)

    def on_shutdown(self) -> None:
        mover = getattr(self, "mover", None)
        if mover is not None and not mover.join(SHUTDOWN_JOIN_S):
            log.warning("The robot's last call is still running.")
        steps = getattr(self, "steps", None)
        kind = getattr(self, "kind", None)
        # Stopped part way (Ctrl+C), with no call that failed: put the robot back. After a Stop from the
        # window the driver refuses this, and the robot holds where it stopped.
        # A call that answered False (a stop, a UR protective stop, a Franka reflex) means the robot
        # stopped itself or was stopped: nothing more is sent to it.
        early = (steps is not None and not steps.done and steps.i >= 0 and mover is not None
                 and mover.error is None and mover.result is not False)
        if early and kind in ARM_WAVES and self.start_deg is not None:
            log.info("Stopped, going back.")
            self.robot.move_joints([math.radians(v) for v in self.start_deg], speed=ARM_WAVES[kind].speed)
        elif early and kind == "al5d":
            log.info("Stopped, going home.")
            self.robot.move_to_home()
        elif early and kind == "create2":
            self.robot.stop_base()
        elif early and kind == "reachy":
            self._head_back()
        elif kind == "reachy" and self._woken_and_left_awake(steps, mover):
            log.info("Going back to sleep.")
            try:
                self.robot.sleep()
            except StoppedByUser:
                pass                     # a Stop from the window: the driver holds the robot where it is
        if kind == "go2" and getattr(self, "stood", False) and not isinstance(getattr(mover, "error", None),
                                                                             StoppedByUser):
            # Ended early with the dog standing: it lies down now, gently, rather than when its driver closes.
            log.info("Lying down.")
            try:
                self.robot.sit()
            except StoppedByUser:
                pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.exit(WaveHello.from_config("robot.yaml").run())
