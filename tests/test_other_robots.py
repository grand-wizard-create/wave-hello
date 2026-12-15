"""Wave hello beyond the SO-101: the SO-100, the AL5D, the arms that take blocking moves (UR, Franka, Kinova,
Piper, xArm, on doubles and on the engine's simulated twins), Reachy Mini, Pepper, the Go2, the G1 and R1, and
the Create 2."""

from __future__ import annotations

import logging
import math
import threading

import pytest
from conftest import (
    MID_DEG,
    REST_DEG,
    FakeAL5D,
    FakeArm,
    FakeJointArm,
    SpecRobot,
    make_app,
    run_steps,
    run_ticks,
)

RATE_HZ = 50
UR_START = [10.0, -80.0, 70.0, -80.0, -90.0, 30.0]
PANDA_START = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]
KINOVA7_START = [0.0, 15.0, 170.0, -130.0, 0.0, -50.0, 90.0]
KINOVA6_START = [0.0, 15.0, -130.0, 0.0, -50.0, 90.0]
PIPER_START = [0.0, 60.0, -60.0, 0.0, 30.0, 10.0]
XARM5_START = [0.0, -20.0, -30.0, 40.0, 15.0]
XARM6_START = [0.0, -20.0, -30.0, 0.0, 40.0, 15.0]
XARM7_START = [0.0, -20.0, 0.0, 30.0, 0.0, 40.0, 15.0]
LITE6_START = [0.0, 10.0, 40.0, 0.0, 30.0, 15.0]
UF850_START = [0.0, 10.0, -40.0, 0.0, 30.0, 15.0]

ARMS = {
    "universal_robots_ur10e": (UR_START, 5, 20.0, 0.1),
    "universal_robots_ur5": (UR_START, 5, 20.0, 0.1),
    "franka_panda": (PANDA_START, 6, 20.0, 0.6),
    "franka_fr3": ([0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0], 6, 20.0, 0.6),
    "kinova_gen3_7dof": (KINOVA7_START, 5, 10.0, 0.6),
    "kinova_gen3_6dof": (KINOVA6_START, 4, 10.0, 0.6),
    "agilex_piper": (PIPER_START, 5, 20.0, 0.1),
    "agilex_piper_h": (PIPER_START, 5, 20.0, 0.1),
    "agilex_piper_l": (PIPER_START, 5, 20.0, 0.1),
    "agilex_piper_x": (PIPER_START, 5, 20.0, 0.1),
    "ufactory_xarm5": (XARM5_START, 4, 20.0, 0.08),
    "ufactory_xarm6": (XARM6_START, 5, 20.0, 0.08),
    "ufactory_xarm7": (XARM7_START, 6, 20.0, 0.08),
    "ufactory_lite6": (LITE6_START, 5, 20.0, 0.08),
    "ufactory_850": (UF850_START, 5, 20.0, 0.08),
}


def lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "wave-hello"]


def test_every_listed_robot_has_a_kind(main):
    import tomllib
    from pathlib import Path

    tool = tomllib.loads((Path(main.__file__).parent / "pyproject.toml").read_text())["tool"]["monorobot"]
    for slug in ["hf_so101_follower", *tool["robots"]]:
        assert main.kind_of(slug) is not None, slug
    assert main.kind_of("sim_universal_robots_ur5e") == "ur"
    assert main.kind_of("sim_franka_fr3") == "franka"
    assert main.kind_of("sim_so101_follower") == "so101"
    assert main.kind_of("unitree_go2w") is None      # no tricks on the Go2-W
    assert main.kind_of("sim_agilex_piper") == "piper"
    assert main.kind_of("sim_ufactory_lite6") == "xarm6"
    assert main.kind_of("agilex_nero") is None        # not this app's robot yet


# --------------------------------------------------------------------------- SO-100


def test_so100_streams_inside_its_own_envelope(main):
    from monorobot.hal.registry import get_adapter_class

    caps = get_adapter_class("hf_so100_follower").CAPABILITIES
    limits = [(math.degrees(a), math.degrees(b)) for a, b in zip(caps["joint_limits_lo"], caps["joint_limits_hi"])]
    envelope = main.so100_envelope(limits)
    arm = FakeArm(REST_DEG, gripper=0.2)
    app = make_app(main, arm, "hf_so100_follower")
    run_ticks(app, 5000)
    assert len(app.finish_calls) == 1
    assert {m for m, *_ in arm.targets} == {"send_teleop_action"}
    prev = list(REST_DEG)
    for _, joints, _, _ in arm.targets:
        assert max(abs(a - b) for a, b in zip(prev, joints)) <= 45.0 / RATE_HZ + 1e-9
        prev = joints
    for _, joints, _, label in arm.targets:
        if label == "wave":
            assert all(lo <= v <= hi for v, (lo, hi) in zip(joints, envelope))
    # Back to where it started, held inside the SO-100's envelope; the driver folds the rest.
    assert arm.targets[-1][1] == pytest.approx(main.clip_to_envelope(REST_DEG, envelope))
    assert envelope[0] == (-60.0, 60.0)


# --------------------------------------------------------------------------- the blocking arms


@pytest.mark.parametrize("slug", sorted(ARMS))
def test_an_arm_waves_one_joint_and_ends_where_it_started(main, slug, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    start, joint, amplitude, speed = ARMS[slug]
    arm = FakeJointArm(slug, start)
    app = make_app(main, arm, slug)
    run_steps(app)
    assert len(app.finish_calls) == 1 and app.phase == "done"
    targets = [t for t, _ in arm.moves]
    assert len(targets) == 2 * main.ARM_SWINGS + 1
    assert targets[-1] == pytest.approx(start)
    assert {s for _, s in arm.moves} == {speed}
    limits = main.limits_deg(arm, slug)
    for pose in targets:
        for i, (v, s) in enumerate(zip(pose, start)):
            if i != joint:
                assert v == pytest.approx(s), f"joint {i} moved"
        lo, hi = limits[joint]
        assert lo + main.LIMIT_MARGIN_DEG - 1e-9 <= pose[joint] <= hi - main.LIMIT_MARGIN_DEG + 1e-9
        assert abs(pose[joint] - start[joint]) <= amplitude + 1e-9
    assert max(t[joint] for t in targets) == pytest.approx(start[joint] + amplitude)
    assert min(t[joint] for t in targets) == pytest.approx(start[joint] - amplitude)
    assert arm.threads and "MainThread" not in arm.threads, "the blocking moves run off the loop's thread"
    assert lines(caplog) == ["Waving.", "Done, going back."]


def test_kinova_never_turns_a_joint_that_turns_without_end(main):
    from monorobot.hal.adapters.kinova_gen3.adapter import GEN3_6DOF, GEN3_7DOF

    assert main.ARM_WAVES["kinova7"].joint not in GEN3_7DOF.continuous
    assert main.ARM_WAVES["kinova6"].joint not in GEN3_6DOF.continuous


def test_a_joint_near_its_limit_waves_on_the_inside(main):
    start = list(PANDA_START)
    start[6] = 160.0                         # the Panda's joint 7 stops at about 163 degrees
    arm = FakeJointArm("franka_panda", start)
    run_steps(make_app(main, arm, "franka_panda"))
    hi = main.limits_deg(arm, "franka_panda")[6][1]
    wave = [t[6] for t, _ in arm.moves[:-1]]
    assert max(wave) == pytest.approx(hi - main.LIMIT_MARGIN_DEG)
    assert min(wave) == pytest.approx(hi - main.LIMIT_MARGIN_DEG - 2 * 20.0)
    assert arm.moves[-1][0] == pytest.approx(start)


def test_a_joint_outside_the_drivers_range_moves_nothing(main):
    start = list(KINOVA7_START)
    start[1] = 140.0                         # joint 2 has ends, about 128 degrees either way
    arm = FakeJointArm("kinova_gen3_7dof", start)
    app = make_app(main, arm, "kinova_gen3_7dof")
    with pytest.raises(RuntimeError, match="joint 2 is at 140.0 degrees"):
        app.setup()
    app.on_shutdown()
    assert arm.moves == []


def test_a_move_the_arm_refuses_ends_the_wave_without_more_moves(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    arm = FakeJointArm("universal_robots_ur10e", UR_START, answer=False)
    app = make_app(main, arm, "universal_robots_ur10e")
    run_steps(app)
    assert len(arm.moves) == 1
    assert len(app.finish_calls) == 1
    assert "The robot didn't take the wave step, so Wave hello ends here." in lines(caplog)


def test_a_move_that_raises_stops_the_app(main):
    arm = FakeJointArm("universal_robots_ur5", UR_START, fail_at=0)
    app = make_app(main, arm, "universal_robots_ur5")
    with pytest.raises(RuntimeError, match="release its brakes"):
        run_steps(app)
    app.on_shutdown()                        # a failed call: nothing more is sent
    assert arm.moves == []


def test_a_stop_by_the_user_in_a_move_reaches_the_sdk(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    stop = StoppedByUser("not run: stopped by the user")
    arm = FakeJointArm("kinova_gen3_7dof", KINOVA7_START, fail_at=2, error=stop)
    app = make_app(main, arm, "kinova_gen3_7dof")
    with pytest.raises(StoppedByUser):
        run_steps(app)
    app.on_shutdown()
    assert len(arm.moves) == 2               # no move back after a Stop: the arm holds


def test_a_move_answering_false_in_the_last_tick_sends_nothing_more(main):
    """A second Ctrl+C, a UR protective stop or a Franka reflex: the move in flight answers False, and the
    app ends before loop() sees it. on_shutdown() sends no move back."""

    class StopsOnSecond(FakeJointArm):
        def move_joints(self, joints, speed=0.5):
            if len(self.moves) == 1:
                self.moves.append(([math.degrees(v) for v in joints], speed))
                return False
            return super().move_joints(joints, speed)

    arm = StopsOnSecond("universal_robots_ur10e", UR_START)
    app = make_app(main, arm, "universal_robots_ur10e")
    app.setup()
    for _ in range(2):
        app.loop()
        app.tick += 1
        app.mover.join(5.0)
    assert app.mover.result is False and len(arm.moves) == 2
    app.on_shutdown()
    assert len(arm.moves) == 2


def test_a_franka_move_a_hair_short_goes_on(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")

    class Compliant(FakeJointArm):
        def move_joints(self, joints, speed=0.5):
            super().move_joints(joints, speed)
            self.joints_deg = [v - 0.3 for v in self.joints_deg]
            return False

    arm = Compliant("franka_panda", PANDA_START)
    app = run_steps(make_app(main, arm, "franka_panda"))
    assert len(arm.moves) == 5 and app.phase == "done"
    assert any("short of its target" in line for line in lines(caplog))


def test_a_franka_move_far_short_ends_the_wave(main):
    class Blocked(FakeJointArm):
        def move_joints(self, joints, speed=0.5):
            self.moves.append(([math.degrees(v) for v in joints], speed))
            return False

    arm = Blocked("franka_panda", PANDA_START)
    app = run_steps(make_app(main, arm, "franka_panda"))
    assert len(arm.moves) == 1
    app.on_shutdown()
    assert len(arm.moves) == 1


def test_the_fakes_match_the_real_adapters():
    """The hand-written arm doubles take what the real drivers take."""
    import inspect

    from monorobot.hal.registry import get_adapter_class

    for slug in ("universal_robots_ur10e", "kinova_gen3_7dof", "franka_panda", "agilex_piper", "ufactory_xarm5",
                 "ufactory_xarm6", "ufactory_xarm7", "ufactory_lite6", "ufactory_850"):
        real = inspect.signature(get_adapter_class(slug).move_joints).parameters
        assert {"joints", "speed"} <= set(real)
        assert hasattr(get_adapter_class(slug), "get_joint_positions")
    al5d = get_adapter_class("lynxmotion_al5d")
    assert "duration_ms" in inspect.signature(al5d.move_joints).parameters
    assert hasattr(al5d, "move_to_home")


def test_stopped_part_way_the_arm_goes_back_to_its_start(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    arm = FakeJointArm("franka_panda", PANDA_START)
    app = make_app(main, arm, "franka_panda")
    run_ticks(app, 3, before_tick=lambda a: a.mover.join(5.0))
    assert 0 < len(arm.moves) < 5
    app.on_shutdown()
    assert arm.moves[-1][0] == pytest.approx(PANDA_START)
    assert "Stopped, going back." in lines(caplog)


def test_loop_never_waits_for_a_move(main):
    """A move that blocks: loop() returns at once on every tick while it runs."""
    import time

    gate = threading.Event()

    class SlowArm(FakeJointArm):
        def move_joints(self, joints, speed=0.5):
            gate.wait(5.0)
            return super().move_joints(joints, speed)

    arm = SlowArm("universal_robots_ur10e", UR_START)
    app = make_app(main, arm, "universal_robots_ur10e")
    app.setup()
    started = time.monotonic()
    for _ in range(20):
        app.loop()
        app.tick += 1
    assert time.monotonic() - started < 1.0
    assert app.mover.busy
    gate.set()
    app.mover.join(5.0)


# --------------------------------------------------------------------------- simulated twins


@pytest.mark.parametrize("slug", ["sim_universal_robots_ur5e", "sim_franka_fr3", "sim_agilex_piper",
                                  "sim_ufactory_xarm6", "sim_ufactory_xarm7", "sim_ufactory_lite6"])
def test_on_a_simulated_twin(main, slug, tmp_path):
    from monorobot.hal.registry import load_adapter

    arm = load_adapter(slug, isolate=False, robot_id=f"{slug}-1", state_dir=tmp_path / "sim", time_scale=20.0)
    assert arm.connect()
    try:
        start = [math.degrees(v) for v in arm.get_joint_positions()]
        app = make_app(main, arm, slug)
        run_steps(app)
        assert len(app.finish_calls) == 1 and app.phase == "done"
        end = [math.degrees(v) for v in arm.get_joint_positions()]
        assert end == pytest.approx(start, abs=0.05)
    finally:
        arm.disconnect()


# --------------------------------------------------------------------------- AL5D


def test_al5d_lifts_waves_and_goes_home_at_most_25_degrees_a_second(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    arm = FakeAL5D()
    app = make_app(main, arm, "lynxmotion_al5d")
    arm.app = app
    run_ticks(app, 5000)
    assert len(app.finish_calls) == 1
    first_tick = arm.moves[0][2]
    assert first_tick >= main.AL5D_SETTLE_S * RATE_HZ - 2, "it waits for the connect's home move"
    prev, prev_end = [0.0, 90.0, -90.0, 0.0], 0.0
    limits = main.limits_deg(arm, "lynxmotion_al5d")
    for joints, ms, tick in arm.moves:
        assert tick / RATE_HZ >= prev_end - 1e-9, "a move starts only once the one before has ended"
        gap = max(abs(a - b) for a, b in zip(prev, joints))
        assert gap / (ms / 1000) <= 25.0 + 1e-9
        assert all(lo <= v <= hi for v, (lo, hi) in zip(joints, limits))
        assert joints[2] >= -90.0 and joints[0] == 0.0 and joints[1] == 90.0, "the arm only lifts and waves"
        prev, prev_end = joints, tick / RATE_HZ + ms / 1000
    assert arm.moves[-1][0] == [0.0, 90.0, -90.0, 0.0]
    assert arm.homes == 0
    app.on_shutdown()
    assert arm.homes == 0, "a wave that ended needs no extra move home"
    assert lines(caplog) == ["Rising to say hello.", "Waving.", "Done, going back."]


def test_al5d_gripper_only_rises_above_home(main):
    """Forward kinematics of the AL5D's own description: every target holds the gripper higher than at home."""
    from monorobot.hal.adapters.lynxmotion_al5d.kinematics import fk_rad

    arm = FakeAL5D()
    app = make_app(main, arm, "lynxmotion_al5d")
    arm.app = app
    run_ticks(app, 5000)
    home_z = fk_rad([math.radians(v) for v in main.AL5D_HOME_DEG])[2]
    for joints, _, _ in arm.moves[:-1]:
        assert fk_rad([math.radians(v) for v in joints])[2] >= home_z + 0.05


def test_al5d_stopped_part_way_goes_home(main):
    arm = FakeAL5D()
    app = make_app(main, arm, "lynxmotion_al5d")
    arm.app = app
    run_ticks(app, 200)
    assert arm.moves
    app.on_shutdown()
    assert arm.homes == 1


# --------------------------------------------------------------------------- Pepper, Go2, G1, R1, Create 2


def test_pepper_says_hello_with_its_gesture(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    pepper = SpecRobot("softbank_pepper")
    app = make_app(main, pepper, "softbank_pepper")
    run_steps(app)
    assert len(app.finish_calls) == 1
    assert pepper.calls == [("say", (main.PEPPER_WORDS,), {"gesture": "hello"})]
    assert lines(caplog) == ["Saying hello."]


def test_pepper_without_animated_speech_just_says_hello(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")

    def say(text, **kwargs):
        if kwargs.get("gesture"):
            raise RuntimeError("Pepper has no ALAnimatedSpeech service, so this can't be done on this robot")
        return True

    pepper = SpecRobot("softbank_pepper", answers={"say": say})
    run_steps(make_app(main, pepper, "softbank_pepper"))
    assert pepper.calls[-1] == ("say", (main.PEPPER_WORDS,), {})
    assert any("didn't play" in line for line in lines(caplog))


def test_pepper_stopped_by_the_user_says_nothing_more(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    pepper = SpecRobot("softbank_pepper", raises={"say": StoppedByUser("not run: stopped by the user")})
    app = make_app(main, pepper, "softbank_pepper")
    with pytest.raises(StoppedByUser):
        run_steps(app)
    assert pepper.names() == ["say"]


def test_go2_stands_waves_and_lies_down(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    dog = SpecRobot("unitree_go2")
    app = make_app(main, dog, "unitree_go2")
    run_steps(app)
    assert len(app.finish_calls) == 1
    assert dog.calls == [("stand", (), {}), ("trick", ("hello",), {}),
                         ("wait_for_action", (), {"timeout": main.GO2_TRICK_WAIT_S}), ("sit", (), {})]
    assert main.GO2_TRICK_WAIT_S < 30.0
    assert lines(caplog) == ["Standing up.", "Waving hello.", "Lying down."]
    assert not any(name in ("move_base", "navigate_to") for name in dog.names()), "the dog never walks"


def test_go2_that_does_not_stand_does_nothing_more(main):
    dog = SpecRobot("unitree_go2", answers={"stand": False})
    app = make_app(main, dog, "unitree_go2")
    run_steps(app)
    assert dog.names() == ["stand"]
    assert len(app.finish_calls) == 1


@pytest.mark.parametrize("slug", ["unitree_g1_29dof", "unitree_g1_23dof", "unitree_r1"])
def test_a_humanoid_plays_the_makers_wave(main, slug):
    robot = SpecRobot(slug)
    run_steps(make_app(main, robot, slug))
    assert robot.calls == [("gesture", ("wave",), {})]
    from monorobot.hal.registry import get_adapter_class

    assert "wave" in get_adapter_class(slug).CAPABILITIES["extras"]["gestures"]


def test_create2_shows_hi_plays_and_wiggles_in_place(main):
    base = SpecRobot("irobot_create2")
    app = make_app(main, base, "irobot_create2")
    run_steps(app)
    assert len(app.finish_calls) == 1
    names = base.names()
    assert names[:2] == ["display", "play_notes"] and names[-1] == "stop_base"
    turns = [args for name, args, _ in base.calls if name == "move_base"]
    assert all(vx == 0.0 and vy == 0.0 and abs(vyaw) <= 0.5 for vx, vy, vyaw in turns)
    # Turned left, right twice as long, left again: back where it started.
    assert [vyaw for *_, vyaw in turns] == [0.5, -0.5, 0.5]
    waits = [step.wait_s for step in app.steps.steps if step.phase == "wave"]
    assert sum(w * vyaw for w, (*_, vyaw) in zip(waits, turns)) == pytest.approx(0.0)
    assert max(waits) * 0.5 <= math.radians(30.0)
    notes = base.calls[1][1][0]
    assert len(notes) <= 16 and all(31 <= n <= 127 and 0 < d <= 255 for n, d in notes)


def test_create2_stopped_part_way_stops_its_wheels(main):
    base = SpecRobot("irobot_create2")
    app = make_app(main, base, "irobot_create2")
    run_ticks(app, 60)
    assert "move_base" in base.names() and base.names()[-1] != "stop_base"
    app.on_shutdown()
    assert base.names()[-1] == "stop_base"


def test_the_other_robots_never_stream(main):
    for slug in ("softbank_pepper", "unitree_go2", "unitree_g1_29dof", "irobot_create2"):
        robot = SpecRobot(slug)
        run_steps(make_app(main, robot, slug))
        assert "send_teleop_action" not in robot.names()


def test_a_double_with_a_wrong_method_or_signature_fails():
    """The doubles are the real adapter classes, autospecced: a typo or a wrong call fails a test."""
    dog = SpecRobot("unitree_go2")
    with pytest.raises(AttributeError):
        dog.wave_paw()
    with pytest.raises(TypeError):
        dog.trick("hello", "extra")


def test_go2_whose_trick_is_refused_lies_down_at_the_end(main):
    dog = SpecRobot("unitree_go2", answers={"trick": False})
    app = run_steps(make_app(main, dog, "unitree_go2"))
    assert dog.names() == ["stand", "trick"]
    app.on_shutdown()
    assert dog.names() == ["stand", "trick", "sit"]


def test_go2_stopped_part_way_lies_down(main):
    dog = SpecRobot("unitree_go2")
    app = make_app(main, dog, "unitree_go2")
    run_ticks(app, 5, before_tick=lambda a: a.mover.join(5.0))
    app.on_shutdown()
    assert dog.names()[0] == "stand" and dog.names()[-1] == "sit" and dog.names().count("sit") == 1


def test_go2_that_ended_normally_lies_down_once(main):
    dog = SpecRobot("unitree_go2")
    app = run_steps(make_app(main, dog, "unitree_go2"))
    app.on_shutdown()
    assert dog.names().count("sit") == 1


def test_go2_stopped_by_the_user_is_left_to_its_driver(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    dog = SpecRobot("unitree_go2", raises={"trick": StoppedByUser("not run: stopped by the user")})
    app = make_app(main, dog, "unitree_go2")
    with pytest.raises(StoppedByUser):
        run_steps(app)
    app.on_shutdown()
    assert "sit" not in dog.names()


def test_so101_runs_as_before(main):
    arm = FakeArm(MID_DEG)
    app = make_app(main, arm)
    run_ticks(app, 5000)
    assert app.kind == "so101" and app.steps is None


def test_a_joint_that_turns_without_end_takes_any_start(main):
    start = list(KINOVA7_START)
    start[2] = 179.5                         # joint 3 turns without end: any angle is inside its range
    arm = FakeJointArm("kinova_gen3_7dof", start)
    app = make_app(main, arm, "kinova_gen3_7dof")
    run_steps(app)
    assert arm.moves[-1][0][2] == pytest.approx(179.5)          # it ends where it began


# --------------------------------------------------------------------------- Piper and xArm speeds


def test_piper_and_xarm_wave_no_faster_than_18_degrees_a_second(main):
    """The speed each driver turns ``speed`` into, at its fastest: the Piper's percent of a top joint speed of at
    most 3 rad/s, the xArm's fraction of the SDK's 4 rad/s."""
    from monorobot.hal.adapters.agilex_piper import adapter as piper
    from monorobot.hal.adapters.ufactory_xarm import adapter as xarm

    top = math.degrees(piper.FALLBACK_JOINT_SPEED_RAD_S) * main.ARM_WAVES["piper"].speed
    assert top <= 18.0
    for kind in ("xarm5", "xarm6", "xarm7"):
        assert math.degrees(xarm.SDK_TOP_JOINT_SPEED_RAD_S) * main.ARM_WAVES[kind].speed <= 18.5
    # Each speed is one the driver takes as it is, not one it caps.
    assert main.ARM_WAVES["piper"].speed <= 0.5 and main.ARM_WAVES["xarm6"].speed <= 0.25


def test_piper_waves_inside_the_limits_the_arm_reports(main):
    """A Piper whose joint 6 reports 40 degrees each way: the wave stays 5 inside that, not inside the declared 120."""

    class Narrow(FakeJointArm):
        def get_joint_limits(self):
            limits = [[lo, hi] for lo, hi in zip(self.CAPABILITIES["joint_limits_lo"],
                                                 self.CAPABILITIES["joint_limits_hi"])]
            limits[5] = [math.radians(-40.0), math.radians(40.0)]
            return limits

    start = list(PIPER_START)
    start[5] = 30.0
    arm = Narrow("agilex_piper", start)
    run_steps(make_app(main, arm, "agilex_piper"))
    wave = [t[5] for t, _ in arm.moves[:-1]]
    assert max(wave) == pytest.approx(40.0 - main.LIMIT_MARGIN_DEG)
    assert min(wave) == pytest.approx(40.0 - main.LIMIT_MARGIN_DEG - 2 * 20.0)
    assert arm.moves[-1][0] == pytest.approx(start)


# --------------------------------------------------------------------------- Reachy Mini

HEAD_START = {"roll": 0.0, "pitch": math.radians(-5.0), "yaw": math.radians(10.0), "body_yaw": 0.0,
              "right_antenna": math.radians(-10.0), "left_antenna": math.radians(10.0)}


def reachy(mode: str = "enabled", pose: dict | None = None, **kwargs) -> SpecRobot:
    answers = {"get_motor_mode": mode, "get_head_pose": dict(pose or HEAD_START), **kwargs.pop("answers", {})}
    return SpecRobot("pollen_reachy_mini", answers=answers, **kwargs)


def moves_of(robot: SpecRobot) -> list[tuple[str, tuple, dict]]:
    return [c for c in robot.calls if c[0] in ("set_antennas", "move_head")]


def test_reachy_wiggles_tilts_and_ends_where_it_started(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    robot = reachy()
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    assert len(app.finish_calls) == 1 and app.phase == "done"
    names = robot.names()
    assert names[:2] == ["get_motor_mode", "get_head_pose"]
    assert "wake_up" not in names and "sleep" not in names
    assert not {"turn_body", "look_at"} & set(names), "only the antennas and the head's tilt move"
    antennas = [args for name, args, _ in moves_of(robot) if name == "set_antennas"]
    heads = [args for name, args, _ in moves_of(robot) if name == "move_head"]
    assert len(antennas) == 2 * main.HEAD_WIGGLES + 1 and len(heads) == 2 * main.HEAD_SWINGS + 1
    assert antennas[-1] == pytest.approx((HEAD_START["right_antenna"], HEAD_START["left_antenna"]))
    assert heads[-1] == pytest.approx((HEAD_START["roll"], HEAD_START["pitch"], HEAD_START["yaw"]))
    for roll, pitch, yaw in heads:
        assert (pitch, yaw) == pytest.approx((HEAD_START["pitch"], HEAD_START["yaw"]))
        assert abs(math.degrees(roll)) <= 40.0 - main.HEAD_MARGIN_DEG + 1e-9
    assert lines(caplog) == ["Waving.", "Done, going back."]


def test_reachy_moves_stay_gentle(main):
    """Minimum-jerk moves peak at 1.875 times their average speed."""
    robot = reachy()
    run_steps(make_app(main, robot, "pollen_reachy_mini"))
    prev_head = HEAD_START["roll"]
    prev_ant = (HEAD_START["right_antenna"], HEAD_START["left_antenna"])
    for name, args, kwargs in moves_of(robot):
        seconds = kwargs["duration"]
        assert 0.1 <= seconds <= 10.0
        if name == "move_head":
            gap = abs(args[0] - prev_head)
            prev_head = args[0]
            assert math.degrees(gap) / seconds * 1.875 <= 50.0
        else:
            gap = max(abs(a - b) for a, b in zip(args, prev_ant))
            prev_ant = args
            assert math.degrees(gap) / seconds * 1.875 <= 113.0


def test_reachy_asleep_wakes_up_first_and_goes_back_to_sleep(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    robot = reachy("disabled")
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    names = robot.names()
    assert names[1] == "wake_up" and names[2] == "get_head_pose" and names[-1] == "sleep"
    assert names.count("sleep") == 1
    app.on_shutdown()
    assert robot.names().count("sleep") == 1
    assert lines(caplog) == ["Waking up.", "Waving.", "Going back to sleep."]


def test_reachy_in_gravity_compensation_moves_nothing(main):
    robot = reachy("gravity_compensation")
    app = make_app(main, robot, "pollen_reachy_mini")
    with pytest.raises(RuntimeError, match="gravity_compensation mode"):
        app.setup()
    app.on_shutdown()
    assert robot.names() == ["get_motor_mode"]


def test_reachy_head_tilted_near_its_limit_waves_on_the_inside(main):
    pose = dict(HEAD_START, roll=math.radians(30.0))
    robot = reachy(pose=pose)
    run_steps(make_app(main, robot, "pollen_reachy_mini"))
    rolls = [math.degrees(args[0]) for name, args, _ in moves_of(robot) if name == "move_head"]
    assert max(rolls[:-1]) == pytest.approx(40.0 - main.HEAD_MARGIN_DEG)
    assert rolls[-1] == pytest.approx(30.0)


def test_reachy_stopped_part_way_goes_back(main, caplog):
    caplog.set_level(logging.INFO, logger="wave-hello")
    robot = reachy()
    app = make_app(main, robot, "pollen_reachy_mini")
    run_ticks(app, 4, before_tick=lambda a: a.mover.join(5.0))
    assert 0 < len(moves_of(robot)) < 2 * main.HEAD_WIGGLES + 1
    app.on_shutdown()
    *_, antennas, head = moves_of(robot)
    assert antennas[1] == pytest.approx((HEAD_START["right_antenna"], HEAD_START["left_antenna"]))
    assert head[1] == pytest.approx((HEAD_START["roll"], HEAD_START["pitch"], HEAD_START["yaw"]))
    assert "Stopped, going back." in lines(caplog)


def test_reachy_woken_and_stopped_part_way_goes_back_to_sleep(main):
    robot = reachy("disabled")
    app = make_app(main, robot, "pollen_reachy_mini")
    run_ticks(app, 4, before_tick=lambda a: a.mover.join(5.0))
    assert "sleep" not in robot.names()
    app.on_shutdown()
    assert robot.names()[-1] == "sleep"


def test_reachy_move_refused_ends_the_hello_with_nothing_more(main):
    robot = reachy(answers={"set_antennas": False})
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    assert len(moves_of(robot)) == 1 and len(app.finish_calls) == 1
    app.on_shutdown()
    assert len(moves_of(robot)) == 1


def test_reachy_stopped_by_the_user_is_left_where_it_is(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    robot = reachy(raises={"move_head": StoppedByUser("not run: stopped by the user")})
    app = make_app(main, robot, "pollen_reachy_mini")
    with pytest.raises(StoppedByUser):
        run_steps(app)
    count = len(moves_of(robot))
    app.on_shutdown()
    assert len(moves_of(robot)) == count


# --------------------------------------------------------------------------- review fixes


def test_piper_resting_a_hair_past_a_limit_at_home_still_waves(main):
    """The Piper's home pose sits on joint 2's and joint 3's limits; a reading a hair past them is held there."""
    start = [0.0, -0.3, 0.4, 0.0, 0.0, 0.0]
    arm = FakeJointArm("agilex_piper", start)
    app = run_steps(make_app(main, arm, "agilex_piper"))
    assert app.phase == "done" and len(arm.moves) == 2 * main.ARM_SWINGS + 1
    limits = main.limits_deg(arm, "agilex_piper")
    for pose, _ in arm.moves:
        assert all(lo <= v <= hi for v, (lo, hi) in zip(pose, limits))
    assert arm.moves[-1][0] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert app.start_deg == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_piper_on_the_simulated_twin_from_home(main, tmp_path):
    from monorobot.hal.registry import load_adapter

    arm = load_adapter("sim_agilex_piper", isolate=False, robot_id="sim-piper-home", state_dir=tmp_path / "sim",
                       time_scale=20.0)
    assert arm.connect()
    try:
        assert arm.move_joints([0.0] * 6, speed=0.5)
        run_steps(make_app(main, arm, "sim_agilex_piper"))
        assert [math.degrees(v) for v in arm.get_joint_positions()] == pytest.approx([0.0] * 6, abs=1.0)
    finally:
        arm.disconnect()


def test_an_arm_further_past_a_limit_still_refuses(main):
    arm = FakeJointArm("agilex_piper", [0.0, -2.0, -10.0, 0.0, 0.0, 0.0])
    app = make_app(main, arm, "agilex_piper")
    with pytest.raises(RuntimeError, match="joint 2 is at -2.0 degrees"):
        app.setup()
    assert arm.moves == []


def test_reachy_moves_take_time_by_distance(main):
    """A head that starts tilted near its limit: the first tilt is longer, so it is no faster."""
    pose = dict(HEAD_START, roll=math.radians(-38.0))
    robot = reachy(pose=pose)
    run_steps(make_app(main, robot, "pollen_reachy_mini"))
    prev = -38.0
    for name, args, kwargs in moves_of(robot):
        if name == "move_head":
            gap = abs(math.degrees(args[0]) - prev)
            prev = math.degrees(args[0])
            assert gap / kwargs["duration"] * main.MIN_JERK_PEAK <= 47.0 + 1e-6


@pytest.mark.parametrize("key", ["pitch", "roll", "yaw"])
def test_reachy_head_outside_its_limits_moves_nothing(main, key):
    pose = dict(HEAD_START, **{key: math.radians(70.0)})
    robot = reachy(pose=pose)
    app = make_app(main, robot, "pollen_reachy_mini")
    with pytest.raises(RuntimeError, match=f"head {key} is 70.0 degrees"):
        run_steps(app)
    app.on_shutdown()
    assert moves_of(robot) == []


def test_reachy_woken_then_refused_goes_back_to_sleep(main):
    robot = reachy("disabled", answers={"move_head": False})
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    assert "sleep" not in robot.names()
    app.on_shutdown()
    assert robot.names()[-1] == "sleep" and robot.names().count("sleep") == 1


def test_reachy_woken_then_failing_goes_back_to_sleep(main):
    robot = reachy("disabled", pose=dict(HEAD_START, pitch=math.radians(-60.0)))
    app = make_app(main, robot, "pollen_reachy_mini")
    with pytest.raises(RuntimeError, match="head pitch"):
        run_steps(app)
    app.on_shutdown()
    assert moves_of(robot) == [] and robot.names()[-1] == "sleep"


def test_reachy_woken_and_stopped_by_the_user_is_left_to_its_driver(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    robot = reachy("disabled", raises={"set_antennas": StoppedByUser("not run: stopped by the user")})
    app = make_app(main, robot, "pollen_reachy_mini")
    with pytest.raises(StoppedByUser):
        run_steps(app)
    app.on_shutdown()
    assert "sleep" not in robot.names()


def test_reachy_whose_wake_up_fails_goes_back_to_sleep(main):
    """The driver turns the motors on before the wake-up move, so a wake-up that answers False still sleeps."""
    robot = reachy("disabled", answers={"wake_up": False})
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    app.on_shutdown()
    assert robot.names() == ["get_motor_mode", "wake_up", "sleep"]


def test_reachy_woken_with_a_step_answering_false_as_ctrl_c_lands_goes_back_to_sleep(main):
    """Ctrl+C ends loop() before it sees the False: on_shutdown still puts the robot it woke back to sleep."""
    robot = reachy("disabled", answers={"set_antennas": False})
    app = make_app(main, robot, "pollen_reachy_mini")
    app.setup()
    for _ in range(2):                       # the wake-up, then the first antenna move, which answers False
        app.loop()
        app.tick += 1
        app.mover.join(5.0)
    assert app.mover.result is False and app.steps.refused is None
    app.on_shutdown()
    assert robot.names()[-1] == "sleep" and robot.names().count("sleep") == 1


def test_reachy_woken_and_latched_by_a_stop_ignores_the_refused_sleep(main):
    from monorobot.hal.rpc_protocol import StoppedByUser

    robot = reachy("disabled", answers={"set_antennas": False},
                   raises={"sleep": StoppedByUser("not run: stopped by the user")})
    app = run_steps(make_app(main, robot, "pollen_reachy_mini"))
    app.on_shutdown()                        # no error: the driver holds the robot
    assert robot.names()[-1] == "sleep"
