# Wave hello

Your robot says hello in its own way, small and slow, then goes back to rest. It takes about 10 to
20 seconds and makes a gentle first app for a new robot.

## What it does on each robot

| Robot | What it does |
| --- | --- |
| SO-101, SO-100 | The arm rises, waves its wrist three times, then folds back to rest. |
| Lynxmotion AL5D | From its home pose the forearm lifts a little, the wrist waves three times, then the arm goes home. |
| Universal Robots (UR3e, UR5e, UR10e, UR16e, UR20, UR30, UR3, UR5, UR10) | The arm waves from where it stands: only the last joint turns, twisting the tool flange 20 degrees each way twice. Then it goes back to the exact pose it started in. |
| Franka Panda, Franka FR3 | The same as the UR arms: joint 7 twists 20 degrees each way twice, then back. |
| Kinova Gen3 (7 or 6 joints) | The wrist bends 10 degrees each way twice, then the arm goes back to the pose it started in. |
| AgileX Piper, Piper H, Piper L, Piper X (Preview) | The same as the UR arms: joint 6 twists 20 degrees each way twice, then back. |
| UFACTORY xArm 5, xArm 6, xArm 7, Lite 6, 850 (Preview) | The same as the UR arms: the last joint twists 20 degrees each way twice, then back. |
| Pollen Reachy Mini (Preview) | Wiggles its antennas three times, tilts its head 15 degrees side to side twice, then goes back to the tilt, turn and antenna angles it started with, its head centred. Asleep, it wakes up first and goes back to sleep at the end. |
| SoftBank Pepper | Says "Hello! Nice to meet you." with its own hello gesture. |
| Unitree Go2 | Stands up, waves a front paw (the maker's own Hello trick), then lies down. It never walks. |
| Unitree G1 (29 or 23 joints), Unitree R1 | Plays the maker's own wave gesture, standing in place. It never walks. |
| iRobot Create 2 | Shows HI, plays a short tune and wiggles about 15 degrees left and right on the spot. |

Every move is small and slow. The SO arms never move a joint faster than 45 degrees a second, the
AL5D 25, the UR, Franka, Kinova, Piper and xArm arms about 18 at most. Those arms start from wherever
they are, move one wrist joint only, and end where they started (a joint resting up to a degree
past its limit, as a Piper can at its home pose, ends on the limit). Reachy Mini's head tilts at
most about 47 degrees a second, and its antennas swing at most about 113.

Preview: the Piper, xArm and Reachy Mini drivers have not yet run on a real robot, so neither has this
hello on them. Stay close and keep a hand on the stop the first time.

The app opens no camera or microphone.

## Before you run it

- Keep the robot's own emergency stop, or its remote, within reach.
- Arms: leave at least 10 cm of free space around the tool, and more around a long tool. The
  SO-101, SO-100 and AL5D need room to rise in front of them.
- Franka Panda and FR3: the arm is compliant, so a move can end a hair short of its target. Within
  1 degree the wave goes on and the log says so; further than that, the wave ends there.
- Universal Robots: power the arm on and release its brakes on the teach pendant first, and on an
  e-Series arm switch the pendant to Remote Control.
- AgileX Piper: when the app ends, the Piper's driver takes the arm to its home pose (every joint at
  zero, unless you set `home_joints`), as it does after any app. Leave room for that move too.
- UFACTORY xArm and Lite 6, 850: enable the arm and clear any error in UFACTORY Studio first.
- Reachy Mini: start the robot's daemon (the maker's desktop app, for a Lite) and leave its motors on
  or asleep, not in gravity compensation. Every head move the driver makes centres the head, so a
  head that was shifted or lowered ends centred.
- Unitree Go2: give it about a metre of clear floor to stand up in.
- Unitree G1 and R1: start the robot's walking control with the maker's remote first, and hold the
  remote during the run.

## Run it from Robot App Store

Find Wave hello in Discover, install it, choose your robot, and click Run.

## Run it from a terminal

```
monorobot pull grand-wizard-create/wave-hello
monorobot robot bind hf_so101_follower --kwarg port=<port>
monorobot start wave-hello
```

Replace `<port>` with your arm's USB port. For another robot, name it in a run settings file, such
as `ur10e.yaml`:

```yaml
run:
  robot_type: universal_robots_ur10e
robots:
  universal_robots_ur10e:
    kwargs: {host: <address>}
```

Then run `monorobot start wave-hello --binding ur10e.yaml`.

## Stop it

In Robot App Store, press Space or Esc: the robot stops where it is. In a terminal, press Ctrl+C:
the UR, Franka, Kinova, Piper and xArm arms go back to where they started, the AL5D goes home,
Reachy Mini goes back to the angles it started with (or back to sleep, if the app woke it), and the SO arms fold
back to rest. Press Ctrl+C a second time to stop the robot where it is.

## License

Apache License 2.0. See `LICENSE`.
