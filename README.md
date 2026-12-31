# SO101 Teleoperation Module

Control a [SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arm with your bare hand in front of a
webcam. Hand landmarks from MediaPipe are mapped to gripper motion through a clutch and an IK solver, and drive a
MuJoCo digital twin, the real arm (Feetech STS3215 servos), or both side by side.

![demo scenes](report/figures/demo_scenes.png)

```
Webcam ─► HandTracker ─► FeatureExtractor ─► Retargeter ─► rate limit ─► Arm
(OpenCV)  (MediaPipe,     (PnP position,      (joint | IK,   (safety)      ├─ SimArm  (MuJoCo twin)
 thread)   21 landmarks)   rotation, pinch)    One-Euro)                   ├─ RealArm (Feetech STS3215)
                                                                           └─ MultiArm(real + twin)
```

## Setup

Tested on Windows 11 with Python 3.12 and the exact package versions in `requirements.txt` (MediaPipe had no
wheels for Python 3.14 at the time of writing). Everything else is in the repository: the SO-101 MuJoCo model
(`sim/so101/`, from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), Apache-2.0) and the
MediaPipe hand model (`models/hand_landmarker.task`).

With conda:

```bash
conda create -n armteleop python=3.12 -y
conda activate armteleop
pip install -r requirements.txt
```

Or with a plain virtual environment (needs Python 3.12 installed):

```bash
py -3.12 -m venv .venv            # macOS / Linux: python3.12 -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Check the install (no camera or robot needed, about a minute):

```bash
python scripts/00_selftest.py                       # expect "15/15 checks passed"
python scripts/06_scene_demo.py --all --headless    # expect all four scenes SOLVED
```

Run all scripts from the repository root.

## Quick start

```bash
python scripts/00_selftest.py                       # no camera: synthetic hands through the whole pipeline
python scripts/04_teleop.py --scene blocks          # webcam -> twin, with objects to pick up
python scripts/06_scene_demo.py --scene sort        # watch a scripted pick-and-place solve a scene
```

Teleop keys (the camera window must have focus):

| Key | Action |
|---|---|
| `SPACE` | engage / disengage. Only hand motion *after* engaging moves the arm, so you can disengage, move your hand back to a comfortable spot and re-engage |
| pinch | thumb + index closes the gripper |
| `h` | send the arm home (while disengaged) |
| `m` | switch between joint mapping and IK mapping |
| `v` | start / stop recording (see [Recording a session](#recording-a-session)) |
| `o` | choose the folder recordings are saved to |
| `r` | reset the scene objects (`--scene` only) |
| `g` | grasp assist on / off (`--scene` only) |
| `q` | quit |

If the hand is lost for more than 0.3 s the arm disengages and holds its position.

Directions with the default viewer camera (robot facing you): hand right → gripper to screen-right, hand up → up,
hand toward the camera → gripper toward you, fingertips tilted toward the camera → gripper tip up,
forearm twist → wrist roll.

## Scripts

| Script | Purpose |
|---|---|
| `00_selftest.py` | synthetic hands through features → mapping → twin, no camera |
| `01_drive_twin.py` | joint and Cartesian (IK) targets in the twin; `--interactive` for viewer sliders |
| `02_test_tracker.py` | live landmarks and feature readouts (use it to set the pinch thresholds) |
| `03_record_hand.py` | record hand logs for offline replay |
| `04_teleop.py` | the full pipeline; `--replay LOG --auto-engage` runs without a camera, `--arm real\|both --port COM3` drives hardware, `--record [DIR]` records from the start (`--log` = old name) |
| `05_calibrate_real.py` | calibrate the real arm against the twin, then mirror real → twin |
| `06_scene_demo.py` | scripted pick-and-place in the demo scenes (`--list`, `--all --headless`, `--free`) |

## Recording a session

Recording is a run-time choice, not a separate script: press `v` in the camera window to start and
again to stop, and `o` to pick the folder (native folder dialog, or type a path in the console if
tkinter is unavailable; a take that is still running is saved first). On the command line, `--record DIR` starts recording immediately into
`DIR`, plain `--record` starts into `logs/` (`config.RECORD_DIR`), and `--log` is the old
name for that.

Each recording writes two files with the same timestamp into the folder you chose:

| File | Contents |
|---|---|
| `teleop_<stamp>.npz` | one row per control tick (100 Hz): `t`, `q_goal`, `q_cmd`, `q_meas`, `engaged`, `ee_target`, `hand_pos`, `hand_pinch`, `hand_depth_ok`, `signal`, the mapping `mode` of that tick, plus `arm`, `scene`, `duration` |
| `hand_<stamp>.npz` | one row per camera frame (~30 Hz): the raw 21 MediaPipe landmarks (image and world) and a `valid` flag for frames with no hand |

`t` is seconds since recording started in both files, so tick *i* and hand frame *j* line up
directly. Missing values (no hand, no IK target, disengaged) are stored as NaN instead of being
dropped, so the tick times stay evenly spaced. The hand file is replayable as-is:

```bash
python scripts/04_teleop.py --replay "D:/data/picks/hand_20261213_140024.npz" --loop
```

Stopping with `v` (or quitting) writes what has been collected so far. For hand-only logs,
`scripts/03_record_hand.py --out PATH` still works.

## Demo scenes

| Scene | Objects | Task |
|---|---|---|
| `blocks` | five 3 cm cubes | free play, stacking |
| `stack` | 4, 3.2 and 2.5 cm blocks and a target pad | build a tower on the pad |
| `sort` | three red and three blue 2.5 cm cubes, two bins | sort by colour |
| `shapes` | cube, can, ball, bar, capsule, a box | put everything in the box |

Progress is shown in the camera-window HUD. Scenes are built in code on top of the upstream `scene.xml`
(`arm/scenes.py`, via `MjSpec`), so the SO-101 files stay untouched. The upstream fixed-jaw collision mesh has a
convex hull that fills the space between the jaws, so objects ignore that mesh (collision bitmasks) and two box
finger pads act as the grip surfaces. Elliptic friction cones keep held objects from slipping.

### Grasp assist

Picking things up from webcam tracking alone is hard: forward/back comes from monocular depth (the noisiest axis,
~2.5 cm std), and closing the fingers moves the hand by a few centimetres right when the jaws close. In the scenes
the grasp assist (`arm/grasp_assist.py`, on by default in the twin) leaves you only position and pinch:

- the gripper points straight down and lines its jaws up with the nearest object by itself;
- within 5 cm of an object the jaws are pulled over its centre (green highlight when locked);
- when locked the gripper stops at grasp height, and a carried object stops just above whatever is beneath it;
- the arm holds still while you pinch, and pinching near an object lowers the gripper and closes it;
- after a release the jaws only open a little until you move away, so stacks aren't knocked over.

Results with a scripted hand that has the measured aim error and pinch-induced jumps:

| Test | Without assist | With assist |
|---|---|---|
| grasp and lift, 72 trials (`report/tests/scene_assist_grasp.py`) | 15/72 | 72/72 |
| same, pinching 4.5 cm too high (`--high`) | 4/72 | 72/72 |
| stack one cube on another, 12 trials (`report/tests/scene_assist_stack.py`) | – | 10/12 |

## Code layout

```
config.py              all tunables: paths, gains, signs, filters, workspace box, speed limits, ports
record.py              session recorder: control ticks + hand frames -> .npz, and the folder picker
arm/base.py            Arm interface + MultiArm (drive several arms with one command)
arm/sim_arm.py         MuJoCo twin: real-time stepping, passive viewer, markers, collision query
arm/real_arm.py        Feetech bus, ticks <-> rad via a calibration file (no EEPROM writes)
arm/scenes.py          demo scenes: objects, bins, finger pads, progress, scripted solutions
arm/autopilot.py       scripted top-down pick-and-place
arm/grasp_assist.py    grasp assist retargeter for the scenes
vision/hand_tracker.py camera + MediaPipe HandLandmarker in a background thread
vision/replay.py       replays recorded hand logs through the same interface
vision/synthetic.py    synthetic hands with known ground truth, for tests
mapping/features.py    PnP hand position, hand frame, pinch ratio, pitch / roll
mapping/filters.py     One-Euro filter, synchronised joint rate limiter
mapping/ik.py          damped least-squares IK: position first, gripper pitch in the null space
mapping/retarget.py    joint-space and IK retargeters behind one clutch interface
scripts/               the entry points above
sim/so101/             SO-101 MuJoCo model (bundled, unmodified, Apache-2.0; see sim/so101/NOTICE.md)
models/                MediaPipe hand landmarker model
report/                figures, test runner and LaTeX sources for the project report
```

## Tests

```bash
python scripts/00_selftest.py                   # pipeline self-test
python scripts/06_scene_demo.py --all --headless
python report/tests/scene_teleop_grasp.py       # synthetic hand grasps through the plain IK mapping
python report/tests/scene_assist_grasp.py       # grasp assist vs plain mapping
python report/tests/scene_assist_stack.py
python report/tests/fakebus_real_arm.py         # real-arm driver against a fake servo bus
```

`python report/run_tests.py` runs the report's test set; `report/make_figures.py` and
`report/latex/build.py` regenerate the figures and the PDF.

## Tuning

All in `config.py`:

- Jitter with the hand still: lower `ONE_EURO_MIN_CUTOFF`. Lag when moving: raise `ONE_EURO_BETA`.
- Arm moves too little or too much: `POS_SCALE` (IK mode) or `GAIN_*` (joint mode). Wrong direction: flip the
  matching `SIGN_*` or row of `CAM_TO_ROBOT`.
- Gripper doesn't fully open or close: set `PINCH_OPEN` / `PINCH_CLOSED` from the values `02_test_tracker.py` shows.
- Real arm too aggressive: lower `MAX_JOINT_SPEED` and `REAL_TORQUE_LIMIT`.

## Status

- Simulation: joint and IK targets, the full pipeline, all demo scenes and the grasp assist are covered by the
  tests above.
- Live webcam teleoperation in the twin works (~25–30 fps tracking, ~100 Hz control loop).
- **The real-arm driver has only been tested against a fake bus.** For first runs on hardware keep
  `REAL_TORQUE_LIMIT` low (500) and `MAX_JOINT_SPEED` low, check directions with `05_calibrate_real.py --mirror`
  before enabling torque, and keep a hand on the power switch. Quitting disables torque, so the arm goes limp.
