"""Central configuration: paths, robot constants, camera, mapping gains, safety limits.

Everything you are likely to tune lives here so the rest of the code stays generic.

Conventions
-----------
Robot frame (MuJoCo world): +x forward (away from the base), +y left, +z up.
Camera frame (OpenCV / MediaPipe, after mirroring): +x right, +y down, +z away from the camera.
Joint signs (verified from the model):
    shoulder_pan  -  -> arm swings to +y (left)
    shoulder_lift -  -> arm lifts up/back
    elbow_flex    -  -> forearm lifts up (extends)
    wrist_flex    +  -> gripper pitches down
"""
import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
# SO-101 MuJoCo model, bundled from https://github.com/TheRobotStudio/SO-ARM100 (see sim/so101/NOTICE.md).
# Set SO101_SCENE_XML to use a different copy.
SCENE_XML = Path(os.environ.get("SO101_SCENE_XML", ROOT / "sim/so101/scene.xml"))
HAND_MODEL = ROOT / "models/hand_landmarker.task"
LOG_DIR = ROOT / "logs"
# Where 04_teleop.py saves recordings (the 'v' key). Change it here, with --record DIR on the
# command line, or with the 'o' key at run time (folder picker).
RECORD_DIR = LOG_DIR
REAL_CALIB_FILE = ROOT / "real_arm_calibration.json"

# --------------------------------------------------------------------------- robot
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
N_JOINTS = len(JOINT_NAMES)
EE_SITE = "gripperframe"

# Comfortable "ready" pose; gripper ends up at roughly (0.26, 0.0, 0.12) m.
HOME_POSE = np.array([0.0, -1.0, 1.0, 0.5, 0.0, 0.0])

# Stay this far (rad) inside the model's joint limits when commanding.
JOINT_LIMIT_MARGIN = 0.02

# --------------------------------------------------------------------------- control loop
CONTROL_HZ = 100.0          # teleop loop rate (sim physics runs at 1/timestep = 500 Hz underneath)
VIEWER_HZ = 60.0            # MuJoCo viewer sync rate
UI_HZ = 30.0                # OpenCV window refresh rate

# Max joint speed the commanded target may move at (rad/s). Protects the real arm from jumps.
MAX_JOINT_SPEED = np.array([2.0, 2.0, 2.0, 3.0, 4.0, 4.0])

# If the hand disappears for longer than this while engaged, auto-disengage (arm holds).
HAND_LOST_TIMEOUT = 0.3     # seconds

# --------------------------------------------------------------------------- camera
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_HFOV_DEG = 65.0      # typical laptop webcam; only affects absolute depth scale
MIRROR = True               # flip image so moving your hand right moves it right on screen

# Depth outlier rejection: a frame-to-frame depth jump larger than this is ignored (previous depth kept)
# unless it persists for DEPTH_MAX_REJECTS frames in a row (then it is a real move and accepted).
DEPTH_MAX_JUMP = 0.15       # m
DEPTH_MAX_REJECTS = 5

# MediaPipe
MIN_DETECTION_CONF = 0.6
MIN_PRESENCE_CONF = 0.6
MIN_TRACKING_CONF = 0.5

# --------------------------------------------------------------------------- signal filtering
# One-Euro filter on the hand signal [dx, dy, dz, pitch, roll, pinch].
# min_cutoff lower = smoother when still; beta higher = less lag when moving fast.
# Depth (dz) gets the lowest cutoff: live data showed monocular depth is ~4x noisier than x/y.
ONE_EURO_MIN_CUTOFF = np.array([1.5, 1.5, 0.4, 1.0, 1.0, 2.0])
ONE_EURO_BETA = np.array([4.0, 4.0, 2.0, 0.3, 0.3, 0.5])
ONE_EURO_D_CUTOFF = 1.0

# --------------------------------------------------------------------------- gripper (pinch)
# pinch = |thumb_tip - index_tip| / |wrist - middle_mcp|  (scale-free)
# Measured live: a relaxed open hand reads ~0.7, a firm pinch 0.1-0.25.
# (The grasp assist in the demo scenes uses its own binary thresholds.)
PINCH_CLOSED = 0.30         # at or below -> gripper closed
PINCH_OPEN = 0.70           # at or above -> gripper fully open
GRIPPER_CLOSED = 0.0        # rad
GRIPPER_OPEN = 1.5          # rad

# --------------------------------------------------------------------------- v1: joint-space mapping
# Hand displacement (metres, camera frame) / hand rotation (rad) -> joint delta (rad).
# Positive gain + sign convention below chosen so the twin mirrors you in the default viewer camera.
GAIN_PAN = 5.0              # hand right/left   -> shoulder_pan
GAIN_LIFT = 4.0             # hand up/down      -> shoulder_lift
GAIN_ELBOW = 4.0            # hand toward/away from camera -> elbow_flex
GAIN_WRIST_FLEX = 1.0       # hand pitch        -> wrist_flex
GAIN_WRIST_ROLL = 1.0       # hand roll         -> wrist_roll
SIGN_PAN = -1.0
SIGN_LIFT = 1.0             # hand up (dy<0) -> lift negative (arm up)
SIGN_ELBOW = 1.0            # hand toward camera (dz<0) -> elbow negative (extend)
SIGN_WRIST_FLEX = -1.0
SIGN_WRIST_ROLL = 1.0

# --------------------------------------------------------------------------- v2: Cartesian + IK mapping
# robot_delta = POS_SCALE * (CAM_TO_ROBOT @ hand_delta_cam)
# hand right (+x_cam) -> robot +y, hand up (-y_cam) -> robot +z, hand toward camera (-z_cam) -> robot +x
CAM_TO_ROBOT = np.array([
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
])
# Robot x comes from hand depth, the noisiest signal (measured: ~25 mm std with the hand still, correlated
# with wrist pitch), so it is scaled down relative to y/z.
POS_SCALE = np.array([0.5, 1.0, 1.0])
EE_BOX_MIN = np.array([0.08, -0.35, 0.04])   # workspace clamp for the gripper target (m);
EE_BOX_MAX = np.array([0.42, 0.35, 0.42])    # z_min keeps the jaws (which hang below the site) off the floor
GAIN_IK_PITCH = 1.0         # hand pitch -> gripper pitch (rad/rad); >0: fingers toward camera = gripper tip up
GAIN_IK_ROLL = 1.0          # hand roll  -> wrist_roll
IK_PITCH_RATE = 1.5         # max change of the gripper-pitch target (rad/s); prevents IK branch jumps
IK_DAMPING = 0.02
IK_MAX_ITERS = 30
IK_TOL = 1e-4

# --------------------------------------------------------------------------- demo scenes (arm/scenes.py)
# Objects to grab in the twin (scripts/04_teleop.py --scene NAME, scripts/06_scene_demo.py).
# Twin-only overrides, applied when a scene is loaded with --arm sim:
SCENE_EE_Z_MIN = 0.012      # gripper target may go this low (m) so objects on the floor are reachable
SCENE_GRIPPER_CLOSED = -0.15  # rad. At 0 the jaws are still ~2.5 cm apart: too wide to hold the 2.5 cm cubes
# Start / 'h' pose: gripper pointing straight down, tip at (0.20, 0, 0.06) m. On engage your neutral hand
# maps to this pitch, and a vertical gripper can grasp every scene object without wrist alignment.
# Straight-down is only reachable below ~7 cm (wrist_flex limit); higher up the IK tilts the gripper.
SCENE_HOME_POSE = np.array([0.0, -0.207, 0.344, 1.433, 0.0, 0.0])

# --------------------------------------------------------------------------- real arm (Feetech STS3215)
REAL_PORT = "COM3"
REAL_BAUDRATE = 1_000_000
REAL_MOTOR_IDS = (1, 2, 3, 4, 5, 6)          # same order as JOINT_NAMES
TICKS_PER_REV = 4096
REAL_TORQUE_LIMIT = 500     # 0..1000 (per mille of max). 500 = half torque for first tests; None = leave as is
