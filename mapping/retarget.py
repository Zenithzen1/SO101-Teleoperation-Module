"""Hand features -> 6 joint targets. Two strategies sharing one clutch-style interface.

Clutch ("engage") model, standard in teleoperation:
    engage(features, q_now) remembers where your hand is AND where the arm is right now.
    Afterwards only hand *motion since engaging* moves the arm, relative to that arm pose.
So engaging never makes the arm jump, and you can disengage, move your hand back to a
comfortable spot, and re-engage (like lifting a mouse off the desk).

    v1 JointRetargeter : each hand feature drives one joint directly. Simple, predictable.
    v2 IKRetargeter    : hand displacement -> gripper displacement in 3D, solved with IK.
                         More intuitive: the gripper moves the way your hand moves.
The gripper is absolute in both: pinch distance -> gripper opening.
"""
import numpy as np

import config
from .features import HandFeatures, relative_angles
from .filters import OneEuroFilter
from .ik import IKSolver


def pinch_to_gripper(pinch: float) -> float:
    a = np.clip((pinch - config.PINCH_CLOSED) / (config.PINCH_OPEN - config.PINCH_CLOSED), 0.0, 1.0)
    return float(config.GRIPPER_CLOSED + a * (config.GRIPPER_OPEN - config.GRIPPER_CLOSED))


class Retargeter:
    name = "base"

    def __init__(self):
        self.filter = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF, config.ONE_EURO_BETA, config.ONE_EURO_D_CUTOFF)
        self.engaged = False
        self.last_signal = np.zeros(6)

    def engage(self, feats: HandFeatures, q_now: np.ndarray):
        self.ref_pos = feats.position.copy()
        self.ref_R = feats.rotation.copy()
        self.q_ref = np.asarray(q_now, float).copy()
        self.filter.reset()
        self.engaged = True
        self._on_engage()

    def disengage(self):
        self.engaged = False

    def signal(self, feats: HandFeatures) -> np.ndarray:
        """Filtered [dx, dy, dz (m, camera frame), pitch, roll (rad), pinch] since engaging."""
        pitch, roll, _ = relative_angles(self.ref_R, feats.rotation)
        raw = np.r_[feats.position - self.ref_pos, pitch, roll, feats.pinch]
        self.last_signal = self.filter(raw, feats.timestamp)
        return self.last_signal

    def __call__(self, feats: HandFeatures) -> np.ndarray:
        assert self.engaged, "call engage() first"
        s = self.signal(feats)
        q = self._map(s)
        q[5] = pinch_to_gripper(s[5])
        return q

    # subclass hooks
    def _on_engage(self):
        pass

    def _map(self, s: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class JointRetargeter(Retargeter):
    """v1: hand x -> pan, hand y -> shoulder_lift, depth -> elbow, pitch -> wrist_flex, roll -> wrist_roll."""
    name = "joint"

    def _map(self, s):
        dx, dy, dz, pitch, roll, _ = s
        q = self.q_ref.copy()
        q[0] += config.SIGN_PAN * config.GAIN_PAN * dx
        q[1] += config.SIGN_LIFT * config.GAIN_LIFT * dy
        q[2] += config.SIGN_ELBOW * config.GAIN_ELBOW * dz
        q[3] += config.SIGN_WRIST_FLEX * config.GAIN_WRIST_FLEX * pitch
        q[4] += config.SIGN_WRIST_ROLL * config.GAIN_WRIST_ROLL * roll
        return q


class IKRetargeter(Retargeter):
    """v2: gripper target = gripper position at engage + scaled hand displacement (robot frame)."""
    name = "ik"

    def __init__(self, solver: IKSolver | None = None):
        super().__init__()
        self.ik = solver or IKSolver()
        self.target_pos = None
        self.clamped = np.zeros(3, int)
        self.last_info = {}

    def _on_engage(self):
        self.ref_ee, self.ref_pitch = self.ik.fk(self.q_ref)
        self._q_last = self.q_ref.copy()
        self._pitch_last = self.ref_pitch
        self._t_last = None
        self.target_pos = self.ref_ee.copy()
        self.clamped = np.zeros(3, int)

    def __call__(self, feats):
        self._dt = 1 / 30 if self._t_last is None else max(feats.timestamp - self._t_last, 1e-3)
        self._t_last = feats.timestamp
        return super().__call__(feats)

    def _map(self, s):
        d_robot = config.POS_SCALE * (config.CAM_TO_ROBOT @ s[:3])
        unclamped = self.ref_ee + d_robot
        self.target_pos = np.clip(unclamped, config.EE_BOX_MIN, config.EE_BOX_MAX)
        # per robot axis: -1 = pinned at box min, +1 = at box max, 0 = free (shown in the UI)
        self.clamped = np.sign(unclamped - self.target_pos).astype(int)
        # Slew-limit the pitch target from the pitch actually achieved last frame. Without this,
        # when an unreachable pitch becomes reachable again the solver swings the whole arm to a
        # different IK branch in one frame (same gripper position, very different joints).
        desired_pitch = self.ref_pitch + config.GAIN_IK_PITCH * s[3]
        max_dp = config.IK_PITCH_RATE * self._dt
        target_pitch = self._pitch_last + np.clip(desired_pitch - self._pitch_last, -max_dp, max_dp)
        q, self.last_info = self.ik.solve(self._q_last, self.target_pos, target_pitch)
        self._pitch_last = self.ik.fk(q)[1]
        q[4] = self.q_ref[4] + config.SIGN_WRIST_ROLL * config.GAIN_IK_ROLL * s[4]
        self._q_last = q.copy()
        return q


def make_retargeters(solver: IKSolver | None = None) -> dict[str, Retargeter]:
    return {"joint": JointRetargeter(), "ik": IKRetargeter(solver)}
