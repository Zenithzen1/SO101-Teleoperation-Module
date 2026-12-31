"""Turn raw landmarks into the few numbers the mapping needs.

position  - hand centre in the camera frame (metres). x/y from where the hand is in the image,
            z (depth) from solvePnP: MediaPipe's metric world landmarks + their 2D image positions
            + an approximate camera matrix. Unlike "palm size in pixels", this doesn't shrink
            when you tilt your hand.
rotation  - hand frame [across, finger, normal] in camera coordinates, from the world landmarks.
pinch     - thumb-tip/index-tip distance divided by palm length: scale-free, ~0.1 closed, ~1 open.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config
from vision.hand_tracker import (HandObservation, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP,
                                 THUMB_TIP, WRIST)
from vision.synthetic import camera_matrix


@dataclass
class HandFeatures:
    position: np.ndarray      # (3,) metres, camera frame (+x right, +y down, +z away)
    rotation: np.ndarray      # (3, 3) columns = hand axes [across, finger, normal] in camera frame
    pinch: float
    timestamp: float
    depth_ok: bool            # False if PnP failed and depth fell back to the palm-size estimate


class FeatureExtractor:
    """Stateful only to warm-start solvePnP from the previous frame (stabler, faster)."""

    def __init__(self):
        self._rvec = None
        self._tvec = None
        self._z_last = None
        self._rejects = 0
        self.n_depth_rejected = 0   # running count, for diagnostics

    def reset(self):
        self._rvec = self._tvec = None
        self._z_last, self._rejects = None, 0

    def __call__(self, obs: HandObservation) -> HandFeatures:
        w, h = obs.image_size
        K = camera_matrix(w, h)
        img_px = (obs.image_landmarks[:, :2] * [w, h]).astype(np.float64)
        world = obs.world_landmarks.astype(np.float64)

        position, depth_ok = self._solve_position(world, img_px, K)
        position = self._gate_depth(position)
        return HandFeatures(position=position, rotation=hand_frame(world), pinch=pinch_ratio(world),
                            timestamp=obs.timestamp, depth_ok=depth_ok)

    def _gate_depth(self, p):
        """Reject single-frame depth spikes (live data: up to 0.57 m between consecutive frames).

        On a spike the previous depth is kept and the point is moved along its own camera ray
        (p * z_last / z), so x/y stay consistent with where the hand is in the image. A jump that
        persists for DEPTH_MAX_REJECTS frames is a real move and is accepted.
        """
        z = p[2]
        if self._z_last is not None and abs(z - self._z_last) > config.DEPTH_MAX_JUMP \
                and self._rejects < config.DEPTH_MAX_REJECTS:
            self._rejects += 1
            self.n_depth_rejected += 1
            return p * (self._z_last / z)
        self._rejects = 0
        self._z_last = z
        return p

    def _solve_position(self, world, img_px, K):
        if self._rvec is None:
            # World landmarks are already camera-aligned, so R ~ I; guess 0.5 m in front.
            rvec, tvec = np.zeros((3, 1)), np.array([[0.0], [0.0], [0.5]])
        else:
            rvec, tvec = self._rvec.copy(), self._tvec.copy()
        ok, rvec, tvec = cv2.solvePnP(world, img_px, K, None, rvec, tvec, useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if ok and 0.1 < tvec[2, 0] < 3.0:
            self._rvec, self._tvec = rvec, tvec
            return tvec.ravel(), True
        # Fallback: pinhole depth from palm length (metric vs pixels).
        self.reset()
        L_m = np.linalg.norm(world[MIDDLE_MCP] - world[WRIST])
        L_px = np.linalg.norm(img_px[MIDDLE_MCP] - img_px[WRIST]) + 1e-6
        z = K[0, 0] * L_m / L_px
        c = img_px.mean(0)
        return np.array([(c[0] - K[0, 2]) * z / K[0, 0], (c[1] - K[1, 2]) * z / K[1, 1], z]), False


def hand_frame(world: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal frame: x = across palm (pinky->index), y = finger direction
    (wrist->middle MCP), z = palm normal."""
    finger = world[MIDDLE_MCP] - world[WRIST]
    finger /= np.linalg.norm(finger)
    across = world[INDEX_MCP] - world[PINKY_MCP]
    across -= (across @ finger) * finger
    across /= np.linalg.norm(across)
    normal = np.cross(across, finger)
    return np.column_stack([across, finger, normal])


def pinch_ratio(world: np.ndarray) -> float:
    palm = np.linalg.norm(world[MIDDLE_MCP] - world[WRIST]) + 1e-6
    return float(np.linalg.norm(world[THUMB_TIP] - world[INDEX_TIP]) / palm)


def relative_angles(R_ref: np.ndarray, R: np.ndarray) -> tuple[float, float, float]:
    """Hand rotation since the reference (engage) pose, as (pitch, roll, yaw) in radians.

    pitch: about the camera x axis; > 0 = finger tips tilt toward the camera.
    roll : about the reference finger direction (forearm twist).
    yaw  : about the camera z axis.
    Computed from R @ R_ref.T (rotation expressed in the camera frame), which is identical for
    left and right hands - unlike angles about the hand's own across-palm axis, whose direction
    flips with handedness.
    """
    rvec, _ = cv2.Rodrigues(R @ R_ref.T)
    w = rvec.ravel()
    return float(w[0]), float(w @ R_ref[:, 1]), float(w[2])
