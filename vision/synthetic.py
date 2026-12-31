"""Synthetic hand observations with known ground truth (position, rotation, pinch).

Used by scripts/00_selftest.py to check feature extraction, retargeting and the full pipeline
without a camera: we know exactly where the hand "is", so we can check what comes out.
"""
import numpy as np

import config
from .hand_tracker import HandObservation, INDEX_TIP, THUMB_TIP

# Open right hand, palm facing the camera, fingers pointing up (-y). Camera-aligned axes, metres,
# relative to the wrist. Rough adult proportions; small z curl on the finger tips.
_CANON = np.array([
    [0.000, 0.000, 0.000],                                                          # 0 wrist
    [0.025, -0.020, -0.005], [0.045, -0.040, -0.010], [0.060, -0.060, -0.012], [0.070, -0.080, -0.014],  # thumb
    [0.020, -0.090, 0.000], [0.022, -0.125, -0.004], [0.023, -0.150, -0.008], [0.024, -0.170, -0.012],   # index
    [0.000, -0.095, 0.000], [0.000, -0.135, -0.004], [0.000, -0.160, -0.008], [0.000, -0.180, -0.012],   # middle
    [-0.018, -0.090, 0.000], [-0.020, -0.125, -0.004], [-0.021, -0.148, -0.008], [-0.022, -0.165, -0.012],  # ring
    [-0.035, -0.080, 0.000], [-0.040, -0.105, -0.004], [-0.043, -0.120, -0.008], [-0.045, -0.135, -0.012],  # pinky
])


def rot(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def camera_matrix(w=config.CAMERA_WIDTH, h=config.CAMERA_HEIGHT, hfov_deg=config.CAMERA_HFOV_DEG):
    f = (w / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def make_observation(position, R=np.eye(3), pinch_closure=0.0, noise_px=0.0, rng=None,
                     t=0.0, w=config.CAMERA_WIDTH, h=config.CAMERA_HEIGHT, left=False) -> HandObservation:
    """position: hand centre in camera frame (m). R: hand rotation (camera frame).
    pinch_closure: 0 = open hand, 1 = thumb tip touching index tip. left: mirror-image hand."""
    pts = _CANON.copy()
    if left:
        pts[:, 0] *= -1
    pts[THUMB_TIP] = (1 - pinch_closure) * pts[THUMB_TIP] + pinch_closure * (pts[INDEX_TIP] + [0.008, 0, 0])
    pts = pts - pts.mean(0)                    # world landmarks are centred on the hand
    world = pts @ R.T
    cam = world + np.asarray(position, float)
    K = camera_matrix(w, h)
    uv = (cam @ K.T)[:, :2] / cam[:, 2:3]
    if noise_px:
        uv = uv + (rng or np.random.default_rng()).normal(0, noise_px, uv.shape)
    img = np.column_stack([uv[:, 0] / w, uv[:, 1] / h, world[:, 2] - world[0, 2]])
    return HandObservation(img, world, "Left" if left else "Right", 1.0, t, (w, h))
