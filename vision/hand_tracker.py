"""Webcam + MediaPipe HandLandmarker running in a background thread.

All hand sources (live tracker, replay, synthetic) share the same tiny interface:
    start() / stop() / latest() -> (HandObservation | None, annotated BGR frame, seq)
`seq` increments on every processed frame, so consumers can tell when something new arrived.
"""
import threading
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

import config

# Landmark indices (MediaPipe hand model)
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 13, 17
HAND_CONNECTIONS = [(c.start, c.end) for c in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS]


@dataclass
class HandObservation:
    image_landmarks: np.ndarray   # (21, 3): x, y normalised to [0, 1] in the (mirrored) image; z relative depth
    world_landmarks: np.ndarray   # (21, 3): metres, origin at hand centre, axes aligned with the camera
    handedness: str               # "Left" / "Right" as MediaPipe reports it for the (mirrored) image
    score: float
    timestamp: float              # time.perf_counter() when the frame was captured
    image_size: tuple[int, int]   # (width, height)


def draw_hand(frame: np.ndarray, obs: HandObservation | None) -> np.ndarray:
    if obs is None:
        return frame
    h, w = frame.shape[:2]
    pts = (obs.image_landmarks[:, :2] * [w, h]).astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 200, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(frame, tuple(p), 5 if i in (THUMB_TIP, INDEX_TIP) else 3, (0, 0, 255), -1, cv2.LINE_AA)
    return frame


class HandTracker:
    def __init__(self, camera_index=config.CAMERA_INDEX, width=config.CAMERA_WIDTH,
                 height=config.CAMERA_HEIGHT, mirror=config.MIRROR, model_path=config.HAND_MODEL):
        self.camera_index, self.width, self.height, self.mirror = camera_index, width, height, mirror
        # Pass the model as bytes: avoids MediaPipe path issues with spaces / non-ASCII on Windows.
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=open(model_path, "rb").read()),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=config.MIN_DETECTION_CONF,
            min_hand_presence_confidence=config.MIN_PRESENCE_CONF,
            min_tracking_confidence=config.MIN_TRACKING_CONF,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._cap = None
        self._lock = threading.Lock()
        self._latest = (None, np.zeros((height, width, 3), np.uint8), 0)
        self._thread = None
        self._running = False
        self.fps = 0.0
        self.error: str | None = None

    # ------------------------------------------------------------------ source interface
    def start(self):
        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)  # DSHOW: fast open on Windows
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always process the freshest frame
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open camera {self.camera_index}")
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="HandTracker", daemon=True)
        self._thread.start()
        return self

    def latest(self):
        with self._lock:
            return self._latest

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()
        self._landmarker.close()

    # ------------------------------------------------------------------ internals
    def _loop(self):
        seq, t0, last_ts_ms = 0, time.perf_counter(), -1
        fps_t, fps_n = time.perf_counter(), 0
        while self._running:
            ok, frame = self._cap.read()
            t_cap = time.perf_counter()
            if not ok:
                self.error = "camera read failed"
                time.sleep(0.05)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            last_ts_ms = max(last_ts_ms + 1, int((t_cap - t0) * 1000))  # VIDEO mode needs strictly increasing ms
            obs = self.process(frame, t_cap, last_ts_ms)
            draw_hand(frame, obs)
            seq += 1
            with self._lock:
                self._latest = (obs, frame, seq)
            fps_n += 1
            if t_cap - fps_t >= 1.0:
                self.fps, fps_t, fps_n = fps_n / (t_cap - fps_t), t_cap, 0

    def process(self, frame_bgr: np.ndarray, t_capture: float, ts_ms: int) -> HandObservation | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.hand_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        cat = res.handedness[0][0]
        return HandObservation(
            image_landmarks=np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]]),
            world_landmarks=np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]]),
            handedness=cat.category_name,
            score=float(cat.score),
            timestamp=t_capture,
            image_size=(w, h),
        )
