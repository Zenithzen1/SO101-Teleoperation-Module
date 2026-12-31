"""Replay a recorded hand log (from scripts/03_record_hand.py) with the same interface as HandTracker.

Lets you debug/tune the mapping and the full teleop pipeline without a camera, repeatably.
"""
import threading
import time

import cv2
import numpy as np

from .hand_tracker import HandObservation, draw_hand


def save_log(path, observations: list[HandObservation | None], timestamps: list[float], image_size,
             t0: float | None = None):
    """Write the replayable hand log. `t0`: the clock origin for `t` (default: the first timestamp)."""
    n = len(timestamps)
    valid = np.array([o is not None for o in observations])
    img = np.full((n, 21, 3), np.nan)
    wld = np.full((n, 21, 3), np.nan)
    for i, o in enumerate(observations):
        if o is not None:
            img[i], wld[i] = o.image_landmarks, o.world_landmarks
    t = np.asarray(timestamps, float)
    np.savez_compressed(path, t=t - (t[0] if t0 is None else t0), valid=valid, image_landmarks=img,
                        world_landmarks=wld, image_size=np.asarray(image_size))


class HandReplay:
    def __init__(self, path, loop: bool = True, speed: float = 1.0):
        d = np.load(path)
        self.t, self.valid = d["t"], d["valid"]
        self.img, self.wld = d["image_landmarks"], d["world_landmarks"]
        self.image_size = tuple(int(v) for v in d["image_size"])
        self.loop, self.speed = loop, speed
        self.fps = 0.0
        self.finished = False
        w, h = self.image_size
        self._latest = (None, np.zeros((h, w, 3), np.uint8), 0)
        self._lock = threading.Lock()
        self._running = False

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="HandReplay", daemon=True)
        self._thread.start()
        return self

    def latest(self):
        with self._lock:
            return self._latest

    def stop(self):
        self._running = False
        self._thread.join(timeout=2)

    def _loop(self):
        seq = 0
        w, h = self.image_size
        if len(self.t) > 1:
            self.fps = (len(self.t) - 1) / max(self.t[-1], 1e-6)
        while self._running:
            t_start = time.perf_counter()
            for i in range(len(self.t)):
                while self._running and time.perf_counter() - t_start < self.t[i] / self.speed:
                    time.sleep(0.001)
                if not self._running:
                    return
                obs = None
                if self.valid[i]:
                    obs = HandObservation(self.img[i], self.wld[i], "replay", 1.0, time.perf_counter(), (w, h))
                frame = np.full((h, w, 3), 40, np.uint8)
                cv2.putText(frame, f"REPLAY {i + 1}/{len(self.t)}", (10, h - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
                draw_hand(frame, obs)
                seq += 1
                with self._lock:
                    self._latest = (obs, frame, seq)
            if not self.loop:
                self.finished = True
                return
