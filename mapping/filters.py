"""Signal conditioning: One-Euro filter (jitter vs lag) and a per-joint rate limiter (safety)."""
import numpy as np


class OneEuroFilter:
    """Vectorised One-Euro filter (Casiez et al., CHI 2012).

    Adaptive low-pass: heavy smoothing when the signal is still (kills jitter), light smoothing
    when it moves fast (low lag). Tune min_cutoff first (jitter), then beta (lag).
    """

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = np.asarray(min_cutoff, float)
        self.beta = np.asarray(beta, float)
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t: float):
        x = np.asarray(x, float)
        if self._x is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self._t, 1e-4)
        dx = (x - self._x) / dt
        self._dx = self._dx + self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        self._x = self._x + self._alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x.copy()


def rate_limit(target, current, max_speed, dt):
    """Move `current` toward `target` with no joint exceeding max_speed.

    All joints are slowed by the same factor (synchronised), so the arm moves along the straight
    joint-space line to the target instead of each joint finishing at a different time - this
    keeps the gripper path much closer to the intended one during large moves.
    """
    step = np.asarray(target, float) - current
    limit = np.asarray(max_speed, float) * dt
    scale = min(1.0, float(np.min(limit / np.maximum(np.abs(step), 1e-12))))
    return current + scale * step
