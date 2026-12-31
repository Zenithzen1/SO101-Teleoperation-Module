"""The Arm interface. Teleop code only ever talks to this, so sim and real are interchangeable."""
from abc import ABC, abstractmethod

import numpy as np

import config


class Arm(ABC):
    joint_names = config.JOINT_NAMES

    def __init__(self, lower: np.ndarray, upper: np.ndarray):
        # Command limits = model joint limits shrunk by a small safety margin.
        self.lower = np.asarray(lower, float) + config.JOINT_LIMIT_MARGIN
        self.upper = np.asarray(upper, float) - config.JOINT_LIMIT_MARGIN

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, float), self.lower, self.upper)

    @abstractmethod
    def set_targets(self, q: np.ndarray) -> None:
        """Command joint position targets (rad), order = config.JOINT_NAMES. Clipped to limits."""

    @abstractmethod
    def get_targets(self) -> np.ndarray:
        """Last commanded targets (rad)."""

    @abstractmethod
    def get_positions(self) -> np.ndarray:
        """Measured joint positions (rad)."""

    def update(self) -> None:
        """Called every control tick. Sim: advance physics to wall-clock time + sync viewer."""

    @property
    def is_running(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MultiArm(Arm):
    """Send the same commands to several arms. Measurements come from `primary`.

    Typical use: primary = real arm, mirror = MuJoCo twin, for side-by-side sim2real comparison.
    """

    def __init__(self, primary: Arm, mirrors: list[Arm]):
        self.primary, self.mirrors = primary, list(mirrors)
        self.arms = [primary, *self.mirrors]
        super().__init__(np.max([a.lower for a in self.arms], 0) - config.JOINT_LIMIT_MARGIN,
                         np.min([a.upper for a in self.arms], 0) + config.JOINT_LIMIT_MARGIN)

    def set_targets(self, q):
        q = self.clip(q)
        for a in self.arms:
            a.set_targets(q)

    def get_targets(self):
        return self.primary.get_targets()

    def get_positions(self):
        return self.primary.get_positions()

    def get_all_positions(self) -> list[np.ndarray]:
        return [a.get_positions() for a in self.arms]

    def update(self):
        for a in self.arms:
            a.update()

    @property
    def is_running(self):
        return all(a.is_running for a in self.arms)

    def close(self):
        for a in self.arms:
            a.close()
