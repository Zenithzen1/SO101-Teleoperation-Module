"""Recorder for teleoperation sessions: the arm data and the replayable hand data.

Added because `--log` could only record a whole run into `logs/`. Now recording is a run-time
choice: `v` starts/stops it, `o` picks the folder (native folder dialog, or a path typed in the
console), and `--record [DIR]` records from the start.

Two files per recording, same timestamp, same time origin:

    teleop_<stamp>.npz   control loop: q_goal / q_cmd / q_meas, engaged, IK target, hand
                         position / pinch / depth flag, retargeted signal, mapping mode per tick
    hand_<stamp>.npz     raw MediaPipe landmarks per camera frame -> replayable as-is with
                         `python scripts/04_teleop.py --replay hand_<stamp>.npz`

`t` in both files is seconds since the moment recording started, so tick i and hand frame j
line up directly. No camera or MuJoCo imports here, so the recorder can be tested on its own.
"""
import time
from pathlib import Path

import numpy as np

import config

# One entry per control tick, all float arrays except `mode` (strings).
_TICK_KEYS = ("q_goal", "q_cmd", "q_meas", "engaged", "ee_target", "hand_pos", "hand_pinch",
              "hand_depth_ok", "signal", "mode")


def _unique(path: Path) -> Path:
    """`path`, or `path` with -2, -3, ... before the suffix if it already exists (same-second runs)."""
    if not path.exists():
        return path
    k = 2
    while (alt := path.with_name(f"{path.stem}-{k}{path.suffix}")).exists():
        k += 1
    return alt


def choose_dir(initial=None) -> Path | None:
    """Ask where recordings should go. Native folder dialog if tkinter works, else a typed path.

    Returns the chosen folder, or None if the user cancelled.
    """
    initial = Path(initial or config.RECORD_DIR).expanduser()
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:                                    # no tkinter in this Python build
        tk = None
    if tk is not None:
        try:
            root = tk.Tk()
            try:
                root.withdraw()
                root.attributes("-topmost", True)
                chosen = filedialog.askdirectory(title="Where should the recordings go?",
                                                 initialdir=str(initial if initial.is_dir() else config.ROOT))
            finally:
                root.destroy()
            return Path(chosen).expanduser() if chosen else None
        except Exception as exc:                          # no display / broken install
            print(f"folder dialog unavailable ({exc}); type a path instead")
    try:
        typed = input(f"Recording folder [{initial}]: ").strip().strip('"')
    except (EOFError, OSError):
        return None
    return Path(typed).expanduser() if typed else initial


class SessionRecorder:
    """Collects control ticks and hand frames while `active`, writes them on `stop()`."""

    def __init__(self, out_dir=None, meta: dict | None = None, joint_names=config.JOINT_NAMES):
        self.out_dir = Path(out_dir).expanduser() if out_dir else Path(config.RECORD_DIR)
        self.joint_names = tuple(joint_names)
        self.meta = dict(meta or {})                      # extra scalars stored in the teleop file
        self.saved: list[Path] = []                       # every file written, for reporting
        self.start_time: float | None = None              # perf_counter at start; None = not recording
        self.stamp = None
        self._clear()

    # ---------------------------------------------------------------- state
    def _clear(self):
        self._t: list[float] = []
        self._robot = {k: [] for k in _TICK_KEYS}
        self._q_all: list = []
        self._hand: list = []
        self._hand_t: list[float] = []
        self._image_size = None

    @property
    def active(self) -> bool:
        return self.start_time is not None

    @property
    def duration(self) -> float:
        """Seconds since recording started (0 when idle)."""
        return 0.0 if not self.active else time.perf_counter() - self.start_time

    @property
    def n_ticks(self) -> int:
        return len(self._t)

    @property
    def n_frames(self) -> int:
        return len(self._hand_t)

    @property
    def out_name(self) -> str:
        """Folder name alone, for the HUD (the full path goes to the console)."""
        return self.out_dir.name or str(self.out_dir)

    def set_dir(self, out_dir):
        self.out_dir = Path(out_dir).expanduser()

    # ---------------------------------------------------------------- recording
    def start(self, out_dir=None, now=None) -> Path:
        """Begin a new recording; `now` is a perf_counter value (defaults to the current time)."""
        if out_dir is not None:
            self.set_dir(out_dir)
        self._clear()
        self.start_time = time.perf_counter() if now is None else float(now)
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        return self.out_dir

    def add_tick(self, now, q_goal, q_cmd, q_meas, engaged, *, ee_target=None, hand_pos=None,
                 hand_pinch=np.nan, hand_depth_ok=False, signal=None, mode="ik", q_all=None):
        """One control-loop sample. Missing values are stored as NaN; no-op while idle."""
        if not self.active:
            return
        self._t.append(float(now) - self.start_time)
        nan3, nan6 = np.full(3, np.nan), np.full(6, np.nan)
        self._robot["q_goal"].append(np.asarray(q_goal, float).copy())
        self._robot["q_cmd"].append(np.asarray(q_cmd, float).copy())
        self._robot["q_meas"].append(np.asarray(q_meas, float).copy())
        self._robot["engaged"].append(bool(engaged))
        self._robot["ee_target"].append(nan3 if ee_target is None else np.asarray(ee_target, float).copy())
        self._robot["hand_pos"].append(nan3 if hand_pos is None else np.asarray(hand_pos, float).copy())
        self._robot["hand_pinch"].append(float(np.nan if hand_pinch is None else hand_pinch))
        self._robot["hand_depth_ok"].append(bool(hand_depth_ok))
        self._robot["signal"].append(nan6 if signal is None else np.asarray(signal, float).copy())
        self._robot["mode"].append(str(mode))
        if q_all is not None:
            self._q_all.append(np.array(q_all, float))

    def add_hand(self, obs, now):
        """One camera frame (HandObservation or None for 'no hand in this frame')."""
        if not self.active:
            return
        self._hand.append(obs)
        self._hand_t.append(float(obs.timestamp if obs is not None else now))
        if obs is not None:
            self._image_size = tuple(obs.image_size)

    def stop(self, now=None) -> list[Path]:
        """Write the files and clear the buffers. Returns the paths actually written.

        `now` is a perf_counter value (defaults to the current time), as in `start()`.
        """
        if not self.active:
            return []
        duration = (time.perf_counter() if now is None else float(now)) - self.start_time
        files: list[Path] = []
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self._t:
            path = _unique(self.out_dir / f"teleop_{self.stamp}.npz")
            # meta first, then the reserved keys: a meta key can never silently replace the data
            payload = {k: np.asarray(v) for k, v in self.meta.items()}
            payload.update(
                t=np.asarray(self._t, float),
                joint_names=np.array(self.joint_names),
                created=np.array(time.strftime("%Y-%m-%d %H:%M:%S")),
                duration=np.array(duration),
                **{k: np.array(v) for k, v in self._robot.items()},
            )
            if self._q_all:
                payload["q_all"] = np.array(self._q_all)
            np.savez_compressed(path, **payload)
            files.append(path)
        if self._hand_t:
            from vision.replay import save_log           # imported here: needs mediapipe
            path = _unique(self.out_dir / f"hand_{self.stamp}.npz")
            size = self._image_size or (config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
            # t0 = recording start, so the hand file uses the same clock as the teleop file
            save_log(path, self._hand, self._hand_t, size, t0=self.start_time)
            files.append(path)
        self.saved.extend(files)
        self.start_time, self.stamp = None, None
        self._clear()
        return files
