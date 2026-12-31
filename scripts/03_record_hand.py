"""Record hand landmark logs to .npz for offline tuning / repeatable tests.

    python scripts/03_record_hand.py                  # r = start/stop recording, q = quit
    python scripts/03_record_hand.py --seconds 10     # record 10 s immediately, then exit

Logs go to logs/hand_YYYYmmdd_HHMMSS.npz. Replay them with
    python scripts/04_teleop.py --replay logs/hand_....npz
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from vision.hand_tracker import HandTracker  # noqa: E402
from vision.replay import save_log  # noqa: E402


def write_synthetic(out: Path, fps=30.0, seconds=12.0):
    """1 s still, 6 s circle (8 cm), 1 s still, 2 pinch-close/open cycles, 1 s still."""
    import numpy as np
    from vision.synthetic import make_observation, rot
    rng = np.random.default_rng(0)
    base = np.array([0.0, 0.0, 0.5])
    obs, ts = [], []
    for i in range(int(seconds * fps)):
        t = i / fps
        a = 2 * np.pi * np.clip((t - 1) / 6, 0, 1)
        pos = base + 0.08 * np.array([np.sin(a), -(1 - np.cos(a)), 0])
        pinch = 0.5 * (1 - np.cos(2 * np.pi * (t - 8) / 1.5)) if 8 <= t < 11 else 0.0
        R = rot("x", 0.3 * np.sin(a))                    # a little wrist pitch along the way
        obs.append(make_observation(pos, R, pinch_closure=pinch, noise_px=0.8, rng=rng, t=t))
        ts.append(t)
    out.parent.mkdir(exist_ok=True)
    save_log(out, obs, ts, (config.CAMERA_WIDTH, config.CAMERA_HEIGHT))
    print(f"wrote synthetic demo log ({len(ts)} frames, {seconds:.0f} s) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--seconds", type=float, default=0, help="record this long right away, then exit")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true",
                    help="no camera: write a synthetic demo log (hand circles, then pinches)")
    args = ap.parse_args()

    if args.synthetic:
        write_synthetic(args.out or config.LOG_DIR / "synthetic_demo.npz")
        return

    tracker = HandTracker(camera_index=args.camera).start()
    recording = bool(args.seconds)
    obs_log, t_log, t_rec = [], [], time.perf_counter()
    last_seq = -1

    def finish():
        if not t_log:
            return
        config.LOG_DIR.mkdir(exist_ok=True)
        out = args.out or config.LOG_DIR / time.strftime("hand_%Y%m%d_%H%M%S.npz")
        save_log(out, obs_log, t_log, (tracker.width, tracker.height))
        n_hand = sum(o is not None for o in obs_log)
        print(f"saved {len(t_log)} frames ({n_hand} with a hand, {t_log[-1] - t_log[0]:.1f} s) -> {out}")
        obs_log.clear()
        t_log.clear()

    try:
        while True:
            obs, frame, seq = tracker.latest()
            if seq != last_seq:
                last_seq = seq
                if recording:
                    obs_log.append(obs)
                    t_log.append(obs.timestamp if obs is not None else time.perf_counter())
                label = f"REC {time.perf_counter() - t_rec:5.1f}s  ({len(t_log)} frames)" if recording else "r = record   q = quit"
                cv2.putText(frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255) if recording else (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("record hand", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                if recording:
                    finish()
                recording, t_rec = not recording, time.perf_counter()
            if args.seconds and time.perf_counter() - t_rec > args.seconds:
                break
    finally:
        if recording:
            finish()
        tracker.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
