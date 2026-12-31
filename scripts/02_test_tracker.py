"""Hand tracking on its own: webcam + landmarks + the features the mapping uses.

    python scripts/02_test_tracker.py                 # window with live overlay
    python scripts/02_test_tracker.py --no-window --seconds 5   # print stats only

Keys (in the camera window):  c = set reference pose for pitch/roll/displacement   q / Esc = quit

What to check: values are steady when your hand is still and change smoothly when it moves;
pinch reads < ~0.25 when thumb and index touch and > ~0.9 with the hand open (else tune
PINCH_CLOSED / PINCH_OPEN in config.py).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from mapping.features import FeatureExtractor, relative_angles  # noqa: E402
from vision.hand_tracker import HandTracker  # noqa: E402


def put(frame, lines, color=(255, 255, 255)):
    for i, s in enumerate(lines):
        y = 22 + 20 * i
        cv2.putText(frame, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until q)")
    args = ap.parse_args()

    tracker = HandTracker(camera_index=args.camera).start()
    fx = FeatureExtractor()
    ref = None
    last_seq, t0, n_frames, n_hand = -1, time.perf_counter(), 0, 0
    last_print = 0.0
    try:
        while True:
            obs, frame, seq = tracker.latest()
            if seq != last_seq:
                last_seq = seq
                n_frames += 1
                lines = [f"FPS {tracker.fps:4.1f}"]
                if obs is not None:
                    n_hand += 1
                    f = fx(obs)
                    if ref is None:
                        ref = f
                    pitch, roll, yaw = relative_angles(ref.rotation, f.rotation)
                    d = 100 * (f.position - ref.position)
                    lines += [
                        f"{obs.handedness} hand  score {obs.score:.2f}",
                        f"pos  x {100 * f.position[0]:+6.1f}  y {100 * f.position[1]:+6.1f}  "
                        f"z {100 * f.position[2]:5.1f} cm {'' if f.depth_ok else '(fallback depth)'}",
                        f"since ref  dx {d[0]:+5.1f}  dy {d[1]:+5.1f}  dz {d[2]:+5.1f} cm",
                        f"pitch {np.degrees(pitch):+5.0f}  roll {np.degrees(roll):+5.0f}  "
                        f"yaw {np.degrees(yaw):+5.0f} deg",
                        f"pinch {f.pinch:4.2f}  ({'CLOSED' if f.pinch < config.PINCH_CLOSED else 'open' if f.pinch > config.PINCH_OPEN else 'between'})",
                        "c = set reference   q = quit",
                    ]
                    if args.no_window and time.perf_counter() - last_print > 0.5:
                        last_print = time.perf_counter()
                        print(" | ".join(lines[1:6]))
                else:
                    lines.append("no hand")
                if not args.no_window:
                    put(frame, lines, (255, 255, 255) if obs is not None else (80, 80, 255))
                    cv2.imshow("hand tracker", frame)
            if not args.no_window:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c") and obs is not None:
                    ref = fx(obs)
            else:
                time.sleep(0.005)
            if tracker.error:
                print("tracker error:", tracker.error)
            if args.seconds and time.perf_counter() - t0 > args.seconds:
                break
    finally:
        tracker.stop()
        cv2.destroyAllWindows()
    dt = time.perf_counter() - t0
    print(f"\nprocessed {n_frames} frames in {dt:.1f} s ({n_frames / dt:.1f} fps), hand detected in {n_hand}")


if __name__ == "__main__":
    main()
