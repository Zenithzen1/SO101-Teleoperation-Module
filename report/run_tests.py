"""Re-run every verification test and save its console output for the test-records PDF.

    python report/run_tests.py      -> report/latex/test_out/T*.txt + tests.json
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "latex" / "test_out"
OUT.mkdir(parents=True, exist_ok=True)
NOISE = re.compile(r"^(INFO|WARNING|W0000|I0000|E0000)|absl|XNNPACK|LiteRT|TensorFlow Lite|Logging before InitGoogle")
PY = sys.executable

TESTS = [
    ("T1", "Phase 1: joint and Cartesian targets in the twin", ["scripts/01_drive_twin.py", "--headless", "--cartesian"],
     "18 joint poses within 0.02 rad, settled within 1 s; 5 IK points reached in the twin within 5 mm."),
    ("T2", "Self-test: synthetic hands through every stage", ["scripts/00_selftest.py"],
     "15 checks against known ground truth (features, depth-spike gate, mapping directions, full pipeline)."),
    ("T3", "Real-arm driver against a simulated servo bus", ["report/tests/fakebus_real_arm.py"],
     "Conversion, encoder wrap, signs, limits and safe torque enable, without hardware."),
    ("T4", "Synthetic demo hand log", ["scripts/03_record_hand.py", "--synthetic"],
     "Writes the 12 s replay log used by T5."),
    ("T5", "Teleop program on the replay (headless, auto-engage)",
     ["scripts/04_teleop.py", "--replay", "logs/synthetic_demo.npz", "--auto-engage", "--headless", "--no-window"],
     "The full 12 s log at 100 Hz, every hand frame used while engaged."),
    ("T6", "Live webcam tracker smoke test", ["scripts/02_test_tracker.py", "--no-window", "--seconds", "6"],
     "Camera and MediaPipe run without errors (a hand may or may not be in view)."),
]


def run(args):
    t0 = time.time()
    p = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, timeout=600,
                       encoding="utf-8", errors="replace")
    out = "\n".join(ln for ln in (p.stdout + "\n" + p.stderr).splitlines() if ln.strip() and not NOISE.search(ln))
    return p.returncode, out, time.time() - t0


def wrap(text, n=124):
    text = text.encode("ascii", "replace").decode()   # pdflatex listings can't print arbitrary unicode
    lines = []
    for ln in text.splitlines():
        while len(ln) > n:
            lines.append(ln[:n])
            ln = "    " + ln[n:]
        lines.append(ln)
    return "\n".join(lines)


def main():
    results = []
    for tid, name, args, purpose in TESTS:
        print(f"running {tid} {name} ...")
        rc, out, dt = run(args)
        (OUT / f"{tid}.txt").write_text(wrap(out), encoding="utf-8")
        passed = re.findall(r"(\d+)/(\d+) checks passed", out)
        results.append({"id": tid, "name": name, "cmd": "python " + " ".join(args), "purpose": purpose,
                        "rc": rc, "seconds": round(dt, 1), "checks": passed[-1] if passed else None})
        print(f"   rc={rc} {dt:.1f}s")
    (OUT / "tests.json").write_text(json.dumps({"run_at": time.strftime("%d %B %Y, %H:%M"), "tests": results}, indent=1))


if __name__ == "__main__":
    main()
