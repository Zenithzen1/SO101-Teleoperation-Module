"""Demo scenes: objects on the floor in front of the twin that you can grab and move.

    python scripts/06_scene_demo.py --list                    # what scenes exist
    python scripts/06_scene_demo.py --scene sort              # watch the autopilot solve it (viewer)
    python scripts/06_scene_demo.py --scene sort --free       # just open it; drag joints with the
                                                              # viewer's Control sliders yourself
    python scripts/06_scene_demo.py --all --headless          # check every scene, fast, no window

To grab things with YOUR hand use the teleop script with the same scene names:
    python scripts/04_teleop.py --scene blocks
    (pinch = close gripper, 'r' in the camera window = put the objects back)

In the viewer: double-click an object to select it, Ctrl + right-drag to shove it around.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from arm.autopilot import Autopilot  # noqa: E402
from arm.scenes import SCENES, get_scene  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402


def run_scene(name: str, headless: bool, free: bool, repeat: bool) -> bool:
    sim = SimArm(render=not headless, scene=name, start_pose=config.SCENE_HOME_POSE if free else config.HOME_POSE)
    print(f"\n=== {name}: {sim.scene.description}")
    try:
        if free:
            print("free mode: use the viewer's Control panel sliders; close the viewer to quit")
            while sim.is_running:
                sim.update()
                time.sleep(0.002)
            return True

        def tick(q, dt):
            sim.set_targets(q)
            if headless:
                sim.step(max(1, round(dt / sim.dt)))
            else:
                t_end = time.perf_counter() + dt
                while time.perf_counter() < t_end:
                    sim.update()
                    time.sleep(0.001)
            return sim.is_running

        # let the objects settle on the floor
        tick(sim.get_targets(), 0.5)
        print("start:", sim.scene_status())
        while True:
            ok = Autopilot(sim).run(sim.scene.plan, tick)
            status = sim.scene_status()
            print("end:  ", status)
            if not (repeat and ok and not headless):
                break
            tick(sim.get_targets(), 2.0)
            sim.reset_objects()
            tick(sim.get_targets(), 0.5)
        if not headless and ok:
            print("done - close the viewer to quit")
            while sim.is_running:
                sim.update()
                time.sleep(0.002)
        return ok and _solved(status)
    finally:
        sim.close()


def _solved(status: str) -> bool:
    """Every scene's status line contains 'k/n'; solved when k == n (blocks: a 3-cube tower)."""
    import re
    k, n = map(int, re.search(r"(\d+)/(\d+)", status).groups())
    return k >= 3 if status.startswith("tallest") else k == n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=list(SCENES), default="blocks")
    ap.add_argument("--all", action="store_true", help="run every scene in turn")
    ap.add_argument("--list", action="store_true", help="list scenes and exit")
    ap.add_argument("--free", action="store_true", help="no autopilot: open the scene and drive it yourself")
    ap.add_argument("--headless", action="store_true", help="no viewer, faster than real time")
    ap.add_argument("--repeat", action="store_true", help="with the viewer: reset and solve again, forever")
    args = ap.parse_args()

    if args.list:
        for n in SCENES:
            s = get_scene(n)
            print(f"{n:8s} {s.description}   ({len(s.objects)} objects)")
        return
    names = list(SCENES) if args.all else [args.scene]
    results = {n: run_scene(n, args.headless, args.free, args.repeat) for n in names}
    if not args.free:
        print("\n" + "  ".join(f"{n}: {'SOLVED' if ok else 'not solved'}" for n, ok in results.items()))
        sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
