"""Calibrate the real SO-101 against the twin, then check it with a live mirror.

    python scripts/05_calibrate_real.py --port COM3            # full calibration
    python scripts/05_calibrate_real.py --port COM3 --mirror   # twin mirrors the real arm (torque off)
    python scripts/05_calibrate_real.py --flip wrist_roll      # flip a joint's direction in the saved file

Calibration steps (torque is OFF throughout, move the arm by hand):
  1. The viewer shows the twin at q = 0. Pose the real arm the same way, gripper closed. Enter.
  2. Move every joint slowly through its full range. Enter.
  3. Live mirror: the twin follows the real arm. If a joint moves the opposite way,
     rerun with --flip <joint_name>.
Writes real_arm_calibration.json. Find the COM port in Device Manager -> Ports.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from arm.real_arm import FeetechBus, TICKS, load_calibration, wrap_ticks  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402


def show_pose(sim: SimArm, q):
    sim.data.qpos[sim._qadr] = q
    sim.data.ctrl[sim._act_ids] = q
    mujoco.mj_forward(sim.model, sim.data)
    if sim.viewer is not None:
        sim.viewer.sync()


def calibrate(args, sim: SimArm):
    bus = FeetechBus(args.port, config.REAL_MOTOR_IDS)
    alive = bus.ping_all()
    print("servo ping:", {config.JOINT_NAMES[k]: ("ok" if v else "NO RESPONSE") for k, v in enumerate(alive.values())})
    if not all(alive.values()):
        sys.exit("not all servos respond - check power supply, cable, IDs (1..6) and baudrate")
    bus.set_torque(False)

    show_pose(sim, np.zeros(6))
    input("\n[1/2] Pose the real arm like the twin in the viewer (q = 0), gripper CLOSED. Then press Enter...")
    zero = bus.read_positions()
    if zero is None:
        sys.exit("read failed")
    print("zero ticks:", dict(zip(config.JOINT_NAMES, zero.tolist())))

    lo = np.zeros(6, int)
    hi = np.zeros(6, int)
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            t = bus.read_positions()
            if t is not None:
                d = wrap_ticks(t - zero)
                np.minimum(lo, d, out=lo)
                np.maximum(hi, d, out=hi)
            time.sleep(0.01)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    input("[2/2] Move EVERY joint slowly through its full range (incl. gripper). Then press Enter...")
    stop.set()
    th.join()

    model_lo, model_hi = sim.lower + config.JOINT_LIMIT_MARGIN, sim.upper - config.JOINT_LIMIT_MARGIN
    cal = {"port": args.port, "model_lower": model_lo.tolist(), "model_upper": model_hi.tolist(), "joints": {}}
    for k, name in enumerate(config.JOINT_NAMES):
        span_deg = (hi[k] - lo[k]) * 360 / TICKS
        print(f"  {name:14s} range {lo[k] * 360 / TICKS:+7.1f} .. {hi[k] * 360 / TICKS:+7.1f} deg (span {span_deg:5.1f})")
        if span_deg < 20:
            print(f"    warning: {name} barely moved - was it moved through its range?")
        if hi[k] - lo[k] > TICKS - 100:
            print(f"    warning: {name} range wraps around the encoder; re-seat the horn or use LeRobot's calibration")
        cal["joints"][name] = {"id": config.REAL_MOTOR_IDS[k], "zero_ticks": int(zero[k]), "sign": 1,
                               "min_offset": int(lo[k]), "max_offset": int(hi[k])}
    if config.REAL_CALIB_FILE.exists():  # keep previously verified sign flips
        old = load_calibration()
        for name in config.JOINT_NAMES:
            cal["joints"][name]["sign"] = old["joints"].get(name, {}).get("sign", 1)
    config.REAL_CALIB_FILE.write_text(json.dumps(cal, indent=2))
    print(f"\nsaved -> {config.REAL_CALIB_FILE}")
    bus.close()


def mirror(args, sim: SimArm):
    """Torque off; twin shows what the real arm is doing. The real->sim direction of the twin."""
    from arm.real_arm import RealArm
    real = RealArm(port=args.port, enable_torque=False)
    print("\nMirror: move the real arm by hand - the twin should move the SAME way.")
    print("Wrong direction on a joint? Close the viewer and run with --flip <joint>.\n")
    last = 0.0
    try:
        while sim.is_running:
            q = real.get_positions()
            show_pose(sim, q)
            if time.perf_counter() - last > 0.5:
                last = time.perf_counter()
                print("  ".join(f"{n[:8]}={np.degrees(v):+6.1f}" for n, v in zip(config.JOINT_NAMES, q)))
            time.sleep(1 / 60)
    finally:
        real.bus.close()  # torque already off


def flip(names):
    cal = load_calibration()
    for n in names:
        cal["joints"][n]["sign"] *= -1
        print(f"{n}: sign -> {cal['joints'][n]['sign']}")
    config.REAL_CALIB_FILE.write_text(json.dumps(cal, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=config.REAL_PORT)
    ap.add_argument("--mirror", action="store_true", help="only run the live mirror check")
    ap.add_argument("--flip", nargs="+", choices=config.JOINT_NAMES, help="flip joint direction(s) and exit")
    args = ap.parse_args()

    if args.flip:
        flip(args.flip)
        return
    sim = SimArm(render=True)
    try:
        if not args.mirror:
            calibrate(args, sim)
        mirror(args, sim)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
