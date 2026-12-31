"""Drive the MuJoCo twin from Python and check it reaches the commanded targets.

Usage (from the repository root, in the armteleop env):
    python scripts/01_drive_twin.py                 # joint-target test with viewer
    python scripts/01_drive_twin.py --headless      # same, no window, faster than real time
    python scripts/01_drive_twin.py --cartesian     # also test IK: move the gripper to 3D points
    python scripts/01_drive_twin.py --interactive   # use the viewer's Control sliders yourself

Pass criterion per pose: every joint within --tol rad of its target, and settled within --settle-max s.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402

H = config.HOME_POSE


def test_poses(arm: SimArm) -> list[tuple[str, np.ndarray]]:
    """Home, each joint pushed toward both limits (others at home), and a few mixed poses.

    Poses that would put the arm into the floor or itself can't be reached by a real arm either,
    so for the per-joint sweep we back off toward home until the pose is collision-free.
    """
    poses = [("home", H.copy())]
    for j, name in enumerate(config.JOINT_NAMES):
        for tag in ("+", "-"):
            limit = arm.upper[j] if tag == "+" else arm.lower[j]
            for frac in (0.8, 0.6, 0.4, 0.2):
                q = H.copy()
                q[j] = H[j] + frac * (limit - H[j])
                if not arm.contacts_at(q):
                    break
            poses.append((f"{name} {tag}{'' if frac == 0.8 else f' ({frac:.0%})'}", q))
    poses += [
        ("zero (stretched)", np.zeros(6)),
        ("reach left low", np.array([0.9, 0.0, 0.5, 0.9, 0.0, 0.8])),
        ("reach right high", np.array([-0.9, -1.2, 0.4, -0.3, 1.0, 0.2])),
        ("tucked", np.array([0.0, -1.5, 1.5, 0.6, 0.0, 0.0])),
        ("home", H.copy()),
    ]
    for name, q in poses:
        if c := arm.contacts_at(q):
            print(f"warning: test pose '{name}' is in collision: {c}")
    return poses


def run(arm: SimArm, seconds: float, realtime: bool, on_tick=None):
    """Advance the sim for `seconds`, yielding (t, q) every 2 ms of sim time."""
    t_start, sim_t = time.perf_counter(), 0.0
    while sim_t < seconds and arm.is_running:
        if realtime:
            arm.update()
            sim_t = time.perf_counter() - t_start
            time.sleep(0.001)
        else:
            arm.step(1)
            sim_t += arm.dt
        if on_tick:
            on_tick()
        yield sim_t, arm.get_positions()


def settle_stats(trace: list[tuple[float, np.ndarray]], target: np.ndarray, tol: float):
    ts = np.array([t for t, _ in trace])
    err = np.abs(np.array([q for _, q in trace]) - target)          # (T, 6)
    ok = (err < tol).all(1)
    # settle time = first instant after which we stay within tolerance until the end
    bad = np.flatnonzero(~ok)
    if len(bad) == 0:
        t_settle = 0.0
    elif bad[-1] == len(ok) - 1:
        t_settle = float("inf")
    else:
        t_settle = ts[bad[-1] + 1]
    return err[-1], t_settle


def joint_test(arm: SimArm, args) -> bool:
    print(f"\n=== Joint-target test (tol {args.tol} rad, settle <= {args.settle_max} s) ===")
    hdr = "".join(f"{n[:11]:>12}" for n in config.JOINT_NAMES)
    print(f"{'pose':<20}{hdr}{'settle[s]':>11}  result")
    all_ok = True
    for name, q in test_poses(arm):
        arm.set_targets(q)
        target = arm.get_targets()  # after clipping to limits
        trace = list(run(arm, args.hold, realtime=not args.headless))
        if not arm.is_running:
            print("viewer closed - stopping")
            return False
        final_err, t_settle = settle_stats(trace, target, args.tol)
        ok = final_err.max() < args.tol and t_settle <= args.settle_max
        all_ok &= ok
        errs = "".join(f"{e:12.4f}" for e in final_err)
        print(f"{name:<20}{errs}{t_settle:11.2f}  {'PASS' if ok else 'FAIL'}")
    return all_ok


def cartesian_test(arm: SimArm, args) -> bool:
    print("\n=== Cartesian test: IK -> joint targets -> did the gripper get there? ===")
    ik = IKSolver()
    pts = [
        ("front", [0.28, 0.00, 0.12], 0.0),
        ("left", [0.22, 0.18, 0.10], 0.0),
        ("right", [0.22, -0.18, 0.10], 0.0),
        ("high", [0.20, 0.00, 0.30], 0.0),
        ("low far", [0.35, 0.00, 0.04], -0.5),
    ]
    _, home_pitch = ik.fk(arm.get_targets())
    print(f"{'point':<10}{'target [m]':>26}{'reached [m]':>26}{'err[mm]':>9}  result")
    all_ok = True
    q = arm.get_targets()
    for name, p, dpitch in pts:
        q, info = ik.solve(q, np.array(p), home_pitch + dpitch)
        arm.set_targets(q)
        for _ in run(arm, args.hold, realtime=not args.headless,
                     on_tick=lambda: arm.show_target_marker(p)):
            pass
        reached = arm.ee_position()
        err_mm = 1000 * np.linalg.norm(reached - p)
        ok = err_mm < args.cart_tol_mm
        all_ok &= ok
        print(f"{name:<10}{np.array2string(np.array(p), precision=3):>26}"
              f"{np.array2string(reached, precision=3):>26}{err_mm:9.1f}  {'PASS' if ok else 'FAIL'}"
              f"   (IK residual {1000 * info['pos_err']:.1f} mm, {info['iters']} it)")
    arm.show_target_marker(None)
    return all_ok


def interactive(arm: SimArm):
    print("\nInteractive: open the 'Control' panel on the right of the viewer and drag the sliders.")
    print("Measured vs target is printed twice a second. Close the viewer to quit.\n")
    last = 0.0
    while arm.is_running:
        arm.update()
        if time.perf_counter() - last > 0.5:
            last = time.perf_counter()
            q, t = arm.get_positions(), arm.get_targets()
            print("  ".join(f"{n[:6]}={qq:+.3f}({tt:+.3f})" for n, qq, tt in zip(config.JOINT_NAMES, q, t)))
        time.sleep(0.002)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="no viewer; simulate as fast as possible")
    ap.add_argument("--interactive", action="store_true", help="drive joints with viewer sliders")
    ap.add_argument("--cartesian", action="store_true", help="also run the IK / Cartesian test")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold each pose")
    ap.add_argument("--tol", type=float, default=0.02, help="joint tolerance (rad)")
    ap.add_argument("--settle-max", type=float, default=1.0, help="max settle time (s)")
    ap.add_argument("--cart-tol-mm", type=float, default=5.0, help="Cartesian tolerance (mm)")
    args = ap.parse_args()

    arm = SimArm(render=not args.headless)
    try:
        if args.interactive:
            interactive(arm)
            return
        ok = joint_test(arm, args)
        if args.cartesian:
            ok &= cartesian_test(arm, args)
        print("\nOVERALL:", "PASS" if ok else "FAIL")
        if not args.headless:
            print("Close the viewer window to exit.")
            while arm.is_running:
                arm.update()
                time.sleep(0.005)
    finally:
        arm.close()


if __name__ == "__main__":
    main()
