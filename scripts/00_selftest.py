"""Self-test without a camera: synthetic hands with known ground truth through every stage.

    python scripts/00_selftest.py

1. features   : PnP depth/position, pinch ratio, pitch/roll recovery (right and left hands)
2. retargeting: hand moves right/up/toward camera -> arm moves the expected way (both modes)
3. pipeline   : a synthetic hand trajectory -> filter -> IK -> rate limiter -> MuJoCo twin;
                checks the twin's gripper actually follows the commanded path.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.features import FeatureExtractor, relative_angles  # noqa: E402
from mapping.filters import rate_limit  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402
from mapping.retarget import IKRetargeter, JointRetargeter  # noqa: E402
from vision.synthetic import make_observation, rot  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def test_features():
    print("\n1. Feature extraction")
    rng = np.random.default_rng(0)
    fx = FeatureExtractor()
    errs = []
    for pos in ([0, 0, 0.5], [0.12, -0.05, 0.45], [-0.1, 0.08, 0.6], [0.05, 0.05, 0.35]):
        for R in (np.eye(3), rot("x", 0.4), rot("y", -0.5) @ rot("z", 0.3)):
            f = FeatureExtractor()(make_observation(pos, R, noise_px=1.0, rng=rng))  # independent frames
            errs.append(np.linalg.norm(f.position - pos))
    check("PnP position error < 15 mm with 1 px landmark noise",
          max(errs) < 0.015, f"mean {1000 * np.mean(errs):.1f} mm, max {1000 * max(errs):.1f} mm")

    p_open = fx(make_observation([0, 0, 0.5])).pinch
    p_closed = fx(make_observation([0, 0, 0.5], pinch_closure=1.0)).pinch
    check("pinch: open > PINCH_OPEN and closed < PINCH_CLOSED",
          p_open > config.PINCH_OPEN and p_closed < config.PINCH_CLOSED, f"open {p_open:.2f}, closed {p_closed:.2f}")

    for left in (False, True):
        R0 = fx(make_observation([0, 0, 0.5], left=left)).rotation
        Rp = fx(make_observation([0, 0, 0.5], rot("x", 0.3), left=left)).rotation
        Rr = fx(make_observation([0, 0, 0.5], rot("y", 0.4), left=left)).rotation  # twist about finger axis
        pitch = relative_angles(R0, Rp)[0]
        roll = relative_angles(R0, Rr)[1]
        hand = "left " if left else "right"
        # fingers point along -y, so a +0.4 rotation about camera y is a -0.4 roll about the finger axis
        check(f"{hand} hand: pitch 0.30 and roll -0.40 recovered",
              abs(pitch - 0.3) < 0.02 and abs(roll + 0.4) < 0.02, f"pitch {pitch:+.3f}, roll {roll:+.3f}")


def test_retargeting(ik):
    print("\n2. Retargeting directions (engage at hand (0,0,0.5) m, arm at HOME)")
    base = np.array([0, 0, 0.5])
    moves = {"right": [0.1, 0, 0], "up": [0, -0.1, 0], "toward camera": [0, 0, -0.1]}

    def run(rt, delta, pinch=0.0):
        rt.engage(FeatureExtractor()(make_observation(base)), config.HOME_POSE)
        fx = FeatureExtractor()
        q = None
        for k in range(60):  # 2 s at 30 fps so the filter settles
            q = rt(fx(make_observation(base + delta, pinch_closure=pinch, t=k / 30)))
        return q

    jr = JointRetargeter()
    dq = {k: run(jr, np.array(v)) - config.HOME_POSE for k, v in moves.items()}
    check("joint mode: hand right -> shoulder_pan negative (arm to +y)", dq["right"][0] < -0.3, f"d_pan {dq['right'][0]:+.2f}")
    check("joint mode: hand up -> shoulder_lift negative (arm up)", dq["up"][1] < -0.3, f"d_lift {dq['up'][1]:+.2f}")
    check("joint mode: toward camera -> elbow negative (extend)", dq["toward camera"][2] < -0.3,
          f"d_elbow {dq['toward camera'][2]:+.2f}")

    ir = IKRetargeter(ik)
    ee0, _ = ik.fk(config.HOME_POSE)
    for k, v in moves.items():
        expect = config.POS_SCALE * (config.CAM_TO_ROBOT @ np.array(v))   # includes the per-axis scale
        q = run(ir, np.array(v))
        d = ik.fk(q)[0] - ee0
        err = np.linalg.norm(d - expect)
        check(f"IK mode: hand {k} 10 cm -> gripper moves {np.round(expect, 3).tolist()} m", err < 0.01,
              f"got {np.round(d, 3)}, err {1000 * err:.1f} mm")

    fx = FeatureExtractor()
    fx(make_observation(base))
    spike = fx(make_observation(base + [0, 0, 0.4]))           # one-frame 40 cm depth spike
    check("depth spike rejected (single 40 cm jump keeps previous depth)",
          abs(spike.position[2] - base[2]) < 0.01, f"z {spike.position[2]:.3f} m")
    for _ in range(config.DEPTH_MAX_REJECTS):
        moved = fx(make_observation(base + [0, 0, 0.4]))       # ...but a persistent one is accepted
    check("persistent depth change accepted after DEPTH_MAX_REJECTS frames",
          abs(moved.position[2] - 0.9) < 0.02, f"z {moved.position[2]:.3f} m")

    q_closed = run(ir, np.zeros(3), pinch=1.0)
    q_open = run(ir, np.zeros(3), pinch=0.0)
    check("pinch closed -> gripper closed, open hand -> gripper open",
          abs(q_closed[5] - config.GRIPPER_CLOSED) < 0.05 and abs(q_open[5] - config.GRIPPER_OPEN) < 0.05,
          f"closed {q_closed[5]:.2f}, open {q_open[5]:.2f} rad")


def test_pipeline(ik):
    print("\n3. Full pipeline into the twin (synthetic circle, 30 fps hand, 100 Hz control)")
    arm = SimArm(render=False)
    rt = IKRetargeter(ik)
    fx = FeatureExtractor()
    rng = np.random.default_rng(1)
    base = np.array([0, 0, 0.5])
    rt.engage(fx(make_observation(base)), arm.get_targets())
    ee0 = arm.ee_position()

    dt, T = 1.0 / config.CONTROL_HZ, 8.0
    steps_per_tick = round(dt / arm.dt)
    q_goal = q_cmd = arm.get_targets()
    errs, cmd_errs = [], []
    for i in range(int(T / dt)):
        t = i * dt
        # hand traces a 8 cm circle in the image plane (period 4 s) after 1 s
        a = 2 * np.pi * max(t - 1.0, 0) / 4.0
        hand = base + 0.08 * np.array([np.sin(a), -(1 - np.cos(a)), 0])
        if i % round(config.CONTROL_HZ / 30) == 0:   # new camera frame at ~30 fps
            q_goal = rt(fx(make_observation(hand, noise_px=1.0, rng=rng, t=t)))
        q_cmd = rate_limit(q_goal, q_cmd, config.MAX_JOINT_SPEED, dt)
        arm.set_targets(q_cmd)
        arm.step(steps_per_tick)
        if t > 2.0:
            desired = ee0 + config.POS_SCALE * (config.CAM_TO_ROBOT @ (hand - base))
            errs.append(np.linalg.norm(arm.ee_position() - desired))
            cmd_errs.append(np.linalg.norm(arm.ee_position() - ik.fk(q_cmd)[0]))
    errs, cmd_errs = np.array(errs), np.array(cmd_errs)
    check("twin follows the commanded joints (gripper vs FK of command) < 5 mm",
          np.percentile(cmd_errs, 95) < 0.005, f"p95 {1000 * np.percentile(cmd_errs, 95):.1f} mm")
    check("gripper tracks the hand path (incl. filter + control lag) p95 < 25 mm",
          np.percentile(errs, 95) < 0.025,
          f"mean {1000 * errs.mean():.1f} mm, p95 {1000 * np.percentile(errs, 95):.1f} mm")


def main():
    ik = IKSolver()
    test_features()
    test_retargeting(ik)
    test_pipeline(ik)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
