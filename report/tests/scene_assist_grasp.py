"""Grasp assist vs. plain teleop, with the errors a real webcam user makes (no camera needed).

Error model (magnitudes measured from live teleop logs):
  - the user aims at the object with a random horizontal error (AIM_STD per axis);
  - they push down to the lowest reachable height before pinching (or, with --high, pinch while
    still ~4.5 cm up);
  - pinching moves the hand: the target jumps by ~PINCH_JUMP_STD (robot frame) while the fingers
    close.
PASS per trial = the object rises with the gripper. Both modes see the same random errors.

    python report/tests/scene_assist_grasp.py            # 12 trials x 6 objects x 2 modes, headless
    python report/tests/scene_assist_grasp.py --high     # pinch too high: exercises auto-grab
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from arm.grasp_assist import GraspAssistRetargeter  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.features import FeatureExtractor  # noqa: E402
from mapping.filters import rate_limit  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402
from vision.synthetic import make_observation  # noqa: E402

OBJECTS = [("blocks", "blue_cube"), ("blocks", "red_cube"), ("sort", "red_1"),
           ("shapes", "can"), ("shapes", "ball"), ("shapes", "bar")]
TRIALS = 12
AIM_STD = 0.010                       # m per horizontal axis
PINCH_JUMP_STD = np.array([0.03, 0.014, 0.008])   # m, robot x / y / z
HAND0 = np.array([0.0, 0.0, 0.5])
AIM_Z = 0.045 if "--high" in sys.argv else None


def robot_to_hand(d_robot):
    return np.linalg.solve(config.CAM_TO_ROBOT, np.asarray(d_robot) / config.POS_SCALE)


def drive(sim, rt, phases, rng, dt=0.01, cam_dt=1 / 30):
    """Play a scripted hand through the teleop chain.

    phases: [(duration s, gripper-site target, pinch closure 0..1, pinch-induced offset)], each
    blended smoothly from the previous one. The hand is rendered as a synthetic camera observation
    every cam_dt and the arm is stepped every dt, as in scripts/04_teleop.py.
    """
    fx = FeatureExtractor()
    start = sim.ee_position()
    q_cmd = q_goal = sim.get_targets()
    t, next_cam, engaged = 0.0, 0.0, False
    prev = (start, 0.0, np.zeros(3))
    for dur, ee, pinch, jump in phases:
        for k in range(int(dur / dt)):
            a = min(1.0, (k + 1) * dt / (0.8 * dur))
            a = a * a * (3 - 2 * a)                       # smooth start/stop
            cur = prev[0] + a * (ee - prev[0])
            cp = prev[1] + a * (pinch - prev[1])
            cj = prev[2] + a * (jump - prev[2])
            if t >= next_cam:
                next_cam += cam_dt
                obs = make_observation(HAND0 + robot_to_hand(cur + cj - start), pinch_closure=cp,
                                       noise_px=0.3, rng=rng, t=t)
                feats = fx(obs)
                if not engaged:
                    rt.engage(feats, q_cmd)
                    engaged = True
                else:
                    q_goal = rt(feats)
            q_cmd = rate_limit(q_goal, q_cmd, config.MAX_JOINT_SPEED, dt)
            sim.set_targets(q_cmd)
            sim.step(round(dt / sim.dt))
            t += dt
        prev = (ee, pinch, jump)


def run_trial(sim, rt, name, assist, rng):
    rt.enabled = assist
    p0 = sim.data.body(name).xpos.copy()
    start = sim.ee_position()
    aim = p0.copy()
    aim[:2] += rng.normal(0, AIM_STD, 2)
    aim[2] = AIM_Z if AIM_Z else config.SCENE_EE_Z_MIN
    above = aim.copy()
    above[2] = start[2] + 0.03
    jump, none = rng.normal(0, PINCH_JUMP_STD), np.zeros(3)
    drive(sim, rt, [
        (0.5, start, 0.0, none), (2.5, np.r_[aim[:2], start[2]], 0.0, none), (2.0, aim, 0.0, none),
        (1.0, aim, 1.0, jump), (1.0, aim, 1.0, jump),                                # pinch
        (2.0, above, 1.0, jump), (1.0, above, 1.0, jump),                            # lift
    ], rng)
    lift = sim.data.body(name).xpos[2] - p0[2]
    return lift > 0.6 * (above[2] - aim[2])


def main():
    config.EE_BOX_MIN = np.array([*config.EE_BOX_MIN[:2], config.SCENE_EE_Z_MIN])
    config.GRIPPER_CLOSED = config.SCENE_GRIPPER_CLOSED
    ik = IKSolver()
    totals = {False: 0, True: 0}
    n = 0
    for scene, name in OBJECTS:
        sim = SimArm(render=False, scene=scene, start_pose=config.SCENE_HOME_POSE)
        rt = GraspAssistRetargeter(sim, ik)
        res = {False: 0, True: 0}
        for i in range(TRIALS):
            for assist in (False, True):
                sim.reset(config.SCENE_HOME_POSE)
                res[assist] += run_trial(sim, rt, name, assist, np.random.default_rng(1000 + i))
        n += TRIALS
        for k in res:
            totals[k] += res[k]
        print(f"{scene:7s} {name:10s} plain {res[False]:2d}/{TRIALS}   assist {res[True]:2d}/{TRIALS}")
        sim.close()
    print(f"\nheld after lift: plain {totals[False]}/{n} ({100 * totals[False] / n:.0f}%)   "
          f"assist {totals[True]}/{n} ({100 * totals[True] / n:.0f}%)")
    return totals[True] / n


if __name__ == "__main__":
    sys.exit(0 if main() >= 0.9 else 1)
