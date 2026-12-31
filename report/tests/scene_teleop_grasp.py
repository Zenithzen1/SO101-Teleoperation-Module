"""Hand-driven grasp in a demo scene, no camera: synthetic hand -> features -> IK retargeter -> twin.

Same chain and same scene overrides as `scripts/04_teleop.py --scene NAME`: the hand engages at the
scene home pose, moves over a cube, lowers, pinches, lifts. PASS if the cube rises with the gripper.

    python report/tests/scene_teleop_grasp.py            # all cases, headless
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.features import FeatureExtractor  # noqa: E402
from mapping.filters import rate_limit  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402
from mapping.retarget import IKRetargeter  # noqa: E402
from vision.synthetic import make_observation  # noqa: E402

# scene, object, jaw-centre offset (m) of the site behind the object along the radial direction
CASES = [("blocks", "blue_cube", 0.017), ("blocks", "red_cube", 0.017), ("sort", "red_1", 0.0145),
         ("stack", "big_block", 0.022), ("shapes", "can", 0.019), ("shapes", "ball", 0.020)]

HAND0 = np.array([0.0, 0.0, 0.5])     # hand centre in the camera frame at engage (m)


def robot_to_hand(d_robot):
    """Invert robot_delta = POS_SCALE * CAM_TO_ROBOT @ hand_delta."""
    return np.linalg.solve(config.CAM_TO_ROBOT, np.asarray(d_robot) / config.POS_SCALE)


def run_case(scene, name, offset):
    # the overrides 04_teleop.py applies for --scene with --arm sim
    config.EE_BOX_MIN = np.array([*config.EE_BOX_MIN[:2], config.SCENE_EE_Z_MIN])
    config.GRIPPER_CLOSED = config.SCENE_GRIPPER_CLOSED

    sim = SimArm(render=False, scene=scene, start_pose=config.SCENE_HOME_POSE)
    rt, fx = IKRetargeter(IKSolver()), FeatureExtractor()
    p0 = sim.data.body(name).xpos.copy()
    radial = np.r_[p0[:2] / np.linalg.norm(p0[:2]), 0.0]
    start_ee = sim.ee_position()
    grasp_ee = p0 - offset * radial
    grasp_ee[2] = config.SCENE_EE_Z_MIN
    above = grasp_ee.copy()
    above[2] = start_ee[2]

    # (duration s, robot-frame gripper target relative to start, pinch closure 0 open .. 1 closed)
    phases = [(0.5, start_ee, 0.0), (2.5, above, 0.0), (2.0, grasp_ee, 0.0), (1.0, grasp_ee, 1.0),
              (1.0, grasp_ee, 1.0), (2.0, above, 1.0), (1.0, above, 1.0)]
    q_cmd, q_goal = sim.get_targets(), sim.get_targets()
    t, dt, cam_dt, next_cam = 0.0, 0.01, 1 / 30, 0.0
    prev_ee, prev_pinch, engaged = start_ee, 0.0, False
    for dur, ee, pinch in phases:
        for k in range(int(dur / dt)):
            a = min(1.0, (k + 1) * dt / (0.8 * dur))
            a = a * a * (3 - 2 * a)                       # smooth start/stop
            cur_ee = prev_ee + a * (ee - prev_ee)
            cur_pinch = prev_pinch + a * (pinch - prev_pinch)
            if t >= next_cam:
                next_cam += cam_dt
                obs = make_observation(HAND0 + robot_to_hand(cur_ee - start_ee),
                                       pinch_closure=cur_pinch, noise_px=0.3,
                                       rng=np.random.default_rng(int(t * 1000)), t=t)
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
        prev_ee, prev_pinch = ee, pinch
    p1 = sim.data.body(name).xpos.copy()
    lift = p1[2] - p0[2]
    want = above[2] - grasp_ee[2]
    ok = lift > 0.6 * want
    print(f"{'PASS' if ok else 'FAIL'}  {scene:7s} {name:10s} lifted {100 * lift:4.1f} cm "
          f"(gripper rose {100 * want:.1f} cm)   gripper q {sim.get_positions()[5]:+.2f}")
    sim.close()
    return ok


if __name__ == "__main__":
    results = [run_case(*c) for c in CASES]
    print(f"\n{sum(results)}/{len(results)} hand-driven grasps held")
    sys.exit(0 if all(results) else 1)
