"""Grasp assist: carry a cube onto another one and let go (stacking), with webcam-like user errors.

Same error model as scene_assist_grasp.py (1 cm aim error at pick and at place, pinch-induced hand
jumps at grasp and at release), open loop: the scripted user never corrects what they see.
PASS per trial = the carried cube ends up resting on the other one.

    python report/tests/scene_assist_stack.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from arm.grasp_assist import GraspAssistRetargeter  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from scene_assist_grasp import AIM_STD, PINCH_JUMP_STD, drive  # noqa: E402

PAIRS = [("blue_cube", "yellow_cube"), ("red_cube", "blue_cube"),
         ("green_cube", "blue_cube"), ("orange_cube", "red_cube")] * 3
CUBE = 0.03          # m, edge length of the blocks-scene cubes


def run_trial(sim, rt, src, dst, rng):
    sim.reset(config.SCENE_HOME_POSE)
    p_src, p_dst = sim.data.body(src).xpos.copy(), sim.data.body(dst).xpos.copy()
    start = sim.ee_position()
    pick, place = p_src.copy(), p_dst.copy()
    pick[:2] += rng.normal(0, AIM_STD, 2)
    place[:2] += rng.normal(0, AIM_STD, 2)
    pick[2] = place[2] = 0.0                              # push all the way down
    hi = start[2] + 0.04
    j1, j2 = rng.normal(0, PINCH_JUMP_STD), rng.normal(0, PINCH_JUMP_STD)
    none = np.zeros(3)

    def up(p):
        return np.r_[p[:2], hi]

    drive(sim, rt, [
        (0.5, start, 0, none), (2.0, np.r_[pick[:2], start[2]], 0, none), (1.5, pick, 0, none),
        (1.0, pick, 1, j1), (0.6, pick, 1, j1), (1.5, up(pick), 1, j1),              # grasp, lift
        (2.5, up(place), 1, j1), (1.5, place, 1, j1), (0.6, place, 1, j1),           # carry, lower
        (1.0, place, 0, j1 + j2), (0.5, place, 0, j1 + j2),                          # release
        (1.5, up(place), 0, j1 + j2), (1.0, up(place), 0, j1 + j2),                  # back off
    ], rng)
    ps, pd = sim.data.body(src).xpos, sim.data.body(dst).xpos
    off = np.linalg.norm(ps[:2] - pd[:2])
    ok = abs(ps[2] - (pd[2] + CUBE)) < 0.006 and off < 0.015
    print(f"{'OK  ' if ok else 'FAIL'} {src:11s} on {dst:11s}: z {100 * ps[2]:.1f} cm "
          f"(want {100 * (pd[2] + CUBE):.1f}), xy off {100 * off:.1f} cm")
    return ok


def main():
    config.EE_BOX_MIN = np.array([*config.EE_BOX_MIN[:2], config.SCENE_EE_Z_MIN])
    config.GRIPPER_CLOSED = config.SCENE_GRIPPER_CLOSED
    sim = SimArm(render=False, scene="blocks", start_pose=config.SCENE_HOME_POSE)
    rt = GraspAssistRetargeter(sim)
    n_ok = sum(run_trial(sim, rt, src, dst, np.random.default_rng(100 + i))
               for i, (src, dst) in enumerate(PAIRS))
    print(f"stacked {n_ok}/{len(PAIRS)}")
    return n_ok


if __name__ == "__main__":
    sys.exit(0 if main() >= 9 else 1)
