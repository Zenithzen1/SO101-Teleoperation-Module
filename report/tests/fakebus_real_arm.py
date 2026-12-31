"""RealArm logic test against a simulated Feetech bus (no hardware needed).

Checks: no jump when torque is enabled, ticks<->rad round trip incl. encoder wrap-around,
negative joint signs, limit intersection with the model, clipping.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
import arm.real_arm as ra  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


class FakeBus:
    """Servos that reach their goal instantly."""
    def __init__(self, port, ids, baudrate=None):
        self.ids = list(ids)
        self.ticks = np.array([2048, 2048, 2048, 2048, 4000, 2048])
        self.torque, self.writes, self.limit = False, [], None

    def read_positions(self):
        return self.ticks.copy()

    def write_positions(self, t):
        self.writes.append(np.array(t))
        self.ticks = np.array(t) % 4096

    def set_torque(self, on):
        self.torque = on

    def set_torque_limit(self, p):
        self.limit = p

    def close(self):
        pass


def main():
    ra.FeetechBus = FakeBus
    sim_lo = [-1.9, -1.72, -1.67, -1.64, -2.72, -0.15]
    sim_hi = [1.9, 1.72, 1.67, 1.64, 2.82, 1.72]
    zeros = [2048, 2000, 2100, 1900, 4000, 2048]   # wrist_roll zero sits next to the 4095->0 wrap
    signs = [1, -1, 1, 1, 1, -1]
    cal = {"port": "FAKE", "model_lower": sim_lo, "model_upper": sim_hi,
           "joints": {n: {"id": k + 1, "zero_ticks": zeros[k], "sign": signs[k], "min_offset": -1200, "max_offset": 1000}
                      for k, n in enumerate(config.JOINT_NAMES)}}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cal.json"
        p.write_text(json.dumps(cal))
        arm = ra.RealArm(calib_file=p)

    print("calibration: zero_ticks", zeros, "signs", signs, "offset range -1200..+1000 ticks")
    print("initial joint angles (rad):", np.round(arm.get_positions(), 3))
    first = arm.bus.writes[0] % 4096
    check("first goal written == current position (no jump when torque enables)",
          np.array_equal(first, [2048, 2048, 2048, 2048, 4000, 2048]) and arm.bus.torque, f"goal {first.tolist()}")
    check("torque limit applied", arm.bus.limit == config.REAL_TORQUE_LIMIT, f"{arm.bus.limit}")
    # shoulder_lift has sign -1: offsets [-1200, +1000] ticks = [-1.841, +1.534] rad, flipped -> [-1.534, +1.841],
    # intersected with the model [-1.72, 1.72] -> [-1.534, 1.72], minus the 0.02 rad margin
    check("negative-sign joint limits mirrored and intersected with model limits",
          abs(arm.lower[1] - (-1000 * ra.RAD_PER_TICK + config.JOINT_LIMIT_MARGIN)) < 1e-9
          and abs(arm.upper[1] - (1.72 - config.JOINT_LIMIT_MARGIN)) < 1e-9,
          f"shoulder_lift [{arm.lower[1]:.3f}, {arm.upper[1]:.3f}] rad")
    q = np.array([0.5, -0.4, 0.3, -0.2, 0.6, 0.3])
    arm.set_targets(q)
    back = arm.get_positions()
    err = np.abs(back - arm.clip(q)).max()
    check("ticks <-> rad round trip within one encoder tick", err < ra.RAD_PER_TICK, f"max err {err:.5f} rad, 1 tick = {ra.RAD_PER_TICK:.5f}")
    check("wrist_roll command wraps past 4095 correctly", arm.bus.ticks[4] < 1000 and abs(back[4] - 0.6) < ra.RAD_PER_TICK,
          f"ticks {arm.bus.ticks[4]}, angle {back[4]:.4f} rad")
    arm.set_targets(np.full(6, 10.0))
    check("out-of-range commands clipped to limits", np.allclose(arm.get_positions(), arm.upper, atol=ra.RAD_PER_TICK))
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
