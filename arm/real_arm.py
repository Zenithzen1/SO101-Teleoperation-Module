"""Real SO-101 (Feetech STS3215 servos) implementing the same Arm interface as the twin.

UNTESTED ON HARDWARE so far - written against the feetech-servo-sdk (scservo_sdk) API and the
STS3215 control table. First runs: low speed limits, arm clear of obstacles, hand near the power.

Joint angle convention matches the MuJoCo model (so101_new_calib.xml): radians, zero = the pose
the twin shows at q = 0. The mapping ticks <-> radians comes from real_arm_calibration.json,
written by scripts/05_calibrate_real.py:
    rad = sign * wrap(ticks - zero_ticks) * 2*pi / 4096        wrap() -> [-2048, 2047]
"""
import json
import math

import numpy as np

import config
from .base import Arm

# STS3215 control table (address, size in bytes)
ADDR_TORQUE_ENABLE = 40       # 1 B, RAM
ADDR_ACCELERATION = 41        # 1 B
ADDR_GOAL_POSITION = 42       # 2 B
ADDR_TORQUE_LIMIT = 48        # 2 B, 0..1000 (x0.1 %)
ADDR_PRESENT_POSITION = 56    # 2 B
TICKS = config.TICKS_PER_REV
RAD_PER_TICK = 2 * math.pi / TICKS


def wrap_ticks(d):
    return (np.asarray(d) + TICKS // 2) % TICKS - TICKS // 2


class FeetechBus:
    """Thin wrapper over scservo_sdk: open port, ping, sync read/write positions, torque."""

    def __init__(self, port: str, ids, baudrate=config.REAL_BAUDRATE):
        import scservo_sdk as scs  # pip install feetech-servo-sdk
        self.scs = scs
        self.ids = list(ids)
        self.port = scs.PortHandler(port)
        if not self.port.openPort():
            raise RuntimeError(f"cannot open serial port {port!r} (check Device Manager -> Ports)")
        if not self.port.setBaudRate(baudrate):
            raise RuntimeError(f"cannot set baudrate {baudrate}")
        self.ph = scs.PacketHandler(0)  # protocol 0 = STS/SMS series
        self._reader = scs.GroupSyncRead(self.port, self.ph, ADDR_PRESENT_POSITION, 2)
        for i in self.ids:
            self._reader.addParam(i)
        self._writer = scs.GroupSyncWrite(self.port, self.ph, ADDR_GOAL_POSITION, 2)

    def ping_all(self) -> dict[int, bool]:
        """{id: responded}. ph.ping returns (model_number, comm_result, error)."""
        return {i: self.ph.ping(self.port, i)[1] == self.scs.COMM_SUCCESS for i in self.ids}

    def read_positions(self) -> np.ndarray | None:
        if self._reader.txRxPacket() != self.scs.COMM_SUCCESS:
            return None
        out = []
        for i in self.ids:
            if not self._reader.isAvailable(i, ADDR_PRESENT_POSITION, 2):
                return None
            out.append(self._reader.getData(i, ADDR_PRESENT_POSITION, 2))
        return np.array(out, dtype=np.int64)

    def write_positions(self, ticks):
        self._writer.clearParam()
        for i, t in zip(self.ids, ticks):
            t = int(t) % TICKS
            self._writer.addParam(i, [t & 0xFF, (t >> 8) & 0xFF])
        self._writer.txPacket()

    def set_torque(self, on: bool):
        for i in self.ids:
            self.ph.write1ByteTxRx(self.port, i, ADDR_TORQUE_ENABLE, 1 if on else 0)

    def set_torque_limit(self, permille: int):
        for i in self.ids:
            self.ph.write2ByteTxRx(self.port, i, ADDR_TORQUE_LIMIT, int(np.clip(permille, 0, 1000)))

    def close(self):
        self.port.closePort()


def load_calibration(path=config.REAL_CALIB_FILE) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise RuntimeError(f"no calibration at {path}. Run: python scripts/05_calibrate_real.py") from None


class RealArm(Arm):
    def __init__(self, port: str | None = None, calib_file=config.REAL_CALIB_FILE, enable_torque=True,
                 torque_limit: int | None = config.REAL_TORQUE_LIMIT):
        cal = load_calibration(calib_file)
        j = [cal["joints"][n] for n in config.JOINT_NAMES]
        self.zero = np.array([c["zero_ticks"] for c in j])
        self.sign = np.array([c["sign"] for c in j], float)
        # limits: recorded physical range, intersected with the model's limits
        lo_t = np.array([c["min_offset"] for c in j]) * RAD_PER_TICK
        hi_t = np.array([c["max_offset"] for c in j]) * RAD_PER_TICK
        lo = np.where(self.sign > 0, lo_t, -hi_t)
        hi = np.where(self.sign > 0, hi_t, -lo_t)
        sim_lo, sim_hi = np.array(cal["model_lower"]), np.array(cal["model_upper"])
        super().__init__(np.maximum(lo, sim_lo), np.minimum(hi, sim_hi))

        self.bus = FeetechBus(port or cal.get("port") or config.REAL_PORT, [c["id"] for c in j])
        q = self._read()
        if q is None:
            raise RuntimeError("could not read servo positions - check power, IDs and baudrate")
        self._q = q
        self._targets = self.clip(q)
        if torque_limit is not None:
            self.bus.set_torque_limit(torque_limit)
        if enable_torque:
            # Goal = where the arm already is BEFORE enabling torque, so it doesn't jump.
            self.bus.write_positions(self._to_ticks(q))
            self.bus.set_torque(True)

    # ------------------------------------------------------------------ conversions
    def _to_rad(self, ticks):
        return self.sign * wrap_ticks(ticks - self.zero) * RAD_PER_TICK

    def _to_ticks(self, q):
        return np.round(self.zero + self.sign * np.asarray(q) / RAD_PER_TICK).astype(int) % TICKS

    def _read(self):
        t = self.bus.read_positions()
        return None if t is None else self._to_rad(t)

    # ------------------------------------------------------------------ Arm interface
    def set_targets(self, q):
        self._targets = self.clip(q)
        self.bus.write_positions(self._to_ticks(self._targets))

    def get_targets(self):
        return self._targets.copy()

    def get_positions(self):
        q = self._read()
        if q is not None:
            self._q = q
        return self._q.copy()   # last good reading if this one failed

    def close(self):
        print("RealArm: disabling torque - the arm will go limp, support it.")
        try:
            self.bus.set_torque(False)
        finally:
            self.bus.close()
