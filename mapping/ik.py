"""Damped-least-squares inverse kinematics for the SO-101 gripper site.

Tasks, in priority order:
  1. gripper position (x, y, z)
  2. gripper pitch in the arm's vertical plane, solved in the null space of task 1
     (so an unreachable pitch never costs position accuracy).
Joints solved: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex. wrist_roll and the
gripper don't affect this task and are passed through unchanged.

The solver owns a private MjData, so it never disturbs the simulation (or the real arm).
"""
import mujoco
import numpy as np

import config

IK_JOINTS = 4  # pan, lift, elbow, wrist_flex


class IKSolver:
    def __init__(self, xml_path=config.SCENE_XML):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        jnt = [m.joint(n).id for n in config.JOINT_NAMES]
        self._qadr = np.array([m.jnt_qposadr[j] for j in jnt])
        self._dof = np.array([m.jnt_dofadr[j] for j in jnt])[:IK_JOINTS]
        rng = m.jnt_range[jnt]
        self.lower = rng[:, 0] + config.JOINT_LIMIT_MARGIN
        self.upper = rng[:, 1] - config.JOINT_LIMIT_MARGIN
        self._site = m.site(config.EE_SITE).id
        self._shoulder = m.body("shoulder").id
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

        # Pick the gripper-site axis that lies most in the arm's vertical plane at home;
        # its angle in that plane is our "pitch".
        self._set(config.HOME_POSE)
        r, _ = self._plane_axes()
        R = self.data.site_xmat[self._site].reshape(3, 3)
        in_plane = [np.hypot(R[:, k] @ r, R[2, k]) for k in range(3)]
        self._axis = int(np.argmax(in_plane))

    # ------------------------------------------------------------------ helpers
    def _set(self, q):
        self.data.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def _plane_axes(self):
        """r = horizontal radial direction (shoulder -> gripper), h = in-plane rotation axis."""
        d = self.data.site_xpos[self._site] - self.data.xpos[self._shoulder]
        r = np.array([d[0], d[1], 0.0])
        n = np.linalg.norm(r)
        r = r / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        h = np.cross(r, [0.0, 0.0, 1.0])   # rotating about +h raises the radial direction
        return r, h

    def _pitch(self, r):
        v = self.data.site_xmat[self._site].reshape(3, 3)[:, self._axis]
        return np.arctan2(v[2], v @ r)

    # ------------------------------------------------------------------ public API
    def fk(self, q) -> tuple[np.ndarray, float]:
        """Gripper position (m) and pitch (rad) for joint vector q."""
        self._set(q)
        r, _ = self._plane_axes()
        return self.data.site_xpos[self._site].copy(), float(self._pitch(r))

    def solve(self, q_init, target_pos, target_pitch=None, max_iters=config.IK_MAX_ITERS):
        """Return (q, info). Warm-start from q_init (usually the current command) for continuity.

        If target_pitch is None, only position is solved.
        Unreachable targets converge to the closest reachable point (least squares).
        If chasing the pitch leaves the solver pinned against a joint limit with a position error
        > 2 mm, it falls back to a position-only solve: position always wins over pitch.
        """
        q, info = self._solve(q_init, target_pos, target_pitch, max_iters)
        if target_pitch is not None and info["pos_err"] > 2e-3:
            # Restart from q_init, not from the failed result: a failed pitch solve may have drifted
            # far along the null space, and starting there would make the arm jump between branches.
            q2, info2 = self._solve(q_init, target_pos, None, max_iters)
            if info2["pos_err"] < info["pos_err"]:
                _, pitch = self.fk(q2)
                info2["pitch_err"] = float(abs(_wrap(target_pitch - pitch)))
                info2["iters"] += info["iters"]
                info2["pitch_dropped"] = True
                return q2, info2
        return q, info

    def _solve(self, q_init, target_pos, target_pitch, max_iters):
        q = np.array(q_init, float)
        lam2 = config.IK_DAMPING ** 2
        for it in range(1, max_iters + 1):
            self._set(q)
            r, h = self._plane_axes()
            e1 = target_pos - self.data.site_xpos[self._site]
            e2 = 0.0 if target_pitch is None else _wrap(target_pitch - self._pitch(r))
            if np.linalg.norm(e1) < config.IK_TOL and abs(e2) < 10 * config.IK_TOL:
                break
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._site)
            J1 = self._jacp[:, self._dof]                                   # (3, 4)
            J2 = (h @ self._jacr[:, self._dof])[None, :]                    # (1, 4)

            qj, lo, hi = q[:IK_JOINTS], self.lower[:IK_JOINTS], self.upper[:IK_JOINTS]

            # Priority 1, position (damped least squares). Joints at a limit that the step would
            # push further out are locked (column zeroed) and the step recomputed - otherwise
            # clipping afterwards would silently break the position task.
            free = np.ones(IK_JOINTS)
            for _ in range(IK_JOINTS):
                J1f = J1 * free
                J1_pinv = J1f.T @ np.linalg.inv(J1f @ J1f.T + lam2 * np.eye(3))
                dq = J1_pinv @ e1
                newly = (((qj >= hi - 1e-9) & (dq > 0)) | ((qj <= lo + 1e-9) & (dq < 0))) & (free > 0)
                if not newly.any():
                    break
                free[newly] = 0.0

            # Priority 2, pitch, inside the position task's null space, scaled down so it never
            # drives a joint past its limit (so pitch can never cost position accuracy).
            if target_pitch is not None:
                N = np.diag(free) - J1_pinv @ J1f
                J2N = (J2 * free) @ N
                dq2 = (N @ J2N.T / (J2N @ J2N.T + lam2)).ravel() * (e2 - J2 @ dq).item()
                alpha = 1.0
                for j in range(IK_JOINTS):
                    room = (hi[j] if dq2[j] > 0 else lo[j]) - qj[j] - dq[j]
                    if abs(dq2[j]) > 1e-12 and room / dq2[j] < alpha:
                        alpha = max(0.0, room / dq2[j])
                dq = dq + alpha * dq2

            dq *= min(1.0, 0.2 / (np.abs(dq).max() + 1e-12))   # cap step size, keep direction
            q[:IK_JOINTS] = np.clip(qj + dq, lo, hi)
        pos, pitch = self.fk(q)
        info = {"iters": it, "pos_err": float(np.linalg.norm(target_pos - pos)),
                "pitch_err": None if target_pitch is None else float(abs(_wrap(target_pitch - pitch)))}
        return q, info


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
