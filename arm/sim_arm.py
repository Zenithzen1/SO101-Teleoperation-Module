"""MuJoCo digital twin implementing the Arm interface."""
import time
from contextlib import nullcontext as _nullcontext

import mujoco
import mujoco.viewer
import numpy as np

import config
from .base import Arm


class SimArm(Arm):
    def __init__(self, xml_path=config.SCENE_XML, start_pose=config.HOME_POSE, render: bool = True,
                 scene: str | None = None):
        """scene: name of a demo scene from arm/scenes.py (objects to grab), or None for the bare arm."""
        self.scene = None
        if scene:
            from .scenes import build_scene
            self.model, self.scene = build_scene(scene)
        else:
            self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self._act_ids = np.array([m.actuator(n).id for n in config.JOINT_NAMES])
        jnt_ids = [m.joint(n).id for n in config.JOINT_NAMES]
        self._qadr = np.array([m.jnt_qposadr[j] for j in jnt_ids])
        self._dofadr = np.array([m.jnt_dofadr[j] for j in jnt_ids])
        ctrl = m.actuator_ctrlrange[self._act_ids]
        super().__init__(ctrl[:, 0], ctrl[:, 1])

        self.dt = m.opt.timestep
        self.reset(start_pose)

        self.viewer = mujoco.viewer.launch_passive(m, self.data) if render else None
        self._last_sync = 0.0

    # ------------------------------------------------------------------ Arm interface
    def set_targets(self, q):
        self.data.ctrl[self._act_ids] = self.clip(q)

    def get_targets(self):
        return self.data.ctrl[self._act_ids].copy()

    def get_positions(self):
        return self.data.qpos[self._qadr].copy()

    def get_velocities(self):
        return self.data.qvel[self._dofadr].copy()

    def update(self):
        """Advance physics so sim time tracks wall-clock time, then sync the viewer."""
        now = time.perf_counter()
        due = int((now - self._t0) / self.dt) - self._steps
        if due > 0:
            max_catchup = int(0.05 / self.dt)  # never simulate >50 ms in one go; drop time instead
            if due > max_catchup:
                self._t0 += (due - max_catchup) * self.dt
                due = max_catchup
            self.step(due)
        if self.viewer is not None and now - self._last_sync >= 1.0 / config.VIEWER_HZ:
            self.viewer.sync()
            self._last_sync = now

    @property
    def is_running(self):
        return self.viewer is None or self.viewer.is_running()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    # ------------------------------------------------------------------ sim-specific
    def reset(self, pose=config.HOME_POSE):
        """Teleport the arm to `pose` at rest, with targets = pose."""
        mujoco.mj_resetData(self.model, self.data)
        pose = self.clip(pose)
        self.data.qpos[self._qadr] = pose
        self.data.ctrl[self._act_ids] = pose
        mujoco.mj_forward(self.model, self.data)
        self._t0 = time.perf_counter()
        self._steps = 0

    def reset_objects(self):
        """Put every loose object back where the scene started it; the arm is not touched."""
        m, d = self.model, self.data
        lock = self.viewer.lock() if self.viewer is not None else _nullcontext()
        with lock:
            for j in range(m.njnt):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
                    d.qpos[a:a + 7] = m.qpos0[a:a + 7]
                    d.qvel[v:v + 6] = 0.0
            mujoco.mj_forward(m, d)

    def scene_status(self) -> str | None:
        """One-line progress of the scene's task (e.g. 'sorted: 4/6'), None without a scene."""
        if self.scene is None or self.scene.status is None:
            return None
        return self.scene.status(self.scene, self.data)

    def step(self, n: int = 1):
        """Advance physics by n timesteps (not tied to wall clock)."""
        if self.viewer is not None:
            with self.viewer.lock():
                mujoco.mj_step(self.model, self.data, nstep=n)
        else:
            mujoco.mj_step(self.model, self.data, nstep=n)
        self._steps += n

    def contacts_at(self, q) -> list[tuple[str, str]]:
        """Collision pairs if the arm were statically at pose q (doesn't touch the live sim)."""
        if not hasattr(self, "_scratch"):
            self._scratch = mujoco.MjData(self.model)
        d = self._scratch
        d.qpos[self._qadr] = q
        mujoco.mj_forward(self.model, d)
        m = self.model
        body = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        return sorted({(body(c.geom1), body(c.geom2)) for c in d.contact[:d.ncon]})

    def ee_position(self) -> np.ndarray:
        return self.data.site(config.EE_SITE).xpos.copy()

    def show_target_marker(self, pos: np.ndarray | None, rgba=(1.0, 0.3, 0.1, 0.8), extra=()):
        """Draw a sphere at `pos` in the viewer (e.g. the IK target); None hides it.
        extra: more markers, ("sphere", pos, radius, rgba) or ("line", p0, p1, width, rgba)."""
        if self.viewer is None:
            return
        items = ([] if pos is None else [("sphere", pos, 0.012, rgba)]) + list(extra)
        scn = self.viewer.user_scn
        scn.ngeom = 0
        for it in items[:scn.maxgeom]:
            g = scn.geoms[scn.ngeom]
            if it[0] == "sphere":
                _, p, r, c = it
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]),
                                    np.asarray(p, float), np.eye(3).flatten(), np.asarray(c, np.float32))
            else:
                _, p0, p1, wdt, c = it
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                    np.eye(3).flatten(), np.asarray(c, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, wdt,
                                     np.asarray(p0, float), np.asarray(p1, float))
            scn.ngeom += 1
