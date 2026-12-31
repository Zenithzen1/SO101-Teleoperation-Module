"""Scripted top-down pick-and-place for the demo scenes (no hand needed).

Used by scripts/06_scene_demo.py to show each scene's task being solved, and as the automated
check that objects really can be grasped, carried, stacked and dropped in the twin.

Grasp geometry (measured from the jaw meshes, see arm/scenes.py):
  - the `gripperframe` site sits on the FIXED fingertip, not between the jaws. The fixed pad's
    inner face is 2 mm behind it along the site's z axis (the closing direction), so to centre an
    object of half-width w between the jaws the site aims (w - 2 mm + MARGIN) short of its centre.
  - fingertips go GRASP_DEPTH below the object's centre, but never below MIN_SITE_Z: the moving
    jaw's tip sweeps ~7 mm lower than the fixed one while closing and would shove off the floor.
  - wrist_roll is chosen so the jaws close across a pair of faces. Long objects (the bar, a lying
    capsule) are only gripped across their narrow side.
  - the wrist roll found for the grasp is kept for the whole carry (no wrist spin mid-air).
"""
import numpy as np

import config
from mapping.filters import rate_limit
from mapping.ik import IKSolver

PAD_FACE = -0.002        # m, fixed-pad inner face along the closing axis, relative to the site
MARGIN = 0.003           # m, clearance between the fixed pad and the object while descending
GRASP_DEPTH = 0.010      # m, fingertips below the object centre
MIN_SITE_Z = 0.012       # m
DOWN = -np.pi / 2        # gripper pitch: pointing straight down
OPEN, CLOSED, RELEASE = 1.5, config.SCENE_GRIPPER_CLOSED, 0.45   # small release: a wide swing hits bin walls
HOVER = 0.08             # m above the pick / place point
SPEED = 0.5              # fraction of config.MAX_JOINT_SPEED


def _wrap_half(a):
    """Wrap to [-pi/2, pi/2): jaws closing along +a or -a is the same grasp."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


class Autopilot:
    def __init__(self, sim, ik: IKSolver | None = None):
        self.sim = sim
        self.ik = ik or IKSolver()
        self.q = sim.get_targets().copy()
        self.objects = {o.name: o for o in sim.scene.objects}

    # ------------------------------------------------------------------ geometry
    def _closing_axis(self, q):
        self.ik._set(q)
        return self.ik.data.site_xmat[self.ik._site].reshape(3, 3)[:, 2].copy()

    def _ik(self, q, site):
        sol, _ = self.ik.solve(q, site, DOWN, max_iters=200)
        sol[4] = q[4]
        return sol

    def grasp_options(self, name):
        """[(closing-axis yaw in world, object half-width along it)] the jaws may use."""
        o = self.objects[name]
        _, yaw = self.obj_pose(name)
        if o.shape == "sphere" or (o.shape in ("cylinder", "capsule") and not o.lying):
            return [(yaw, o.size[0])]                     # round: any direction
        if o.shape in ("cylinder", "capsule"):           # lying along local y: close across it
            return [(yaw, o.size[0])]
        opts = [(yaw, o.size[0]), (yaw + np.pi / 2, o.size[1])]
        narrow = min(o.size[0], o.size[1])
        return [op for op in opts if op[1] < 1.5 * narrow]  # skip the long side of a bar

    def grasp_pose(self, name, grip):
        """Joint goal for gripping `name` top-down: picks the option needing the least wrist roll."""
        center, _ = self.obj_pose(name)
        best = None
        for ax_yaw, half in self.grasp_options(name):
            q = self.q.copy()
            q[4] = 0.0
            q = self._ik(q, self._site_for(center, half, q, 0.0))
            for _ in range(3):   # roll moves the site, so alternate roll choice and IK
                cands = []
                for s in (1.0, -1.0):
                    a = self._closing_axis(q)
                    t = q.copy()
                    t[4] = np.clip(q[4] + s * _wrap_half(ax_yaw - np.arctan2(a[1], a[0])),
                                   self.ik.lower[4], self.ik.upper[4])
                    a2 = self._closing_axis(t)
                    cands.append((abs(_wrap_half(ax_yaw - np.arctan2(a2[1], a2[0]))), t))
                q = min(cands, key=lambda c: c[0])[1]
                q = self._ik(q, self._site_for(center, half, q, 0.0))
            a = self._closing_axis(q)
            err = abs(_wrap_half(ax_yaw - np.arctan2(a[1], a[0])))
            score = err + 0.1 * abs(q[4])
            if best is None or score < best[0]:
                best = (score, q, half)
        q, half = best[1], best[2]
        q[5] = grip
        return q, half

    def _site_for(self, center, half, q, lift):
        site = np.asarray(center, float) - (half - PAD_FACE + MARGIN) * self._closing_axis(q)
        site[2] = max(center[2] - GRASP_DEPTH, MIN_SITE_Z) + lift
        return site

    def pose_at(self, center, half, roll, grip, lift):
        q = self.q.copy()
        q[4] = roll
        for _ in range(2):
            q = self._ik(q, self._site_for(center, half, q, lift))
        q[5] = grip
        return q

    def obj_pose(self, name):
        d = self.sim.data
        R = d.body(name).xmat.reshape(3, 3)
        return d.body(name).xpos.copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    # ------------------------------------------------------------------ motion
    def waypoints(self, name, dest):
        """Yield (joint goal, seconds) for one pick-and-place. Object pose is read at pick time."""
        p, _ = self.obj_pose(name)
        dest = np.asarray(dest, float)
        grasp, half = self.grasp_pose(name, OPEN)
        r = grasp[4]
        yield self.pose_at(p, half, r, OPEN, HOVER), 1.5
        yield grasp, 1.2
        yield self.pose_at(p, half, r, CLOSED, 0.0), 0.8
        yield self.pose_at(p, half, r, CLOSED, HOVER), 1.2
        yield self.pose_at(dest, half, r, CLOSED, HOVER), 1.8
        yield self.pose_at(dest, half, r, CLOSED, 0.005), 1.0
        yield self.pose_at(dest, half, r, RELEASE, 0.005), 0.6
        yield self.pose_at(dest, half, r, RELEASE, HOVER), 0.8

    def run(self, plan, tick, log=print):
        """Execute [(object, destination centre xyz), ...]. `tick(q_cmd, dt)` advances the arm by dt
        and returns False to abort (e.g. viewer closed)."""
        dt = self.sim.dt * 5
        for name, dest in plan:
            p0, _ = self.obj_pose(name)
            for goal, secs in self.waypoints(name, dest):
                for _ in range(int(secs / dt)):
                    self.q = rate_limit(goal, self.q, SPEED * config.MAX_JOINT_SPEED, dt)
                    if tick(self.q, dt) is False:
                        return False
            p1, _ = self.obj_pose(name)
            err = np.linalg.norm(p1[:2] - np.asarray(dest)[:2])
            log(f"  {name:12s} {np.round(p0, 3)} -> {np.round(p1, 3)}  (target {np.round(dest, 3)}, "
                f"off by {100 * err:.1f} cm)")
        for _ in range(int(2.0 / dt)):
            self.q = rate_limit(config.HOME_POSE, self.q, SPEED * config.MAX_JOINT_SPEED, dt)
            if tick(self.q, dt) is False:
                return False
        return True
