"""Grasp assist for the demo scenes (simulation only).

Grasping from webcam hand tracking alone is unreliable:
  - forward/back comes from monocular hand depth, the noisiest signal (~2.5 cm std);
  - closing the fingers moves the hand, which shifts the gripper target by a few cm exactly when
    the jaws close;
  - the gripper site is on the fixed fingertip, not between the jaws, so aiming the site at an
    object puts a jaw on top of it.

This retargeter keeps the clutch + IK mapping of IKRetargeter but leaves only position and pinch
to the user:
  - the gripper points straight down and the wrist roll is chosen automatically;
  - snap: within SNAP_R of an object the jaws are pulled over its centre and aligned with its
    faces (fully locked inside SNAP_FULL; the lock is sticky, see STICKY);
  - height stop: when locked, the fingertips stop at grasp height; while carrying, a held object
    stops just above any object it overlaps (stacking);
  - the gripper is binary with hysteresis, and the arm holds still from the moment the fingers
    start to close until FREEZE_S after the gripper switches (hand drift is absorbed into the
    clutch offset);
  - auto-grab: pinching near an object first moves the jaws over it and down to grasp height,
    then closes;
  - after a release the jaws open only partially until the hand moves away, so they don't knock
    the released object off a stack.
"""
from collections import deque

import numpy as np

import config
from mapping.ik import IKSolver
from mapping.retarget import IKRetargeter
from .autopilot import DOWN, GRASP_DEPTH, MARGIN, MIN_SITE_Z, PAD_FACE, RELEASE, Autopilot, _wrap_half

SNAP_R = 0.050            # m, jaw centre to object centre (horizontal) where snapping starts
SNAP_FULL = 0.025         # m, fully locked inside this
STICKY = 0.020            # m, once fully locked, the lock zone grows by this (lets go only beyond 7 cm),
                          # so the hand drifting as you start to pinch can't pull the jaws off
Z_DEAD = 0.015            # m, locked: the hand may rise this much above the grasp height before the
                          # gripper follows (pinching also lifts the hand a little)
SNAP_ABOVE = 0.08         # m, snapping fades out when the fingertips are this far above the object top
JAW_C = 0.012             # m, approx. jaw centre from the site along the closing axis (open gripper)
FREEZE_S = 0.5            # s
PINCH_CLOSE = 0.35        # pinch ratio below -> close
PINCH_OPEN = 0.50         # pinch ratio above -> open
PRE_FRAC = 0.75           # locked + open: pinch drops below this fraction of your recent open-hand
                          # level -> the arm holds still already (fingers moving = hand moving)
CLEAR = 0.015             # m, height stop above an object top while only partly locked
STACK_GAP = 0.004         # m, held object bottom above the object it's being placed on


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class GraspAssistRetargeter(IKRetargeter):
    name = "ik"

    def __init__(self, sim, solver: IKSolver | None = None):
        super().__init__(solver)
        self.sim = sim
        self.enabled = True
        self.helper = Autopilot(sim, self.ik)        # grasp geometry (options, half-widths)
        self.objects = {o.name: o for o in sim.scene.objects}
        m = sim.model
        self._pads = {m.geom("pad_fixed").id, m.geom("pad_moving").id}
        self._obj_geom = {m.geom(f"{n}_geom").id: n for n in self.objects}
        self.grip_closed = False
        self._grab = []
        self.held = None
        self.lock = (None, 0.0)                      # (object name, weight 0..1)
        self._locked = None                          # object in the sticky (fully locked) state
        self.jaw_centre = None

    # ------------------------------------------------------------------ helpers
    def _axis(self, q):
        """Horizontal unit closing axis of the jaws at q."""
        self.ik._set(q)
        a = self.ik.data.site_xmat[self.ik._site].reshape(3, 3)[:, 2].copy()
        a[2] = 0.0
        n = np.linalg.norm(a)
        return a / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])

    def _yaw(self, q):
        a = self._axis(q)
        return np.arctan2(a[1], a[0])

    def _roll_for(self, name, q):
        """Wrist roll that lines the jaws up with `name`'s faces (least roll change)."""
        y0 = self._yaw(q)
        t = q.copy()
        t[4] += 0.05
        sgn = np.sign(_wrap_half(self._yaw(t) - y0)) or 1.0
        best = None
        for ax_yaw, _ in self.helper.grasp_options(name):
            r = q[4] + sgn * _wrap_half(ax_yaw - y0)
            if best is None or abs(r - q[4]) < abs(best - q[4]):
                best = r
        return float(np.clip(best, self.ik.lower[4], self.ik.upper[4]))

    def _half(self, name, q):
        """Object half-width along the closing axis (for centring the jaws)."""
        a = self._yaw(q)
        opts = self.helper.grasp_options(name)
        return min(opts, key=lambda o: abs(_wrap_half(o[0] - a)))[1]

    def _held_object(self):
        if not self.grip_closed:
            return None
        d = self.sim.data
        for c in d.contact[:d.ncon]:
            for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self._pads and other in self._obj_geom:
                    return self._obj_geom[other]
        return None

    @staticmethod
    def _top(o, p):
        from .scenes import _resting_z
        return p[2] + _resting_z(o)

    # ------------------------------------------------------------------ retargeter
    def _on_engage(self):
        super()._on_engage()
        self.offset = np.zeros(3)
        self.freeze_until = -np.inf
        self.grip_closed = self.q_ref[5] < 0.5 * (config.GRIPPER_OPEN + config.GRIPPER_CLOSED)
        self.held = self._held_object()
        self.lock = (None, 0.0)
        self.roll_rest = self.q_ref[4]
        self._reanchor = False
        self._frozen = (self.target_pos.copy(), self.q_ref[4])
        self.held_rel = None
        self._locked = None
        self._release_pt = None
        self._pre = None
        self._pinch_hist = deque()
        self._grab = []

    def _grasp_target(self, name, q):
        """Site target + wrist roll for gripping `name` top-down with the jaws centred on it."""
        p = self.sim.data.body(name).xpos
        qq = q.copy()
        qq[4] = self._roll_for(name, q)
        axis = self._axis(qq)
        xy = p[:2] - (self._half(name, qq) - PAD_FACE + MARGIN) * axis[:2]
        return np.r_[xy, max(p[2] - GRASP_DEPTH, MIN_SITE_Z)], qq[4]

    def __call__(self, feats):
        if not self.enabled:
            return super().__call__(feats)
        assert self.engaged, "call engage() first"
        t = feats.timestamp
        s = self.signal(feats)
        self.last_signal = s
        hand = self.ref_ee + self.offset + config.POS_SCALE * (config.CAM_TO_ROBOT @ s[:3])
        q = self._q_last.copy()

        # gripper: binary with hysteresis; each switch freezes the arm exactly where it is
        if (not self.grip_closed and s[5] < PINCH_CLOSE) or (self.grip_closed and s[5] > PINCH_OPEN):
            self.grip_closed = not self.grip_closed
            self.freeze_until = t + FREEZE_S
            self._frozen = (self.target_pos.copy(), q[4])
            self._reanchor = True
            if not self.grip_closed:
                self.held_rel = None
                self._grab = []
                if self.held:                       # put something down: no snapping until you lift /
                    self._release_pt = self.target_pos.copy()   # move away (open jaws vs. the stack)
            self._pre = None
            name, w = self.lock
            if self.grip_closed and self.held is None and name is not None and w > 0.3:
                # auto-grab: pinched near an object -> centre over it, go down to grasp height, then close
                tgt, roll = self._grasp_target(name, q)
                o, p = self.objects[name], self.sim.data.body(name).xpos
                above = np.r_[tgt[:2], max(self.target_pos[2], self._top(o, p) + CLEAR)]
                self._grab = [[above, roll, t], [tgt, roll, None]]
        if self._grab:
            wp = self._grab[0]
            wp[2] = t if wp[2] is None else wp[2]
            if np.linalg.norm(self.sim.ee_position() - wp[0]) < 0.004 or t - wp[2] > 1.2:
                self._grab.pop(0)
                if not self._grab:
                    self.freeze_until = t + FREEZE_S        # arrived: now close
                    self._frozen = (wp[0].copy(), wp[1])
            if self._grab:
                return self._finish(q, self._grab[0][0].copy(), self._grab[0][1])
        if t < self.freeze_until:
            target, roll = self._frozen
            return self._finish(q, target, roll)

        # early hold: locked on an object and the fingers start to close
        self._pinch_hist.append((t, s[5]))
        while self._pinch_hist[0][0] < t - 1.0:
            self._pinch_hist.popleft()
        open_level = max(p for _, p in self._pinch_hist)
        if (self._pre is None and not self.grip_closed and self._locked is not None and self.held is None
                and s[5] < PRE_FRAC * open_level):
            self._pre = (self.target_pos.copy(), q[4])
        if self._pre is not None:
            if s[5] < 0.9 * open_level:
                return self._finish(q, *self._pre)
            self._frozen, self._reanchor, self._pre = self._pre, True, None   # changed mind: carry on
        if self._reanchor:
            # clutch re-anchor: hand drift during the freeze (and the snap offset) is absorbed, so the
            # arm continues from exactly where it stopped
            self.offset += self._frozen[0] - hand
            hand = self._frozen[0].copy()
            self._reanchor = False

        unclamped = hand
        hand = np.clip(hand, config.EE_BOX_MIN, config.EE_BOX_MAX)
        self.clamped = np.sign(unclamped - hand).astype(int)
        self.offset += hand - unclamped                  # no wind-up past the workspace edge

        self.held = self._held_object()
        if self.held and self.held_rel is None:
            self.held_rel = self.sim.data.body(self.held).xpos - self.target_pos
        jc = hand + JAW_C * self._axis(q)

        # pick the snap object (none while closed on nothing)
        best, w, best_d = None, 0.0, np.inf
        rp = self._release_pt
        if rp is not None and (np.linalg.norm(hand[:2] - rp[:2]) > SNAP_R or hand[2] > rp[2] + 0.03):
            self._release_pt = rp = None
        if rp is None and not (self.grip_closed and self.held is None):
            ref = jc if self.held is None else hand + self.held_rel
            for n, o in self.objects.items():
                if n == self.held:
                    continue
                p = self.sim.data.body(n).xpos
                d = np.linalg.norm(ref[:2] - p[:2])
                grow = STICKY if n == self._locked else 0.0
                wn = _smooth((SNAP_R + grow - d) / (SNAP_R - SNAP_FULL))
                wn *= _smooth((self._top(o, p) + SNAP_ABOVE - hand[2]) / 0.03)
                if wn > w or (wn == w and wn > 0 and d < best_d):
                    best, w, best_d = n, wn, d
        if w >= 0.999:
            self._locked = best
        elif self._locked != best:
            self._locked = None

        target, roll = hand.copy(), q[4]
        if best is not None:
            o, p = self.objects[best], self.sim.data.body(best).xpos.copy()
            top = self._top(o, p)
            if self.held is None:                        # approach: centre jaws, align wrist, height stop
                roll = self.roll_rest + w * (self._roll_for(best, q) - self.roll_rest)
                q[4] = roll
                axis = self._axis(q)
                site_xy = p[:2] - (self._half(best, q) - PAD_FACE + MARGIN) * axis[:2]
                target[:2] = hand[:2] + w * (site_xy - hand[:2])
                grasp_z = max(p[2] - GRASP_DEPTH, MIN_SITE_Z)
                target[2] = max(hand[2] - w * Z_DEAD, grasp_z + (1 - w) * (top + CLEAR - grasp_z))
            else:                                        # carrying: centre over the object below
                target[:2] = hand[:2] + w * (p[:2] - self.held_rel[:2] - hand[:2])
                held_half = self._top(self.objects[self.held], np.zeros(3))
                stop = top + STACK_GAP + held_half - self.held_rel[2]
                if best_d < 2 * SNAP_FULL:               # footprints overlap: never lower it onto an edge
                    target[2] = max(target[2], stop)
        elif not self.grip_closed:
            self.roll_rest = roll                        # free and open: wrist stays where it is
        self.lock = (best, w)
        return self._finish(q, target, roll)

    def _finish(self, q, target, roll):
        self.target_pos = target
        q[4] = roll
        q, self.last_info = self.ik.solve(q, target, DOWN)
        q[4] = roll
        if self.grip_closed and not self._grab:
            q[5] = config.GRIPPER_CLOSED
        else:   # just released: open only a little (a full swing of the moving jaw knocks the object
                # off a stack); fully open once you lift or move away
            q[5] = RELEASE if self._release_pt is not None else config.GRIPPER_OPEN
        self._q_last = q.copy()
        self.jaw_centre = target + JAW_C * self._axis(q)
        return q

    # ------------------------------------------------------------------ HUD / viewer
    def hud(self) -> str:
        if not self.enabled:
            return "assist OFF (g to turn on)"
        name, w = self.lock
        parts = ["assist ON (g)"]
        if self.held:
            parts.append(f"holding {self.held}")
        if name:
            parts.append(("LOCKED on " if w > 0.99 else "snapping to ") + name +
                         (" - push down, then pinch" if not self.held and w > 0.99 else ""))
        elif not self.held:
            parts.append("move over an object")
        if self._grab:
            parts.append("auto-grab: going down...")
        elif self.grip_closed and not self.held:
            parts.append("gripper closed on nothing - open hand")
        return "   ".join(parts)

    def markers(self):
        """Viewer markers for SimArm.show_target_marker(extra=...): drop line from the jaw centre + highlight of the snap object."""
        if not self.enabled or self.jaw_centre is None:
            return []
        out = []
        jc = self.jaw_centre
        out.append(("line", jc, np.array([jc[0], jc[1], 0.0005]), 0.002, (1.0, 1.0, 1.0, 0.6)))
        out.append(("sphere", np.array([jc[0], jc[1], 0.001]), 0.006, (1.0, 1.0, 1.0, 0.8)))
        name, w = self.lock
        if name:
            p = self.sim.data.body(name).xpos
            rgba = (0.2, 1.0, 0.3, 0.35) if w > 0.99 else (1.0, 0.85, 0.1, 0.25)
            if self.held:
                rgba = (0.3, 0.6, 1.0, 0.3)
            out.append(("sphere", p, 0.028, rgba))
        return out
