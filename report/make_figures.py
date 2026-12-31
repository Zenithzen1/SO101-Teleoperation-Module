"""Generate every figure + metrics.json used by the project report, from fresh runs of the code.

    python report/make_figures.py        (from the repository root, armteleop env)

Nothing here is hand-entered: plots and numbers come from running the actual modules.
The "before fixes" pipeline curve is a faithful reconstruction of the pre-fix code paths
(per-joint rate clipping, no pitch slew limit, fallback restarted from the failed solve).
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.features import FeatureExtractor  # noqa: E402
from mapping.filters import OneEuroFilter, rate_limit  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402
from mapping.retarget import IKRetargeter  # noqa: E402
from vision.hand_tracker import HAND_CONNECTIONS  # noqa: E402
from vision.synthetic import _CANON, make_observation, rot  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
METRICS = {}

C = dict(blue="#2563eb", orange="#ea580c", green="#16a34a", red="#dc2626", purple="#7c3aed",
         gray="#6b7280", light="#e5e7eb", dark="#111827", teal="#0d9488", amber="#d97706")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  wrote", name)


# =============================================================================== diagrams
def box(ax, x, y, w, h, title, sub="", fc="#eff6ff", ec=C["blue"], fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2 + (0.12 if sub else 0), title, ha="center", va="center",
            fontsize=fs, weight="bold", color=C["dark"])
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center", fontsize=7, color="#374151")


def arrow(ax, p, q, text="", color=C["dark"], off=(0, 0.1), style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, lw=1.3, color=color, ls=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="bottom",
                fontsize=6.8, color="#374151", style="italic")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.grid(False)
    # perception lane
    ax.add_patch(Rectangle((0.05, 2.45), 9.9, 2.05, fc="#f8fafc", ec=C["light"], lw=1))
    ax.text(0.15, 4.36, "PERCEPTION  (background thread, ~30 Hz)", fontsize=7.5, color=C["gray"], weight="bold")
    ax.add_patch(Rectangle((0.05, 0.1), 9.9, 2.25, fc="#fffbeb", ec=C["light"], lw=1))
    ax.text(0.15, 2.2, "CONTROL  (main loop, 100 Hz)", fontsize=7.5, color=C["gray"], weight="bold")

    box(ax, 0.3, 3.1, 1.3, 0.9, "Webcam", "640x480, mirrored", fc="#f1f5f9", ec=C["gray"])
    box(ax, 2.2, 3.1, 1.95, 0.9, "HandTracker", "MediaPipe HandLandmarker\n21 landmarks (2D + 3D)")
    box(ax, 4.75, 3.1, 1.85, 0.9, "FeatureExtractor", "PnP position, hand\nframe, pinch ratio")
    box(ax, 7.2, 3.1, 2.5, 0.9, "Retargeter", "clutch + One-Euro filter\nJoint map (v1) | IK map (v2)",
        fc="#f5f3ff", ec=C["purple"])
    for x0, x1, lab in ((1.6, 2.2, "frame"), (4.15, 4.75, "landmarks"), (6.6, 7.2, "features")):
        arrow(ax, (x0, 3.55), (x1, 3.55))
        ax.text((x0 + x1) / 2, 3.3, lab, ha="center", fontsize=6.8, color="#374151", style="italic")

    box(ax, 7.2, 1.15, 2.5, 0.85, "Rate limiter", "synchronised, per-joint\nmax speed (rad/s)", fc="#fef2f2", ec=C["red"])
    box(ax, 3.9, 1.15, 2.5, 0.85, "Arm interface", "set_targets / get_positions\nupdate / is_running",
        fc="#ecfdf5", ec=C["green"])
    arrow(ax, (8.45, 3.1), (8.45, 2.0))
    ax.text(8.55, 2.5, "q_goal (6 joints)", fontsize=6.8, color="#374151", style="italic")
    arrow(ax, (7.2, 1.57), (6.4, 1.57))
    ax.text(6.8, 1.65, "q_cmd", ha="center", fontsize=6.8, color="#374151", style="italic")

    impl = [("SimArm", "MuJoCo twin, 500 Hz physics", 1.55), ("RealArm", "Feetech STS3215 bus", 0.9),
            ("MultiArm", "real + twin, same commands", 0.25)]
    for name, sub, y in impl:
        box(ax, 0.3, y, 2.4, 0.52, name, sub, fc="#ecfdf5", ec=C["green"], fs=8)
        arrow(ax, (3.9, 1.57), (2.7, y + 0.26), style="-|>", ls="--", color=C["green"])
    ax.text(3.3, 2.05, "implemented by", fontsize=6.8, color=C["green"], ha="center", style="italic")
    box(ax, 7.2, 0.25, 2.5, 0.6, "UI + keys + logger", "OpenCV window 30 Hz, .npz logs", fc="#f1f5f9",
        ec=C["gray"], fs=8)
    ax.text(5.0, 2.7, "latest() is non-blocking: the control loop never waits for the camera",
            fontsize=7, color=C["gray"], ha="center", style="italic")
    save(fig, "architecture")


def fig_threads():
    fig, ax = plt.subplots(figsize=(10, 2.5))
    T = 0.1
    rows = [("Camera + MediaPipe thread", 1 / 30, 0.026, C["blue"]),
            ("Control loop (retarget, limit, command)", 1 / 100, 0.0015, C["orange"]),
            ("Physics mj_step x5 (2 ms each)", 1 / 100, 0.0006, C["green"]),
            ("MuJoCo viewer sync", 1 / 60, 0.001, C["purple"]),
            ("OpenCV UI + keys", 1 / 30, 0.002, C["gray"])]
    for i, (name, period, dur, col) in enumerate(rows):
        y = len(rows) - 1 - i
        t = 0.0
        while t < T:
            ax.add_patch(Rectangle((t, y - 0.3), dur, 0.6, fc=col, ec="none", alpha=0.85))
            t += period
        ax.text(-0.002, y, name, ha="right", va="center", fontsize=8)
    ax.set_xlim(0, T)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xlabel("time (s) - 100 ms window, schematic")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    save(fig, "threads")


def fig_frames():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax in axs:
        ax.set_xlim(-1.4, 1.6)
        ax.set_ylim(-1.3, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")

    def triad(ax, o, vecs, labels, cols):
        for v, lab, c in zip(vecs, labels, cols):
            ax.annotate("", xy=(o[0] + v[0], o[1] + v[1]), xytext=o,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
            ax.text(o[0] + 1.15 * v[0], o[1] + 1.15 * v[1], lab, color=c, ha="center", va="center", fontsize=9,
                    weight="bold")
    triad(axs[0], (0, 0), [(1, 0), (0, -1), (0.55, 0.55)], ["+x right", "+y down", "+z away"],
          [C["red"], C["green"], C["blue"]])
    axs[0].set_title("Camera frame\n(OpenCV / MediaPipe, mirrored image)")
    triad(axs[1], (0, 0), [(-0.55, -0.55), (1, 0), (0, 1)], ["+x forward\n(toward you)", "+y left of robot\n(screen right)",
                                                             "+z up"], [C["red"], C["green"], C["blue"]])
    axs[1].set_title("Robot frame\n(MuJoCo world, default viewer camera)")
    fig.text(0.5, 0.0, "CAM_TO_ROBOT:  x_r = -z_c   y_r = x_c   z_r = -y_c   "
             "(hand toward camera -> gripper toward you; right -> screen right; up -> up)",
             ha="center", fontsize=8, color=C["dark"])
    save(fig, "frames")


# =============================================================================== twin renders
def fig_renders():
    m = mujoco.MjModel.from_xml_path(str(config.SCENE_XML))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 420, 520)
    poses = [("HOME  [0, -1, 1, 0.5, 0, 0]", config.HOME_POSE, None),
             ("q = 0 (calibration pose)", np.zeros(6), None),
             ("IK target reached (0.22, 0.18, 0.10)", None, np.array([0.22, 0.18, 0.10]))]
    ik = IKSolver()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
    for ax, (title, q, target) in zip(axs, poses):
        if q is None:
            q, _ = ik.solve(config.HOME_POSE, target, ik.fk(config.HOME_POSE)[1])
            q[5] = 0.8
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 135, -22, 0.62
        cam.lookat[:] = [0.15, 0.03, 0.13]
        r.update_scene(d, camera=cam)
        if target is not None:
            scn = r.scene
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.014, 0, 0]),
                                target, np.eye(3).flatten(), np.array([1, 0.3, 0.1, 0.9], np.float32))
            scn.ngeom += 1
        ax.imshow(r.render())
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")
    save(fig, "renders")


def fig_workspace(sim: SimArm):
    m, d = sim.model, mujoco.MjData(sim.model)
    rng = np.random.default_rng(0)
    pts, free = [], []
    for _ in range(6000):
        q = np.array([rng.uniform(lo, hi) for lo, hi in zip(sim.lower[:5], sim.upper[:5])] + [0.0])
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        pts.append(d.site(config.EE_SITE).xpos.copy())
        free.append(d.ncon == 0)
    pts, free = np.array(pts), np.array(free)
    METRICS["workspace"] = {"samples": len(pts), "collision_free_frac": float(free.mean()),
                            "min": pts[free].min(0).round(3).tolist(), "max": pts[free].max(0).round(3).tolist()}
    home = SimArm.__new__(SimArm)  # just FK of HOME via IK solver
    ee_home = IKSolver().fk(config.HOME_POSE)[0]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (i, j, lab) in zip(axs, ((0, 1, ("x forward (m)", "y left (m)")), (0, 2, ("x forward (m)", "z up (m)")))):
        ax.scatter(pts[~free, i], pts[~free, j], s=2, c=C["light"], label="in collision")
        ax.scatter(pts[free, i], pts[free, j], s=2, c=C["blue"], alpha=0.35, label="reachable, collision-free")
        lo, hi = config.EE_BOX_MIN, config.EE_BOX_MAX
        ax.add_patch(Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], fill=False, ec=C["orange"], lw=1.8,
                               label="teleop target box"))
        ax.plot(ee_home[i], ee_home[j], "*", ms=12, c=C["red"], label="HOME gripper")
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
        ax.set_aspect("equal")
    axs[0].set_title("Top view")
    axs[1].set_title("Side view")
    leg = axs[1].legend(loc="upper left", fontsize=7)
    for h in leg.legend_handles[:2]:
        h.set_sizes([25])
    del home
    save(fig, "workspace")


# =============================================================================== phase 1
def settle(ts, qs, target, tol):
    err = np.abs(qs - target)
    ok = (err < tol).all(1)
    bad = np.flatnonzero(~ok)
    if len(bad) == 0:
        return err[-1], 0.0
    if bad[-1] == len(ok) - 1:
        return err[-1], float("inf")
    return err[-1], float(ts[bad[-1] + 1])


def phase1(sim: SimArm):
    H = config.HOME_POSE
    poses = [("home", H.copy())]
    for j, name in enumerate(config.JOINT_NAMES):
        for tag in ("+", "-"):
            limit = sim.upper[j] if tag == "+" else sim.lower[j]
            for frac in (0.8, 0.6, 0.4, 0.2):
                q = H.copy()
                q[j] = H[j] + frac * (limit - H[j])
                if not sim.contacts_at(q):
                    break
            poses.append((f"{name} {tag}" + ("" if frac == 0.8 else f" ({int(frac * 100)}%)"), q))
    poses += [("zero (stretched)", np.zeros(6)), ("reach left low", np.array([0.9, 0.0, 0.5, 0.9, 0.0, 0.8])),
              ("reach right high", np.array([-0.9, -1.2, 0.4, -0.3, 1.0, 0.2])),
              ("tucked", np.array([0.0, -1.5, 1.5, 0.6, 0.0, 0.0])), ("home", H.copy())]
    sim.reset(H)
    rows, traces = [], {}
    for name, q in poses:
        sim.set_targets(q)
        tgt = sim.get_targets()
        q_start = sim.get_positions()
        ts, qs = [], []
        for k in range(1000):  # 2 s
            sim.step(1)
            ts.append((k + 1) * sim.dt)
            qs.append(sim.get_positions())
        ts, qs = np.array(ts), np.array(qs)
        e, t_s = settle(ts, qs, tgt, 0.02)
        rows.append({"pose": name, "final_err": e.round(5).tolist(), "max_err": float(e.max()), "settle": t_s,
                     "pass": bool(e.max() < 0.02 and t_s <= 1.0)})
        traces[name] = (ts, qs, tgt, q_start)
    METRICS["phase1"] = rows

    # step responses
    fig, axs = plt.subplots(2, 2, figsize=(9, 5))
    sel = [("shoulder_pan -", 0), ("shoulder_lift -", 1), ("elbow_flex -", 2), ("wrist_roll -", 4)]
    for ax, (name, j) in zip(axs.flat, sel):
        ts, qs, tgt, q0 = traces[name]
        ax.axhspan(tgt[j] - 0.02, tgt[j] + 0.02, color=C["green"], alpha=0.15, label="±0.02 rad tolerance")
        ax.axhline(tgt[j], color=C["green"], lw=1, ls="--", label="target")
        ax.plot(ts, qs[:, j], color=C["blue"], lw=1.6, label="measured")
        others = [k for k in range(5) if k != j]
        ax.plot(ts, np.abs(qs[:, others] - tgt[others]).max(1) + tgt[j], color=C["gray"], lw=0.8, alpha=0.6,
                label="other joints' max error (offset)")
        r = next(rr for rr in rows if rr["pose"] == name)
        ax.axvline(r["settle"], color=C["orange"], lw=1, ls=":")
        ax.text(r["settle"] + 0.03, ax.get_ylim()[0] + 0.05 * np.ptp(ax.get_ylim()), f"settled {r['settle']:.2f} s",
                color=C["orange"], fontsize=7.5)
        ax.set_title(f"{config.JOINT_NAMES[j]}: {q0[j]:+.2f} -> {tgt[j]:+.2f} rad")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("angle (rad)")
    axs[0, 0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    save(fig, "step_responses")

    fig, ax = plt.subplots(figsize=(9, 3.4))
    names = [r["pose"] for r in rows]
    st = [r["settle"] for r in rows]
    cols = [C["green"] if r["pass"] else C["red"] for r in rows]
    ax.bar(range(len(rows)), st, color=cols)
    ax.axhline(1.0, color=C["red"], ls="--", lw=1, label="1.0 s requirement")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7)
    ax.set_ylabel("settle time (s)")
    ax2 = ax.twinx()
    ax2.plot(range(len(rows)), [1000 * r["max_err"] for r in rows], "o", color=C["purple"], ms=4,
             label="final max error (mrad)")
    ax2.set_ylabel("final max error (mrad)", color=C["purple"])
    ax2.grid(False)
    ax2.set_ylim(0, 2)
    ax.set_ylim(0, 1.25)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    ax.set_title("Phase 1: all 18 target poses reached (tolerance 0.02 rad = 20 mrad)")
    save(fig, "phase1_summary")


def ik_figs():
    ik = IKSolver()
    _, hp = ik.fk(config.HOME_POSE)
    pts = [("front", [0.28, 0.00, 0.12], 0.0), ("left", [0.22, 0.18, 0.10], 0.0),
           ("right", [0.22, -0.18, 0.10], 0.0), ("high", [0.20, 0.00, 0.30], 0.0),
           ("low far", [0.35, 0.00, 0.04], -0.5)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    res = []
    for (name, p, dp), col in zip(pts, [C["blue"], C["green"], C["orange"], C["purple"], C["red"]]):
        errs = []
        for k in range(0, 31):
            q, info = ik._solve(config.HOME_POSE, np.array(p), hp + dp, max(k, 1)) if k else (config.HOME_POSE, None)
            errs.append(np.linalg.norm(ik.fk(q)[0] - p))
        axs[0].semilogy(range(31), np.maximum(errs, 1e-7) * 1000, color=col, lw=1.5, label=name)
        q, info = ik.solve(config.HOME_POSE, np.array(p), hp + dp)
        res.append({"point": name, "target": p, "pos_err_mm": 1000 * info["pos_err"], "iters": info["iters"],
                    "pitch_err_deg": float(np.degrees(info["pitch_err"])), "pitch_dropped": bool(info.get("pitch_dropped"))})
    axs[0].set_xlabel("iteration (cold start from HOME)")
    axs[0].set_ylabel("position error (mm)")
    axs[0].set_title("IK convergence (prioritised DLS)")
    axs[0].legend(fontsize=7)
    METRICS["ik"] = res

    # timing
    rng = np.random.default_rng(3)
    t0 = time.perf_counter()
    n = 300
    q = config.HOME_POSE.copy()
    ee0 = ik.fk(q)[0]
    for i in range(n):
        tgt = np.clip(ee0 + rng.normal(0, 0.01, 3), config.EE_BOX_MIN, config.EE_BOX_MAX)
        q, _ = ik.solve(q, tgt, hp)
    METRICS["ik_warm_ms"] = 1000 * (time.perf_counter() - t0) / n

    names = [r["point"] for r in res]
    shown = [max(r["pos_err_mm"], 2e-4) for r in res]   # floor so sub-0.0002 mm errors stay visible
    axs[1].bar(names, shown, color=C["blue"])
    axs[1].set_ylabel("final position error (mm)")
    axs[1].set_yscale("log")
    axs[1].set_ylim(1e-4, 30)
    axs[1].axhline(5, color=C["red"], ls="--", lw=1, label="5 mm requirement")
    for i, r in enumerate(res):
        val = "< 0.0002 mm" if r["pos_err_mm"] < 2e-4 else f"{r['pos_err_mm']:.3f} mm"
        axs[1].text(i, shown[i] * 1.6, f"{val}\n{r['iters']} it" + ("\npitch relaxed" if r["pitch_dropped"] else ""),
                    ha="center", fontsize=6.5)
    axs[1].set_title("IK accuracy (cold start)")
    axs[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "ik")


# =============================================================================== perception
def fig_hand():
    pts = _CANON.copy()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    for a, b in HAND_CONNECTIONS:
        ax.plot(pts[[a, b], 0], -pts[[a, b], 1], color=C["gray"], lw=1.5)
    used = {0: "wrist", 4: "thumb tip", 5: "index MCP", 8: "index tip", 9: "middle MCP", 17: "pinky MCP"}
    for i, p in enumerate(pts):
        u = i in used
        ax.plot(p[0], -p[1], "o", ms=7 if u else 4, color=C["red"] if u else C["blue"], zorder=3)
        ax.text(p[0] + 0.004, -p[1] + 0.003, str(i), fontsize=6.5, color=C["dark"])
    label_at = {0: (0.035, -0.012), 4: (0.085, 0.065), 5: (0.06, 0.112), 8: (0.05, 0.185),
                9: (-0.015, 0.125), 17: (-0.085, 0.06)}
    for i, lab in used.items():
        ax.annotate(lab, (pts[i, 0], -pts[i, 1]), xytext=label_at[i], fontsize=7, color=C["red"],
                    arrowprops=dict(arrowstyle="-", color=C["red"], lw=0.6))
    ax.annotate("", xy=(pts[9, 0], -pts[9, 1]), xytext=(pts[0, 0], -pts[0, 1]),
                arrowprops=dict(arrowstyle="-|>", color=C["green"], lw=2.2))
    ax.text(-0.012, 0.03, "finger axis", color=C["green"], fontsize=7.5, rotation=90)
    ax.annotate("", xy=(pts[5, 0], -pts[5, 1]), xytext=(pts[17, 0], -pts[17, 1]),
                arrowprops=dict(arrowstyle="-|>", color=C["orange"], lw=2.2))
    ax.text(-0.03, 0.068, "across axis", color=C["orange"], fontsize=7.5)
    ax.plot(pts[[4, 8], 0], -pts[[4, 8], 1], ls="--", color=C["purple"], lw=1.4)
    ax.text(0.052, 0.14, "pinch\ndistance", color=C["purple"], fontsize=7.5)
    ax.set_xlim(-0.1, 0.13)
    ax.set_ylim(-0.025, 0.2)
    ax.set_aspect("equal")
    ax.set_title("21 MediaPipe landmarks; red = used by features")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)

    # PnP accuracy vs noise
    ax = axs[1]
    rng = np.random.default_rng(0)
    noise = [0, 0.5, 1, 2, 3]
    out = {}
    for z, col in ((0.35, C["green"]), (0.5, C["blue"]), (0.7, C["orange"])):
        means, p95 = [], []
        for nz in noise:
            e = []
            for _ in range(150):
                pos = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.07, 0.07), z])
                R = rot("x", rng.uniform(-0.5, 0.5)) @ rot("y", rng.uniform(-0.5, 0.5)) @ rot("z", rng.uniform(-0.4, 0.4))
                f = FeatureExtractor()(make_observation(pos, R, noise_px=nz, rng=rng))
                e.append(np.linalg.norm(f.position - pos))
            means.append(1000 * np.mean(e))
            p95.append(1000 * np.percentile(e, 95))
        ax.plot(noise, means, "o-", color=col, label=f"mean, hand at {z:.2f} m")
        ax.plot(noise, p95, "s--", color=col, alpha=0.6, label=f"p95, {z:.2f} m")
        out[str(z)] = {"noise_px": noise, "mean_mm": np.round(means, 2).tolist(), "p95_mm": np.round(p95, 2).tolist()}
    METRICS["pnp"] = out
    ax.set_xlabel("landmark noise (px, std)")
    ax.set_ylabel("3D position error (mm)")
    ax.set_title("Hand position from solvePnP (synthetic, known truth)")
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    save(fig, "hand_features")


def fig_one_euro():
    fs = 30.0
    t = np.arange(0, 5, 1 / fs)
    truth = np.where(t < 2, 0.0, np.where(t < 2.4, 0.10 * (t - 2) / 0.4, 0.10))
    truth = truth + np.where(t > 3.5, 0.03 * np.sin(2 * np.pi * 0.5 * (t - 3.5)), 0)
    rng = np.random.default_rng(2)
    raw = truth + rng.normal(0, 0.003, len(t))
    oe = OneEuroFilter(config.ONE_EURO_MIN_CUTOFF[0], config.ONE_EURO_BETA[0], config.ONE_EURO_D_CUTOFF)
    f1 = np.array([oe(x, tt) for x, tt in zip(raw, t)])
    ema, a, e_ = [], 0.15, raw[0]
    for x in raw:
        e_ = e_ + a * (x - e_)
        ema.append(e_)
    ema = np.array(ema)
    still = t < 2
    move = (t > 2) & (t < 2.6)
    METRICS["one_euro"] = {
        "raw_jitter_mm": 1000 * float(np.std(raw[still])), "oe_jitter_mm": 1000 * float(np.std(f1[still])),
        "ema_jitter_mm": 1000 * float(np.std(ema[still])),
        "oe_move_err_mm": 1000 * float(np.abs(f1[move] - truth[move]).max()),
        "ema_move_err_mm": 1000 * float(np.abs(ema[move] - truth[move]).max())}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax in axs:
        ax.plot(t, 100 * raw, color=C["light"], lw=1.2, label="raw (3 mm noise)")
        ax.plot(t, 100 * truth, color=C["dark"], lw=1, ls=":", label="true hand")
        ax.plot(t, 100 * ema, color=C["orange"], lw=1.4, label="fixed low-pass (EMA a=0.15)")
        ax.plot(t, 100 * f1, color=C["blue"], lw=1.6, label="One-Euro (config values)")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("hand x (cm)")
    axs[0].legend(fontsize=7, loc="upper left")
    axs[0].set_title("Still -> fast 10 cm move -> slow motion")
    axs[1].set_xlim(1.9, 2.8)
    axs[1].set_ylim(-1, 11.5)
    axs[1].set_title("Zoom: the move")
    fig.tight_layout()
    save(fig, "one_euro")


def fig_rate_limit():
    ik = IKSolver()
    q0 = config.HOME_POSE.copy()
    q1 = np.array([1.3, -0.3, 0.2, 1.2, 0.0, 0.0])
    dt = 0.01

    def path(sync):
        q, out = q0.copy(), []
        for _ in range(400):
            if sync:
                q = rate_limit(q1, q, config.MAX_JOINT_SPEED, dt)
            else:
                q = q + np.clip(q1 - q, -config.MAX_JOINT_SPEED * dt, config.MAX_JOINT_SPEED * dt)
            out.append(ik.fk(q)[0])
        return np.array(out)
    straight = np.array([ik.fk(q0 + s * (q1 - q0))[0] for s in np.linspace(0, 1, 200)])
    ps, pi = path(True), path(False)

    def dev(p):
        return max(np.min(np.linalg.norm(straight - x, axis=1)) for x in p)
    METRICS["rate_limit_dev_mm"] = {"synchronised": 1000 * dev(ps), "independent": 1000 * dev(pi)}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, (i, j, lab) in zip(axs, ((0, 1, ("x (m)", "y (m)")), (0, 2, ("x (m)", "z (m)")))):
        ax.plot(straight[:, i], straight[:, j], color=C["dark"], ls=":", lw=1.2, label="joint-space straight line")
        ax.plot(pi[:, i], pi[:, j], color=C["red"], lw=1.6, label=f"independent clip (dev {METRICS['rate_limit_dev_mm']['independent']:.0f} mm)")
        ax.plot(ps[:, i], ps[:, j], color=C["green"], lw=1.6, label=f"synchronised (dev {METRICS['rate_limit_dev_mm']['synchronised']:.0f} mm)")
        ax.plot(*straight[0, [i, j]], "o", color=C["dark"])
        ax.plot(*straight[-1, [i, j]], "s", color=C["dark"])
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
    axs[0].set_aspect("equal")
    axs[0].set_title("Gripper path, large move (top view)")
    axs[1].set_title("Side view")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "rate_limit")


# =============================================================================== pipeline
def run_pipeline(variant: str):
    """variant 'final' = current code; 'before' = reconstruction of the pre-fix behaviour."""
    orig_solve, orig_rate = IKSolver.solve, config.IK_PITCH_RATE
    orig_scale, orig_cut = config.POS_SCALE.copy(), config.ONE_EURO_MIN_CUTOFF.copy()
    if variant == "before":
        # the depth settings of that time too (changed after live session 2)
        config.POS_SCALE = np.array([1.0, 1.0, 1.0])
        config.ONE_EURO_MIN_CUTOFF = np.array([1.5, 1.5, 0.8, 1.0, 1.0, 2.0])
        def old_solve(self, q_init, target_pos, target_pitch=None, max_iters=config.IK_MAX_ITERS):
            q, info = self._solve(q_init, target_pos, target_pitch, max_iters)
            if target_pitch is not None and info["pos_err"] > 2e-3:
                q2, info2 = self._solve(q, target_pos, None, max_iters)   # old: restarted from failed q
                if info2["pos_err"] < info["pos_err"]:
                    return q2, info2
            return q, info
        IKSolver.solve = old_solve
        config.IK_PITCH_RATE = 1e9
    try:
        ik = IKSolver()
        arm = SimArm(render=False)
        rt = IKRetargeter(ik)
        fx = FeatureExtractor()
        rng = np.random.default_rng(1)
        base = np.array([0, 0, 0.5])
        rt.engage(fx(make_observation(base)), arm.get_targets())
        ee0 = arm.ee_position()
        dt = 1 / config.CONTROL_HZ
        q_goal = q_cmd = arm.get_targets()
        rec = {k: [] for k in ("t", "desired", "target", "ee", "fk_goal", "fk_cmd")}
        for i in range(int(8.0 / dt)):
            t = i * dt
            a = 2 * np.pi * max(t - 1.0, 0) / 4.0
            hand = base + 0.08 * np.array([np.sin(a), -(1 - np.cos(a)), 0])
            if i % 3 == 0:
                q_goal = rt(fx(make_observation(hand, noise_px=1.0, rng=rng, t=t)))
            if variant == "before":
                q_cmd = q_cmd + np.clip(q_goal - q_cmd, -config.MAX_JOINT_SPEED * dt, config.MAX_JOINT_SPEED * dt)
            else:
                q_cmd = rate_limit(q_goal, q_cmd, config.MAX_JOINT_SPEED, dt)
            arm.set_targets(q_cmd)
            arm.step(round(dt / arm.dt))
            rec["t"].append(t)
            rec["desired"].append(ee0 + config.POS_SCALE * (config.CAM_TO_ROBOT @ (hand - base)))
            rec["target"].append(rt.target_pos.copy())
            rec["ee"].append(arm.ee_position())
            rec["fk_goal"].append(ik.fk(q_goal)[0])
            rec["fk_cmd"].append(ik.fk(q_cmd)[0])
        return {k: np.array(v) for k, v in rec.items()}
    finally:
        IKSolver.solve, config.IK_PITCH_RATE = orig_solve, orig_rate
        config.POS_SCALE, config.ONE_EURO_MIN_CUTOFF = orig_scale, orig_cut


def fig_pipeline():
    fin, bef = run_pipeline("final"), run_pipeline("before")
    out = {}
    for name, r in (("final", fin), ("before", bef)):
        s = r["t"] > 2
        tot = np.linalg.norm(r["ee"] - r["desired"], axis=1)[s]
        lag = np.linalg.norm(r["target"] - r["desired"], axis=1)[s]
        rl = np.linalg.norm(r["fk_goal"] - r["fk_cmd"], axis=1)[s]
        servo = np.linalg.norm(r["ee"] - r["fk_cmd"], axis=1)[s]
        out[name] = {"total_mean_mm": 1000 * tot.mean(), "total_p95_mm": 1000 * np.percentile(tot, 95),
                     "total_max_mm": 1000 * tot.max(), "filter_lag_p95_mm": 1000 * np.percentile(lag, 95),
                     "rate_limit_p95_mm": 1000 * np.percentile(rl, 95), "servo_p95_mm": 1000 * np.percentile(servo, 95)}
    METRICS["pipeline"] = out
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for ax, (name, r, col) in zip(axs[:2], (("before fixes", bef, C["red"]), ("final", fin, C["green"]))):
        s = r["t"] > 1
        ax.plot(r["desired"][s, 1], r["desired"][s, 2], color=C["dark"], ls=":", lw=1.2, label="hand path (desired)")
        ax.plot(r["ee"][s, 1], r["ee"][s, 2], color=col, lw=1.5, label="twin gripper")
        ax.set_aspect("equal")
        ax.set_xlabel("y (m)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"{name}: p95 {out['final' if r is fin else 'before']['total_p95_mm']:.0f} mm")
        ax.legend(fontsize=6.5, loc="center")
    ax = axs[2]
    for name, r, col in (("before fixes", bef, C["red"]), ("final", fin, C["green"])):
        ax.plot(r["t"], 1000 * np.linalg.norm(r["ee"] - r["desired"], axis=1), color=col, lw=1.3, label=name)
    ax.plot(fin["t"], 1000 * np.linalg.norm(fin["target"] - fin["desired"], axis=1), color=C["blue"], lw=1, ls="--",
            label="final: filter lag only")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("gripper error vs hand path (mm)")
    ax.set_title("Synthetic 8 cm circle, 30 fps hand, 100 Hz control")
    ax.set_xlim(1, 8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "pipeline")


# =============================================================================== live sessions
JLO = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385, -0.17453]) + config.JOINT_LIMIT_MARGIN
JHI = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121, 1.74533]) - config.JOINT_LIMIT_MARGIN


def live_logs():
    """Operator sessions = teleop logs longer than 30 s with >15 s engaged (replays/smoke runs excluded)."""
    out = []
    for p in sorted((ROOT / "logs").glob("teleop_*.npz")):
        d = np.load(p)
        if d["t"].size and d["t"][-1] > 30 and d["engaged"].mean() * d["t"][-1] > 15:
            out.append((p, d))
    return out


def session_metrics(p, d):
    t, tgt, eng, qc, qm = d["t"], d["ee_target"], d["engaged"], d["q_cmd"], d["q_meas"]
    ok = ~np.isnan(tgt[:, 0])
    k = 30
    jit = []
    for a in range(3):
        x = tgt[ok, a]
        jit.append(1000 * float(np.std((x - np.convolve(x, np.ones(k) / k, "same"))[k:-k])))
    e = eng.astype(int)
    m = {"file": p.name, "duration_s": float(t[-1]), "engaged_s": float(eng.mean() * t[-1]),
         "segments": int((np.diff(e) == 1).sum() + e[0]),
         "x_clamped_frac": float((np.abs(tgt[ok, 0] - config.EE_BOX_MIN[0]) < 1e-4).mean()),
         "at_limit_frac": dict(zip(config.JOINT_NAMES, np.round(((np.abs(qc - JLO) < 0.01) | (np.abs(qc - JHI) < 0.01))[eng].mean(0), 3).tolist())),
         "jitter_mm": jit, "track_p95_rad": np.percentile(np.abs(qc - qm)[eng], 95, 0).round(4).tolist(),
         "gripper_closed_frac": float((qm[eng, 5] < 0.3).mean())}
    if "hand_pos" in d:   # raw hand data (logged from session 2 on): depth diagnosis
        hp, pinch, sig = d["hand_pos"], d["hand_pinch"], d["signal"]
        seen = ~np.isnan(hp[:, 0])
        still = []
        for a in np.arange(0, t[-1] - 1, 0.5):
            s = (t >= a) & (t < a + 1) & seen
            if s.sum() >= 60 and hp[s, :2].std(0).max() < 0.01:
                still.append((hp[s, :2].std(0).max(), hp[s, 2].std(), np.ptp(hp[s, 2])))
        still = np.array(still)
        z = hp[seen, 2]
        dz = np.abs(np.diff(z))
        dz = dz[dz > 0]
        v = seen & eng
        m["depth"] = {"still_windows": len(still), "lateral_std_mm": 1000 * float(np.median(still[:, 0])),
                      "depth_std_mm": 1000 * float(np.median(still[:, 1])), "depth_std_p90_mm": 1000 * float(np.percentile(still[:, 1], 90)),
                      "depth_range_mm": 1000 * float(np.median(still[:, 2])),
                      "jump_median_mm": 1000 * float(np.median(dz)), "jump_p95_mm": 1000 * float(np.percentile(dz, 95)),
                      "jump_max_mm": 1000 * float(dz.max()),
                      "corr_pitch": float(np.corrcoef(hp[v, 2], sig[v, 3])[0, 1]),
                      "corr_pinch": float(np.corrcoef(hp[v, 2], pinch[v])[0, 1])}
        m["_still"] = still
    return m


def fig_live():
    sessions = live_logs()
    if not sessions:
        return
    ms = [session_metrics(p, d) for p, d in sessions]
    METRICS["live_sessions"] = [{k: v for k, v in m.items() if not k.startswith("_")} for m in ms]
    METRICS["live"] = METRICS["live_sessions"][0]
    p, d = sessions[0]
    t, tgt, eng, qm = d["t"], d["ee_target"], d["engaged"], d["q_meas"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    ax = axs[0]
    for i, (nm, col) in enumerate(zip(("x forward", "y left", "z up"), (C["red"], C["green"], C["blue"]))):
        ax.plot(t, tgt[:, i], color=col, lw=1.3, label=f"target {nm}")
    ax.axhline(config.EE_BOX_MIN[0], color=C["red"], ls="--", lw=0.9)
    ax.text(1, config.EE_BOX_MIN[0] + 0.008, "workspace x lower bound (0.08 m)", color=C["red"], fontsize=7)
    ax.set_ylabel("gripper target (m)")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax.set_title("Live webcam session: IK gripper target while engaged")
    ax = axs[1]
    for j, col in ((1, C["purple"]), (3, C["orange"]), (5, C["teal"])):
        ax.plot(t, qm[:, j], color=col, lw=1.2, label=config.JOINT_NAMES[j])
    ax.set_ylabel("joint (rad)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    for a in axs:
        a.fill_between(t, 0, 1, where=eng, color=C["green"], alpha=0.06, transform=a.get_xaxis_transform())
    fig.tight_layout()
    save(fig, "live_session")

    # ---- depth diagnosis from the first session that logged raw hand data
    dm = next((m for m in ms if "depth" in m), None)
    if dm is None:
        return
    p2, d2 = next((p, d) for p, d in sessions if p.name == dm["file"])
    t2, hp, eng2 = d2["t"], d2["hand_pos"], d2["engaged"]
    e = eng2.astype(int)
    starts = np.flatnonzero(np.diff(e) == 1) + 1
    ends = np.flatnonzero(np.diff(e) == -1) + 1
    a0, a1 = starts[0], ends[0]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.7, 1, 1]})
    ax = axs[0]
    seg = slice(a0, a1)
    for i, (nm, col) in enumerate(zip(("x (right)", "y (down)", "z (depth)"), (C["red"], C["green"], C["blue"]))):
        y = hp[seg, i]
        ax.plot(t2[seg], 100 * (y - np.nanmean(y)), color=col, lw=1.1 if i < 2 else 1.4, label=nm)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("hand position - mean (cm)")
    ax.set_title("Raw hand position, session 2, first engaged stretch")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax = axs[1]
    st = dm["_still"]
    ax.scatter(1000 * st[:, 0], 1000 * st[:, 1], s=14, color=C["blue"], alpha=0.7)
    lim = max(60, 1000 * st[:, 1].max() * 1.1)
    ax.plot([0, lim], [0, lim], ls=":", color=C["gray"], lw=1)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, lim)
    ax.set_xlabel("lateral std in window (mm)")
    ax.set_ylabel("depth std in window (mm)")
    ax.set_title(f"{len(st)} 1-s windows, hand still sideways")
    ax = axs[2]
    labels = ["x target\nat edge", "shoulder_lift\nat limit", "wrist_flex\nat limit"]
    vals = [[100 * m["x_clamped_frac"], 100 * m["at_limit_frac"]["shoulder_lift"], 100 * m["at_limit_frac"]["wrist_flex"]] for m in ms[:2]]
    xx = np.arange(3)
    for j, (v, col, nm) in enumerate(zip(vals, (C["red"], C["green"]), ("session 1", "session 2"))):
        ax.bar(xx + (j - 0.5) * 0.36, v, 0.36, color=col, label=nm)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("% of engaged time")
    ax.set_title("Session 1 vs 2")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "depth_diagnosis")


# =============================================================================== code stats
def code_stats():
    files = sorted([p for p in ROOT.rglob("*.py") if "report" not in p.parts])
    rows = []
    for p in files:
        lines = p.read_text(encoding="utf-8").splitlines()
        code = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
        rows.append({"file": str(p.relative_to(ROOT)).replace("\\", "/"), "lines": len(lines), "code": len(code)})
    METRICS["code"] = rows


def main():
    t0 = time.time()
    print("diagrams");      fig_architecture(); fig_threads(); fig_frames()
    print("renders");       fig_renders()
    sim = SimArm(render=False)
    print("workspace");     fig_workspace(sim)
    print("phase 1");       phase1(sim)
    print("ik");            ik_figs()
    print("perception");    fig_hand(); fig_one_euro(); fig_rate_limit()
    print("pipeline");      fig_pipeline()
    print("live session");  fig_live()
    code_stats()
    METRICS["generated"] = time.strftime("%Y-%m-%d %H:%M")
    METRICS["versions"] = {"python": sys.version.split()[0], "mujoco": mujoco.__version__,
                           "numpy": np.__version__, "matplotlib": matplotlib.__version__}
    try:
        import cv2
        import mediapipe
        METRICS["versions"].update(opencv=cv2.__version__, mediapipe=mediapipe.__version__)
    except Exception:
        pass
    (FIG / "metrics.json").write_text(json.dumps(METRICS, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
