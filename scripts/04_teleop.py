"""Full teleoperation pipeline: webcam hand tracking -> retargeting -> MuJoCo twin (and/or real arm).

    python scripts/04_teleop.py                      # IK mode, twin only
    python scripts/04_teleop.py --mode joint         # v1 joint-space mapping
    python scripts/04_teleop.py --replay logs/hand_x.npz --auto-engage   # no camera needed
    python scripts/04_teleop.py --arm both --port COM3 --log   # real arm + twin, log for sim2real
    python scripts/04_teleop.py --record D:/data/picks        # record from the start, into that folder
    python scripts/04_teleop.py --scene blocks       # objects to grab: blocks | stack | sort | shapes

Keys (camera window must be focused):
    SPACE  engage / disengage (clutch). On engage, your current hand pose is mapped to the arm's
           current pose; only motion after that moves the arm. Disengaged = arm holds still.
    v      start / stop recording. Saves teleop_<stamp>.npz (joints, hand, IK target) and
           hand_<stamp>.npz (raw landmarks, replayable) into the recording folder
    o      choose the recording folder (folder picker, or type a path in the console)
    h      send arm home (while disengaged)
    m      switch mapping mode joint <-> ik (disengages)
    r      (with --scene) put the objects back where they started
    g      (with --scene, twin only) grasp assist on/off (default on, see arm/grasp_assist.py):
           snaps the jaws onto objects, lines the wrist up, stops at grasp height, freezes the arm
           while you pinch / release. You only steer position; hand tilt/twist are ignored.
    q/Esc  quit
Gestures: pinch thumb + index to close the gripper. Hand lost for >0.3 s = auto-disengage.

Threads: camera + MediaPipe run in a background thread (~30 Hz). This main loop runs at 100 Hz:
latest hand -> retarget -> rate limit -> arm.set_targets -> physics/viewer; UI refresh at 30 Hz.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from arm import make_arm  # noqa: E402
from arm.base import MultiArm  # noqa: E402
from arm.sim_arm import SimArm  # noqa: E402
from mapping.features import FeatureExtractor  # noqa: E402
from mapping.filters import rate_limit  # noqa: E402
from mapping.ik import IKSolver  # noqa: E402
from mapping.retarget import make_retargeters  # noqa: E402
from record import SessionRecorder, choose_dir  # noqa: E402


def find_sim(arm) -> SimArm | None:
    if isinstance(arm, SimArm):
        return arm
    if isinstance(arm, MultiArm):
        return next((a for a in arm.mirrors if isinstance(a, SimArm)), None)
    return None


def overlay(frame, lines, engaged):
    """HUD text. `lines` items are str, or (str, BGR colour) to force a colour."""
    engaged_color = (60, 220, 60) if engaged else (200, 200, 200)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 8 + 20 * len(lines)), (0, 0, 0), -1)
    for i, item in enumerate(lines):
        text, color = item if isinstance(item, tuple) else (item, engaged_color if i == 0 else (230, 230, 230))
        cv2.putText(frame, text, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    if engaged:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (60, 220, 60), 4)
    return frame


def report_saved(paths):
    """Print where a finished recording went, and how to replay it."""
    if not paths:
        print("recording stopped: nothing was recorded")
        return
    for p in paths:
        print(f"saved -> {p}")
    hand = next((p for p in paths if p.name.startswith("hand_")), None)
    if hand is not None:
        print(f"replay the hand motion: python scripts/04_teleop.py --replay {hand}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["ik", "joint"], default="ik")
    ap.add_argument("--arm", choices=["sim", "real", "both"], default="sim")
    ap.add_argument("--port", default=None, help="serial port of the real arm (default from calibration/config)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--replay", type=Path, default=None, help="use a recorded hand log instead of the webcam")
    ap.add_argument("--loop", action="store_true", help="with --replay: loop the log instead of stopping at its end")
    ap.add_argument("--auto-engage", action="store_true", help="engage as soon as a hand is seen")
    ap.add_argument("--record", nargs="?", const=str(config.RECORD_DIR), default=None, metavar="DIR",
                    help="record from the start, into DIR (default: logs/). "
                         "The 'v' key toggles recording at run time, 'o' picks another folder")
    ap.add_argument("--log", action="store_true", help="older name for --record (records from the start)")
    ap.add_argument("--headless", action="store_true", help="no MuJoCo viewer")
    ap.add_argument("--no-window", action="store_true", help="no camera window (keys unavailable)")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds")
    ap.add_argument("--scene", default=None,
                    help="demo scene with objects to grab in the twin: blocks | stack | sort | shapes")
    ap.add_argument("--no-assist", action="store_true", help="with --scene: start with grasp assist off")
    args = ap.parse_args()

    if args.scene:
        from arm.scenes import SCENES
        if args.scene not in SCENES:
            ap.error(f"unknown scene {args.scene!r}; choose from {', '.join(SCENES)}")
        if args.arm == "sim":
            # Twin only: let the gripper reach the floor and squeeze small objects. Kept at the
            # conservative defaults whenever a real arm is attached.
            config.EE_BOX_MIN = np.array([*config.EE_BOX_MIN[:2], config.SCENE_EE_Z_MIN])
            config.GRIPPER_CLOSED = config.SCENE_GRIPPER_CLOSED
        else:
            print("note: --scene objects exist only in the twin; real-arm workspace limits unchanged")

    # ---------------------------------------------------------------- setup
    if args.replay:
        from vision.replay import HandReplay
        source = HandReplay(args.replay, loop=args.loop)
    else:
        from vision.hand_tracker import HandTracker
        source = HandTracker(camera_index=args.camera)
    arm = make_arm(args.arm, render=not args.headless, port=args.port, scene=args.scene)
    sim = find_sim(arm)
    home = config.HOME_POSE
    if args.scene and args.arm == "sim":
        home = config.SCENE_HOME_POSE
        sim.reset(home)
    source.start()

    retargeters = make_retargeters(IKSolver())
    assist = None
    if args.scene and args.arm == "sim":
        from arm.grasp_assist import GraspAssistRetargeter
        assist = retargeters["ik"] = GraspAssistRetargeter(sim, retargeters["ik"].ik)
        assist.enabled = not args.no_assist
    mode = args.mode
    fx = FeatureExtractor()

    q_cmd = arm.get_targets().copy()
    q_goal = q_cmd.copy()
    engaged, want_engage = False, args.auto_engage
    last_seq, last_seen, feats = -1, -np.inf, None
    status = "SPACE to engage" if not args.auto_engage else "waiting for hand"
    latency = deque(maxlen=60)
    n_engaged_frames = 0
    rec = SessionRecorder(args.record or config.RECORD_DIR, meta={"arm": args.arm, "scene": args.scene or ""})

    dt_nom = 1.0 / config.CONTROL_HZ
    t0 = last_tick = next_tick = time.perf_counter()
    last_ui, ticks = 0.0, 0

    def do_engage():
        nonlocal engaged, want_engage, status
        retargeters[mode].engage(feats, q_cmd)
        engaged, want_engage, status = True, False, "ENGAGED"

    def do_disengage(reason):
        nonlocal engaged, q_goal, status
        engaged = False
        retargeters[mode].disengage()
        q_goal = q_cmd.copy()     # hold exactly where the arm is being commanded now
        status = reason

    print(__doc__.split("Threads:")[0])
    if args.record or args.log:
        rec.start()
        print(f"recording -> {rec.out_dir}   (v stops, o changes the folder)")
    try:
        while arm.is_running:
            now = time.perf_counter()
            dt = min(now - last_tick, 0.05)
            last_tick = now

            # ---------------------------------------------------- new hand frame?
            obs, frame, seq = source.latest()
            if seq != last_seq:
                last_seq = seq
                if rec.active and not args.replay:
                    rec.add_hand(obs, now)
                if obs is not None:
                    feats = fx(obs)
                    last_seen = now
                    if want_engage and not engaged:
                        do_engage()
                    elif engaged:
                        q_goal = retargeters[mode](feats)
                        latency.append(now - obs.timestamp)
                        n_engaged_frames += 1
                else:
                    feats = None
            if engaged and now - last_seen > config.HAND_LOST_TIMEOUT:
                do_disengage("hand lost -> disengaged (SPACE to re-engage)")
                if args.auto_engage:
                    want_engage = True

            # ---------------------------------------------------- command the arm
            q_cmd = rate_limit(q_goal, q_cmd, config.MAX_JOINT_SPEED, dt)
            arm.set_targets(q_cmd)
            arm.update()
            ee_target = retargeters["ik"].target_pos if (engaged and mode == "ik") else None
            if sim is not None:
                on = assist is not None and assist.enabled and engaged and mode == "ik"
                sim.show_target_marker(None if on else ee_target, extra=assist.markers() if on else ())

            if rec.active:
                rec.add_tick(now, q_goal, q_cmd, arm.get_positions(), engaged,
                             ee_target=ee_target,
                             # raw hand data (camera frame), for diagnosing depth / mapping issues
                             hand_pos=None if feats is None else feats.position,
                             hand_pinch=np.nan if feats is None else feats.pinch,
                             hand_depth_ok=feats is not None and feats.depth_ok,
                             signal=retargeters[mode].last_signal if engaged else None,
                             mode=mode,
                             q_all=arm.get_all_positions() if isinstance(arm, MultiArm) else None)

            # ---------------------------------------------------- UI + keys (30 Hz)
            if not args.no_window and now - last_ui >= 1.0 / config.UI_HZ:
                last_ui = now
                lat_ms = 1000 * np.mean(latency) if latency else float("nan")
                lines = [f"{status}   mode: {mode.upper()}",
                         f"camera {source.fps:4.1f} fps   capture->command {lat_ms:5.1f} ms",
                         "hand: " + ("yes" if feats is not None else "NO") +
                         (f"   pinch {feats.pinch:.2f}" if feats is not None else ""),
                         "SPACE engage  h home  m mode  v rec  o folder  q quit" +
                         ("  r reset" if args.scene else "")]
                if sim is not None and sim.scene is not None:
                    lines.insert(1, f"[{sim.scene.name}] {sim.scene_status()}")
                if assist is not None and mode == "ik":
                    lines.insert(2, assist.hud() if engaged or not assist.enabled else
                                 "assist ON (g) - SPACE to engage, then move over an object")
                if engaged and mode == "ik":
                    rt_ik = retargeters["ik"]
                    s = rt_ik.last_signal
                    lines.append(f"hand since engage: right {100 * s[0]:+5.1f}  up {-100 * s[1]:+5.1f}  "
                                 f"toward cam {-100 * s[2]:+5.1f} cm")
                    edge = {(0, -1): "BACK (move hand toward camera)", (0, 1): "FRONT (move hand away)",
                            (1, -1): "RIGHT", (1, 1): "LEFT", (2, -1): "BOTTOM", (2, 1): "TOP"}
                    hits = [edge[(ax, int(c))] for ax, c in enumerate(rt_ik.clamped) if c != 0]
                    if hits:
                        lines.append("AT WORKSPACE EDGE: " + ", ".join(hits) + " - or re-engage (SPACE x2)")
                    if rt_ik.last_info.get("pitch_dropped"):
                        lines.append("(wrist at limit: pitch not fully reachable)")
                if rec.active:
                    lines.append((f"REC {rec.duration:5.1f} s  {rec.n_ticks} ticks  {rec.n_frames} frames"
                                  f" -> {rec.out_name}", (60, 60, 235)))
                cv2.imshow("teleop", overlay(frame.copy(), lines, engaged))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    if engaged:
                        do_disengage("disengaged (holding)")
                    elif feats is not None:
                        do_engage()
                    else:
                        want_engage, status = True, "show your hand to engage"
                elif key == ord("h") and not engaged:
                    q_goal, status = home.copy(), "going home"
                elif key == ord("r") and sim is not None and sim.scene is not None:
                    sim.reset_objects()
                    status = "objects reset"
                elif key == ord("g") and assist is not None:
                    if engaged:
                        do_disengage("assist toggled - SPACE to engage")
                    assist.enabled = not assist.enabled
                elif key == ord("m"):
                    if engaged:
                        do_disengage("mode switched - SPACE to engage")
                    mode = "joint" if mode == "ik" else "ik"
                elif key == ord("v"):
                    if rec.active:
                        report_saved(rec.stop())
                        status = f"recording saved -> {rec.out_dir.name}"
                    else:
                        rec.start()
                        status = f"RECORDING -> {rec.out_dir.name}"
                        print(f"recording -> {rec.out_dir}")
                elif key == ord("o"):
                    if rec.active:
                        report_saved(rec.stop())
                    chosen = choose_dir(rec.out_dir)
                    if chosen is not None:
                        rec.set_dir(chosen)
                        status = f"recordings -> {rec.out_dir.name}"
                        print(f"recordings -> {rec.out_dir}")

            if args.duration and now - t0 > args.duration:
                break
            if getattr(source, "finished", False):
                break

            # ---------------------------------------------------- pace the loop
            ticks += 1
            next_tick += dt_nom
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.perf_counter()
    finally:
        source.stop()
        cv2.destroyAllWindows()
        elapsed = time.perf_counter() - t0
        if rec.active:
            report_saved(rec.stop())
        print(f"depth spikes rejected: {fx.n_depth_rejected}")
        if sim is not None:
            print(f"final gripper position {np.round(sim.ee_position(), 3)} m")
            if sim.scene is not None:
                print(f"scene [{sim.scene.name}] {sim.scene_status()}")
        arm.close()
        print(f"ran {elapsed:.1f} s, control loop {ticks / max(elapsed, 1e-6):.0f} Hz, "
              f"{n_engaged_frames} hand frames while engaged, "
              f"mean capture->command latency {1000 * np.mean(latency) if latency else float('nan'):.1f} ms")


if __name__ == "__main__":
    main()
