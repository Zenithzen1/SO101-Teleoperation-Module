"""Turn figures/metrics.json + test_out/tests.json into numbers.tex (LaTeX macros).

Every number quoted in the report comes from here, so the wording can't drift from the runs.
    python report/latex/fill_numbers.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import config  # noqa: E402

M = json.loads((HERE.parent / "figures" / "metrics.json").read_text())
T = json.loads((HERE / "test_out" / "tests.json").read_text())
macros = {}


def put(name, value, fmt="{}"):
    assert name.isalpha(), name
    macros[name] = fmt.format(value)


ph1 = M["phase1"]
put("phaseNpass", sum(r["pass"] for r in ph1))
put("phaseNtotal", len(ph1))
put("phaseMaxErr", max(r["max_err"] for r in ph1) * 1000, "{:.2f}")
put("phaseMaxSettle", max(r["settle"] for r in ph1), "{:.2f}")
put("ikMaxErr", max(r["pos_err_mm"] for r in M["ik"]), "{:.3f}")
put("ikMs", M["ik_warm_ms"], "{:.2f}")
put("ikHighPitch", next(r for r in M["ik"] if r["point"] == "high")["pitch_err_deg"], "{:.0f}")
put("pnpMeanHalf", M["pnp"]["0.5"]["mean_mm"][2], "{:.1f}")
put("pnpPHalf", M["pnp"]["0.5"]["p95_mm"][2], "{:.1f}")
put("pnpMeanFar", M["pnp"]["0.7"]["mean_mm"][2], "{:.1f}")
oe = M["one_euro"]
put("oeRaw", oe["raw_jitter_mm"], "{:.1f}")
put("oeJit", oe["oe_jitter_mm"], "{:.2f}")
put("emaJit", oe["ema_jitter_mm"], "{:.2f}")
put("oeLag", oe["oe_move_err_mm"], "{:.0f}")
put("emaLag", oe["ema_move_err_mm"], "{:.0f}")
put("rlInd", M["rate_limit_dev_mm"]["independent"], "{:.0f}")
put("rlSync", M["rate_limit_dev_mm"]["synchronised"], "{:.1f}")
pf, pb = M["pipeline"]["final"], M["pipeline"]["before"]
for tag, p in (("Fin", pf), ("Bef", pb)):
    put(f"pipe{tag}Mean", p["total_mean_mm"], "{:.1f}")
    put(f"pipe{tag}P", p["total_p95_mm"], "{:.1f}")
    put(f"pipe{tag}Max", p["total_max_mm"], "{:.0f}")
    put(f"pipe{tag}Lag", p["filter_lag_p95_mm"], "{:.1f}")
    put(f"pipe{tag}Rl", p["rate_limit_p95_mm"], "{:.1f}")
    put(f"pipe{tag}Servo", p["servo_p95_mm"], "{:.1f}")
put("wsFree", M["workspace"]["collision_free_frac"] * 100, "{:.0f}")

s1, s2 = M["live_sessions"][0], M["live_sessions"][1]
for tag, s in (("One", s1), ("Two", s2)):
    put(f"live{tag}Dur", s["duration_s"], "{:.0f}")
    put(f"live{tag}Eng", s["engaged_s"], "{:.0f}")
    put(f"live{tag}Seg", s["segments"])
    put(f"live{tag}Clamp", s["x_clamped_frac"] * 100, "{:.0f}")
    put(f"live{tag}Lift", s["at_limit_frac"]["shoulder_lift"] * 100, "{:.0f}")
    put(f"live{tag}Wrist", s["at_limit_frac"]["wrist_flex"] * 100, "{:.0f}")
    put(f"live{tag}Jit", sum(s["jitter_mm"]) / 3, "{:.1f}")
    put(f"live{tag}Grip", s["gripper_closed_frac"] * 100, "{:.0f}")
    put(f"live{tag}Track", max(s["track_p95_rad"][:5]), "{:.3f}")
dp = s2["depth"]
put("depthWin", dp["still_windows"])
put("depthLat", dp["lateral_std_mm"], "{:.0f}")
put("depthStd", dp["depth_std_mm"], "{:.0f}")
put("depthStdP", dp["depth_std_p90_mm"], "{:.0f}")
put("depthRange", dp["depth_range_mm"], "{:.0f}")
put("depthJumpP", dp["jump_p95_mm"], "{:.0f}")
put("depthJumpMax", dp["jump_max_mm"], "{:.0f}")
put("depthCorrPitch", dp["corr_pitch"], "{:+.2f}")
put("depthCorrPinch", dp["corr_pinch"], "{:+.2f}")
put("depthRatio", dp["depth_std_mm"] / dp["lateral_std_mm"], "{:.0f}")

put("cfgPosScaleX", config.POS_SCALE[0], "{:g}")
put("cfgDepthCut", config.ONE_EURO_MIN_CUTOFF[2], "{:g}")
put("cfgDepthJump", config.DEPTH_MAX_JUMP * 100, "{:g}")
put("cfgDepthRej", config.DEPTH_MAX_REJECTS)
put("cfgTorque", config.REAL_TORQUE_LIMIT)
put("cfgPitchRate", config.IK_PITCH_RATE, "{:g}")

code = M["code"]
put("codeLines", f"{sum(r['lines'] for r in code):,}")
put("codeFiles", sum(1 for r in code if r["lines"]))
v = M["versions"]
put("verPython", v["python"])
put("verMujoco", v["mujoco"])
put("verMediapipe", v.get("mediapipe", "?"))
put("verOpencv", v.get("opencv", "?"))
put("verNumpy", v["numpy"])

tests = T["tests"]
put("testsRunAt", T["run_at"])
put("testsPass", sum(t["rc"] == 0 for t in tests))
put("testsTotal", len(tests))
self_t = next(t for t in tests if t["id"] == "T2")["checks"]
put("selfPass", self_t[0])
put("selfTotal", self_t[1])
fake = next(t for t in tests if t["id"] == "T3")["checks"]
put("fakePass", fake[0])
put("fakeTotal", fake[1])

# file cards: code listings located by function name (via ast), so they follow code edits
import ast  # noqa: E402

CARDS = {"cardRateLimit": ("mapping/filters.py", "rate_limit"),
         "cardGateDepth": ("mapping/features.py", "_gate_depth"),
         "cardIkSolve": ("mapping/ik.py", "_solve"),
         "cardSimUpdate": ("arm/sim_arm.py", "update")}
root = HERE.parents[1]
for macro, (rel, fn) in CARDS.items():
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn)
    first = node.lineno if not node.decorator_list else node.decorator_list[0].lineno
    path = "../../" + rel
    macros[macro] = (f"\\lstinputlisting[firstline={first},lastline={node.end_lineno},"
                     f"firstnumber={first},numbers=left,numberstyle=\\tiny\\color{{rule}}]{{{path}}}")

# T7: live-session analysis, written as a test record from the same metrics
t7 = []
for s in M["live_sessions"]:
    t7.append(f"session log: logs/{s['file']}")
    t7.append(f"  duration {s['duration_s']:.1f} s, engaged {s['engaged_s']:.1f} s in {s['segments']} segment(s)")
    t7.append(f"  forward (x) target at workspace edge: {100 * s['x_clamped_frac']:.1f}% of engaged time")
    t7.append("  at a joint limit: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["at_limit_frac"].items()))
    t7.append("  target jitter x/y/z (mm rms): " + ", ".join(f"{j:.1f}" for j in s["jitter_mm"]))
    t7.append("  tracking |cmd - meas| p95 (rad): " + ", ".join(f"{x:.3f}" for x in s["track_p95_rad"]))
    t7.append(f"  gripper closed: {100 * s['gripper_closed_frac']:.0f}% of engaged time")
    if "depth" in s:
        d = s["depth"]
        t7.append(f"  depth diagnosis ({d['still_windows']} one-second windows with the hand still sideways):")
        t7.append(f"    lateral std median {d['lateral_std_mm']:.1f} mm | depth std median {d['depth_std_mm']:.1f} mm, "
                  f"p90 {d['depth_std_p90_mm']:.1f} mm | depth range median {d['depth_range_mm']:.0f} mm")
        t7.append(f"    frame-to-frame depth jump: median {d['jump_median_mm']:.1f} mm, p95 {d['jump_p95_mm']:.0f} mm, "
                  f"max {d['jump_max_mm']:.0f} mm")
        t7.append(f"    correlation of depth with wrist pitch {d['corr_pitch']:+.2f}, with pinch {d['corr_pinch']:+.2f}")
    t7.append("")
(HERE / "test_out" / "T7.txt").write_text("\n".join(t7), encoding="utf-8")

lines = ["% generated by fill_numbers.py - do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# test summary table rows for test_records.tex
rows = []
for t in tests:
    res = r"\textcolor{accent3}{\textbf{pass}}" if t["rc"] == 0 else r"\textcolor{accent2}{\textbf{FAIL}}"
    chk = f" ({t['checks'][0]}/{t['checks'][1]} checks)" if t["checks"] else ""
    rows.append(f"{t['id']} & {t['name']}{chk} & {t['rc']} & {t['seconds']} s & {res} \\\\")
(HERE / "test_rows.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
sections = []
for t in tests:
    cmd = t["cmd"].replace("_", r"\_")
    sections.append(
        f"\\section{{{t['id']}. {t['name']}}}\n"
        f"\\textbf{{Command:}} \\texttt{{{cmd}}}\\\\\n\\textbf{{Checks:}} {t['purpose']}\\\\\n"
        f"\\textbf{{Outcome:}} exit code {t['rc']}, {t['seconds']} s.\n"
        f"\\lstinputlisting[style=out]{{test_out/{t['id']}.txt}}\n")
(HERE / "test_sections.tex").write_text("\n".join(sections), encoding="utf-8")
print(f"wrote numbers.tex ({len(macros)} macros), test_rows.tex, test_sections.tex")
