"""
training/live_trainer.py
=========================
ASTRA Training Mode — live drill trainer.

Reuses JoystickReader from live_overlay.py unchanged (same controller
polling thread, same axis convention: roll/pitch/yaw -1..+1, throttle
0..1) so Training Mode and Assessment Mode's live overlay never drift
out of sync on how the controller is read.

DRILLS
------
  Hover    — dot starts offset from centre, holds still, then hops to a
             new nearby position every few seconds (see training/motion.py).
             ALL FOUR channels drive the single crosshair simultaneously:
             roll + yaw combine into horizontal drift, pitch + throttle
             combine into vertical drift (throttle relative to wherever it
             was at drill start — see the calibration note below). Trains
             holding position against combined 4-axis drift, same as a
             real hover — one pointer, one match condition, exactly like
             every other drill.
  Throttle — dot oscillates vertically. Crosshair y driven by throttle,
             centred on TRAINING_THROTTLE_NEUTRAL (above = climb, below =
             descend, matching real rate-mode altitude control).
  Pitch    — dot oscillates vertically (same axis as Throttle). Crosshair
             y driven by pitch instead of throttle.
  Roll     — dot oscillates horizontally. Crosshair x driven by roll.
  Yaw      — dot oscillates horizontally (same axis as Roll). Crosshair x
             driven by yaw instead of roll.
  Infinity — dot traces a figure-eight, looping continuously for the
             whole drill. ALL FOUR channels drive the single crosshair
             simultaneously, same combined model as Hover — trains
             coordinated multi-axis tracking on a continuously changing
             path, including passing back through the centre crossing
             twice per loop.

  Double-axis drills (Pitch-Roll, Throttle-Yaw, Pitch-Yaw, Throttle-Roll)
           — dot follows a FIXED sequence through all four corners and
             back to centre each time: 0-1-0-2-0-3-0-4-0, repeating (see
             training/motion.py _quad_position()). Each drill pairs one
             vertical channel (throttle or pitch) with one horizontal
             channel (roll or yaw) — practising exactly two axes at
             once, deliberately never randomised even on hard (the fixed
             sequence IS the drill; only its size/pace scale with
             difficulty). Sign conventions, matching the single-axis
             drills already established:
               pitch    forward -> pointer DOWN,  backward -> pointer UP
               throttle forward -> pointer UP,    backward -> pointer DOWN
               roll / yaw used directly, same as the Roll/Yaw drills

CROSSHAIR MODEL
----------------
Double integrator (stick -> acceleration -> velocity -> position) — see
training/crosshair.py docstring. Centering the stick does not instantly
stop the crosshair; residual velocity must be actively countered.

HOW TO RUN
----------
  python -m training.live_trainer
(or via run_training_mode.bat)
"""

import sys
import time
import math

from live_overlay import JoystickReader
from config.settings import (
    TRAINING_THROTTLE_NEUTRAL, TRAINING_WINDOW_SIZE, TRAINING_OVERLAY_FPS,
    TRAINING_DOT_RADIUS_PX, TRAINING_CROSSHAIR_PX, TRAINING_CROSSHAIR_MAX_TILT_DEG,
    TRAINING_CROSSHAIR_ACCEL_GAIN, TRAINING_CROSSHAIR_DAMPING,
    TRAINING_MATCH_RADIUS,
    TRAINING_SENSITIVITY_DEFAULT, TRAINING_SENSITIVITY_MIN, TRAINING_SENSITIVITY_MAX,
    TRAINING_DURATION_OPTIONS, TRAINING_DRILL_DURATION_S,
)
from training.drills import DRILL_NAMES, DIFFICULTY_NAMES, build_drill, DrillConfig
from training.motion import dot_position
from training.crosshair import Crosshair
from training.scoring import DrillSession


# ══════════════════════════════════════════════════════════════════════════
#  CLI MENU
# ══════════════════════════════════════════════════════════════════════════

def prompt_choice(label: str, options: list, default: str) -> str:
    opts_str = "/".join(o.upper() if o == default else o for o in options)
    while True:
        raw = input(f"{label} [{opts_str}] (default {default}): ").strip().lower()
        if raw == "":
            return default
        if raw in options:
            return raw
        print(f"  Not recognised — choose one of: {', '.join(options)}")


def run_menu():
    print("\n" + "=" * 50)
    print("  ASTRA — Training Mode")
    print("=" * 50)
    print("Drills: " + ", ".join(DRILL_NAMES))
    drill_key = prompt_choice("Drill", DRILL_NAMES, DRILL_NAMES[0])
    difficulty = prompt_choice("Difficulty", DIFFICULTY_NAMES, "medium")
    duration_str = prompt_choice(
        "Duration (seconds)",
        [str(d) for d in TRAINING_DURATION_OPTIONS],
        str(int(TRAINING_DRILL_DURATION_S)),
    )
    return drill_key, difficulty, int(duration_str)


# ══════════════════════════════════════════════════════════════════════════
#  INPUT MAPPING — which stick(s) drive the crosshair for a given drill
# ══════════════════════════════════════════════════════════════════════════

DEFAULT_SENSITIVITIES = {"throttle": 1.0, "roll": 1.0, "pitch": 1.0, "yaw": 1.0}


def crosshair_input(drill: DrillConfig, thr: float, roll: float, pitch: float,
                     yaw: float, thr0: float, sensitivities: dict = None) -> tuple:
    """
    Returns (input_x, input_y) fed into Crosshair.update() this frame.

    `thr0` is the throttle value captured the instant the drill started
    (see run_drill_window) — throttle sticks on FPV transmitters don't
    self-centre like roll/pitch/yaw gimbals, they sit wherever they were
    last left, so "neutral" has to be calibrated per-session rather than
    assumed as a fixed constant.

    `sensitivities` (dict with keys "throttle"/"roll"/"pitch"/"yaw", each a
    multiplier — see config/settings.py TRAINING_SENSITIVITY_*) scales each
    axis's ALREADY-computed, already-signed contribution — applied last, on
    top of the existing calibrated formulas below, so adjusting sensitivity
    from the dashboard can never change any of the sign/scale conventions
    already verified elsewhere in this file. Defaults to 1.0 for every axis
    (unchanged behaviour) when not supplied, e.g. from the interactive menu.
    """
    sens = sensitivities or DEFAULT_SENSITIVITIES

    if drill.key in ("hover", "infinity"):
        # ALL FOUR channels drive the one pointer: roll and yaw both
        # contribute to horizontal drift, pitch and throttle both
        # contribute to vertical drift — matching real flight, where
        # roll/yaw both cause lateral movement and pitch/throttle both
        # affect the vertical. Throttle is inverted (screen Y is
        # positive-DOWN, but climbing throttle should move the pointer
        # UP) and measured relative to thr0, not a fixed neutral.
        input_x = roll * sens["roll"] + yaw * sens["yaw"]
        input_y = pitch * sens["pitch"] - (thr - thr0) * sens["throttle"]
        return (input_x, input_y)

    if drill.orientation == "quad":
        # Double-axis drills: exactly one vertical channel (throttle or
        # pitch) and one horizontal channel (roll or yaw), each used
        # directly — SAME sign conventions as the matching single-axis
        # drill, so a pilot who already learned Pitch/Throttle/Roll/Yaw
        # doesn't have to relearn the mapping here:
        #   pitch    -> used as-is (forward = positive = pointer DOWN)
        #   throttle -> inverted around the FIXED neutral, same as the
        #               standalone Throttle drill (forward = pointer UP)
        #   roll/yaw -> used as-is, same as the Roll/Yaw drills
        def _axis_value(axis_name: str) -> float:
            if axis_name == "throttle":
                return -(thr - TRAINING_THROTTLE_NEUTRAL) * 2.0 * sens["throttle"]
            return {"roll": roll, "pitch": pitch, "yaw": yaw}[axis_name] * sens[axis_name]

        input_x = _axis_value(drill.h_axis)
        input_y = _axis_value(drill.v_axis)
        return (input_x, input_y)

    if drill.axis == "throttle":
        # Screen Y is positive-DOWN (standard canvas convention), but
        # "push throttle forward" should mean "climb" = crosshair moves UP
        # = negative Y. Recentre 0..1 throttle around the neutral/hover
        # point, scale to a -1..1-ish signed range, then invert so higher
        # throttle drives the crosshair upward instead of downward.
        val = -(thr - TRAINING_THROTTLE_NEUTRAL) * 2.0 * sens["throttle"]
    else:
        val = {"roll": roll, "pitch": pitch, "yaw": yaw}[drill.axis] * sens[drill.axis]

    if drill.orientation == "vertical":
        return (0.0, val)
    else:  # "horizontal"
        return (val, 0.0)


# ══════════════════════════════════════════════════════════════════════════
#  RENDER LOOP (tkinter — same transparent/always-on-top pattern as
#  live_overlay.py's run_overlay(), extended with dot + crosshair + timer)
# ══════════════════════════════════════════════════════════════════════════

def run_drill_window(reader: JoystickReader, drill: DrillConfig, sensitivities: dict = None):
    import tkinter as tk

    BG        = "#0a0f14"
    DOT_COLOR = "#e74c3c"
    XH_COLOR  = "#2ecc71"
    XH_MATCH  = "#f1c40f"   # crosshair colour when currently matching the dot
    WHITE     = "#f0f0f0"
    GREY      = "#5a6b7a"

    W = H = TRAINING_WINDOW_SIZE
    cx_px, cy_px = W / 2, H / 2                # pixel centre = normalised (0,0)
    scale = (W / 2) * 0.85                     # normalised -1..1 -> pixels, with margin

    def to_px(nx, ny):
        return (cx_px + nx * scale, cy_px + ny * scale)

    root = tk.Tk()
    root.title(f"ASTRA Training — {drill.key.upper()} ({drill.difficulty})")
    root.attributes("-topmost", True)
    root.configure(bg=BG)
    root.geometry(f"{W}x{H}+80+80")

    canvas = tk.Canvas(root, width=W, height=H, bg=BG, highlightthickness=0)
    canvas.pack()

    crosshair = Crosshair(
        accel_gain=TRAINING_CROSSHAIR_ACCEL_GAIN,
        damping=TRAINING_CROSSHAIR_DAMPING,
        bounds=1.0,
    )
    session = DrillSession()

    state = {"phase": "countdown", "phase_start": time.time(), "last_t": time.time()}
    match_radius_px = TRAINING_MATCH_RADIUS * scale

    def draw_frame(elapsed_drill_s: float, dot_pos: tuple, matched_now: bool, roll_value: float):
        canvas.delete("all")

        # Target zone + dot
        dx, dy = to_px(*dot_pos)
        r = match_radius_px
        canvas.create_oval(dx - r, dy - r, dx + r, dy + r,
                            outline="#3a2020", fill="#241414")
        canvas.create_oval(dx - TRAINING_DOT_RADIUS_PX, dy - TRAINING_DOT_RADIUS_PX,
                            dx + TRAINING_DOT_RADIUS_PX, dy + TRAINING_DOT_RADIUS_PX,
                            fill=DOT_COLOR, outline="")

        # Crosshair — tilts about its own centre proportional to the live
        # roll stick, purely cosmetic (matches real aircraft banking:
        # roll right = right side dips down). Drawn as two rotated line
        # segments instead of a fixed horizontal/vertical "+".
        px, py = to_px(*crosshair.position)
        s = TRAINING_CROSSHAIR_PX
        color = XH_MATCH if matched_now else XH_COLOR

        theta = math.radians(max(-1.0, min(1.0, roll_value)) * TRAINING_CROSSHAIR_MAX_TILT_DEG)
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        def _rot(dx_local, dy_local):
            # Canvas Y is positive-DOWN, so this rotation direction reads
            # as CLOCKWISE on screen for positive theta (roll right).
            rx = dx_local * cos_t - dy_local * sin_t
            ry = dx_local * sin_t + dy_local * cos_t
            return (px + rx, py + ry)

        hx1, hy1 = _rot(-s, 0)   # horizontal arm, rotated
        hx2, hy2 = _rot(s, 0)
        vx1, vy1 = _rot(0, -s)   # vertical arm, rotated
        vx2, vy2 = _rot(0, s)
        canvas.create_line(hx1, hy1, hx2, hy2, fill=color, width=2)
        canvas.create_line(vx1, vy1, vx2, vy2, fill=color, width=2)
        canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=color, outline="")

        # HUD
        remaining = max(0.0, drill.duration_s - elapsed_drill_s)
        canvas.create_text(10, 10, anchor="nw", fill=WHITE, font=("Consolas", 11, "bold"),
                            text=f"{drill.key.upper()}  ({drill.difficulty})")
        canvas.create_text(10, 28, anchor="nw", fill=GREY, font=("Consolas", 10),
                            text=f"time left: {remaining:4.1f}s")
        canvas.create_text(W - 10, 10, anchor="ne", fill=WHITE, font=("Consolas", 11, "bold"),
                            text=f"match: {session.match_pct:5.1f}%")

    def draw_countdown(n: int):
        canvas.delete("all")
        canvas.create_text(W / 2, H / 2, fill=WHITE, font=("Consolas", 48, "bold"),
                            text=str(n) if n > 0 else "GO!")
        canvas.create_text(W / 2, H / 2 + 60, fill=GREY, font=("Consolas", 12),
                            text=f"{drill.key.upper()} — {drill.difficulty}")

    def draw_report(report: dict):
        canvas.delete("all")
        lines = [
            f"{drill.key.upper()} DRILL COMPLETE",
            "",
            f"Grade:        {report['grade']}",
            f"Match score:  {report['match_pct']:.1f}%",
            f"Matched time: {report['matched_time_s']:.1f}s / {report['total_time_s']:.1f}s",
        ]
        if "avg_tracking_error" in report:
            lines += [
                "",
                f"Avg tracking error: {report['avg_tracking_error']:.3f}",
                f"Oscillation rate:   {report['oscillation_rate_pct']:.2f}%",
                f"Jerk:               {report['jerk']:.4f}",
                f"Overshoot events:   {report['overshoot_events']}",
            ]
        lines += ["", "[R] restart   [N] new drill   [Q] quit"]

        y = 30
        for line in lines:
            canvas.create_text(W / 2, y, fill=WHITE, font=("Consolas", 12), text=line)
            y += 22

    result = {"action": None}   # "restart" | "new" | "quit"

    def on_key(event):
        k = event.char.lower()
        if state["phase"] != "done":
            return
        if k == "r":
            result["action"] = "restart"
            root.destroy()
        elif k == "n":
            result["action"] = "new"
            root.destroy()
        elif k == "q":
            result["action"] = "quit"
            root.destroy()

    root.bind("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", lambda: (result.__setitem__("action", "quit"), root.destroy()))

    def tick():
        now = time.time()

        if state["phase"] == "countdown":
            elapsed = now - state["phase_start"]
            remaining = 3 - int(elapsed)
            if elapsed >= 3.0:
                state["phase"] = "running"
                state["run_start"] = now
                state["last_t"] = now
                # Calibrate the Hover drill's throttle reference to wherever
                # the stick actually is RIGHT NOW, rather than assuming a
                # fixed neutral — throttle sticks don't self-centre like
                # roll/pitch/yaw gimbals, they sit wherever last left. See
                # crosshair_input() docstring.
                thr0, _, _, _, _ = reader.get_values()
                state["thr0"] = thr0
            else:
                draw_countdown(max(0, remaining))
                root.after(int(1000 / TRAINING_OVERLAY_FPS), tick)
                return

        if state["phase"] == "running":
            dt = now - state["last_t"]
            state["last_t"] = now
            elapsed_drill = now - state["run_start"]

            thr, roll, pitch, yaw, _ = reader.get_values()
            ix, iy = crosshair_input(drill, thr, roll, pitch, yaw, state["thr0"], sensitivities)
            crosshair.update(dt, ix, iy)

            dot_pos = dot_position(drill, elapsed_drill)

            matched_now = math.hypot(crosshair.x - dot_pos[0],
                                      crosshair.y - dot_pos[1]) <= TRAINING_MATCH_RADIUS

            session.record(dt, dot_pos, crosshair.position, matched=matched_now)

            draw_frame(elapsed_drill, dot_pos, matched_now, roll)

            if elapsed_drill >= drill.duration_s:
                state["phase"] = "done"
                draw_report(session.report())
                return   # stop scheduling further ticks; wait for keypress

            root.after(int(1000 / TRAINING_OVERLAY_FPS), tick)
            return

    tick()
    root.mainloop()
    return result["action"]


# ══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

def wait_for_controller(timeout_s: float = 30.0) -> JoystickReader:
    """
    JoystickReader() checks pygame's joystick list exactly once, at
    construction time. If the pilot plugs the controller in AFTER the
    launcher's "plug it in now" message (a very normal thing to do —
    the launcher gives no pause before running this), that one-shot
    check fails even though the controller is about to be there a
    second later. Windows can also take a moment to finish enumerating
    a freshly-plugged USB device.

    This retries for up to `timeout_s`, re-running pygame's joystick
    detection each attempt (quit()/init() forces it to re-scan rather
    than trusting a stale device list), with a live countdown so it's
    clear the program is waiting, not stuck.
    """
    import pygame

    start = time.time()
    attempt = 0
    while True:
        try:
            return JoystickReader()
        except RuntimeError:
            elapsed = time.time() - start
            remaining = timeout_s - elapsed
            if remaining <= 0:
                print("\nNo controller detected after "
                      f"{timeout_s:.0f}s. Plug in your FPV controller and "
                      "run this again.")
                raise

            attempt += 1
            print(f"\rNo controller detected yet -- waiting... "
                  f"({remaining:4.1f}s left, plug it in now)", end="", flush=True)

            # Force pygame to re-scan for newly connected devices rather
            # than reusing whatever it saw at import time.
            pygame.joystick.quit()
            pygame.joystick.init()
            time.sleep(1.0)


def main():
    import argparse

    # Printed unconditionally, before anything else, so a launch that's
    # supposed to be non-interactive (e.g. from the dashboard) but ends up
    # at the text menu anyway is immediately diagnosable: if --drill isn't
    # in this line, the argument never reached this process (stale file,
    # wrong interpreter, or a bug in whatever launched it) rather than a
    # problem with argument parsing itself.
    print(f"[live_trainer] argv: {sys.argv[1:]}")

    parser = argparse.ArgumentParser(description="ASTRA Training Mode")
    parser.add_argument("--drill", choices=DRILL_NAMES, default=None,
                         help="Drill to start immediately, skipping the text menu "
                              "(for launching from the dashboard/a script).")
    parser.add_argument("--difficulty", choices=DIFFICULTY_NAMES, default="medium",
                         help="Difficulty when --drill is given (default: medium).")
    parser.add_argument("--duration", type=int,
                         choices=TRAINING_DURATION_OPTIONS,
                         default=int(TRAINING_DRILL_DURATION_S),
                         help=f"Drill duration in seconds when --drill is given "
                              f"(default: {int(TRAINING_DRILL_DURATION_S)}).")
    parser.add_argument("--sens-throttle", type=float, default=TRAINING_SENSITIVITY_DEFAULT,
                         help="Throttle sensitivity multiplier (default: 1.0).")
    parser.add_argument("--sens-roll", type=float, default=TRAINING_SENSITIVITY_DEFAULT,
                         help="Roll sensitivity multiplier (default: 1.0).")
    parser.add_argument("--sens-pitch", type=float, default=TRAINING_SENSITIVITY_DEFAULT,
                         help="Pitch sensitivity multiplier (default: 1.0).")
    parser.add_argument("--sens-yaw", type=float, default=TRAINING_SENSITIVITY_DEFAULT,
                         help="Yaw sensitivity multiplier (default: 1.0).")
    args = parser.parse_args()
    print(f"[live_trainer] parsed: drill={args.drill!r} difficulty={args.difficulty!r} "
          f"duration={args.duration}s "
          f"sensitivities=(thr={args.sens_throttle}, roll={args.sens_roll}, "
          f"pitch={args.sens_pitch}, yaw={args.sens_yaw})")

    def _clamp_sens(v: float) -> float:
        return max(TRAINING_SENSITIVITY_MIN, min(TRAINING_SENSITIVITY_MAX, v))

    sensitivities = {
        "throttle": _clamp_sens(args.sens_throttle),
        "roll":     _clamp_sens(args.sens_roll),
        "pitch":    _clamp_sens(args.sens_pitch),
        "yaw":      _clamp_sens(args.sens_yaw),
    }

    print("Starting ASTRA Training Mode...")
    reader = wait_for_controller()
    print()  # newline after the countdown line
    reader.start()

    try:
        if args.drill:
            drill_key, difficulty, duration = args.drill, args.difficulty, args.duration
        else:
            drill_key, difficulty, duration = run_menu()

        while True:
            drill = build_drill(drill_key, difficulty, duration)
            action = run_drill_window(reader, drill, sensitivities)

            if action == "restart":
                continue
            elif action == "new":
                drill_key, difficulty, duration = run_menu()
                continue
            else:  # "quit" or window closed
                break
    finally:
        reader.stop()
    print("Training Mode session ended.")


if __name__ == "__main__":
    main()
