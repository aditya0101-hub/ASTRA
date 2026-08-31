"""
live_overlay.py
================
Real-time on-screen corrective feedback overlay for FPV simulator training.

WHAT THIS DOES
--------------
Reads your FPV controller directly (via pygame's joystick API) at high
frequency while you fly, and draws a small transparent, always-on-top
window over the Velocidrone game window showing:

  - Your CURRENT stick position on each of the 4 axes (Throttle, Roll,
    Pitch, Yaw), as a live-moving marker on a horizontal gauge.
  - The OPTIMAL / SAFE zone on each gauge, shaded green, matching the
    exact same thresholds used by the offline scoring system in
    core/scoring.py and controller/features.py — so what you see live
    is consistent with what you'll be scored on after the session.
  - A THROTTLE STEADINESS meter — because throttle's problem is not
    "wrong position", it's "not holding still" (see Section 6.3 of the
    Technical Compendium). This shows rolling variation over the last
    second, colour-coded, instead of a fixed target zone.

WHY A SEPARATE OVERLAY WINDOW
------------------------------
Velocidrone has no plugin or in-game overlay API. The only way to show
live feedback while flying is a separate, borderless, always-on-top,
click-through window drawn on top of the game — the same technique used
by OBS overlays, Discord's in-game overlay, or racing sim dashboards.
tkinter's `-transparentcolor` attribute (Windows only) makes one chosen
colour fully invisible and click-through, so only the gauges are seen.

REQUIREMENTS
------------
  pip install pygame          (reads the controller — works cross-platform)
  tkinter                     (ships with standard Python on Windows;
                                used only for the overlay window)
  Velocidrone running in WINDOWED or BORDERLESS WINDOWED mode
                                (a true fullscreen exclusive game would
                                 be drawn on top of any overlay)

HOW TO RUN
----------
  1. Plug in your FPV controller.
  2. Launch Velocidrone in windowed mode.
  3. Run:  python live_overlay.py
  4. Drag the overlay window (top-left corner, semi-transparent grip)
     to sit wherever is least distracting over your game view —
     commonly the bottom-left or bottom-right corner.
  5. Fly. The gauges update live at ~30 fps.

CONFIGURATION
-------------
All thresholds below are named to match the equivalent constant or
metric documented in config/settings.py and the Technical Compendium
(Chapter 4 / Appendix B), so a change made to the offline scoring
thresholds should be mirrored here to keep live feedback consistent
with the post-session score.
"""

import sys
import time
import threading
import collections

import pygame

# ══════════════════════════════════════════════════════════════════════════
#  THRESHOLDS — mirrors config/settings.py and controller/features.py
#  Keep these in sync if the offline scoring thresholds change.
# ══════════════════════════════════════════════════════════════════════════

# Roll / Yaw: safe-zone ceiling as a fraction of full deflection (0.0-1.0).
# Matches the |roll| > 0.7 and |yaw| > 0.6 penalty thresholds used in
# controller/features.py _compute_penalties().
ROLL_SAFE_CEILING = 0.70
YAW_SAFE_CEILING  = 0.60

# Pitch: rate-of-change (per-sample delta) above which a "too fast" flash
# is triggered. Matches the pitch_rate > 0.4 penalty threshold.
PITCH_RATE_WARNING = 0.40

# Throttle steadiness: rolling standard deviation over the last ~1 second
# of samples. Colour bands are calibrated against the same expert/severe
# values documented in Appendix B (residual-based offline metric; this
# live version uses plain rolling std for simplicity and lower latency).
THROTTLE_STEADY_GOOD     = 0.03   # below this: green ("steady")
THROTTLE_STEADY_MODERATE = 0.08   # below this: amber ("some wobble")
                                   # above MODERATE: red ("pumping")

# How many recent throttle samples to keep for the steadiness calculation.
# At a 60 Hz poll rate this is roughly 1 second of history.
THROTTLE_HISTORY_LEN = 60

# Overlay refresh rate (frames per second for the drawn window).
OVERLAY_FPS = 30

# Joystick poll rate (how often we read the controller, independent of
# the drawing rate — polling faster than drawing keeps latency low).
POLL_HZ = 120


# ══════════════════════════════════════════════════════════════════════════
#  CONTROLLER AXIS MAPPING
# ══════════════════════════════════════════════════════════════════════════
# Most FPV controllers expose 4+ axes over USB HID. The exact index for
# each stick varies by controller model — run `python live_overlay.py
# --find-axes` first and move each stick individually to see which axis
# index responds, then fill in the mapping below (matches the pattern
# already used by find_axes.py in the main analyzer project).

AXIS_MAP = {
    "throttle": 2,   # CHANGE to match your controller — see --find-axes
    "roll":     0,
    "pitch":    1,
    "yaw":      3,
}

# Some controllers report throttle inverted (full-down = +1) or centred
# at 0 instead of ranging 0..1. Adjust here if your live throttle bar
# reads backwards or never reaches the edges.
AXIS_INVERT = {
    "throttle": False,
    "roll":     False,
    "pitch":    False,
    "yaw":      False,
}


# ══════════════════════════════════════════════════════════════════════════
#  JOYSTICK READER (background thread)
# ══════════════════════════════════════════════════════════════════════════

class JoystickReader:
    """
    Polls the first connected joystick/controller at POLL_HZ in a
    background thread and exposes the latest normalised axis values.

    All axis values are normalised to the same convention used by the
    offline analyzer: roll/pitch/yaw in -1.0..+1.0 (0 = centred),
    throttle in 0.0..1.0 (0 = idle, 1 = full).
    """

    def __init__(self):
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError(
                "No controller detected. Plug in your FPV controller "
                "and try again."
            )

        self.js = pygame.joystick.Joystick(0)
        self.js.init()
        print(f"Connected: {self.js.get_name()}  "
              f"({self.js.get_numaxes()} axes)")

        self._lock = threading.Lock()
        self._latest = {"throttle": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        self._throttle_history = collections.deque(maxlen=THROTTLE_HISTORY_LEN)
        self._running = False
        self._thread = None

    def _read_axis(self, name: str) -> float:
        idx = AXIS_MAP[name]
        raw = self.js.get_axis(idx)
        if AXIS_INVERT[name]:
            raw = -raw
        if name == "throttle":
            # Most controllers report throttle as -1..+1 (idle..full);
            # shift to canonical 0..1 to match the offline analyzer.
            return max(0.0, min(1.0, (raw + 1.0) / 2.0))
        return max(-1.0, min(1.0, raw))

    def _poll_loop(self):
        interval = 1.0 / POLL_HZ
        while self._running:
            pygame.event.pump()   # required to refresh joystick state
            vals = {name: self._read_axis(name) for name in AXIS_MAP}
            with self._lock:
                self._latest = vals
                self._throttle_history.append(vals["throttle"])
            time.sleep(interval)

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)

    def get_values(self):
        """Returns (throttle, roll, pitch, yaw, throttle_steadiness)."""
        with self._lock:
            v = dict(self._latest)
            hist = list(self._throttle_history)
        steadiness = _rolling_std(hist) if len(hist) >= 5 else 0.0
        return v["throttle"], v["roll"], v["pitch"], v["yaw"], steadiness


def _rolling_std(values):
    """Plain standard deviation, no numpy dependency needed for this script."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    return var ** 0.5


# ══════════════════════════════════════════════════════════════════════════
#  AXIS-FINDER UTILITY  (run with --find-axes to map your controller)
# ══════════════════════════════════════════════════════════════════════════

def run_axis_finder():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No controller detected.")
        return
    js = pygame.joystick.Joystick(0)
    js.init()
    n_axes = js.get_numaxes()
    print(f"Controller: {js.get_name()}  ({n_axes} axes)")
    print("Move ONE stick at a time. Press Ctrl+C to stop.\n")
    try:
        while True:
            pygame.event.pump()
            vals = [round(js.get_axis(i), 2) for i in range(n_axes)]
            line = "  ".join(f"axis{i}={v:+.2f}" for i, v in enumerate(vals))
            print("\r" + line + " " * 10, end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n\nDone. Note which axis index moved for each stick, "
              "then edit AXIS_MAP at the top of this file.")


# ══════════════════════════════════════════════════════════════════════════
#  ZONE CLASSIFICATION  (pure logic — shared by overlay drawing + tests)
# ══════════════════════════════════════════════════════════════════════════

def classify_roll(value: float) -> str:
    """Returns 'safe' or 'danger' based on the same threshold as offline scoring."""
    return "danger" if abs(value) > ROLL_SAFE_CEILING else "safe"

def classify_yaw(value: float) -> str:
    return "danger" if abs(value) > YAW_SAFE_CEILING else "safe"

def classify_pitch_rate(delta: float) -> str:
    return "danger" if abs(delta) > PITCH_RATE_WARNING else "safe"

def classify_throttle_steadiness(std: float) -> str:
    if std < THROTTLE_STEADY_GOOD:
        return "good"
    if std < THROTTLE_STEADY_MODERATE:
        return "moderate"
    return "poor"


# ══════════════════════════════════════════════════════════════════════════
#  OVERLAY WINDOW (tkinter — transparent, always-on-top)
# ══════════════════════════════════════════════════════════════════════════

def run_overlay(reader: JoystickReader):
    import tkinter as tk

    TRANSPARENT_KEY = "#010203"   # arbitrary colour used as the "invisible" key
    BG              = "#101820"
    GREEN           = "#2ecc71"
    AMBER           = "#f39c12"
    RED             = "#e74c3c"
    WHITE           = "#f0f0f0"
    GREY            = "#5a6b7a"

    root = tk.Tk()
    root.title("Live Corrective Overlay")
    root.overrideredirect(True)              # no title bar / borders
    root.attributes("-topmost", True)        # always on top of the game
    root.attributes("-transparentcolor", TRANSPARENT_KEY)  # Windows only
    root.configure(bg=TRANSPARENT_KEY)
    root.geometry("300x260+40+40")           # width x height + x + y offset

    canvas = tk.Canvas(root, width=300, height=260,
                        bg=TRANSPARENT_KEY, highlightthickness=0)
    canvas.pack()

    # Drag-to-move: click and drag the small grip in the top-left corner.
    drag = {"x": 0, "y": 0}
    def start_drag(e):
        drag["x"], drag["y"] = e.x, e.y
    def do_drag(e):
        x = root.winfo_pointerx() - drag["x"]
        y = root.winfo_pointery() - drag["y"]
        root.geometry(f"+{x}+{y}")

    prev_pitch = {"v": 0.0}

    def draw_gauge(y, label, value, lo, hi, safe_lo, safe_hi, zone_color,
                    display_text):
        """Draws one horizontal bar gauge with a shaded safe zone and a marker."""
        x0, x1 = 20, 280
        h = 18
        # Background track
        canvas.create_rectangle(x0, y, x1, y + h, fill=BG, outline=GREY)
        # Safe zone shading
        span = hi - lo
        sx0 = x0 + (safe_lo - lo) / span * (x1 - x0)
        sx1 = x0 + (safe_hi - lo) / span * (x1 - x0)
        canvas.create_rectangle(sx0, y, sx1, y + h, fill="#1e3a2a", outline="")
        # Current value marker
        vx = x0 + (value - lo) / span * (x1 - x0)
        vx = max(x0, min(x1, vx))
        canvas.create_rectangle(vx - 2, y - 3, vx + 2, y + h + 3,
                                 fill=zone_color, outline="")
        # Label + live readout
        canvas.create_text(x0, y - 10, anchor="w", fill=WHITE,
                            font=("Consolas", 10, "bold"),
                            text=f"{label}   {display_text}")

    def tick():
        thr, roll, pitch, yaw, thr_std = reader.get_values()

        pitch_delta = pitch - prev_pitch["v"]
        prev_pitch["v"] = pitch

        canvas.delete("all")
        # Drag grip
        canvas.create_rectangle(0, 0, 300, 14, fill="#222", outline="")
        canvas.create_text(150, 7, fill=GREY, font=("Consolas", 8),
                            text="drag here to move  \u2022  live feedback")

        # Throttle steadiness (special: not a position gauge)
        st_zone = classify_throttle_steadiness(thr_std)
        st_color = {"good": GREEN, "moderate": AMBER, "poor": RED}[st_zone]
        draw_gauge(40, "THROTTLE", thr, 0.0, 1.0, 0.0, 1.0, WHITE,
                   f"{thr*100:.0f}%")
        canvas.create_text(20, 62, anchor="w", fill=st_color,
                            font=("Consolas", 9, "bold"),
                            text=f"steadiness: {st_zone.upper()}  "
                                 f"(std={thr_std:.3f})")

        # Roll
        r_zone = classify_roll(roll)
        r_color = RED if r_zone == "danger" else GREEN
        draw_gauge(100, "ROLL", roll, -1.0, 1.0,
                   -ROLL_SAFE_CEILING, ROLL_SAFE_CEILING, r_color,
                   f"{roll*100:+.0f}%")

        # Pitch
        p_zone = classify_pitch_rate(pitch_delta)
        p_color = RED if p_zone == "danger" else GREEN
        draw_gauge(150, "PITCH", pitch, -1.0, 1.0, -0.6, 0.6, p_color,
                   f"{pitch*100:+.0f}%" + ("  FAST!" if p_zone == "danger" else ""))

        # Yaw
        y_zone = classify_yaw(yaw)
        y_color = RED if y_zone == "danger" else GREEN
        draw_gauge(200, "YAW", yaw, -1.0, 1.0,
                   -YAW_SAFE_CEILING, YAW_SAFE_CEILING, y_color,
                   f"{yaw*100:+.0f}%")

        root.after(int(1000 / OVERLAY_FPS), tick)

    canvas.tag_bind("all", "<ButtonPress-1>", start_drag)
    root.bind("<ButtonPress-1>", start_drag)
    root.bind("<B1-Motion>", do_drag)

    tick()
    root.mainloop()


# ══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

def main():
    if "--find-axes" in sys.argv:
        run_axis_finder()
        return

    print("Starting live corrective overlay...")
    reader = JoystickReader()
    reader.start()
    try:
        run_overlay(reader)
    finally:
        reader.stop()


if __name__ == "__main__":
    main()
