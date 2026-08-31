"""
dashboard/training_ui.py
=========================
Training Mode landing page for the unified ASTRA dashboard. Reuses the
same visual language as the Analysis dashboard (.hero-banner,
.section-header, .drill-card — all already defined in dashboard/styles.css)
so this reads as one app, not a bolt-on.

WHY THIS LAUNCHES A SUBPROCESS INSTEAD OF RENDERING INLINE
-------------------------------------------------------------
training/live_trainer.py drives a tkinter window with a 60fps physics loop
reading live joystick input every frame. Streamlit has no equivalent —
it reruns the whole script on each interaction and has no persistent
real-time render loop — so the drill itself has to stay a separate
process. This page's job is just to make starting one a single click
instead of a CLI menu, and to launch it with a Python interpreter that
actually has pygame/numpy/pandas installed.
"""

import os
import sys
import subprocess

import streamlit as st

from training.drills import DRILL_NAMES, DIFFICULTY_NAMES
from config.settings import (
    TRAINING_SENSITIVITY_DEFAULT, TRAINING_SENSITIVITY_MIN, TRAINING_SENSITIVITY_MAX,
    TRAINING_DURATION_OPTIONS, TRAINING_DRILL_DURATION_S,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DRILL_INFO = {
    "hover":    dict(emoji="", title="Hover",
                      desc="Hold position. "
                           "Match the pointer with the target "
                           "Target hops to a new nearby spot "
                           "every 8 seconds."),
    "throttle": dict(emoji="", title="Throttle",
                      desc="Track a dot moving vertically using throttle only. "
                           "Push up to climb, pull back to descend."),
    "pitch":    dict(emoji="↕", title="Pitch",
                      desc="Track a dot moving vertically using pitch only."
                      "pull back to climb, Push up to descend."),
    "roll":     dict(emoji="↔", title="Roll",
                      desc="Track a dot moving horizontally using roll only."),
    "yaw":      dict(emoji="↔", title="Yaw",
                      desc="Track a dot moving horizontally using yaw only."),
    "infinity": dict(emoji="∞", title="Infinity",
                      desc="Track a dot tracing a figure-eight"),
    "pitch_roll":    dict(emoji="", title="Pitch-Roll",
                           desc="Double-axis: "
                                "Use Pitch and Roll to follow the Dot"),
    "throttle_yaw":  dict(emoji="", title="Throttle-Yaw",
                           desc="Double-axis: "
                                "Use Throttle and Yaw to follow the Dot"),
    "pitch_yaw":     dict(emoji="", title="Pitch-Yaw",
                           desc="Double-axis: "
                                "Use Pitch and Yaw to follow the Dot"),
    "throttle_roll": dict(emoji="", title="Throttle-Roll",
                           desc="Double-axis: "
                                "Use Throttle and Roll to follow the Dot"),
}


def _find_launch_python():
    """
    Returns an argv-prefix list (e.g. ["py", "-3.13"] or [sys.executable])
    for a Python interpreter that has pygame importable, or None if none
    can be found. Tries the interpreter already running this dashboard
    first (fast path — if Streamlit itself is running, numpy/pandas are
    already proven to work in it), then falls back to the same
    3.10-3.13 preference used by run_training_mode.bat, since pygame does
    not yet ship wheels for the newest Python (currently 3.14).
    """
    candidates = [[sys.executable]]
    for v in ("3.13", "3.12", "3.11", "3.10"):
        candidates.append(["py", f"-{v}"])

    for cmd in candidates:
        try:
            r = subprocess.run(
                cmd + ["-c", "import pygame"],
                capture_output=True, timeout=8,
            )
            if r.returncode == 0:
                return cmd
        except Exception:
            continue
    return None


def _current_sensitivities() -> dict:
    """Reads the dashboard's sensitivity sliders from session_state, falling
    back to the default for any not yet set (e.g. before the sliders have
    rendered once)."""
    ss = st.session_state
    return {
        "throttle": ss.get("sens_throttle", TRAINING_SENSITIVITY_DEFAULT),
        "roll":     ss.get("sens_roll",     TRAINING_SENSITIVITY_DEFAULT),
        "pitch":    ss.get("sens_pitch",    TRAINING_SENSITIVITY_DEFAULT),
        "yaw":      ss.get("sens_yaw",      TRAINING_SENSITIVITY_DEFAULT),
    }


def _launch_drill(drill_key: str, difficulty: str, duration: int):
    python_cmd = _find_launch_python()
    if python_cmd is None:
        st.error(
            "Couldn't find a Python interpreter with **pygame** installed "
            "(checked this dashboard's own interpreter, then py -3.13 down "
            "to py -3.10 — pygame doesn't yet support Python 3.14). "
            "Run `run_training_mode.bat` directly once to install it, "
            "then try launching from here again."
        )
        return

    sens = _current_sensitivities()
    launch_args = python_cmd + [
        "-m", "training.live_trainer",
        "--drill", drill_key,
        "--difficulty", difficulty,
        "--duration", str(duration),
        "--sens-throttle", str(sens["throttle"]),
        "--sens-roll", str(sens["roll"]),
        "--sens-pitch", str(sens["pitch"]),
        "--sens-yaw", str(sens["yaw"]),
    ]

    popen_kwargs = dict(cwd=PROJECT_ROOT)
    if os.name == "nt":
        # Open a real console for the drill window's process so any
        # startup error (missing controller, missing dependency, etc.)
        # is visible instead of silently vanishing — same reasoning as
        # run_training_mode.bat staying a visible console window.
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE

    try:
        subprocess.Popen(launch_args, **popen_kwargs)
        st.success(
            f"Launching **{DRILL_INFO[drill_key]['title']}** "
            f"({difficulty}, {duration}s) — a new window should open in a "
            "few seconds. Plug in your controller if you haven't already."
        )
    except Exception as e:
        st.error(f"Failed to launch: {e}")


def _drill_card(drill_key: str):
    """Renders one drill card + difficulty selector + launch button."""
    info = DRILL_INFO.get(drill_key, dict(emoji="🎮", title=drill_key.title(), desc=""))
    st.markdown(f"""
    <div class="drill-card">
      <p style="font-family:Orbitron;font-size:1.1rem;font-weight:700;
                color:#00e676;margin:0 0 6px">
        {info['emoji']}&nbsp; {info['title']}
      </p>
      <p style="font-size:0.85rem;color:#a8c9b4;margin:0 0 12px;
                min-height:70px">
        {info['desc']}
      </p>
    </div>
    """, unsafe_allow_html=True)

    default_duration_idx = TRAINING_DURATION_OPTIONS.index(int(TRAINING_DRILL_DURATION_S)) \
        if int(TRAINING_DRILL_DURATION_S) in TRAINING_DURATION_OPTIONS else 0

    dcol, tcol = st.columns(2)
    with dcol:
        difficulty = st.selectbox(
            "Difficulty", DIFFICULTY_NAMES, index=1,
            key=f"diff_{drill_key}", label_visibility="collapsed",
        )
    with tcol:
        duration = st.selectbox(
            "Duration", TRAINING_DURATION_OPTIONS, index=default_duration_idx,
            key=f"dur_{drill_key}", label_visibility="collapsed",
            format_func=lambda s: f"{s}s",
        )
    if st.button(f"▶  Launch {info['title']}", key=f"launch_{drill_key}"):
        _launch_drill(drill_key, difficulty, duration)


def _render_sensitivity_controls():
    """
    Four sliders — one per control — each a multiplier applied on top of
    that axis's existing calibrated response (see training/live_trainer.py
    crosshair_input()). Values persist in session_state across reruns and
    across drill launches, and are read by _launch_drill() at launch time
    — so this is a dashboard-wide setting, not something re-chosen per
    drill, matching how a pilot would actually want to dial in "how
    twitchy is my throttle" once and have it apply everywhere.
    """
    st.markdown('<p class="section-header">Control Sensitivity</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.82rem;color:#a8c9b4;margin:0 0 10px">'
        'Multiplier on top of each control\'s existing response — 1.0 is '
        'unchanged, lower is gentler, higher is twitchier. Applies to '
        'whichever drills use that channel; launch a drill after adjusting.'
        '</p>', unsafe_allow_html=True,
    )

    cols = st.columns(4)
    labels = [
        ("sens_throttle", "Throttle"),
        ("sens_roll",     "Roll"),
        ("sens_pitch",    "Pitch"),
        ("sens_yaw",      "Yaw"),
    ]
    for col, (key, label) in zip(cols, labels):
        with col:
            if key not in st.session_state:
                st.session_state[key] = TRAINING_SENSITIVITY_DEFAULT
            st.slider(
                label, min_value=TRAINING_SENSITIVITY_MIN, max_value=TRAINING_SENSITIVITY_MAX,
                step=0.1, key=key,
            )


def render_training_mode():
    st.markdown("""
    <div class="hero-banner">
      <p class="hero-title">ASTRA — TRAINING MODE</p>
    </div>""", unsafe_allow_html=True)

    _render_sensitivity_controls()

    st.markdown('<p class="section-header">Choose a Drill</p>',
                unsafe_allow_html=True)

    # Fixed 4-column layout matching the reference sketch:
    #   row 1 (featured, all-axis drills): [ blank | Hover | Infinity | blank ]
    #   row 2 (single-axis drills):        [ Throttle | Yaw | Pitch | Roll ]
    #   row 3 (double-axis drills):        [ Throttle-Yaw | Pitch-Roll | Pitch-Yaw | Throttle-Roll ]
    # None = an empty column slot (kept blank, not a card) — used to centre
    # Hover/Infinity over the grid rather than left-aligning them.
    layout = [
        [None,        "hover",         "infinity",    None],
        ["throttle",  "yaw",           "pitch",       "roll"],
        ["throttle_yaw", "pitch_roll", "pitch_yaw",   "throttle_roll"],
    ]

    # Safety net: if a new drill gets added to config/settings.py later and
    # someone forgets to add it to the fixed layout above, surface that
    # loudly instead of it silently never appearing on the dashboard.
    laid_out = {d for row in layout for d in row if d is not None}
    missing = set(DRILL_NAMES) - laid_out
    if missing:
        st.warning(f"Drill(s) not yet placed in the dashboard layout: {', '.join(sorted(missing))}")

    for row in layout:
        cols = st.columns(4)
        for col, drill_key in zip(cols, row):
            with col:
                if drill_key is not None:
                    _drill_card(drill_key)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#10293a;border:1px solid #40c4ff;
                border-radius:10px;padding:1rem 1.2rem;margin:1rem 0">
      <p style="font-size:0.85rem;color:#eef7f0;margin:0">
        ℹ Each drill opens in its own window (it needs a real-time render
        loop this dashboard can't provide). Scores are shown in that
        window when the drill ends — they aren't saved back into this
        dashboard yet.
      </p>
    </div>""", unsafe_allow_html=True)
