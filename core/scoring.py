"""
core/scoring.py
===============
All scoring, grading, mistake detection, and drill recommendation logic.

Changes in v3
-------------
- 3-signal crash confirmation (sharpness + motion + was-normal)
- Gate miss rate incorporated into gate_score
- Per-axis technique scores stored on SessionStats
- Lap time score (0-10) as 5th sub-score — total now /110, normalised to 100
- Lap trend analysis stored on SessionStats
- Weighted final score (later laps weighted higher to reward in-session learning)
- Timestamped mistake log built and stored
- Gate-contextual feedback built and stored
"""

import statistics
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from core.data_models import FrameData, SessionStats, TimelineEvent
from config.settings import (
    SCORE_SMOOTHNESS_MAX, SCORE_CONTROL_MAX,
    SCORE_GATE_MAX, SCORE_PATH_MAX, SCORE_CONSISTENCY_MAX,
    GRADE_A_MIN, GRADE_B_MIN, SCORE_LENIENCY_FACTOR, PATH_LENIENCY_FACTOR,
    PATH_CAMERA_HFOV_DEG, PATH_ON_LINE_TOLERANCE_DEG,
    PATH_OFF_LINE_CEILING_DEG, PATH_PRESENCE_MIN_FRAMES,
    PATH_NEUTRAL_SCORE_FRACTION,
    PATH_VERTICAL_MIN_CHANGE,
    PATH_VERTICAL_INTENSITY_FLOOR, PATH_VERTICAL_INTENSITY_CEILING,
    PATH_VERTICAL_MAX_PENALTY,
    PATH_QUALITY_AT_ZERO_DEG, PATH_QUALITY_AT_TOLERANCE,
    PATH_VERTICAL_MIN_FRAMES,
    OVERCONTROL_ROLL_THRESHOLD, OVERCONTROL_PITCH_THRESHOLD,
    OVERCONTROL_THROTTLE_THRESHOLD,
    ROLL_OSCILLATION_CEILING, ROLL_JERK_CEILING,
    PITCH_OSCILLATION_CEILING, PITCH_JERK_CEILING,
    YAW_OSCILLATION_CEILING, YAW_JERK_CEILING,
    CONTROLLER_SAMPLE_HZ,
    PSI1_SHARPNESS, PSI1_TARGET_SMOOTHNESS, PSI1_YAW_COORDINATION_WEIGHT,
)
# The control-score explainers below re-use psi1's own bounding curve rather
# than re-deriving it, so a coaching target can never drift from the formula
# that produced the score it is explaining.
from psi1 import bounded_score, roughness_for_score


# ══════════════════════════════════════════════════════════════════════════════
#  DRILL LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

ASTRA_DRILL_LIBRARY: Dict[str, dict] = {
    "hover": dict(
        title="Hover Drill",
        goal="Hold position against combined drift on all four channels at "
             "once — the foundation every other control skill builds on.",
    ),
    "throttle": dict(
        title="Throttle Drill",
        goal="Isolates throttle: track a vertically-moving target using "
             "climb/descend control only, to build smoother, less twitchy "
             "throttle response.",
    ),
    "pitch": dict(
        title="Pitch Drill",
        goal="Isolates pitch: track a vertically-moving target using pitch "
             "only, to reduce pitch oscillation and overcorrection.",
    ),
    "roll": dict(
        title="Roll Drill",
        goal="Isolates roll: track a horizontally-moving target using roll "
             "only, to build cleaner, less jerky bank control.",
    ),
    "yaw": dict(
        title="Yaw Drill",
        goal="Isolates yaw: track a horizontally-moving target using yaw "
             "only, to build sparing, deliberate yaw discipline instead of "
             "yaw-steering.",
    ),
    "infinity": dict(
        title="Infinity Drill",
        goal="All four channels combined on a continuously-changing "
             "figure-eight path — coordinated multi-axis control under "
             "sustained pressure.",
    ),
    "pitch_roll": dict(
        title="Pitch-Roll Drill",
        goal="Practises pitch and roll together through a fixed "
             "four-corner sequence — the specific combination that's weak "
             "TOGETHER, not just either axis alone.",
    ),
    "throttle_yaw": dict(
        title="Throttle-Yaw Drill",
        goal="Practises throttle and yaw together through the same fixed "
             "corner sequence.",
    ),
    "pitch_yaw": dict(
        title="Pitch-Yaw Drill",
        goal="Practises pitch and yaw together through the same fixed "
             "corner sequence.",
    ),
    "throttle_roll": dict(
        title="Throttle-Roll Drill",
        goal="Practises throttle and roll together through the same fixed "
             "corner sequence.",
    ),
}


def _build_astra_drill(drill_key: str, difficulty: str, duration_s: int = 60,
                       why: str = None) -> dict:
    """
    Builds a recommendation dict for one ASTRA Training Mode drill at a
    given difficulty and duration. Keeps the SAME shape (name/duration/
    goal/steps) the dashboard's existing drill-card rendering already
    expects, so no display code needs to change — only what these drills
    recommend.

    `duration_s` must be one of TRAINING_DURATION_OPTIONS (30/60/90) —
    see recommend_drills()'s duration_for() for how it's chosen: weaker
    pilots get longer sessions, since they need more repetitions to
    develop the habit, not just to hit the target once.

    `why`, when given, is a crisp, personalised one-liner using the
    pilot's OWN measured number and its calibrated target (see
    _dominant_axis_issue()) — prepended to the generic goal text so the
    recommendation is grounded in this specific flight, not generic advice
    that would read the same for every pilot.

    The success criterion below uses Training Mode's own match-% grading
    (see training/scoring.py _grade() — 75%+ = A) rather than borrowing
    the flight assessment's oscillation/jerk numbers: those are measured
    on a different signal (raw stick output vs. crosshair tracking error),
    so treating them as directly interchangeable targets would overstate
    a precision that doesn't actually hold. Match % is what the drill
    itself measures, so it's the honest target to give here.
    """
    lib  = ASTRA_DRILL_LIBRARY[drill_key]
    diff = difficulty.capitalize()
    goal = f"{why} " + lib["goal"] if why else lib["goal"]
    next_diff = {"Easy": "Medium", "Medium": "Hard"}.get(diff)
    progression = (
        f"Score Grade A (75%+ match) twice in a row, then move up to {next_diff}."
        if next_diff else
        "Score Grade A (75%+ match) twice in a row to confirm it's solid."
    )
    return {
        "name":     f"{lib['title']} — {diff}",
        "duration": f"{duration_s}s (repeat 3-5x)",
        "goal":     goal,
        "steps": [
            "Open the ASTRA dashboard and switch to Training Mode.",
            f"Select the {lib['title']} from the drill grid.",
            f"Set difficulty to {diff} and duration to {duration_s}s.",
            f"Launch and complete the {duration_s}-second session, keeping "
            "the crosshair on the dot as much as possible.",
            progression,
        ],
    }


# Which single-axis Training Mode drill isolates each control-score axis.
AXIS_DRILL_KEY: Dict[str, str] = {
    "throttle": "throttle", "roll": "roll", "pitch": "pitch", "yaw": "yaw",
}

# Which double-axis Training Mode drill practises a given PAIR of axes
# together — used when two axes are weak at the same time, since that's
# usually a coordination problem between them, not either axis alone.
AXIS_PAIR_DRILL: Dict[frozenset, str] = {
    frozenset({"pitch", "roll"}):     "pitch_roll",
    frozenset({"throttle", "yaw"}):   "throttle_yaw",
    frozenset({"pitch", "yaw"}):      "pitch_yaw",
    frozenset({"throttle", "roll"}):  "throttle_roll",
}


# ══════════════════════════════════════════════════════════════════════════════
#  CRASH DETECTION  (Velocidrone HUD icon — primary method)
# ══════════════════════════════════════════════════════════════════════════════

def _detect_crashes_icon(frames: List[FrameData]) -> int:
    """
    Count crashes by detecting the Velocidrone red broken-drone HUD icon.

    Velocidrone displays a red icon in the top-centre of the screen when
    the drone crashes. This function counts the number of distinct crash
    events based solely on that icon — no motion spike or sharpness
    signals are used.

    A cooldown of 12 sampled frames (~3 seconds) groups the multiple
    consecutive icon-present frames that belong to one crash event into
    a single count.
    """
    if not frames:
        return 0

    COOLDOWN    = 12
    crash_count = 0
    cooldown    = 0
    in_icon     = False   # True while the icon is currently displayed

    for f in frames:
        icon = getattr(f, "crash_icon_detected", False)

        # Count only the RISING EDGE — when icon first appears (was off, now on)
        # and the cooldown from any previous crash has fully expired.
        # Cooldown is decremented at the END of the loop so that cooldown == 0
        # at the top of an iteration genuinely means the window has passed.
        if icon and not in_icon and cooldown == 0:
            crash_count += 1
            cooldown     = COOLDOWN

        in_icon = icon   # track previous state for rising-edge detection

        if cooldown > 0:
            cooldown -= 1

    return crash_count

# ══════════════════════════════════════════════════════════════════════════════
#  SCORING
# ══════════════════════════════════════════════════════════════════════════════

def compute_scores(frames: List[FrameData],
                   fps: float,
                   duration: float,
                   gate_events: list = None,
                   controller_df=None) -> SessionStats:
    """
    Compute all sub-scores and the final score.

    Parameters
    ----------
    frames         : FrameData list from extract_visual_features (fused if ctrl)
    fps            : video fps
    duration       : session duration in seconds
    gate_events    : GateEvent list from GateTracker (for miss rate)
    controller_df  : engineered DataFrame from engineer_features() (optional)
    """
    from controller.features import (
        compute_controller_control_score,
        score_throttle_management, analyse_roll_technique,
        score_pitch_control, score_yaw_discipline, score_lap_time,
        estimate_gate_miss_rate, build_timestamped_mistakes,
    )

    stats = SessionStats(
        total_frames_analyzed = len(frames),
        duration_seconds      = duration,
        fps                   = fps,
        has_controller_data   = any(f.has_controller for f in frames),
    )
    if not frames:
        return stats

    motions   = [f.motion    for f in frames]
    tilts     = [f.tilt      for f in frames]
    sharpness = [f.sharpness for f in frames]
    reds      = [f.red_pixels for f in frames]

    stats.avg_motion  = round(statistics.mean(motions), 2)
    stats.peak_motion = round(max(motions), 2)
    stats.avg_tilt    = round(statistics.mean(tilts),   2)
    stats.gate_frames = sum(1 for r in reds if r > 8_000)

    # ── Vertical (altitude) stability — computed early so both the video-only
    # control fallback below AND the path accuracy score further down can use
    # it. Measures whether the drone's altitude/pitch was OSCILLATING
    # (repeated up/down bouncing) rather than how far it strayed from a
    # slow trend line — see the design-history comment in config/settings.py
    # for why a trend-deviation (Holt residual) approach was tried and
    # rejected: it misfires on any one-time legitimate transition (e.g. the
    # pre-flight/launch view descending into normal flight orientation),
    # since a slow-adapting smoother takes many samples to "catch up" after
    # a single large step, and reads that catch-up lag as instability.
    #
    # SIGNAL SOURCE: sky_ratio (fraction of frame that is sky-coloured),
    # already computed for every sampled frame regardless of whether path
    # dots are visible — a whole-frame measurement with no per-object
    # identity to churn, unlike the tracked path dots.
    #
    # METHOD: count direction reversals in the sky_ratio series (ignoring
    # changes smaller than PATH_VERTICAL_MIN_CHANGE as noise), weighted by
    # the size of each reversal, normalised by session length. A one-time
    # monotonic transition has zero or almost zero reversals and scores
    # near 0 regardless of how large that single transition was. Genuine
    # altitude bouncing reverses direction repeatedly and scores high
    # regardless of how gradual each individual bounce is — this is what
    # actually distinguishes "the view legitimately changed once" from
    # "the drone is oscillating."
    _sky_series = [f.sky_ratio for f in frames if f.sky_ratio is not None]
    if len(_sky_series) >= PATH_VERTICAL_MIN_FRAMES:
        _sv = np.asarray(_sky_series, dtype=float)
        _diffs = np.diff(_sv)
        _reversal_mags = []
        for _t in range(1, len(_diffs)):
            if (abs(_diffs[_t]) < PATH_VERTICAL_MIN_CHANGE or
                    abs(_diffs[_t-1]) < PATH_VERTICAL_MIN_CHANGE):
                continue
            if np.sign(_diffs[_t]) != np.sign(_diffs[_t-1]):
                _reversal_mags.append((abs(_diffs[_t]) + abs(_diffs[_t-1])) / 2.0)
        _v_intensity = (float(np.sum(_reversal_mags)) / len(_sv)
                        if _reversal_mags else 0.0)
        stats.path_vertical_residual = round(_v_intensity, 5)  # field name kept for compat
        _v_penalty_raw = max(0.0, min(1.0,
            (_v_intensity - PATH_VERTICAL_INTENSITY_FLOOR)
            / (PATH_VERTICAL_INTENSITY_CEILING - PATH_VERTICAL_INTENSITY_FLOOR)))
        # Hard cap: vertical instability can reduce the path score by at
        # most PATH_VERTICAL_MAX_PENALTY, however extreme the raw reading —
        # see the calibration note in config/settings.py for why.
        stats.path_vertical_penalty  = round(min(_v_penalty_raw, PATH_VERTICAL_MAX_PENALTY), 4)
        stats.path_vertical_reliable = True
    else:
        # Too few sampled frames to judge altitude stability — apply no
        # penalty rather than guess (extremely short sessions only).
        stats.path_vertical_residual = 0.0
        stats.path_vertical_penalty  = 0.0
        stats.path_vertical_reliable = False

    m_mean = statistics.mean(motions)
    m_std  = statistics.stdev(motions) if len(motions) > 1 else 1

    # ── Spike count ───────────────────────────────────────────────────────────
    if stats.has_controller_data:
        stats.motion_spikes      = sum(1 for f in frames if f.is_spike)
        stats.total_stick_spikes = stats.motion_spikes
        tv_vals = [f.throttle_variance for f in frames
                   if f.throttle_variance is not None]
        stats.avg_throttle_variance = (round(statistics.mean(tv_vals), 4)
                                        if tv_vals else None)
        ma_vals = [f.multi_axis_count for f in frames
                   if f.multi_axis_count is not None]
        stats.avg_multi_axis = (round(statistics.mean(ma_vals), 2)
                                if ma_vals else None)
    else:
        stats.motion_spikes = sum(1 for m in motions if m > m_mean + 2 * m_std)

    # Tilt: prefer horizon_angle when available
    horizon_vals = [f.horizon_angle for f in frames if f.horizon_angle is not None]
    if horizon_vals:
        stats.extreme_tilt_count = sum(
            1 for f in frames
            if (f.horizon_angle is not None and abs(f.horizon_angle) > 50)
            or (f.horizon_angle is None and f.tilt > 70)
        )
    else:
        stats.extreme_tilt_count = sum(1 for t in tilts if t > 70)

    # ── Gate proximity events — counted TOTAL and PER LAP ───────────────────
    # Uses the same 20-frame cooldown as GateTracker so both counters agree
    # on the number of gates in the track.
    # Without the cooldown a single gate pass can register 2–3 times if
    # the drone briefly exits the red-pixel zone (drops below 3,000) while
    # still near the gate arch, inflating the expected count and producing
    # false misses.
    from config.settings import GATE_COOLDOWN_FRAMES as _GCF
    gate_evs          = 0
    gate_prox_per_lap = defaultdict(int)
    _prox_in_gate     = False
    _prox_cooldown    = 0
    for f, r in zip(frames, reds):
        if _prox_cooldown > 0:
            _prox_cooldown -= 1
        if r > 8_000 and not _prox_in_gate and _prox_cooldown == 0:
            gate_evs += 1
            gate_prox_per_lap[f.lap_number] += 1
            _prox_in_gate  = True
            _prox_cooldown = _GCF
        if r < 3_000:
            _prox_in_gate = False
    stats.gate_proximity_events = gate_evs

    # ── Crash detection ───────────────────────────────────────────────────────
    stats.crash_count = _detect_crashes_icon(frames)

    # ── Gate miss rate ─────────────────────────────────────────────────────────
    # Strategy (in order of reliability):
    #
    # A) GateTracker events available AND multiple laps:
    #    expected = max GateTracker passes across all laps.
    #    Any lap below that count has missed gates.
    #
    # B) GateTracker events available AND single lap:
    #    expected = max(GateTracker passes, gate_proximity_events on that lap).
    #    gate_proximity_events is an upper bound — if proximity > passes,
    #    the extra proximity events are gates the pilot flew near but missed.
    #
    # C) No GateTracker events (old sessions or threshold not reached):
    #    proximity_per_lap is all we have.
    #    expected = max proximity count across laps.
    #    Any lap below that has missed gates.
    #    If single lap: we cannot detect misses → neutral 25 pts (honest).

    if gate_events:
        # GateTracker produced events — use them with proximity correction
        by_lap_tracker = defaultdict(int)
        for ev in gate_events:
            by_lap_tracker[ev.lap] += 1

        # Expected = highest gate count seen on any lap
        max_tracker = max(by_lap_tracker.values(), default=0)

        # expected = GateTracker count on the best lap.
        # Both counters now share the same cooldown, so they agree on gate
        # count. We no longer inflate expected from proximity because the
        # old max(tracker, proximity) caused false misses when the proximity
        # counter double-fired on gates with secondary red-pixel lobes.
        expected = max_tracker

        gm = {}
        for ln in sorted(set(list(by_lap_tracker.keys()) +
                              list(gate_prox_per_lap.keys()))):
            passed   = by_lap_tracker.get(ln, 0)
            miss     = max(0, expected - passed)
            gm[ln]   = {
                "passed":    passed,
                "expected":  expected,
                "miss_rate": round(miss / max(expected, 1), 3),
            }
        stats.gates_per_lap  = gm
        stats.gate_miss_rate = round(
            statistics.mean(v["miss_rate"] for v in gm.values()), 3)

    elif gate_prox_per_lap:
        # No GateTracker events — fall back to proximity-per-lap
        max_prox = max(gate_prox_per_lap.values(), default=0)

        if len(gate_prox_per_lap) == 1:
            # Single lap with no cross-lap reference — cannot reliably
            # detect misses. Give neutral 25 pts and note in stats.
            stats.gates_per_lap  = {}
            stats.gate_miss_rate = 0.0
            # Neutral score applied in gate score block below
        else:
            # Multiple laps — use max as expected
            gm = {}
            for ln, prox in gate_prox_per_lap.items():
                miss  = max(0, max_prox - prox)
                gm[ln] = {
                    "passed":    prox,
                    "expected":  max_prox,
                    "miss_rate": round(miss / max(max_prox, 1), 3),
                }
            stats.gates_per_lap  = gm
            stats.gate_miss_rate = round(
                statistics.mean(v["miss_rate"] for v in gm.values()), 3)

    n = len(frames)

    # ── Smoothness (kept for display/drills only — NOT in final score) ─────────
    mp = min(stats.avg_motion / 25.0, 1.0)
    sp = min(stats.motion_spikes / (n * 0.15), 1.0)
    stats.smoothness_score = max(0.0, round(
        SCORE_SMOOTHNESS_MAX * (1 - 0.6*mp - 0.4*sp), 1))

    # ── Consistency (kept for display/drills only — NOT in final score) ──────
    cv_ = statistics.stdev(motions) / (statistics.mean(motions) + 1e-6)
    stats.consistency_score = max(0.0, round(
        SCORE_CONSISTENCY_MAX * (1 - min(cv_ / 2.0, 1.0)), 1))

    # ── Lap time (kept for display only — NOT in final score) ────────────────
    stats.lap_time_score = score_lap_time(frames)

    # ── Control score (0-50 pts) ──────────────────────────────────────────────
    # With a controller CSV: computed purely from stick data by the ψ1
    # methodology (psi1.py / controller/features.py, after Doroftei et al.
    # eq. 6 and eq. 3) — the smoothness of each stick's RATE of change,
    # combined multiplicatively across the four axes. No video quality factor
    # is applied.
    #
    # Without a CSV: there are no control signals to measure, so ψ1 cannot
    # run at all and the video proxy below is used instead. That branch is a
    # fallback, not a second opinion — it estimates control quality from
    # image cues rather than measuring it, and control_source records which
    # of the two produced the number.
    if controller_df is not None:
        ctrl_ctrl = compute_controller_control_score(
            controller_df, crash_count=0)   # crash penalty applied once below
        stats.controller_control_score = ctrl_ctrl["total"]
        stats.control_score            = ctrl_ctrl["total"]
        stats.control_source           = "controller"
        stats.video_quality_factor     = 1.0
        stats.video_instability_penalty= 0.0
        stats._axis_detail_cache       = ctrl_ctrl["detail"]
    else:
        # Video-based fallback (no CSV uploaded) — sharpness + tilt +
        # vertical-instability proxy. Weights tightened to match the stricter
        # CSV-mode formula: vertical-instability now carries the most weight
        # (0.50) since sky_ratio oscillation is the most reliable video-only
        # signal distinguishing skilled from unskilled pilots; tilt contributes
        # 0.30, sharpness 0.20 (sharpness alone is too easy to score well on
        # since most sessions are not significantly blurred).
        tp  = min(stats.extreme_tilt_count / (n * 0.20), 1.0)  # ceiling 20% (was 30%)
        shp = max(0.0, 1.0 - min(statistics.mean(sharpness) / 350.0, 1.0))  # tighter sharpness threshold
        vp  = stats.path_vertical_penalty if stats.path_vertical_reliable else 0.0
        stats.control_score  = max(0.0, round(
            SCORE_CONTROL_MAX * (1 - 0.20*tp - 0.20*shp - 0.60*vp), 1))
        stats.control_source = "video"
        stats.video_quality_factor      = 1.0
        stats.video_instability_penalty = 0.0


    # ── Gate score (0-25 pts) ─────────────────────────────────────────────────
    # Rule: 25 pts if all gates passed, −5 pts per missed gate, floor = 0.
    # Gate proximity ratio is NOT used — only gate pass count matters.
    # If no gate data available → neutral 12.5 pts (half marks).
    if stats.gates_per_lap:
        total_missed = sum(
            max(0, v["expected"] - v["passed"])
            for v in stats.gates_per_lap.values()
        )
        stats.gates_missed_total = total_missed
        stats.gate_score = max(0.0, round(
            SCORE_GATE_MAX - total_missed * 5.0, 1))
    else:
        stats.gates_missed_total = 0
        stats.gate_score = round(SCORE_GATE_MAX / 2.0, 1)   # 12.5 pts neutral

    # ── Path accuracy score (0-25 pts) ────────────────────────────────────────
    # Measures how closely the pilot followed the marked ground path (row of
    # white dots) using the per-frame path_deviation computed in
    # video_features.py._detect_path_deviation().
    #
    # deviation = 0.0   → nearest path dots dead-centre in frame (on line)
    # deviation = ±1.0  → nearest path dots at the frame edge (far off line)
    # deviation = None  → path dots not detected in this frame at all
    #
    # ANGULAR TOLERANCE MODEL
    # deviation is a normalised screen-space fraction, not a physically
    # meaningful angle on its own — 0.4 means a very different real-world
    # offset on a narrow-FOV camera than on a wide one. It is converted to
    # degrees using the configured camera horizontal FOV, then judged
    # against an explicit angular tolerance: the drone is considered ON PATH
    # (full credit) as long as the marked path stays within
    # PATH_ON_LINE_TOLERANCE_DEG (30°) of the drone's forward heading,
    # matching how a human coach would judge "following the line" — being
    # a little off-centre while still clearly on the intended path is not
    # a mistake worth penalising.
    #
    #   angle_deg = |deviation| × (PATH_CAMERA_HFOV_DEG / 2)
    #
    #   quality = 1.0                       angle_deg ≤ ON_LINE_TOLERANCE_DEG
    #   quality = taper 1.0 → 0.0           between tolerance and ceiling
    #   quality = 0.0                       angle_deg ≥ OFF_LINE_CEILING_DEG,
    #                                       OR dots not detected at all
    #                                       (path confirmed present — see
    #                                       PATH_PRESENCE_MIN_FRAMES)
    #
    #   path_accuracy_score = SCORE_PATH_MAX × mean(quality over every
    #                                               sampled frame in the lap)
    #
    # PATH-PRESENCE CONFIRMATION
    # A "missing" frame is only treated as zero-quality evidence of straying
    # off path once the path has been CONFIRMED present in this session —
    # otherwise a track with no ground-path markings at all would be scored
    # as if the pilot were permanently off a path that was never there.
    # Presence is confirmed once at least PATH_PRESENCE_MIN_FRAMES frames
    # show a valid detection anywhere in the session. If presence is never
    # confirmed, a neutral score is given instead.
    _path_devs_raw = [f.path_deviation for f in frames if f.path_deviation is not None]
    stats.path_frames_total    = len(frames)
    stats.path_frames_detected = len(_path_devs_raw)

    if stats.path_frames_detected >= PATH_PRESENCE_MIN_FRAMES and frames:
        _n_missing   = stats.path_frames_total - stats.path_frames_detected
        _half_fov    = PATH_CAMERA_HFOV_DEG / 2.0
        _tol         = PATH_ON_LINE_TOLERANCE_DEG
        _ceil        = PATH_OFF_LINE_CEILING_DEG
        _taper_span  = max(_ceil - _tol, 1e-6)   # avoid div-by-zero if misconfigured
        # Quality gradient within the tolerance zone:
        #   0°  → PATH_QUALITY_AT_ZERO_DEG   (1.0 = perfect centre)
        #   tol → PATH_QUALITY_AT_TOLERANCE  (0.85 at tolerance edge)
        # This removes the old flat 1.0 zone where any deviation up to 15° (now)
        # was identical to being dead-centre, rewarding genuine precision.
        _inner_range = PATH_QUALITY_AT_ZERO_DEG - PATH_QUALITY_AT_TOLERANCE

        _angles_deg = [abs(d) * _half_fov for d in _path_devs_raw]
        _qualities  = []
        for _ang in _angles_deg:
            if _ang <= _tol:
                # Graduated credit within tolerance zone
                _q = PATH_QUALITY_AT_ZERO_DEG - _inner_range * (_ang / max(_tol, 1e-6))
                _qualities.append(float(max(PATH_QUALITY_AT_TOLERANCE, _q)))
            elif _ang >= _ceil:
                _qualities.append(0.0)                       # at/past the ceiling
            else:
                # Taper from PATH_QUALITY_AT_TOLERANCE down to 0 between tol and ceil
                _qualities.append(
                    PATH_QUALITY_AT_TOLERANCE * (1.0 - (_ang - _tol) / _taper_span))
        _qualities.extend([0.0] * _n_missing)   # missing = zero credit, not excluded

        _mean_h_quality = float(np.mean(_qualities))
        _avg_angle      = float(np.mean(_angles_deg)) if _angles_deg else 0.0
        stats.path_horizontal_quality = round(_mean_h_quality, 4)
        stats.avg_path_deviation      = round(_avg_angle, 2)  # in degrees

        # Vertical (altitude) stability was already computed earlier in this
        # function (before the control score block, so the video-only
        # control fallback could also use it) — stats.path_vertical_penalty
        # is reused here rather than recomputed.

        # ── Combine: BOTH dimensions must be good for a high path score ──────
        _combined_quality = _mean_h_quality * (1.0 - stats.path_vertical_penalty)

        stats.rms_path_deviation  = round(1.0 - _combined_quality, 4)  # kept for display continuity
        stats.path_data_reliable  = True
        stats.path_accuracy_score = round(max(0.0, min(SCORE_PATH_MAX,
            SCORE_PATH_MAX * _combined_quality)), 1)
    else:
        # NOTE: stats.path_vertical_residual / path_vertical_penalty /
        # path_vertical_reliable were already computed earlier in this
        # function (before the control score block) and must NOT be reset
        # here — they were also used by the video-only control fallback
        # above, and remain valid/informative even when the horizontal
        # path-presence check below did not confirm a marked path.
        stats.rms_path_deviation      = 0.0
        stats.avg_path_deviation      = 0.0
        stats.path_data_reliable      = False
        stats.path_horizontal_quality = 0.0
        stats.path_accuracy_score = round(
            SCORE_PATH_MAX * PATH_NEUTRAL_SCORE_FRACTION, 1)  # neutral — path never confirmed


    # ── Cache controller_df for detect_mistakes() error diagnosis ───────────
    if controller_df is not None:
        stats._ctrl_df_cache = controller_df

    # ── Per-axis technique scores (controller mode only) ─────────────────────
    if controller_df is not None:
        tm = score_throttle_management(controller_df)
        rt = analyse_roll_technique(controller_df)
        pc = score_pitch_control(controller_df)
        yd = score_yaw_discipline(controller_df)
        stats.throttle_management = tm["composite"]
        stats.roll_technique      = rt["composite"]
        stats.pitch_control       = pc["composite"]
        stats.yaw_discipline      = yd["discipline_score"]

    # ── Overall scoring leniency ───────────────────────────────────────────────
    # Applied here, once, to each point-earning sub-score — NOT inside any
    # individual detection or penalty calculation above, all of which remain
    # completely unchanged. Each component is capped at its normal maximum
    # so the adjustment can only ever help, never push a score past its
    # ceiling. Path Accuracy uses its own PATH_LENIENCY_FACTOR rather than
    # sharing SCORE_LENIENCY_FACTOR with Control/Gate, since path detection
    # reliability varies independently of those (e.g. multi-colour dot
    # tracks) and may need separate tuning. Internal tuning knobs only —
    # never surfaced in the dashboard.
    stats.control_score       = round(min(SCORE_CONTROL_MAX,
        stats.control_score       * SCORE_LENIENCY_FACTOR), 1)
    stats.gate_score          = round(min(SCORE_GATE_MAX,
        stats.gate_score          * SCORE_LENIENCY_FACTOR), 1)
    stats.path_accuracy_score = round(min(SCORE_PATH_MAX,
        stats.path_accuracy_score * PATH_LENIENCY_FACTOR), 1)

    # ── FINAL SCORE (0-100) ───────────────────────────────────────────────────
    # Formula:  Control(0-50) + Gate(0-25) + Path Accuracy(0-25) − Crash Penalty
    # Maximum = 100.  Floor = 0.
    # Smoothness, Consistency, and Lap Time are EXCLUDED from the final score
    # (they remain computed for display and drill recommendations only).
    crash_penalty_final = min(stats.crash_count * 5.0, 25.0)  # max −25 pts
    raw_final = (stats.control_score + stats.gate_score
                 + stats.path_accuracy_score - crash_penalty_final)
    stats.final_score = min(100.0, max(0.0, round(raw_final, 1)))

    s = stats.final_score
    stats.grade = ("A" if s >= GRADE_A_MIN
                   else "B" if s >= GRADE_B_MIN
                   else "C")

    # ── "WITHOUT PATH" VARIANT (0-100) ────────────────────────────────────────
    # For sessions with no defined ground path, or where the pilot isn't
    # expected to follow one. Path Accuracy is dropped entirely; Gate
    # Score's budget doubles to fill the freed 25 points so the total still
    # reaches /100. Doubling the ALREADY-computed, already-leniency-adjusted
    # gate_score (rather than recomputing gate scoring from scratch with a
    # different max) keeps the exact same relative gate-quality signal in
    # both modes — a pilot who misses, say, half their gates loses half
    # their gate points either way, just on a bigger point scale here.
    # Control score and the crash penalty are identical in both modes —
    # neither has anything to do with whether a path was being followed.
    stats.gate_score_no_path = round(min(SCORE_GATE_MAX * 2, stats.gate_score * 2), 1)
    raw_final_no_path = (stats.control_score + stats.gate_score_no_path
                          - crash_penalty_final)
    stats.final_score_no_path = min(100.0, max(0.0, round(raw_final_no_path, 1)))

    s_np = stats.final_score_no_path
    stats.grade_no_path = ("A" if s_np >= GRADE_A_MIN
                            else "B" if s_np >= GRADE_B_MIN
                            else "C")

    # ── Timestamped mistake log ───────────────────────────────────────────────
    stats.timestamped_mistakes = build_timestamped_mistakes(frames)

    return stats


def compute_lap_scores(frames: List[FrameData],
                        fps: float,
                        gate_events: list = None,
                        controller_df=None) -> Dict[int, SessionStats]:
    """Score each lap independently."""
    by_lap: Dict[int, List[FrameData]] = defaultdict(list)
    for f in frames:
        by_lap[f.lap_number].append(f)

    lap_scores: Dict[int, SessionStats] = {}
    for lap_num in sorted(by_lap.keys()):
        lap_frames = by_lap[lap_num]
        if len(lap_frames) < 5:
            continue
        dur = max(lap_frames[-1].timestamp - lap_frames[0].timestamp, 1.0)
        lap_gate_events = None
        if gate_events:
            lap_gate_events = [e for e in gate_events if e.lap == lap_num]
        lap_scores[lap_num] = compute_scores(
            lap_frames, fps, dur,
            gate_events=lap_gate_events,
            controller_df=controller_df,
        )
    return lap_scores


# ══════════════════════════════════════════════════════════════════════════════
#  STICK INPUT ERROR DIAGNOSIS
# ══════════════════════════════════════════════════════════════════════════════

def _axis_roughness_report(axis_key: str, detail: dict) -> Tuple[float, float, float]:
    """
    Pull an axis's ψ1 numbers out of the cached control-score detail:
    (measured roughness, roughness target, score cost).

    `cost` is how much score that roughness actually removed from the axis
    — 1 − S_a — so it can be compared against other sources of loss on the
    same axis (yaw's coordination penalty) on a like-for-like basis.
    """
    key    = axis_key.lower()
    rough  = float(detail.get(f"{key}_roughness", 0.0))
    ref    = float((detail.get("roughness_ref") or {}).get(key, 0.0))
    target = roughness_for_score(PSI1_TARGET_SMOOTHNESS, ref, PSI1_SHARPNESS)
    cost   = 1.0 - bounded_score(rough, ref, PSI1_SHARPNESS) if ref > 0 else 0.0
    return rough, target, cost


def _dominant_axis_issue(axis_key: str, detail: dict) -> Tuple[str, str, str]:
    """
    Explains an axis's penalty using the SAME numbers cached from
    compute_controller_control_score() that actually produced the control
    score — so this can never point at a different problem than the one the
    score is penalising.

    WHAT DRIVES THE SCORE is ψ1 control-rate roughness (see
    psi1.py), and that is what gets quoted: the pilot's measured
    roughness against a target derived from the very constants that scored
    them. The target is computed, never hardcoded, so it stays in step if
    PSI1_REFERENCE_ROUGHNESS or PSI1_SHARPNESS are recalibrated.

    WHAT NAMES THE MECHANISM is the descriptive oscillation / jerk /
    recovery breakdown. Those no longer score anything, but they still
    describe the same stick signal, and they answer the question the
    roughness figure alone cannot: rough IN WHAT WAY. A pilot can act on
    "too many quick direction changes"; they cannot act on "roughness 1.4".
    Each is compared as a fraction of its own calibrated ceiling so the
    three are commensurable despite being on different raw scales.

    Yaw is the exception: its coordination penalty is a genuine, separate
    source of score loss, so it competes with roughness on cost rather than
    being one more texture descriptor.

    Returns (mechanism_name, crisp_value_string, crisp_target_string).
    """
    key = axis_key.lower()
    rough, target, rough_cost = _axis_roughness_report(key, detail)
    value_str  = f"control-rate roughness {rough:.2f}"
    target_str = f"under {target:.2f}"

    # Yaw only: is the coordination fault costing more score than the
    # roughness is? Both are expressed as score lost off this axis, so the
    # comparison is meaningful rather than a units mix-up.
    if key == "yaw":
        coord      = float(detail.get("yaw_coordination_penalty", 0.0))
        coord_cost = PSI1_YAW_COORDINATION_WEIGHT * coord
        if coord_cost > rough_cost:
            return ("coordination",
                    f"yaw-instead-of-roll rate {coord:.2f}", "under 0.10")

    pct_field = {"roll": "extreme_roll_pct", "pitch": "pitch_spike_pct",
                 "yaw": "large_yaw_pct"}[key]
    osc  = detail.get(pct_field, 0.0) / 100.0
    jerk = detail.get(f"{key}_jerk", 0.0)
    rec  = detail.get(f"{key}_recovery_penalty", 0.0)

    osc_ceil, jerk_ceil = {
        "roll":  (ROLL_OSCILLATION_CEILING, ROLL_JERK_CEILING),
        "pitch": (PITCH_OSCILLATION_CEILING, PITCH_JERK_CEILING),
        "yaw":   (YAW_OSCILLATION_CEILING, YAW_JERK_CEILING),
    }[key]

    textures = [
        ("oscillation", osc / osc_ceil if osc_ceil else 0.0),
        ("jerk",        jerk / jerk_ceil if jerk_ceil else 0.0),
        ("recovery",    rec),
    ]
    name, strength = max(textures, key=lambda c: c[1])
    # Nothing stands out — say "rough" plainly rather than naming a
    # mechanism the numbers do not actually support.
    if strength < 0.25:
        name = "roughness"

    return name, value_str, target_str


_MECHANISM_PLAIN: Dict[str, str] = {
    "roughness":    "stick rate keeps changing unpredictably",
    "oscillation":  "too many quick direction changes",
    "jerk":         "inputs are too abrupt",
    "recovery":     "slow to settle after corrections",
    "coordination": "steering with yaw instead of roll",
}


def detect_stick_input_errors(controller_df, stats: SessionStats = None) -> dict:
    """
    Diagnose 5 key pilot input errors from the engineered controller DataFrame.

    Errors:
        throttle_instability  – throttle not held steady during flight
        control_smoothness    – sticks moving too fast / jerky inputs
        overcontrol_agg       – sticks pushed to the limits too often
        reaction_delay        – slow to settle after each input spike
        panic_inputs          – sudden desperate stick movements

    Each entry has:
        severity : "none" | "mild" | "moderate" | "severe"
        value    : the raw measured number
        finding  : one sentence describing what was found
        actions  : dict { axis → one short fix sentence }
    """
    import numpy as np

    df    = controller_df
    total = max(len(df), 1)
    errors = {}
    detail = (getattr(stats, "_axis_detail_cache", None) or {}) if stats else {}

    # ── 1. THROTTLE INSTABILITY — the ψ1 roughness that drives the score ──────
    # Uses the exact throttle roughness cached from
    # compute_controller_control_score(), so this can never disagree with why
    # the control score's throttle component is what it is.
    #
    # Severity comes from the ratio to that axis's own reference roughness
    # rather than from absolute cut-offs. That matters: D_ref is the one
    # constant recalibration moves, and expressing the bands as multiples of
    # it means they follow automatically instead of silently going stale —
    # which is exactly how the old absolute 0.030/0.015/0.005 thresholds
    # ended up meaning something different from the score they described.
    thr_rough, thr_target, _ = _axis_roughness_report("throttle", detail)
    thr_ref = float((detail.get("roughness_ref") or {}).get("throttle", 0.0))

    if thr_ref > 0:
        ratio = thr_rough / thr_ref
        sev = ("severe"   if ratio > 1.50 else
               "moderate" if ratio > 0.80 else
               "mild"     if ratio > 0.40 else "none")
    else:
        # No cached ψ1 numbers (a video-only session). Say nothing rather
        # than guessing from a differently-scaled fallback statistic.
        sev = "none"

    errors["throttle_instability"] = {
        "severity": sev,
        "value":    round(thr_rough, 4),
        "finding":  (f"Throttle keeps drifting instead of holding a steady cruise "
                     f"— rate roughness {thr_rough:.2f}, target under {thr_target:.2f}."),
        "actions": {
            "Throttle": "Hold throttle still for 3s on every straight — no touching until the turn. "
                        "Recommended: Throttle Drill in Training Mode.",
        }
    }

    # ── 2. CONTROL SMOOTHNESS — worst of Roll/Pitch/Yaw, using the SAME ────────
    # technique scores shown on the Performance Radar (roll_technique /
    # pitch_control / yaw_discipline), with the specific dominant sub-metric
    # (oscillation / jerk / recovery / coordination) named via
    # _dominant_axis_issue() — same cached numbers, same thresholds as the
    # score, so this is never a second opinion, just an explanation of the
    # first one.
    axis_scores = {
        "Roll":  getattr(stats, "roll_technique", None) if stats else None,
        "Pitch": getattr(stats, "pitch_control", None)  if stats else None,
        "Yaw":   getattr(stats, "yaw_discipline", None) if stats else None,
    }
    worst_axis, worst_score = None, 1.0
    for axis, sc in axis_scores.items():
        if sc is not None and sc < worst_score:
            worst_axis, worst_score = axis, sc

    if worst_axis is not None and detail:
        penalty = round(1.0 - worst_score, 3)
        sev = ("severe"   if penalty > 0.55 else
               "moderate" if penalty > 0.30 else
               "mild"     if penalty > 0.12 else "none")
        mech, val_str, target_str = _dominant_axis_issue(worst_axis, detail)
        plain = _MECHANISM_PLAIN.get(mech, "inconsistent control")
        AXIS_TIP = {
            "Roll":  "Roll in over 0.3s, don't snap the stick. Recommended: Roll Drill.",
            "Pitch": "Ease pitch gradually, never a sudden push. Recommended: Pitch Drill.",
            "Yaw":   "Steer with roll, use yaw sparingly. Recommended: Yaw Drill.",
        }
        errors["control_smoothness"] = {
            "severity": sev,
            "value":    penalty,
            "finding":  f"{worst_axis} is your weakest axis — {plain}.",
            "actions": {worst_axis: AXIS_TIP[worst_axis]},
        }
    else:
        errors["control_smoothness"] = {"severity": "none", "value": 0.0,
                                        "finding": "", "actions": {}}

    # ── 3. OVERCONTROL & AGGRESSIVENESS ─────────────────────────────────────
    # Thresholds are named constants in config/settings.py (OVERCONTROL_*)
    # so this session-level diagnosis and the per-frame "OVER CONTROL"
    # pop-up in core/annotator.py always use an identical definition.
    over_roll     = float((df["roll"].abs()     > OVERCONTROL_ROLL_THRESHOLD).sum() / total)
    over_pitch    = float((df["pitch"].abs()    > OVERCONTROL_PITCH_THRESHOLD).sum() / total)
    over_throttle = float((df["throttle"].abs() > OVERCONTROL_THROTTLE_THRESHOLD).sum() / total)
    agg           = float(((df["roll"].abs() > 0.80) |
                           (df["pitch"].abs() > 0.80) |
                           (df["throttle"].abs() > 0.85)).sum() / total)
    combined_val  = max(over_roll, over_pitch, over_throttle, agg)
    worst_name    = max([("Roll", over_roll), ("Pitch", over_pitch),
                         ("Throttle", over_throttle)], key=lambda x: x[1])[0]
    sev = ("severe"   if combined_val > 0.35 else
           "moderate" if combined_val > 0.18 else
           "mild"     if combined_val > 0.08 else "none")
    errors["overcontrol_agg"] = {
        "severity": sev,
        "value":    round(combined_val * 100, 1),
        "finding":  f"Sticks near maximum {combined_val*100:.0f}% of the flight — worst: {worst_name}. No margin left to correct.",
        "actions": {
            "Roll": (
                f"Roll maxed {over_roll*100:.0f}% of the time — keep it under 70%, turn earlier."
            ) if over_roll > 0.02 else "Roll range is fine.",
            "Pitch": (
                f"Pitch maxed {over_pitch*100:.0f}% of the time — cap cruise at 40-45°."
            ) if over_pitch > 0.02 else "Pitch range is fine.",
            "Throttle": (
                f"Throttle maxed {over_throttle*100:.0f}% of the time — stay under 80% cruise."
            ) if over_throttle > 0.02 else "Throttle range is fine.",
        }
    }

    # ── 4. REACTION DELAY ───────────────────────────────────────────────────
    spike_idx = np.where(df["is_spike"].values)[0]
    recovery_times = []
    for idx in spike_idx:
        for j in range(idx, min(idx + 40, total)):
            if df["total_rate"].iloc[j] < 0.15:
                recovery_times.append(j - idx)
                break
        else:
            recovery_times.append(40)
    avg_rec  = float(np.mean(recovery_times)) if recovery_times else 0.0
    n_spikes = len(spike_idx)
    sev = ("severe"   if avg_rec > 25 else
           "moderate" if avg_rec > 15 else
           "mild"     if avg_rec > 8  else "none")
    errors["reaction_delay"] = {
        "severity": sev,
        "value":    round(avg_rec, 1),
        "finding":  f"Takes {avg_rec/CONTROLLER_SAMPLE_HZ:.2f}s to settle after a big input ({n_spikes} measured) — each correction is triggering another.",
        "actions": {
            "All axes": "Hold the new stick position for 0.3s after every input before touching it again.",
        }
    }

    # ── 5. PANIC INPUTS ─────────────────────────────────────────────────────
    rates       = df["total_rate"].values
    mean_r      = float(rates.mean())
    std_r       = float(rates.std()) if len(rates) > 1 else 1.0
    panic_th    = max(mean_r + 3.5 * std_r, 0.8)
    panic_count = int((rates > panic_th).sum())
    panic_rate  = float(panic_count / total * 100)
    sev = ("severe"   if panic_rate > 3.0 else
           "moderate" if panic_rate > 1.5 else
           "mild"     if panic_rate > 0.5 else "none")
    errors["panic_inputs"] = {
        "severity": sev,
        "value":    round(panic_rate, 2),
        "finding":  f"{panic_count} panic inputs ({panic_rate:.1f}% of flight) — sudden movements far larger than normal, usually make things worse.",
        "actions": {
            "Throttle": (
                "If a crash feels close, reduce throttle by 20% and hold. "
                "Do not cut throttle completely."
            ),
            "Roll":     (
                "To recover from a tilt, apply one small, slow roll to level. "
                "Do not yank the stick."
            ),
            "Pitch":    (
                "To slow down urgently, ease pitch back by 10–15°. "
                "Do not pull sharply — it can flip the drone."
            ),
            "Yaw":      (
                "When things go wrong, take your thumb off the yaw stick. "
                "Yaw at high speed makes recovery harder."
            ),
        }
    }

    return errors


def detect_mistakes(frames: List[FrameData],
                    stats: SessionStats) -> SessionStats:
    """
    Produce pilot-friendly mistake summaries and coaching feedback
    from the 5 key stick input errors, plus crashes and gate misses.
    """
    mistakes: List[str] = []
    feedback: List[str] = []
    total = max(len(frames), 1)

    ICON  = {"severe": "", "moderate": "", "mild": ""}
    LABEL = {"severe": "Needs urgent work",
             "moderate": "Needs improvement", "mild": "Minor issue"}
    NAMES = {
        "throttle_instability": "Throttle Instability",
        "control_smoothness":   "Stick Smoothness",
        "overcontrol_agg":      "Overcontrol / Aggressiveness",
        "reaction_delay":       "Reaction Delay",
        "panic_inputs":         "Panic Inputs",
    }

    def card(icon: str, title: str, finding: str, actions: dict) -> str:
        rows = "".join(
            f"<li style='margin:7px 0;line-height:1.6;color:#0d2b4e'>"
            f"<span style='display:inline-block;min-width:82px;"
            f"font-weight:700;color:#0d47a1'>{ax}</span>"
            f"<span style='color:#0d2b4e'>{tip}</span></li>"
            for ax, tip in actions.items()
        )
        finding_html = (
            f"<div style='font-size:0.87rem;color:#1a3a5c;"
            f"margin-bottom:10px'>{finding}</div>"
        ) if finding else ""
        return (
            f"<div style='margin:8px 0 16px 0;padding:12px 16px;"
            f"background:#f1f8e9;border-left:4px solid #1565c0;"
            f"border-radius:0 6px 6px 0'>"
            f"<div style='font-weight:700;font-size:1rem;"
            f"color:#0d2b4e;margin-bottom:6px'>{icon} {title}</div>"
            f"{finding_html}"
            f"<ul style='margin:0;padding-left:0.6rem;list-style:none'>"
            f"{rows}</ul></div>"
        )

    # ── Diagnose stick input errors ───────────────────────────────────────────
    stick_errors: dict = {}
    ctrl_df = getattr(stats, "_ctrl_df_cache", None)
    if ctrl_df is not None:
        stick_errors = detect_stick_input_errors(ctrl_df, stats)

    ORDER = ["throttle_instability", "control_smoothness",
             "overcontrol_agg", "reaction_delay", "panic_inputs"]

    for key in ORDER:
        err = stick_errors.get(key)
        if not err or err["severity"] == "none":
            continue
        sev  = err["severity"]
        icon = ICON[sev]
        name = NAMES[key]
        label = LABEL[sev]

        # One-line summary for the Mistakes list — keeps the technical
        # finding (residual values, rates, etc.) since that's exactly the
        # diagnostic detail this list is for.
        mistakes.append(
            f"{icon} <b>{name}</b> — {label}. {err['finding']}"
        )

        # Coaching Feedback — action only, no repeated raw numbers (the
        # pilot already saw those in Mistakes Detected above); light text
        # colours to match the dark dashboard theme instead of the navy
        # tones card() uses internally (those work there because that's
        # rendered on its own pale card background, not the dark page).
        if sev in ("severe", "moderate"):
            feedback.append(card(icon, f"{name} — What to do", "", err["actions"]))
        else:
            first_ax, first_tip = next(iter(err["actions"].items()))
            feedback.append(
                f"{icon} <b style='color:#eef7f0'>{name}:</b> "
                f"<b style='color:#69d4ff'>{first_ax}:</b> "
                f"<span style='color:#eef7f0'>{first_tip}</span>"
            )

    # ── No CSV — video-only fallback ──────────────────────────────────────────
    if not stick_errors:
        sp = stats.motion_spikes / total * 100
        if sp > 15:
            mistakes.append(
                f" <b>Jerky Flight</b> — {stats.motion_spikes} large motion "
                f"spikes ({sp:.0f}% of session). "
                "Upload a controller CSV to see which stick is causing this."
            )
        tp = stats.extreme_tilt_count / total * 100
        if tp > 25:
            mistakes.append(
                f" <b>Steep Banking</b> — steep tilt in {tp:.0f}% of frames. "
                "Roll into turns earlier so you need less bank angle."
            )

    # ── Crashes ───────────────────────────────────────────────────────────────
    n_crash = stats.crash_count
    if n_crash >= 5:
        ded = min(n_crash * 5, 25)
        mistakes.append(
            f" <b>Crashes — {n_crash} crashes (−{ded} pts)</b>. "
            "Speed too fast. Reduce Speed "
            "Complete 3 laps in a row without crashing."
        )
        feedback.append(card(
            "", f"Crashes ({n_crash}) — How to stop crashing",
            f"{n_crash} crashes cost you −{ded} pts. Speed is the main cause.",
            {
                "Throttle": (
                    "Drop to 60% throttle for the whole session. "
                    "Only raise it after 3 crash-free laps in a row."
                ),
                "Roll": (
                    "Start every turn earlier. Wider, slower turns are easier "
                ),
                "Pitch": (
                    "Fly at 30° forward pitch maximum. "
                    "Slower speed gives you more time to react."
                ),
                "Yaw": (
                    "After a crash: lift with throttle and level with pitch. "
                    "Do not add yaw while recovering."
                ),
            }
        ))
    elif n_crash >= 2:
        ded = n_crash * 5
        mistakes.append(
            f" <b>Crashes — {n_crash} crashes (−{ded} pts)</b>. "
            "Check the Mistake Log to find where they happened."
        )
        feedback.append(card(
            "", f"Crashes ({n_crash}) — How to reduce them",
            f"−{ded} pts lost. Look at the Mistake Log timestamps "
            f"and slow down in those sections.",
            {
                "Throttle": "Cut speed by 10% in difficult sections.",
                "Roll":     "Enter every turn earlier.",
                "Pitch":    "Ease pitch back slightly on gate approach to buy reaction time.",
                "Yaw":      "No yaw at high speed. It destabilises the drone when you need control most.",
            }
        ))
    elif n_crash == 1:
        mistakes.append(
            " <b>1 Crash (−5 pts)</b>. "
            "Check the Mistake Log for the exact time. "
        )
    else:
        feedback.append(
            " <b>No crashes — good discipline.</b> "
            "Zero crash penalty."
        )

    # ── Gate misses ───────────────────────────────────────────────────────────
    missed = getattr(stats, "gates_missed_total", 0)
    if missed > 0:
        ded = min(missed * 5, 50)
        mistakes.append(
            f" <b>Gate Misses — {missed} gate(s) missed (−{ded} pts)</b>. "
            "5 points lost per gate."
        )
        feedback.append(card(
            "", f"Gate Misses ({missed}) — How to fix",
            f"{missed} gate(s) missed (−{ded} pts). "
            "Reduce speed, then work on approaching gate centre.",
            {
                "Throttle": (
                    "Drop to 50% throttle on the problem section. "
                    "Speed up only after crossing all gates cleanly at slow speed."
                ),
                "Roll": (
                    "Aim at the centre of the gate opening before 2 seconds. "
                    "Maintain straight and level flight before gate crossing."
                ),
                "Pitch": (
                    "Reduce pitch angle to to 25° during gate approach. "
                    "Less pitch = less speed = more time to line up."
                ),
                "Yaw": (
                    "One small yaw tap to point at the gate, then zero yaw. "
                    "Do not yaw while flying through the opening."
                ),
            }
        ))
    else:
        feedback.append(
            " <b>All gates passed — full gate score.</b> "
        )

    # ── Lap trend ─────────────────────────────────────────────────────────────
    lap_trend = getattr(stats, "lap_trend", "")
    cause = getattr(stats, "lap_trend_cause", "")
    rec   = getattr(stats, "lap_trend_rec",   "")
    if lap_trend == "degrading":
        mistakes.append(
            f" <b>Getting worse each lap</b> — {cause}. "
            "You may be fatigued or pressing too hard. Take a break."
        )
        if rec:
            feedback.append(f" <b>Lap trend tip:</b> {rec}")
    elif lap_trend == "erratic":
        mistakes.append(
            f" <b>Inconsistent laps</b> — {cause}. "
            "Focus on one thing per lap — throttle one lap, roll the next."
        )
    elif lap_trend == "improving":
        feedback.append(
            f" <b>You are improving each lap</b> — {cause}. {rec}"
        )
    elif lap_trend == "consistent":
        feedback.append(
            f" <b>Consistent laps</b> — good repeatability. {rec}"
        )

    # ── What is already working well ─────────────────────────────────────────
    clean_labels = {
        "throttle_instability": "Throttle steadiness",
        "control_smoothness":   "Stick smoothness",
        "overcontrol_agg":      "Stick range",
        "reaction_delay":       "Recovery speed",
        "panic_inputs":         "Panic control",
    }
    clean = [clean_labels[k]
             for k, e in stick_errors.items() if e["severity"] == "none"]
    if clean:
        feedback.append(
            " <b>Already good: " + ", ".join(clean) + ".</b> "
            "Keep doing what you are doing on these — do not change them."
        )

    # ── Perfect session ───────────────────────────────────────────────────────
    if not mistakes:
        feedback.append(card(
            "", "Excellent Session — Next targets",
            "No errors found on any of the five key input checks. "
            "Push your performance further with these challenges:",
            {
                "Throttle": "Raise cruise to 85% and keep the same steady hold.",
                "Roll":     "Start each roll 0.1 s earlier to use shallower arcs.",
                "Pitch":    "Try 50° cruise pitch on straights for more top speed.",
                "Yaw":      "Fly one lap with zero yaw to see how little you actually need.",
            }
        ))

    stats.mistakes = mistakes
    stats.feedback = feedback
    return stats


# ══════════════════════════════════════════════════════════════════════════════
#  DRILL RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

def recommend_drills(stats: SessionStats, gate_scores: Dict) -> List[Tuple[str, dict]]:
    """
    Recommends ASTRA TRAINING MODE drills (played inside ASTRA itself —
    see training/live_trainer.py — not the simulator) based purely on the
    control score and the four per-axis technique scores
    (throttle_management/roll_technique/pitch_control/yaw_discipline).

    Deliberately does NOT draw on gate/crash/lap-time metrics the way the
    old simulator-drill version did — Training Mode has no gates or track
    to crash on, so it has no drill that could plausibly fix those; that
    feedback still surfaces elsewhere (mistakes/feedback text), just not
    as a "drill" recommendation here.

    Logic
    -----
    - Foundational: overall control score very low, or 3+ axes weak at
      once -> start with the Hover drill before isolating individual axes.
    - Any axis below the "needs work" bar (0.75) -> its matching
      single-axis drill, HIGH priority if genuinely poor (<0.40), MEDIUM
      otherwise, difficulty scaled to how weak that axis is.
    - Two specific axes weak AT THE SAME TIME -> the matching double-axis
      drill too, since that combination is usually a coordination problem
      between the two, not either axis in isolation.
    - Nothing weak and control score already strong -> Infinity (hard) as
      a "push further" suggestion rather than nothing to recommend.
    """
    recs: List[Tuple[str, dict]] = []

    axis_scores = {
        "throttle": stats.throttle_management,
        "roll":     stats.roll_technique,
        "pitch":    stats.pitch_control,
        "yaw":      stats.yaw_discipline,
    }
    detail = getattr(stats, "_axis_detail_cache", None) or {}

    def why_for(axis: str) -> str:
        """Crisp, personalised one-liner: the pilot's actual number for
        this axis's dominant issue, not generic advice. Falls back to a
        plain score mention if the detailed sub-metrics aren't cached
        (e.g. video-only sessions with no controller CSV)."""
        if axis == "throttle":
            # Throttle has no oscillation/jerk texture worth naming (it is a
            # one-directional axis a pilot holds, not one they steer with),
            # so quote the ψ1 roughness and its computed target directly.
            if detail.get("roughness_ref"):
                rough, target, _ = _axis_roughness_report("throttle", detail)
                return (f"Throttle: control-rate roughness {rough:.2f} "
                        f"(target under {target:.2f}).")
            return f"Throttle score {axis_scores['throttle']:.2f}."
        if detail:
            _, val_str, target_str = _dominant_axis_issue(axis.capitalize(), detail)
            return f"{axis.capitalize()}: {val_str} (target {target_str})."
        return f"{axis.capitalize()} score {axis_scores[axis]:.2f}."

    def difficulty_for(score: float) -> str:
        if score < 0.40: return "easy"
        if score < 0.70: return "medium"
        return "hard"

    def duration_for(score: float) -> int:
        """
        Weaker pilots get LONGER sessions, not just an easier difficulty —
        building a new habit takes more repetitions than confirming an
        existing one does. Same severity thresholds as difficulty_for()
        so the two stay in step (a pilot who gets "Easy" also gets the
        longest duration, not a mismatched combination).
        """
        if score < 0.40: return 90
        if score < 0.70: return 60
        return 30

    weak_axes = [(axis, score) for axis, score in axis_scores.items()
                 if score is not None and score < 0.75]

    if stats.control_score < 20 or len(weak_axes) >= 3:
        recs.append(("HIGH PRIORITY",
                     _build_astra_drill("hover", "easy", duration_s=90)))

    for axis, score in sorted(weak_axes, key=lambda x: x[1]):
        pri = "HIGH PRIORITY" if score < 0.40 else "MEDIUM PRIORITY"
        recs.append((pri, _build_astra_drill(
            AXIS_DRILL_KEY[axis], difficulty_for(score),
            duration_s=duration_for(score), why=why_for(axis))))

    weak_names = {a for a, _ in weak_axes}
    for pair, drill_key in AXIS_PAIR_DRILL.items():
        if pair <= weak_names:
            worst = min(axis_scores[a] for a in pair)
            pair_why = " ".join(why_for(a) for a in sorted(pair))
            recs.append(("HIGH PRIORITY", _build_astra_drill(
                drill_key, difficulty_for(worst),
                duration_s=duration_for(worst), why=pair_why)))

    if not weak_axes and stats.control_score >= 45:
        recs.append(("LOW PRIORITY",
                     _build_astra_drill("infinity", "hard", duration_s=30)))

    seen: set = set()
    unique    = []
    for pri, drill in recs:
        if drill["name"] not in seen:
            seen.add(drill["name"])
            unique.append((pri, drill))
    return unique[:5]


# ══════════════════════════════════════════════════════════════════════════════
#  TIMELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_timeline(frames: List[FrameData]) -> List[TimelineEvent]:
    if not frames:
        return []
    events    = []
    motions   = [f.motion for f in frames]
    m_mean    = statistics.mean(motions)
    m_std     = statistics.stdev(motions) if len(motions) > 1 else 1
    prev_gate = False

    for f in frames:
        if f.motion > m_mean + 2.5 * m_std and f.motion > 25:
            events.append(TimelineEvent(
                timestamp=f.timestamp, event_type="MOTION SPIKE",
                detail=f"motion={f.motion:.1f}  lap={f.lap_number}",
                color="#ff9100", icon="",
            ))
        if f.near_gate and not prev_gate:
            events.append(TimelineEvent(
                timestamp=f.timestamp, event_type="GATE APPROACH",
                detail=f"red_px={f.red_pixels:,}  lap={f.lap_number}",
                color="#00e676", icon="",
            ))
        if f.extreme_tilt:
            angle_str = (f"{abs(f.horizon_angle):.0f}°"
                         if f.horizon_angle is not None
                         else f"tilt={f.tilt:.1f}")
            events.append(TimelineEvent(
                timestamp=f.timestamp, event_type="EXTREME BANK",
                detail=f"{angle_str}  lap={f.lap_number}",
                color="#ff5252", icon="↩",
            ))
        if f.is_spike and f.roll_rate is not None:
            events.append(TimelineEvent(
                timestamp=f.timestamp, event_type="STICK SPIKE",
                detail=(f"roll={f.roll_rate:.3f}  "
                        f"thr={f.throttle:.2f}  lap={f.lap_number}"),
                color="#e040fb", icon="",
            ))
        prev_gate = f.near_gate

    return sorted(events, key=lambda e: e.timestamp)
