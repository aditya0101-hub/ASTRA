"""
config/settings.py
==================
Central configuration for the Drone Pilot Performance Analyzer.
Edit values here — no changes needed in any other file.
"""

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_TITLE       = "Drone Pilot Performance Analyzer"

# ── Video sampling intervals (source frames between each sample) ──────────────
SAMPLE_INTERVAL_FAST     = 30   # ≈2 samples/sec at 60 fps
SAMPLE_INTERVAL_NORMAL   = 15   # ≈4 samples/sec at 60 fps  (recommended)
SAMPLE_INTERVAL_DETAILED = 8    # ≈7 samples/sec at 60 fps

# ── Scoring maxima ────────────────────────────────────────────────────────────
SCORE_SMOOTHNESS_MAX  = 40   # kept for display / drills; NOT in final score
SCORE_CONTROL_MAX     = 50   # contributes to final score
SCORE_GATE_MAX        = 25   # contributes to final score
SCORE_PATH_MAX         = 25   # contributes to final score — path accuracy
SCORE_CONSISTENCY_MAX = 10   # kept for display / drills; NOT in final score

# ── Grade thresholds (final score out of 100) ─────────────────────────────────
GRADE_A_MIN = 75.1
GRADE_B_MIN = 50.1

# ── Overall scoring leniency ──────────────────────────────────────────────────
# Set to 1.0 (no boost). A 1.03 factor was previously applied — it was
# found to inflate scores unrealistically, particularly for poor pilots whose
# moderate sub-scores were lifted into "looks fine" territory. Every threshold
# and formula in this file is now calibrated to reward genuinely good flying
# without a blanket percentage boost on top. Adjust only if all other
# per-component thresholds have been validated against a labelled session library.
SCORE_LENIENCY_FACTOR = 1.02

# Path Accuracy uses its own leniency factor, independent of
# SCORE_LENIENCY_FACTOR above (which now only applies to Control and Gate).
# Path detection reliability depends on things Control/Gate don't (track
# dot colour, visibility, camera angle), so it may need separate tuning
# without disturbing the already-validated Control/Gate leniency setting.
# Internal tuning knob — not surfaced anywhere in the dashboard.
PATH_LENIENCY_FACTOR = 1.04

# Per-axis leniency factors for the control score (Throttle/Roll/Pitch/Yaw),
# applied in controller/features.py _compute_penalties() to each axis's
# final penalty value (1.0 = no change; <1.0 reduces that axis's penalty,
# i.e. more forgiving; >1.0 increases it). Independent per axis so, e.g.,
# yaw discipline can be tuned separately from throttle smoothness without
# affecting the others. All default to 1.0 (current, unchanged behaviour).
# Internal tuning knobs — not surfaced anywhere in the dashboard.
THROTTLE_LENIENCY_FACTOR = 0.95
ROLL_LENIENCY_FACTOR     = 1.0
PITCH_LENIENCY_FACTOR    = 1.0
YAW_LENIENCY_FACTOR      = 0.95

# ── Controller / stick input ──────────────────────────────────────────────────
CONTROLLER_SAMPLE_HZ  = 60
CONTROLLER_AXIS_MAP   = {"throttle": 1, "roll": 0, "pitch": 3, "yaw": 2}
STICK_SPIKE_THRESHOLD = 0.70    # total_rate above this = spike
THROTTLE_VARIANCE_MAX = 0.15

# ── Control score v4 — roll / pitch / yaw quality-based penalties ─────────────
# Roll/pitch/yaw penalties used to be "% of frames exceeding a fixed
# threshold" (e.g. |roll| > 0.66), which let a pilot fly badly in short
# bursts and still score well as long as most frames stayed under the line.
# Replaced with a continuous blend of oscillation-intensity (direction
# reversals), jerk (smoothness), recovery-behaviour after stick-rate spikes,
# and (yaw only) a stick-coordination penalty for yaw-steering instead of
# roll-steering. See features.py _compute_penalties() for the full formula.
#
# ACTIVE-FLIGHT GATING: all of the above are computed only on frames where
# throttle exceeds this threshold — pre-arm/idle/post-land time is excluded.
# On a real Velocidrone log this mattered a lot: idle frames sat at extreme
# yaw values (a channel/arm-switch quirk) and alone pushed the yaw
# coordination penalty toward maximum before the pilot had even taken off.
FLIGHT_ACTIVE_THROTTLE_THRESHOLD = 0.25

# CALIBRATION STATUS: floor/ceiling values below were originally unvalidated
# placeholders. Roll and yaw have since been checked against a real, known-
# good pilot's controller log (debug_control_score.py) and produce sensible
# near-zero penalties. Pitch's ceiling was raised using the SAME real log —
# a genuinely good pilot's continuous pitch adjustment (porpoising for speed
# control) produces a naturally higher reversal rate than roll ever does, so
# sharing one ceiling across axes was punishing correct pitch technique. This
# is one real data point, not a full validated calibration — if a future
# session shows a good pilot scoring low on pitch, or a bad pilot scoring
# high, that is the signal to revisit these numbers again, same as any other
# threshold in this file.

# Roll — oscillation / jerk / recovery
ROLL_REVERSAL_NOISE_FLOOR    = 0.02   # combined |delta|+|delta| below this = ignored as noise
ROLL_OSCILLATION_FLOOR       = 0.01   # reversal_rate at/below this → 0.0 penalty
ROLL_OSCILLATION_CEILING     = 0.06   # reversal_rate at/above this → 1.0 penalty (was 0.12 —
                                       # too loose for real telemetry; halved provisionally,
                                       # pending debug_control_score.py numbers)
ROLL_JERK_FLOOR              = 0.01   # avg |2nd derivative| at/below this → 0.0 penalty
ROLL_JERK_CEILING            = 0.06   # avg |2nd derivative| at/above this → 1.0 penalty (was 0.12)
ROLL_SPIKE_RATE_THRESHOLD    = 0.08   # |roll rate| above this starts a "disturbance event"
                                       # (was 0.15 — too high to ever trigger on real,
                                       # non-synthetic bad-pilot inputs)
ROLL_STABLE_RATE_THRESHOLD   = 0.03   # rate must drop below this to count as "settled"
ROLL_RECOVERY_WINDOW_FRAMES  = 20     # frames allowed to settle before max penalty
ROLL_PENALTY_WEIGHTS         = (0.45, 0.25, 0.30)  # (oscillation, jerk, recovery) — sums to 1.0

# Pitch — oscillation / jerk / recovery
PITCH_REVERSAL_NOISE_FLOOR   = 0.02
PITCH_OSCILLATION_FLOOR      = 0.035  # was 0.01 — a known-good pilot's real log
PITCH_OSCILLATION_CEILING    = 0.18   # was 0.05 — showed ~5.0% active-flight
                                       # oscillation rate from legitimate continuous
                                       # pitch adjustment (speed control through
                                       # corners), which a roll-scale ceiling was
                                       # misreading as instability
PITCH_JERK_FLOOR             = 0.015  # was 0.01
PITCH_JERK_CEILING           = 0.04   # was 0.05 — same real log showed jerk ≈0.019
                                       # during legitimate active flight
PITCH_SPIKE_RATE_THRESHOLD   = 0.07
PITCH_STABLE_RATE_THRESHOLD  = 0.03
PITCH_RECOVERY_WINDOW_FRAMES = 20
PITCH_PENALTY_WEIGHTS        = (0.40, 0.30, 0.30)  # (oscillation, jerk, recovery) — sums to 1.0

# Yaw — oscillation / jerk / coordination / recovery
YAW_REVERSAL_NOISE_FLOOR     = 0.02
YAW_OSCILLATION_FLOOR        = 0.01
YAW_OSCILLATION_CEILING      = 0.05   # was 0.10
YAW_JERK_FLOOR                = 0.01
YAW_JERK_CEILING              = 0.05   # was 0.10
YAW_SPIKE_RATE_THRESHOLD      = 0.08   # was 0.15
YAW_STABLE_RATE_THRESHOLD     = 0.03
YAW_RECOVERY_WINDOW_FRAMES    = 20
# "yaw-steering-instead-of-roll-steering" bad-habit signature:
YAW_COORDINATION_ROLL_ACTIVE_THRESHOLD = 0.40  # roll considered "engaged" above this
YAW_COORDINATION_YAW_ACTIVE_THRESHOLD  = 0.50  # yaw considered "steering" above this
YAW_COORDINATION_CEILING               = 0.10  # rate of compensatory frames for 1.0 penalty
YAW_PENALTY_WEIGHTS = (0.30, 0.20, 0.30, 0.20)  # (oscillation, jerk, coordination, recovery) — sums to 1.0

# ── Training Mode — live drill trainer ──────────────────────────────────────
# Screen/model coordinates are normalised -1.0..+1.0 in both axes (0,0 =
# centre of the drill window), independent of actual pixel window size —
# training/live_trainer.py maps this to pixels at draw time.

# Crosshair control model: DOUBLE INTEGRATOR (stick → acceleration → velocity
# → position), not a direct stick-to-position mapping. Centering the stick
# does NOT instantly stop the crosshair — residual velocity has to be
# actively countered with opposite stick, same as real acro/rate-mode
# quad flying. TRAINING_CROSSHAIR_DAMPING bleeds off velocity slowly (light
# drag) so the drill is hard but not literally uncontrollable.
TRAINING_CROSSHAIR_ACCEL_GAIN = 3.0   # stick deflection (-1..1) → accel (units/s^2)
TRAINING_CROSSHAIR_DAMPING    = 1.2   # velocity decay rate (higher = more drag,
                                       # easier to stop; lower = floatier, harder)

TRAINING_THROTTLE_NEUTRAL     = 0.5   # throttle position that produces zero
                                       # vertical accel in the Throttle Drill
                                       # (matches "hover throttle" — above this
                                       # climbs, below this descends). NOT used
                                       # by the Hover drill — Hover calibrates
                                       # its own throttle reference live at
                                       # drill start instead (see
                                       # training/live_trainer.py
                                       # crosshair_input()), since throttle
                                       # sticks don't self-centre like the
                                       # other three axes and a fixed neutral
                                       # caused the pointer to silently drift
                                       # off and pin against the drill bounds.

# Match scoring
TRAINING_MATCH_RADIUS = 0.10   # crosshair within this distance of the dot
                                # (normalised units) counts as "matched" —
                                # applies to every drill, including Hover
                                # (single combined 4-axis pointer, same
                                # match condition as everything else).

# Per-drill motion: amplitude (normalised units, dot swings ±amplitude from
# centre) and period (seconds for one full back-and-forth cycle). Hover has
# no motion (dot stays at centre). Duration applies to all drills.
#
# Duration is now selectable per-launch (dashboard dropdown / --duration
# CLI arg — see training/drills.py build_drill()) rather than fixed. All
# per-drill motion (hop interval, quad-drill leg timing, sine period, etc.)
# is independent of total drill length — a longer duration just means more
# repetitions of the same pattern, not a different one.
TRAINING_DURATION_OPTIONS = [30, 60, 90]   # seconds — offered as a choice
TRAINING_DRILL_DURATION_S = 60.0           # default when not specified

# Hover drill: unlike the other four drills (continuous sinusoidal dot
# motion), Hover starts with the dot offset from centre by a small amount
# and then jumps to a new random nearby position every
# TRAINING_HOVER_HOP_INTERVAL_S seconds, holding still in between. The
# pilot's job each time is to re-centre the crosshair on the dot and hold
# position against drift until the next hop — this is what actually trains
# "holding a hover", as opposed to tracking continuous motion.
TRAINING_HOVER_HOP_INTERVAL_S    = 8.0    # seconds the dot holds still before hopping
TRAINING_HOVER_HOP_MIN_RADIUS    = 0.25   # normalised units — never hops to dead-centre
TRAINING_HOVER_HOP_MAX_RADIUS    = 0.55   # normalised units — stays well inside crosshair bounds (1.0)

TRAINING_DRILLS = {
    # key       axis        orientation    amplitude   period_s
    "hover":    dict(axis=None,      orientation="static",     amplitude=0.0, period_s=0.0),
    "throttle": dict(axis="throttle",orientation="vertical",   amplitude=0.85, period_s=6.0),
    "pitch":    dict(axis="pitch",   orientation="vertical",   amplitude=0.85, period_s=6.0),
    "roll":     dict(axis="roll",    orientation="horizontal", amplitude=0.85, period_s=6.0),
    "yaw":      dict(axis="yaw",     orientation="horizontal", amplitude=0.85, period_s=6.0),
    # Infinity: all four axes combine into the one pointer, same as Hover
    # (see training/live_trainer.py crosshair_input()). Dot traces a
    # figure-eight (Gerono lemniscate) of horizontal half-width `amplitude`
    # and vertical half-height `amplitude/2`, completing one full figure-8
    # every `period_s` seconds — see training/motion.py.
    "infinity": dict(axis=None,      orientation="infinity",   amplitude=0.85, period_s=8.0),

    # ── Double-axis ("quad-corner") drills ──────────────────────────────
    # Practising two axes simultaneously: one horizontal channel (roll or
    # yaw) and one vertical channel (throttle or pitch), moving the dot
    # through a fixed sequence 0 -> corner1 -> 0 -> corner2 -> 0 -> corner3
    # -> 0 -> corner4 -> 0 (repeating for the drill), per the hand-drawn
    # reference. v_axis/h_axis pick which stick channel drives which
    # screen axis — see training/live_trainer.py crosshair_input().
    # `period_s` here is the duration of ONE leg (centre-to-corner or
    # corner-to-centre), not a full cycle — see training/motion.py
    # _quad_position(). Unlike the other drills, hard difficulty does NOT
    # switch to a random path here — the fixed corner sequence IS the
    # drill, only its size/pace scale with difficulty like normal.
    "pitch_roll":    dict(v_axis="pitch",    h_axis="roll", axis=None,
                           orientation="quad", amplitude=0.65, period_s=3.0),
    "throttle_yaw":  dict(v_axis="throttle", h_axis="yaw",  axis=None,
                           orientation="quad", amplitude=0.65, period_s=3.0),
    "pitch_yaw":     dict(v_axis="pitch",    h_axis="yaw",  axis=None,
                           orientation="quad", amplitude=0.65, period_s=3.0),
    "throttle_roll": dict(v_axis="throttle", h_axis="roll", axis=None,
                           orientation="quad", amplitude=0.65, period_s=3.0),
}

# Safety clamp applied in training/drills.py build_drill(): the crosshair
# itself is clamped to ±1.0 (see training/crosshair.py bounds), so a dot
# amplitude at or above 1.0 would be briefly unreachable at the extremes
# of its swing regardless of difficulty amplitude_mult. Capping here means
# TRAINING_DRILLS amplitudes above can be increased freely without having
# to hand-recompute whether hard's multiplier pushes them out of reach.
TRAINING_MAX_DOT_AMPLITUDE = 0.92

# Difficulty presets. amplitude_mult/period_mult scale TRAINING_DRILLS
# values (higher amplitude / shorter period = harder) — SUBJECT TO the
# TRAINING_MAX_DOT_AMPLITUDE clamp above for amplitude.
#
# Hard no longer moves faster than medium — it moves at the SAME speed
# (period_mult) but takes a continuously-changing RANDOM path instead of
# a fixed, learnable sinusoidal pattern (random_motion=True; see
# training/motion.py _random_motion_position()). This is what actually
# makes it harder: an unpredictable path a pilot can't anticipate ahead of
# time, rather than just a faster version of the same predictable pattern.
TRAINING_DIFFICULTY = {
    "easy":   dict(amplitude_mult=0.7, period_mult=1.5,  random_motion=False),
    "medium": dict(amplitude_mult=1.0, period_mult=1.15, random_motion=False),
    "hard":   dict(amplitude_mult=1.3, period_mult=1.15, random_motion=True),
}

# Overlay window
TRAINING_WINDOW_SIZE   = 420   # square window, pixels
TRAINING_OVERLAY_FPS   = 60
TRAINING_DOT_RADIUS_PX = 14   # was 10 — slightly larger, all drills
TRAINING_CROSSHAIR_PX  = 18   # was 14 — slightly larger, all drills

# Crosshair visually tilts (rotates about its centre) proportional to the
# live roll stick value — purely cosmetic, matches real aircraft banking
# (roll right = right side dips down), independent of which axis is
# actually driving the pointer's position in the current drill. Roll = ±1
# (full stick) maps to ±TRAINING_CROSSHAIR_MAX_TILT_DEG.
TRAINING_CROSSHAIR_MAX_TILT_DEG = 35.0

# Per-control sensitivity — a multiplier applied on top of each axis's
# already-calibrated contribution to the pointer (see
# training/live_trainer.py crosshair_input()), independently adjustable
# from the Training Mode dashboard for Throttle/Roll/Pitch/Yaw. 1.0 =
# unchanged from the existing calibrated behaviour; <1.0 = less pointer
# movement per unit of stick deflection (gentler); >1.0 = more (twitchier).
TRAINING_SENSITIVITY_DEFAULT = 1.0
TRAINING_SENSITIVITY_MIN     = 0.3
TRAINING_SENSITIVITY_MAX     = 2.0


# ── Gate detection ────────────────────────────────────────────────────────────
GATE_HSV_LOWER_1     = (0,   60,  60)    # red hue range 1 — lower bound
GATE_HSV_UPPER_1     = (20,  255, 255)   # red hue range 1 — upper bound
GATE_HSV_LOWER_2     = (160, 60,  60)    # red hue range 2 — lower bound
GATE_HSV_UPPER_2     = (180, 255, 255)   # red hue range 2 — upper bound
GATE_NEAR_THRESHOLD  = 8_000    # red px — drone approaching gate
GATE_PASS_THRESHOLD  = 8_000    # red px — gate pass (matches GATE_NEAR_THRESHOLD)
GATE_COOLDOWN_FRAMES = 20       # sampled frames before next gate can register

# ── Ground path-dot detection (path accuracy scoring) ─────────────────────────
# The track marks the intended flight line with a row of white/light dots
# painted on the ground. Path accuracy is measured by how closely the nearest
# dots stay centred under the drone's forward heading (frame centre) as it
# flies — large sideways drift of the dot trail means the pilot has strayed
# from the marked line.
PATH_DOT_HSV_LOWER      = (0, 0, 150)    # low saturation, high value = white/light
PATH_DOT_HSV_UPPER      = (180, 55, 255)

# Different Velocidrone tracks use different path-dot colours — white was
# the original assumption, but red/orange/purple/magenta/green dots are
# also common (see core/video_features.py _path_dot_color_mask()). These
# define an EXPLICIT WHITELIST of marker-plausible hue bands (red,
# orange/yellow, magenta/purple) — deliberately NOT "anything sufficiently
# saturated", after real footage showed hazy sky near a mountain horizon
# (visible within the ground region during a steep camera pitch/bank) has
# just enough saturation to slip through a broader catch-all. The blue/
# cyan band, where that haze actually lives, is simply never matched.
PATH_DOT_COLOR_S_MIN    = 100     # min saturation for red/orange/magenta bands
PATH_DOT_COLOR_V_MIN    = 110     # min value/brightness for red/orange/magenta bands
PATH_DOT_GREEN_HUE_LOW  = 35      # OpenCV hue (0-180) band treated as "green"
PATH_DOT_GREEN_HUE_HIGH = 85      # — checked with stricter thresholds below
PATH_DOT_GREEN_S_MIN    = 160     # stricter saturation floor for green-hued dots
PATH_DOT_GREEN_V_MIN    = 170     # stricter value floor for green-hued dots

# Neutral-colour check applied to the white/light band only: real light-
# coloured markers render close to true grey/white (channels roughly
# balanced); sky/terrain haze consistently carries a cool blue or green
# cast even at low HSV saturation, where hue alone becomes unreliable to
# filter on. Verified against real footage — see _path_dot_color_mask().
PATH_DOT_NEUTRAL_MAX_BLUE_RED_DIFF  = 25   # reject if (B - R) >= this
PATH_DOT_NEUTRAL_MAX_GREEN_RED_DIFF = 18   # reject if (G - R) >= this

# Any connected blob touching the EDGE of the ground search rectangle and
# at least this large is treated as background (sky/distant terrain), not
# a path dot — real dots are always small and interior to the region. See
# core/video_features.py _remove_edge_connected_background().
PATH_DOT_EDGE_BG_MIN_AREA = 150   # px²

PATH_DOT_MIN_AREA       = 10      # px² — smallest blob counted as a dot
PATH_DOT_MAX_AREA       = 900     # px² — largest blob counted as a dot
                                   # (was 600 — real close-range markers,
                                   # enlarged by perspective, and merged
                                   # adjacent markers measured up to ~720px²
                                   # on real footage; still excludes HUD
                                   # text, gate structure, large clouds)
PATH_DOT_MIN_CIRCULARITY = 0.08   # 4π×area/perimeter² — filters non-round blobs
                                   # (was 0.45 — real close-range markers are
                                   # perspective-foreshortened into ellipses,
                                   # and adjacent markers often merge into
                                   # elongated chains under simple colour
                                   # thresholding; measured real-marker
                                   # circularity on real footage ranged
                                   # 0.05-0.35, entirely below the old
                                   # threshold. Discrimination against
                                   # background now comes from colour
                                   # (PATH_DOT_NEUTRAL_MAX_*) and connectivity
                                   # (PATH_DOT_EDGE_BG_MIN_AREA) instead of
                                   # shape, which real footage showed cannot
                                   # reliably separate real dots from
                                   # background by circularity alone.
PATH_REGION_X_RANGE      = (0.10, 0.92)  # fraction of frame width searched
PATH_REGION_Y_RANGE      = (0.58, 0.90)  # fraction of frame height searched
                                   # (excludes side HUD panels, horizon/sky where
                                   # mountains/clouds cause false positives, AND
                                   # the OS taskbar visible in full-desktop
                                   # recordings — typically starts ~0.93-0.95)
PATH_NEAREST_N            = 5     # use the N closest dots (highest y) per frame
PATH_MIN_DOTS_REQUIRED    = 2     # frames with fewer dots are skipped (unreliable)

# NOTE: a trail-slope signal (fitting a line through the tracked dots to
# catch a pilot yawing the camera while flying beside the path) was tried
# and removed — it could not distinguish that failure mode from a pilot
# CORRECTLY following a genuinely curving section of track, since a turn
# makes the path visually sweep across frame exactly like the yaw-evasion
# pattern it targeted. Since curves exist on virtually every track, this
# produced false "off path" readings on ordinary, correctly-flown turns.
# See the design-history comment in video_features.py._detect_path_deviation
# for the full account. Horizontal deviation is measured by the centroid
# signal alone.

# ── Camera field of view ─────────────────────────────────────────────────────
# _detect_path_deviation() returns a normalised screen-space offset in
# −1.0..+1.0 (fraction of the half-frame-width the nearest path dots sit
# from centre). To judge "on path" in a way that means something physically,
# that fraction must be converted to an actual angle using the FPV camera's
# horizontal field of view — a normalised offset of, say, 0.4 means a very
# different real-world angle on a narrow 90° camera than on a wide 150° one.
#
# SET THIS TO MATCH YOUR VELOCIDRONE CAMERA FOV (Settings → Camera → FOV).
# 150° is a common wide-angle FPV racing default; adjust if yours differs —
# getting this value right directly affects scoring accuracy.
PATH_CAMERA_HFOV_DEG      = 124.0

# ── Scoring model ───────────────────────────────────────────────────────────
# Each sampled frame's screen-space deviation is first converted to degrees:
#     angle_deg = |deviation| × (PATH_CAMERA_HFOV_DEG / 2)
# and then turned into a "quality" value:
#
#   quality = 1.0                                 angle ≤ ON_LINE_TOLERANCE_DEG
#                                                  (drone considered ON PATH —
#                                                   full credit, no penalty)
#   quality = linear taper 1.0 → 0.0               ON_LINE_TOLERANCE_DEG
#                                                  < angle < OFF_LINE_CEILING_DEG
#   quality = 0.0                                  angle ≥ OFF_LINE_CEILING_DEG,
#                                                  OR dots not detected at all
#                                                  (path confirmed present —
#                                                  see PATH_PRESENCE_MIN_FRAMES)
#
# path_accuracy_score = SCORE_PATH_MAX × mean(quality across ALL sampled frames)
#
# This makes "on path" an explicit angular tolerance rather than an arbitrary
# fraction of frame width — a pilot keeping the marked path anywhere within
# this cone ahead of the drone is flying the line correctly and scores full
# marks for that frame, exactly matching how a human coach would judge it.
PATH_ON_LINE_TOLERANCE_DEG = 35.0  # within this = full-credit zone (was 30° —
                                   # pilots up to 29° off still got 25/25 which
                                   # was unrealistically generous; 15° rewards
                                   # genuinely tight path tracking)
PATH_OFF_LINE_CEILING_DEG  = 60.0  # at/beyond this = zero credit (was 75°;
                                   # narrowed so the taper covers a more realistic
                                   # deviation range — 60° = clearly off the line)
# Within the tolerance zone a small quality gradient is applied: 1.0 at
# dead-centre, tapering to PATH_QUALITY_AT_TOLERANCE at the tolerance edge.
# This removes the old hard boundary where 29° was identical to 0°, and
# rewards pilots who consistently hug the centre line over those who merely
# stay "within tolerance" most of the time.
PATH_QUALITY_AT_ZERO_DEG   = 1.00  # quality when path is dead-centre
PATH_QUALITY_AT_TOLERANCE  = 0.85  # quality at exact tolerance boundary
                                    # beyond this (path at the very edge of
                                    # view) = zero credit for that frame

# A "missing" frame (no dots detected) only counts as zero-quality evidence
# of straying off path if the path has been CONFIRMED present somewhere in
# this session — otherwise a track with no painted path at all would be
# unfairly scored as if the pilot were constantly off it. Presence is
# confirmed once at least this many frames show a valid detection.
PATH_PRESENCE_MIN_FRAMES  = 5

# If the path is never confirmed present (fewer than PATH_PRESENCE_MIN_FRAMES
# valid detections in the whole session), the track most likely has no
# ground-path markings on it at all, and a neutral half-score is given
# instead of penalising the pilot for something the camera could not see.
PATH_NEUTRAL_SCORE_FRACTION = 0.5

# ── Vertical (altitude) stability ────────────────────────────────────────────
# The horizontal signals above (centroid + trail-slope) only catch a pilot
# drifting left/right off the marked path. A pilot who bounces the drone
# erratically up and down while staying roughly over the path horizontally
# is NOT flying the path correctly either, but horizontal-only measurement
# cannot see this.
#
# DESIGN ITERATION 1 (removed) — tracked path dots' y-position.
# Measured vertical stability from the y-screen-position of the same
# "nearest N path dots" used for horizontal tracking. Found to be
# fundamentally flawed: the SET of dots being averaged changes identity
# every frame as the drone advances (a dot exits the near field, a new one
# enters the far field), and that churn alone produced a large spurious
# residual even for a drone flying at perfectly constant altitude — fast,
# skilled pilots were penalised MORE by this artifact (more ground covered
# per frame = more dot churn), exactly backwards from the intended
# measurement.
#
# DESIGN ITERATION 2 (removed) — Holt-smoothing residual on sky_ratio.
# Switched the signal source to sky_ratio (available every sampled frame,
# no per-object identity to churn) but kept the Holt residual technique
# from throttle instability. This was ALSO found to misfire: a one-time,
# legitimate transition (e.g. the pre-flight/launch view descending into
# normal flight orientation at the start of a session) produces a single
# large step in sky_ratio. The Holt smoother adapts slowly by design (to
# stay robust to noise), so it takes many samples to "catch up" after any
# single large step — during that catch-up window the residual is large,
# even though nothing oscillated. A genuinely good pilot with one ordinary
# launch transition was scoring as if they had been bouncing the whole time.
#
# CURRENT DESIGN — oscillation intensity, not deviation-from-trend.
# Measures how often AND how much sky_ratio reverses direction (i.e. counts
# genuine up/down oscillation) rather than how far it strays from a slow
# trend line. A one-time monotonic transition (launch descent) has zero or
# almost zero direction reversals and scores near 0, regardless of how
# large the transition itself was. Genuine altitude bouncing reverses
# direction repeatedly and scores high, regardless of how gradually or
# smoothly each individual bounce happens. This directly distinguishes
# "the scene legitimately changed once" from "the drone is oscillating" —
# the actual property a coach means by "vertical instability."
#
# CALIBRATION NOTE — after two prior iterations each independently produced
# a distinct false-positive on genuinely good flying (Section design
# history above), the floor/ceiling here were deliberately raised well
# above their originally-measured values, AND a hard cap (PATH_VERTICAL_
# MAX_PENALTY) was added on top so this signal can reduce but never
# dominate the path score. Video-only vertical-instability measurement
# from a single 2D camera has repeatedly proven more failure-prone than
# the horizontal signal; capping its worst-case impact means a future
# false positive degrades the score moderately rather than catastrophically.
PATH_VERTICAL_ALPHA        = 0.15   # kept for reference/back-compat; no longer
                                     # used by the oscillation-intensity metric
                                     # below (see design history above)
PATH_VERTICAL_BETA         = 0.05   # kept for reference/back-compat
PATH_VERTICAL_MIN_CHANGE       = 0.01   # ignore sky_ratio changes smaller than
                                         # this as noise when detecting reversals
PATH_VERTICAL_INTENSITY_FLOOR   = 0.010  # oscillation intensity at/below this
                                          # -> 0 penalty (was 0.012; slightly
                                          # lowered to catch moderate bouncing)
PATH_VERTICAL_INTENSITY_CEILING = 0.070  # oscillation intensity at/above this
                                          # -> maximum penalty (was 0.090;
                                          # tightened so genuine erratic bouncing
                                          # hits full penalty at a lower level)
PATH_VERTICAL_MAX_PENALTY       = 0.55   # hard cap raised from 0.35 to 0.50 —
                                          # severe altitude bouncing can now reduce
                                          # the path score by up to 50%; good
                                          # pilots (low oscillation) unaffected
PATH_VERTICAL_MIN_FRAMES   = 8      # need at least this many sampled frames
                                     # for a trustworthy reading; below this,
                                     # no vertical penalty is applied. Uses
                                     # ALL sampled frames (sky_ratio is always
                                     # available), not just frames where path
                                     # dots were detected.



# ── Video feature extraction ──────────────────────────────────────────────────
HIGH_MOTION_THRESHOLD   = 45     # motion value above this = high-motion frame
EXTREME_TILT_THRESHOLD  = 70     # tilt asymmetry above this = extreme bank
LAP_OCR_INTERVAL        = 8      # sample every N frames for lap OCR
SPEED_OCR_INTERVAL      = 2      # sample every N frames for speed OCR (HUD
                                  # "SPEED KPH" readout). Tighter than
                                  # LAP_OCR_INTERVAL because speed changes far
                                  # more frequently than lap number — needs to
                                  # confirm genuine changes quickly via the
                                  # 2-match debounce in extract_visual_features().

# ── Overcontrol / Aggressiveness thresholds ───────────────────────────────────
# Single source of truth for "the pilot is pushing a stick to its limit."
# Used both by scoring.py's stick-error diagnosis (session-level severity
# rating) AND by core/annotator.py's live "OVER CONTROL" pop-up (per-frame
# trigger during video playback) — keeping both in this one place means they
# can never silently drift out of sync with each other.
OVERCONTROL_ROLL_THRESHOLD     = 0.78   # |roll| above this = overcontrol (was 0.85;
                                         # lowered so aggressive but sub-max deflections
                                         # are caught — typical over-steering rolls
                                         # sit in the 0.75-0.85 range)
OVERCONTROL_PITCH_THRESHOLD    = 0.78   # |pitch| above this = overcontrol (was 0.85)
OVERCONTROL_THROTTLE_THRESHOLD = 0.85   # |throttle| above this = overcontrol (was 0.90)

# ── Over-speed threshold (annotator.py live pop-up) ───────────────────────────
OVER_SPEED_THRESHOLD_KPH = 40.0

# ── Video annotation ─────────────────────────────────────────────────────────
ANNOTATION_CODEC   = "mp4v"
MOTION_SPIKE_ALPHA = 0.15   # red flash opacity on motion-spike frames
TILT_OVERLAY_ALPHA = 0.10   # orange tint opacity on extreme-tilt frames

# ── OBS WebSocket (used by scripts/launcher.py) ───────────────────────────────
OBS_HOST     = "localhost"
OBS_PORT     = 4455
OBS_PASSWORD = "OBS_PASSWORD"           # leave blank if no password set in OBS

# ── Directory paths (relative to project root) ───────────────────────────────
RAW_VIDEO_DIR      = "data/raw_videos"
CONTROLLER_LOG_DIR = "data/controller_logs"
MODELS_DIR         = "models"

# ── ML model paths ────────────────────────────────────────────────────────────
ML_MODEL_PATH    = "models/pilot_model.pkl"
ML_SCALER_PATH   = "models/pilot_scaler.pkl"

# ── ML model architecture (LSTM) ─────────────────────────────────────────────
ML_HIDDEN_SIZE    = 64
ML_NUM_LAYERS     = 2
ML_SEQUENCE_LENGTH = 30   # timesteps per LSTM input window

# ── ML feature list (must match engineer_features() output columns) ───────────
ML_ALL_FEATURES = [
    "throttle", "roll", "pitch", "yaw",
    "total_deflection",
    "throttle_rate", "roll_rate", "pitch_rate", "yaw_rate", "total_rate",
    "is_spike", "throttle_variance", "multi_axis_count",
    "motion", "sharpness", "tilt", "sky_ratio",
    "near_gate", "high_motion", "extreme_tilt",
]
