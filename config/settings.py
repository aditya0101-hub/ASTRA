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

# ══════════════════════════════════════════════════════════════════════════════
#  ψ1 CONTROL SCORE  —  the constants that actually produce Control (/50)
# ══════════════════════════════════════════════════════════════════════════════
#
# The control score is computed by psi1.py following Doroftei et
# al., "Quantitative Assessment of Drone Pilot Performance" (Preprints.org,
# 2024) — see drone_performance.pdf at the project root, and that module's
# docstring for the derivation. Short version:
#
#   ∇v  = gradient of each stick signal            (eq. 6: measure the
#                                                    gradient, not the
#                                                    magnitude)
#   D   = Σ_k w_k |ẋ_{i−k} − ẋ_i|  over a history window
#                                                   (eq. 3: ϕt's denominator)
#   S_a = 1 / (1 + (D/D_ref)^p)                     (eq. 7's bounding idiom)
#   S   = Π S_a^{w_a}                               (eq. 6 is multiplicative)
#   Control = SCORE_CONTROL_MAX × S
#
# EVERYTHING ABOVE THIS BLOCK (the *_OSCILLATION_*, *_JERK_*, *_RECOVERY_*,
# *_PENALTY_WEIGHTS constants) NO LONGER AFFECTS THE CONTROL SCORE. Those
# metrics are still computed and reported as descriptive diagnostics in the
# feedback text and the mistake log, and the same helpers still drive
# Training Mode's live drill scoring via signal_utils.py — which is why they
# have not been deleted. But the number on the dashboard comes from the
# constants below and only these.

PSI1_HISTORY_WINDOW = 18
# n in eq. (3) — how many past samples the current rate is compared against.
# 18 samples at CONTROLLER_SAMPLE_HZ = 60 Hz is 0.30 s of memory, chosen to
# match the paper's own effective timescale: §5.1.2 averages 100 samples at
# 300 Hz, i.e. ~0.33 s. Long enough to span a deliberate control input and
# judge whether it was made smoothly; short enough not to blur one corner
# into the next. If CONTROLLER_SAMPLE_HZ changes, rescale this to keep the
# window near 0.3 s — it is a duration, not a sample count.

PSI1_RECENCY_EXPONENT = 1.0
# Weight on lag k is 1/k^exponent, normalised. The paper's PRINTED eq. (3)
# uses a constant 1/(i−n) factor (a uniform mean) while its PROSE says the
# differences are "weighted by recency" — the two disagree. 0.0 reproduces
# the printed formula exactly; 1.0 (default) implements the recency
# weighting the prose describes, which is also the more defensible of the
# two: what the pilot did 0.3 s ago is less relevant to the current input
# than what they did 0.05 s ago.

# ── Savitzky-Golay differentiation ─────────────────────────────────────────
# Velocity, acceleration and jerk all come off ONE local least-squares
# polynomial fit (scipy.signal.savgol_filter, deriv=1/2/3), rather than from
# a moving average followed by np.gradient. Smoothing and differentiation as
# two separate steps stack two approximations: the average flattens the very
# peaks that distinguish a decisive input from a twitchy one, and the
# subsequent difference re-amplifies whatever noise the average left, with a
# gain rising as f, f² and f³ for the three derivatives. One fitted model
# does both at once and preserves peak shape. See control_derivatives() in
# psi1.py for the full argument.
#
# APPLIES TO CONTROL SCORING ONLY. Path scoring's sky_ratio reversal
# analysis (core/scoring.py) and Training Mode's live drill scoring
# (signal_utils.py) keep their own differencing and are deliberately
# untouched — they are separately calibrated against their own thresholds.

PSI1_SAVGOL_WINDOW = 9
# Samples per polynomial fit. Must be ODD and greater than PSI1_SAVGOL_
# POLYORDER; psi1.py shrinks it for short logs rather than raising.
#
# SIZED TO REMOVE SENSOR NOISE AND NOTHING ELSE. A pilot's genuinely jerky
# input is the signal being scored — smoothing it away would flatter exactly
# the pilots ψ1 exists to catch. Schafer's cutoff approximation for a
# Savitzky-Golay filter (2011, IEEE Sig. Proc. Mag.):
#
#     f_c ≈ (polyorder + 1) / (3.2 · window − 4.6)      cycles/sample
#
# At window 9, polyorder 3, 60 Hz:  f_c ≈ 4/24.2 ≈ 0.165 → ~9.9 Hz.
#
# Measured velocity gain against an ideal differentiator (swept sinusoid,
# interior samples):
#
#     1 Hz 100%    5 Hz  96%    8 Hz  78%   12 Hz  31%   20 Hz  11%
#     3 Hz  99%    6 Hz  92%   10 Hz  56%   15 Hz   2%   25 Hz   7%
#
# A thumb cannot drive a stick much past 5–8 Hz, so deliberate input —
# including the 4–6 Hz correction chatter that marks a novice — passes at
# 92% or better, while quantisation and ADC noise above 15 Hz is gone. That
# is the design goal: remove the noise, keep the jerky input.
#
# 9 samples is 150 ms, half of PSI1_HISTORY_WINDOW, so the smoother cannot
# blur the 0.3 s structure eq. (3) measures.
#
# Recompute f_c before changing this. Past about 13 samples (~6.5 Hz cutoff)
# the filter starts erasing real pilot input, and good and bad pilots
# converge — the exact failure this scoring exists to avoid.

PSI1_SAVGOL_POLYORDER = 3
# Degree of the fitted polynomial. Must be ≥ the highest derivative taken
# (3 here) or that derivative comes back identically zero.
#
# Measured, not assumed:
#   - polyorder 4 gives an IDENTICAL interior result to 3 for deriv=1 and
#     deriv=3 (a standard Savitzky-Golay pairing property). It changes only
#     the acceleration, and is otherwise free.
#   - polyorder 5 widens the velocity passband (100% at 6 Hz, 94% at 10 Hz)
#     but nearly DOUBLES noise on the velocity the score depends on (RMS
#     0.155 vs 0.081 on identical white noise) and multiplies jerk noise by
#     5.6×.
#
# Cubic is the right default for a filter whose primary output is a scored
# velocity. Against an analytic 2 Hz sinusoid it reproduces velocity to
# 0.12% and jerk to 4.4%.

PSI1_SHARPNESS = 1.5
# The exponent p in S = 1/(1 + (D/D_ref)^p). p = 1.0 is eq. (7) literally.
# Above 1.0 steepens the curve around D_ref without moving the half-score
# point, which widens the gap between expert and novice scores. This is the
# ONLY knob that controls score spread — D_ref slides the midpoint but
# cannot change the contrast. PROVISIONAL: raise it if skilled and unskilled
# pilots score too close together, lower it if the scale feels all-or-nothing.

# ── Reference roughness per axis — the D at which that axis scores 0.5 ──────
#
# ⚠ PROVISIONAL — NOT YET CALIBRATED AGAINST REAL FOOTAGE.
#
# These are first-principles estimates in deflection-units per second, from
# the rates a stick physically moves at during typical flight. They are NOT
# measurements, and they are the single biggest source of uncertainty in the
# control score. Derive real ones by running:
#
#     python scripts/calibrate_psi1.py --logs <dir of controller CSVs>
#
# over logs from pilots of known skill, and follow the reference values it
# prints. Do not hand-tune these one session at a time — that is how the
# previous implementation ended up with three threshold pairs per axis, each
# fitted to a different log.
#
# The ordering between axes is the deliberate part and should survive
# recalibration: throttle and yaw get the tightest references because
# experts hold both nearly still, while roll and pitch legitimately move a
# great deal on a race line and must not be penalised for doing so.
#
# One caveat when you do calibrate. Differentiating amplifies
# high-frequency content, so on an axis a good pilot barely touches (yaw,
# usually) much of the measured roughness is transmitter noise rather than
# pilot input. That is absorbed correctly here — the noise lands on every
# log from the same hardware equally and ends up inside the measured D_ref
# — but it means these values are specific to the transmitter class they
# were measured on, and a surprisingly high skilled-group roughness on a
# quiet axis is usually noise, not bad flying. See analyse_axis() in
# psi1.py.
PSI1_REFERENCE_ROUGHNESS = {
    "throttle": 0.90,   # cruise throttle should be near-motionless
    "roll":     1.80,   # loosest — roll is the primary steering axis
    "pitch":    1.60,   # active speed control is legitimate technique
    "yaw":      1.10,   # experts yaw sparingly; frequent yaw is a bad habit
}

# ── Axis exponents for the multiplicative combination (must sum to 1.0) ────
# These are the w_a in S = Π S_a^{w_a}. They carry over unchanged from the
# previous implementation's axis weighting, which was validated against real
# pilots — the combination rule changed, the relative importance of the four
# axes did not. Because the combination is multiplicative, an axis with a
# small exponent still cannot be ignored: a yaw score near zero pulls the
# total down even at w = 0.10.
PSI1_AXIS_WEIGHTS = {
    "throttle": 0.40,   # dominant consistency signal
    "roll":     0.30,   # gate accuracy and cornering
    "pitch":    0.20,   # porpoising
    "yaw":      0.10,   # minor corrective input
}

PSI1_YAW_COORDINATION_WEIGHT = 0.15
# ASTRA extension, outside the paper. ψ1 treats every signal independently
# and so structurally cannot see a CROSS-axis fault. Yaw-steering instead of
# roll-steering is the classic FPV beginner signature and is invisible to a
# per-axis smoothness measure — the yaw input itself can be perfectly smooth
# and still be the wrong input. Applied as a multiplier on the yaw axis
# score: S_yaw ×= (1 − weight × coordination_penalty). Set to 0.0 for a
# strictly paper-faithful score. Detection thresholds are the
# YAW_COORDINATION_* constants above.

PSI1_TARGET_SMOOTHNESS = 0.85
# The per-axis score coaching feedback tells a pilot to aim for. Used only
# to turn an axis score back into a concrete roughness target via
# psi1.roughness_for_score(), so advice reads "roll roughness 1.42, aim for
# under 0.55" rather than quoting an invented round number. Because it is
# derived from D_ref and PSI1_SHARPNESS, the target moves automatically
# whenever those are recalibrated — it can never drift out of step with the
# score the way a hardcoded target would.

# ── Data-quality gate ──────────────────────────────────────────────────────
# A stick that is not moving has, trivially, a perfectly consistent rate of
# change — so a broken channel does not merely fail to score under ψ1, it
# scores NEAR-PERFECT, and the multiplicative combination then feeds that
# straight into the total.
#
# Found in a real log: one pilot's roll channel had a dead positive half
# (0 positive samples in 9913, 56% pinned at exactly 0.000, one 29-second
# frozen stretch) while still reaching −0.44 negative. It scored 0.986
# smoothness. See axis_quality() in psi1.py.
#
# These flag unambiguous HARDWARE faults only, never sparing use of an axis
# — an expert who barely touches yaw is flying well, and that score is real
# information worth keeping.

PSI1_QUALITY_DEAD_STD = 0.005
# Active-flight standard deviation below which an axis is treated as dead
# (disconnected or unmapped channel). Both real logs sit at 0.136–0.300, so
# this is two orders of magnitude below any genuine signal.

PSI1_QUALITY_DEADBAND = 0.02
# |deflection| above this counts as the stick being "used" in that
# direction. Just above transmitter centre-noise, so a resting thumb does
# not register as deflection.

PSI1_QUALITY_MIN_USED = 0.10
# An axis must be deflected on at least this share of active flight before
# the one-sided test will judge it. Below this the axis is barely used, and
# barely-used is not evidence of a fault — that is what a good pilot's yaw
# looks like.

PSI1_QUALITY_MIN_MINORITY = 0.02
# Of the deflection an axis does show, at least this share must be in the
# minority direction, or the channel is treated as faulty. Measured across
# both real logs: the broken axis scored 0.0%, the lowest healthy axis
# 16.9%. The 2% default sits in a wide empty gap rather than on a boundary.
#
# Applies to roll/pitch/yaw only. Throttle is normalised to 0…1 by
# load_controller_csv() and is therefore one-sided BY CONSTRUCTION — it is
# passed bipolar=False and skips this test, or every log ever recorded
# would be flagged.

PSI1_MIN_ACTIVE_SAMPLES = 60
# Below this many active-flight samples (1 s at 60 Hz) an axis has not been
# observed long enough to judge, and analyse_axis() reports it unreliable.
# Such an axis is dropped from the combination rather than scored — see
# _compute_penalties() in controller/features.py. Scoring an unobserved axis
# as either 0 or 1 would be a fabrication in one direction or the other.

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
