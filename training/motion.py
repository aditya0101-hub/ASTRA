"""
training/motion.py
===================
Computes the target dot's (x, y) position in normalised -1..1 screen space
as a pure function of elapsed drill time. No mutable state — every call
recomputes the position from (drill, elapsed_s) alone — so this stays easy
to test independently of the render loop, even for the Hover drill's
"jump to a new position every N seconds" behaviour (see below).
"""

import math
import random

from training.drills import DrillConfig
from config.settings import (
    TRAINING_HOVER_HOP_INTERVAL_S,
    TRAINING_HOVER_HOP_MIN_RADIUS,
    TRAINING_HOVER_HOP_MAX_RADIUS,
)


def dot_position(drill: DrillConfig, elapsed_s: float) -> tuple:
    """
    Hover      -> dot starts offset from centre (not at dead-centre) and
                  holds still for TRAINING_HOVER_HOP_INTERVAL_S seconds,
                  then jumps to a new random nearby position, repeating
                  for the rest of the drill. Trains re-centring + holding
                  position against drift, not continuous tracking.
    Quad       -> dot follows a FIXED sequence through all four corners
                  and back to centre each time: 0 -> 1 -> 0 -> 2 -> 0 -> 3
                  -> 0 -> 4 -> 0, looping for the rest of the drill (see
                  _quad_position()). Never randomised, even on hard —
                  the fixed sequence is the drill.

    All other drills (vertical / horizontal / infinity):
      random_motion=False (easy/medium) -> fixed sinusoidal pattern, same
                  as always: predictable, learnable shape/timing.
      random_motion=True  (hard)        -> continuously-changing RANDOM
                  path at the SAME speed as medium (see
                  _random_motion_position()) — harder because it can't be
                  anticipated, not because it's faster.

    Sinusoidal (not linear ping-pong) for the fixed-pattern drills so the
    dot's velocity is continuous — no instant direction-reversal at the
    endpoints. The random-path and quad drills use smoothstep easing
    between waypoints for the same reason.
    """
    if drill.key == "hover":
        return _hover_hop_position(drill, elapsed_s)

    if drill.orientation == "quad":
        return _quad_position(drill, elapsed_s)

    if drill.orientation == "static" or drill.period_s <= 0:
        return (0.0, 0.0)

    if drill.random_motion:
        return _random_motion_position(drill, elapsed_s)

    if drill.orientation == "infinity":
        return _infinity_position(drill, elapsed_s)

    phase = 2.0 * math.pi * elapsed_s / drill.period_s
    offset = drill.amplitude * math.sin(phase)

    if drill.orientation == "vertical":
        return (0.0, offset)
    else:  # "horizontal"
        return (offset, 0.0)


def _quad_position(drill: DrillConfig, elapsed_s: float) -> tuple:
    """
    Double-axis drills: dot moves centre -> corner -> centre -> next
    corner -> ... through all four corners in order, looping for the rest
    of the drill. Corners, matching the reference sketch (screen Y is
    positive-DOWN):

        1 = top-right    = (+amplitude, -amplitude)
        2 = bottom-right = (+amplitude, +amplitude)
        3 = bottom-left  = (-amplitude, +amplitude)
        4 = top-left     = (-amplitude, -amplitude)

    Sequence is 0-1-0-2-0-3-0-4-0 -> 8 equal-length legs, each taking
    `drill.period_s` seconds (here meaning "one leg", not "one full
    cycle" — see TRAINING_DRILLS comment in config/settings.py). Position
    within a leg is smoothstep-eased between its start and end waypoint,
    same reasoning as everywhere else in this file: continuous velocity,
    no snapping at the corners or at centre.
    """
    a = drill.amplitude
    waypoints = [
        (0.0, 0.0),    # centre
        (a, -a),       # 1: top-right
        (0.0, 0.0),    # centre
        (a, a),        # 2: bottom-right
        (0.0, 0.0),    # centre
        (-a, a),       # 3: bottom-left
        (0.0, 0.0),    # centre
        (-a, -a),      # 4: top-left
    ]
    n = len(waypoints)
    leg_duration = max(drill.period_s, 0.5)
    cycle_duration = leg_duration * n

    t = elapsed_s % cycle_duration
    leg = int(t // leg_duration)
    frac = (t - leg * leg_duration) / leg_duration
    ease = _smoothstep(frac)

    start = waypoints[leg]
    end = waypoints[(leg + 1) % n]
    x = start[0] + (end[0] - start[0]) * ease
    y = start[1] + (end[1] - start[1]) * ease
    return (x, y)


def _infinity_position(drill: DrillConfig, elapsed_s: float) -> tuple:
    """
    Figure-eight path (Gerono lemniscate), traced continuously for the
    whole drill — no direction reversal, just a repeating loop:

        x(t) = amplitude * sin(angle)
        y(t) = amplitude * 0.5 * sin(2 * angle)
        angle = 2*pi * elapsed_s / period_s

    This crosses itself at the centre (0, 0) twice per loop (like a
    horizontal "∞"), with horizontal half-width `amplitude` and vertical
    half-height `amplitude / 2` — matching real infinity-symbol proportions
    (wider than it is tall).
    """
    omega = 2.0 * math.pi / drill.period_s if drill.period_s > 0 else 0.0
    angle = omega * elapsed_s

    x = drill.amplitude * math.sin(angle)
    y = drill.amplitude * 0.5 * math.sin(2.0 * angle)
    return (x, y)


def _smoothstep(t: float) -> float:
    """Classic smoothstep easing, clamped to [0, 1] input/output."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _random_waypoint_1d(seed: int, axis_tag: str, elapsed_s: float,
                         period_s: float, amplitude: float) -> float:
    """
    Smoothly-interpolated random motion on one axis: pick a new random
    target value for each segment, ease-interpolate between the current
    and next target. Deterministic per (seed, axis_tag, segment) so a
    single drill run is reproducible frame-to-frame, but different attempts
    (fresh drill.seed) and different axes (different axis_tag) each get an
    independent, uncorrelated sequence — e.g. Infinity's x and y don't just
    move in lockstep.

    TWO independent sources of variation, both randomised per segment:
      - target value (uniform across the full ±amplitude range) -> DIRECTION
        varies: consecutive segments can continue the same way, reverse
        sharply, or make only a small move — no fixed pattern.
      - segment DURATION (0.5x-1.6x of a period_s/2 baseline, instead of a
        fixed length) -> SPEED varies: some legs are covered quickly, others
        drawn out, rather than every leg taking identically as long.

    Segment durations differ, so — unlike a fixed interval — which segment
    `elapsed_s` falls into can't be found with simple division; walk forward
    accumulating durations until passing elapsed_s. Cheap in practice (at
    most a few dozen iterations for a 40s drill) and keeps this a pure
    function of (seed, axis_tag, elapsed_s) — no persistent state needed.
    """
    base_interval = max(period_s / 2.0, 0.5)

    def _segment_duration(seg: int) -> float:
        rng = random.Random(f"{seed}-{axis_tag}-dur-{seg}")
        return base_interval * rng.uniform(0.5, 1.6)

    def _target(seg: int) -> float:
        rng = random.Random(f"{seed}-{axis_tag}-{seg}")
        return rng.uniform(-amplitude, amplitude)

    t_acc, segment, dur = 0.0, 0, _segment_duration(0)
    while t_acc + dur <= elapsed_s and segment < 1000:  # safety cap
        t_acc += dur
        segment += 1
        dur = _segment_duration(segment)

    frac = (elapsed_s - t_acc) / dur if dur > 0 else 0.0
    a, b = _target(segment), _target(segment + 1)
    return a + (b - a) * _smoothstep(frac)


def _random_motion_position(drill: DrillConfig, elapsed_s: float) -> tuple:
    """
    Hard-difficulty motion: random (not fixed-pattern) path, independent
    per axis so the result isn't just a randomly-timed version of the same
    straight line/figure-eight shape.
    """
    if drill.orientation == "vertical":
        y = _random_waypoint_1d(drill.seed, "v", elapsed_s, drill.period_s, drill.amplitude)
        return (0.0, y)
    elif drill.orientation == "horizontal":
        x = _random_waypoint_1d(drill.seed, "h", elapsed_s, drill.period_s, drill.amplitude)
        return (x, 0.0)
    else:  # "infinity" — random 2-D wandering instead of the fixed figure-8
        x = _random_waypoint_1d(drill.seed, "ix", elapsed_s, drill.period_s, drill.amplitude)
        y = _random_waypoint_1d(drill.seed, "iy", elapsed_s, drill.period_s, drill.amplitude * 0.5)
        return (x, y)


def _hover_hop_position(drill: DrillConfig, elapsed_s: float) -> tuple:
    """
    Deterministic per-hop position: which "hop" we're in is
    floor(elapsed_s / interval), and each hop index gets its own
    reproducible random point on a ring between MIN_RADIUS and
    MAX_RADIUS from centre (never dead-centre — always "a little apart",
    including hop 0 at drill start). Seeded from drill.seed so different
    drill attempts get different hop sequences, but repeated calls within
    the same hop (every render frame) return the exact same position.
    """
    interval = TRAINING_HOVER_HOP_INTERVAL_S
    hop_index = int(elapsed_s // interval)

    rng = random.Random(drill.seed * 1_000_003 + hop_index)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    radius = rng.uniform(TRAINING_HOVER_HOP_MIN_RADIUS, TRAINING_HOVER_HOP_MAX_RADIUS)

    return (radius * math.cos(angle), radius * math.sin(angle))
