"""
training/drills.py
===================
Drill configuration. Pure data — no pygame/tkinter here — so this can be
unit-tested and reused independently of the render loop.
"""

from dataclasses import dataclass
from typing import Optional
import random

from config.settings import (
    TRAINING_DRILLS, TRAINING_DIFFICULTY, TRAINING_DRILL_DURATION_S,
    TRAINING_DURATION_OPTIONS, TRAINING_MAX_DOT_AMPLITUDE,
)

DRILL_NAMES = list(TRAINING_DRILLS.keys())          # ["hover", "throttle", "pitch", "roll", "yaw"]
DIFFICULTY_NAMES = list(TRAINING_DIFFICULTY.keys()) # ["easy", "medium", "hard"]


@dataclass
class DrillConfig:
    key: str                    # "hover" | "throttle" | "pitch" | "roll" | "yaw" | "infinity" | quad drills
    axis: Optional[str]         # which single stick channel drives the crosshair (None for
                                 # hover/infinity/quad drills, which use more than one channel)
    orientation: str            # "static" | "vertical" | "horizontal" | "infinity" | "quad"
    amplitude: float            # normalised units (-1..1 screen space), dot swings ±amplitude
    period_s: float             # seconds for one full back-and-forth cycle (0 = static);
                                 # for "quad" drills, duration of ONE leg instead — see motion.py
    duration_s: float           # total drill length in seconds
    difficulty: str
    v_axis: Optional[str] = None  # "quad" drills only: which channel drives vertical movement
                                   # ("throttle" or "pitch")
    h_axis: Optional[str] = None  # "quad" drills only: which channel drives horizontal movement
                                   # ("roll" or "yaw")
    random_motion: bool = False  # True (currently: hard only, EXCEPT "quad" drills — see
                                  # build_drill() below) — dot follows a continuously-changing
                                  # random path instead of a fixed pattern (see motion.py
                                  # _random_motion_position()). Hover is unaffected — it
                                  # already hops randomly.
    seed: int = 0                # random seed for this run — drives the Hover
                                  # drill's hop sequence AND, when random_motion
                                  # is True, the random-path waypoints (see
                                  # motion.py). Fresh per build_drill() call so
                                  # both vary between attempts, not just once.


def build_drill(drill_key: str, difficulty: str = "medium",
                 duration_s: float = None) -> DrillConfig:
    if drill_key not in TRAINING_DRILLS:
        raise ValueError(
            f"Unknown drill '{drill_key}'. Choose from: {', '.join(DRILL_NAMES)}"
        )
    if difficulty not in TRAINING_DIFFICULTY:
        raise ValueError(
            f"Unknown difficulty '{difficulty}'. Choose from: {', '.join(DIFFICULTY_NAMES)}"
        )
    if duration_s is None:
        duration_s = TRAINING_DRILL_DURATION_S
    elif duration_s not in TRAINING_DURATION_OPTIONS:
        raise ValueError(
            f"Unknown duration {duration_s}. Choose from: "
            f"{', '.join(str(d) for d in TRAINING_DURATION_OPTIONS)}"
        )

    base = TRAINING_DRILLS[drill_key]
    mult = TRAINING_DIFFICULTY[difficulty]

    # Clamped so a generous difficulty amplitude_mult can never push the
    # dot's swing out past where the crosshair itself is able to reach
    # (bounds=1.0 in training/crosshair.py) — see TRAINING_MAX_DOT_AMPLITUDE.
    amplitude = min(base["amplitude"] * mult["amplitude_mult"],
                     TRAINING_MAX_DOT_AMPLITUDE)

    # "quad" drills always follow the fixed 0->corner->0 sequence — that
    # sequence IS the drill, per the reference sketch. Hard difficulty
    # still makes it bigger/faster via the normal amplitude/period
    # multipliers, it just never substitutes the random-path motion the
    # other drills use for hard.
    random_motion = mult.get("random_motion", False) and base["orientation"] != "quad"

    return DrillConfig(
        key=drill_key,
        axis=base.get("axis"),
        orientation=base["orientation"],
        amplitude=amplitude,
        period_s=base["period_s"] * mult["period_mult"],
        duration_s=float(duration_s),
        difficulty=difficulty,
        v_axis=base.get("v_axis"),
        h_axis=base.get("h_axis"),
        random_motion=random_motion,
        seed=random.randint(0, 2_147_483_647),
    )
