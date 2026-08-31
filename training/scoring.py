"""
training/scoring.py
====================
Two layers of scoring for a completed drill:

1. MATCH SCORE (the spec) — percentage of total drill time the crosshair
   spent within TRAINING_MATCH_RADIUS of the dot.

2. SMOOTHNESS DIAGNOSTICS (bonus, reuses existing v4 machinery) — the
   crosshair-to-dot error signal (x_error, y_error over time) is exactly
   the same shape of data axis_reversal_and_jerk() and
   axis_recovery_penalty() already operate on for the offline roll/pitch/
   yaw control score. Both live here AND in controller/features.py via a
   shared, dependency-light module (signal_utils.py at the project root)
   rather than training importing controller.features directly —
   controller/__init__.py -> core/__init__.py eagerly pulls in cv2 for
   video processing, which Training Mode has no reason to require just
   to score a live drill. Reusing them here means "matched 78% of the
   time, but with 9 overshoot corrections and high jerk" instead of a
   single flat percentage — and there's still only one implementation to
   validate against real footage, not two.
"""

import math
from dataclasses import dataclass, field
from typing import List

import numpy as np

from config.settings import TRAINING_MATCH_RADIUS
from signal_utils import axis_reversal_and_jerk, axis_recovery_penalty


@dataclass
class DrillSession:
    """Accumulates live samples during a drill; produces the final report."""
    dot_x: List[float] = field(default_factory=list)
    dot_y: List[float] = field(default_factory=list)
    cx:    List[float] = field(default_factory=list)
    cy:    List[float] = field(default_factory=list)
    dt:    List[float] = field(default_factory=list)

    matched_time_s: float = 0.0
    total_time_s: float = 0.0

    def record(self, dt: float, dot_pos: tuple, crosshair_pos: tuple,
               matched: bool = None):
        """
        `matched`: if provided, used directly to decide whether this frame
        counts toward matched_time_s — needed for the Hover drill, where
        "matched" means the crosshair AND the altitude gauge AND the
        heading gauge are all within tolerance simultaneously, not just
        crosshair-to-dot distance. If omitted (the other four drills),
        falls back to the simple distance check as before.
        """
        dx, dy = dot_pos
        cx, cy = crosshair_pos
        self.dot_x.append(dx); self.dot_y.append(dy)
        self.cx.append(cx);    self.cy.append(cy)
        self.dt.append(dt)

        if matched is None:
            dist = math.hypot(cx - dx, cy - dy)
            matched = dist <= TRAINING_MATCH_RADIUS

        self.total_time_s += dt
        if matched:
            self.matched_time_s += dt

    @property
    def match_pct(self) -> float:
        if self.total_time_s <= 0:
            return 0.0
        return 100.0 * self.matched_time_s / self.total_time_s

    def report(self) -> dict:
        """Full end-of-drill report: match score + smoothness diagnostics."""
        n = len(self.cx)
        result = {
            "match_pct":     round(self.match_pct, 1),
            "matched_time_s": round(self.matched_time_s, 1),
            "total_time_s":   round(self.total_time_s, 1),
            "grade":          _grade(self.match_pct),
        }
        if n < 5:
            return result

        ex = np.array(self.cx) - np.array(self.dot_x)   # tracking error, x
        ey = np.array(self.cy) - np.array(self.dot_y)   # tracking error, y
        err = np.hypot(ex, ey)

        # Reuse the exact same oscillation/jerk/recovery helpers used for
        # post-flight scoring (from signal_utils.py — no cv2/pandas
        # dependency chain), applied to the radial error signal.
        osc_rate, _, jerk, signed_rate = axis_reversal_and_jerk(err, noise_floor=0.01)
        recovery_penalty, events = axis_recovery_penalty(
            signed_rate, spike_threshold=0.08, stable_threshold=0.03, window=20)

        result.update({
            "avg_tracking_error": round(float(err.mean()), 3),
            "oscillation_rate_pct": round(osc_rate * 100, 2),
            "jerk": round(jerk, 4),
            "overshoot_events": events,
            "recovery_penalty": round(recovery_penalty, 3),
        })
        return result


def _grade(match_pct: float) -> str:
    if match_pct >= 75: return "A"
    if match_pct >= 60: return "B"
    if match_pct >= 30: return "C"
    return "F"
