"""
core/gate_tracker.py
====================
Detects individual gate-pass events from sampled frame data and
computes per-gate cleanliness scores.
"""

import statistics
from collections import defaultdict
from typing import List, Dict

from core.data_models import FrameData, GateEvent, GateScore
from config.settings import GATE_PASS_THRESHOLD, GATE_COOLDOWN_FRAMES


class GateTracker:
    """
    Stateful gate-pass detector.
    Call update() once per sampled FrameData in order.
    After processing all frames, read gate_events.
    """

    def __init__(self):
        self.gate_events:  List[GateEvent] = []
        self._next_id:     int  = 1
        self._cooldown:    int  = 0
        self._was_in_gate: bool = False

    def update(self, fd: FrameData) -> None:
        """Process one frame; append a GateEvent if a new pass is detected."""
        if self._cooldown > 0:
            self._cooldown -= 1

        in_gate = fd.red_pixels > GATE_PASS_THRESHOLD
        if in_gate and not self._was_in_gate and self._cooldown == 0:
            self.gate_events.append(GateEvent(
                gate_id   = self._next_id,
                timestamp = fd.timestamp,
                motion    = fd.motion,
                tilt      = fd.tilt,
                lap       = fd.lap_number,
                red_px    = fd.red_pixels,
            ))
            self._next_id  += 1
            self._cooldown  = GATE_COOLDOWN_FRAMES

        self._was_in_gate = in_gate

    def reset(self) -> None:
        """Re-initialise for a new session."""
        self.__init__()


def score_gates(gate_events: List[GateEvent]) -> Dict[int, GateScore]:
    """
    Group gate events by gate_id and compute a cleanliness score for each.

    Cleanliness formula
    -------------------
    cleanliness = 100 - avg_motion * 1.5 - avg_tilt * 0.4
    (clamped to 0-100)

    Parameters
    ----------
    gate_events : list of GateEvent objects from GateTracker

    Returns
    -------
    Dict mapping gate_id -> GateScore
    """
    by_gate: Dict[int, List[GateEvent]] = defaultdict(list)
    for ev in gate_events:
        by_gate[ev.gate_id].append(ev)

    scores: Dict[int, GateScore] = {}
    for gid, events in by_gate.items():
        avg_motion = statistics.mean(e.motion for e in events)
        avg_tilt   = statistics.mean(e.tilt   for e in events)
        clean      = max(0.0, 100.0
                         - avg_motion * 1.5
                         - avg_tilt   * 0.4)
        scores[gid] = GateScore(
            gate_id     = gid,
            passes      = len(events),
            avg_motion  = round(avg_motion, 1),
            avg_tilt    = round(avg_tilt,   1),
            cleanliness = round(clean,      1),
            laps        = sorted({e.lap for e in events}),
            events      = events,
        )
    return scores
