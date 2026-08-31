"""
signal_utils.py
================
Dependency-light shared signal-processing helpers: oscillation/jerk and
recovery-behaviour analysis on a time series. Only depends on numpy.

WHY THIS FILE EXISTS (separate from controller/features.py)
-------------------------------------------------------------
These two functions are used by BOTH:
  - controller/features.py  (post-flight control score: roll/pitch/yaw
    penalties)
  - training/scoring.py     (live drill tracking-error diagnostics)

controller/__init__.py eagerly imports controller/features.py, which in
turn imports core/data_models, and core/__init__.py eagerly imports
core/video_features.py — which requires cv2 (OpenCV). That's an entirely
reasonable dependency chain for the post-flight assessment pipeline (it
does need to process video), but it means importing ANYTHING from
controller.* — even two small math functions — silently requires OpenCV
to be installed. Training Mode has no video component and should not
need OpenCV just to score a live drill.

Keeping these two functions here, at the project root with zero
dependencies beyond numpy, lets training/scoring.py use the exact same
oscillation/jerk/recovery logic as the offline scorer without pulling in
cv2, pandas, or anything else — one implementation, two lightweight
call sites, neither forcing unrelated dependencies onto the other.

controller/features.py imports its private aliases from here (see the
top of that file) rather than redefining them, so there is still only
ONE implementation to validate against real footage.
"""

from typing import List, Tuple

import numpy as np


def axis_reversal_and_jerk(
    vals: np.ndarray, noise_floor: float
) -> Tuple[float, float, float, np.ndarray]:
    """
    Oscillation-intensity + jerk helper shared by roll/pitch/yaw (offline)
    and the live drill tracking-error signal (Training Mode).

    Oscillation (direction reversals)
    ----------------------------------
    A "reversal" is a sign change in the frame-to-frame delta. Counting
    every sign change would flag sensor jitter around neutral as
    instability (the same "dot-identity-churn" trap that produced false
    positives when this was tried on vertical path accuracy), so a
    reversal only counts if the combined magnitude of the two deltas
    either side of it exceeds `noise_floor`.

        signed_rate[t] = vals[t] − vals[t−1]
        reversal[t]    = sign(signed_rate[t]) != sign(signed_rate[t-1])
                          AND |signed_rate[t]| + |signed_rate[t-1]| > noise_floor

    oscillation_rate = reversal_count / total_samples

    Jerk (smoothness)
    -----------------
    Mean absolute second derivative of the signal. Catches abrupt motion
    that never reverses direction (so oscillation alone would miss it) —
    e.g. one hard snap to full deflection and back.

        jerk[t] = signed_rate[t] − signed_rate[t−1]
        avg_jerk = mean(|jerk|)

    Returns (oscillation_rate, avg_reversal_magnitude, avg_jerk, signed_rate).
    `signed_rate` is returned so the caller can reuse it for recovery
    analysis without recomputing the diff.
    """
    n = len(vals)
    if n < 3:
        return 0.0, 0.0, 0.0, np.zeros(max(n - 1, 0))

    signed_rate = np.diff(vals)
    sign        = np.sign(signed_rate)
    prev_sign   = sign[:-1]
    next_sign   = sign[1:]
    magnitude   = np.abs(signed_rate[:-1]) + np.abs(signed_rate[1:])

    reversal_mask = (
        (prev_sign != 0) & (next_sign != 0) &
        (prev_sign != next_sign) & (magnitude > noise_floor)
    )
    oscillation_rate = float(reversal_mask.sum() / max(len(signed_rate), 1))
    avg_reversal_mag = (
        float(magnitude[reversal_mask].mean()) if reversal_mask.any() else 0.0
    )

    jerk     = np.diff(signed_rate)
    avg_jerk = float(np.abs(jerk).mean()) if len(jerk) else 0.0

    return oscillation_rate, avg_reversal_mag, avg_jerk, signed_rate


def axis_recovery_penalty(
    signed_rate: np.ndarray,
    spike_threshold: float,
    stable_threshold: float,
    window: int,
) -> Tuple[float, int]:
    """
    Recovery-behaviour helper shared by roll/pitch/yaw (offline) and the
    live drill tracking-error signal (Training Mode).

    A "disturbance event" starts where |signed_rate| exceeds
    `spike_threshold`; consecutive spike frames are merged into one event
    so a single hard input isn't counted multiple times. For each event,
    look at the `window` frames immediately after it and find how long it
    takes the signal to settle back under `stable_threshold`.

        settle_penalty = frames_to_settle / window   (0 = instant, 1 = never
                                                        settled within window)

    Sessions with zero disturbance events are NOT penalised here (nothing
    to recover from) — that case is already covered by the oscillation
    and jerk components.

    Returns (avg_recovery_penalty, event_count).
    """
    n = len(signed_rate)
    if n == 0:
        return 0.0, 0

    abs_rate   = np.abs(signed_rate)
    spike_mask = abs_rate > spike_threshold

    event_ends: List[int] = []
    i = 0
    while i < n:
        if spike_mask[i]:
            j = i
            while j < n and spike_mask[j]:
                j += 1
            event_ends.append(j - 1)   # last frame of this spike run
            i = j
        else:
            i += 1

    if not event_ends:
        return 0.0, 0

    penalties = []
    for end in event_ends:
        start   = end + 1
        stop    = min(n, start + window)
        segment = abs_rate[start:stop]
        if len(segment) == 0:
            penalties.append(1.0)      # spike ran to the end of the session
            continue
        settled = np.where(segment < stable_threshold)[0]
        penalties.append(
            1.0 if len(settled) == 0 else float(settled[0] / max(len(segment), 1))
        )

    return float(np.mean(penalties)), len(event_ends)
