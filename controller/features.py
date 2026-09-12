"""
controller/features.py
======================
Loads controller CSV, engineers features, fuses with FrameData.

New in v3
---------
- score_throttle_management()  — cruise/corner/recovery sub-scores
- analyse_roll_technique()     — overcorrection / exit / peak bank
- score_yaw_discipline()       — compensatory yaw detection
- build_timestamped_mistakes() — every mistake gets a MM:SS timestamp
- generate_gate_contextual_feedback() — per-gate mistake list
- analyse_lap_trends()         — improving / degrading / erratic / consistent

New in v5 — control score rebuilt on the paper's ψ1 methodology
---------------------------------------------------------------
The control score now follows Doroftei et al., "Quantitative Assessment
of Drone Pilot Performance" (Preprints.org 2024, ALPHONSE project) — see
drone_performance.pdf at the project root. The mechanics live in
psi1.py at the project root; that module's docstring carries the full derivation
and the reasoning behind every departure from the paper. In outline:

    ∇v  = gradient of each stick signal        eq. (6) — "it is not really
                                                their magnitude which is of
                                                importance, but more their
                                                smoothness"
    D   = Σ_k w_k |ẋ_{i−k} − ẋ_i|              eq. (3) — ϕt's denominator:
                                                current rate vs. the n most
                                                recent rates, recency-weighted
    S_a = 1 / (1 + (D/D_ref)^p)                eq. (7)'s bounding idiom
    S   = Π S_a^{w_a}                          eq. (6) is multiplicative
    Control = SCORE_CONTROL_MAX × S

WHAT THIS FIXES relative to v4
  - v4 measured four different things per axis (oscillation rate, jerk,
    recovery, coordination) and blended them with weights, needing a
    floor AND a ceiling per sub-metric — around a dozen fitted constants
    per axis, each one tuned against whichever log was to hand at the
    time. ψ1 needs ONE reference constant per axis, because it measures
    one thing.
  - v4's throttle path (Holt residual) and its roll/pitch/yaw path
    (oscillation blend) were unrelated algorithms with incomparable
    units, so "throttle 0.4" and "roll 0.4" did not mean the same thing.
    All four axes now run through an identical measurement.
  - v4 combined axes by weighted SUBTRACTION from 1.0, which dilutes a
    catastrophic axis into a mild deduction. The paper's Π does not, and
    neither does the geometric mean that replaces it.
  - v4 sliced each axis to active-flight frames and THEN differentiated,
    manufacturing a large false gradient at every idle/flying boundary.
    The gradient is now taken on the whole signal and masked afterwards.

The v4 oscillation / jerk / recovery metrics are still computed, and are
still reported in the feedback text and the mistake log as descriptive
diagnostics — they describe real properties of the stick signal and are
useful for explaining a score. They no longer produce one. The same
helpers also still back Training Mode's live drill scoring through
signal_utils.py, which is the other reason they remain.
"""

import pandas as pd
import numpy as np
import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from core.data_models import FrameData, GateScore
from signal_utils import (
    axis_reversal_and_jerk as _axis_reversal_and_jerk,
    axis_recovery_penalty as _axis_recovery_penalty,
)
from config.settings import (
    STICK_SPIKE_THRESHOLD, THROTTLE_VARIANCE_MAX,
    FLIGHT_ACTIVE_THROTTLE_THRESHOLD,
    ROLL_REVERSAL_NOISE_FLOOR, ROLL_OSCILLATION_FLOOR, ROLL_OSCILLATION_CEILING,
    ROLL_JERK_FLOOR, ROLL_JERK_CEILING,
    ROLL_SPIKE_RATE_THRESHOLD, ROLL_STABLE_RATE_THRESHOLD,
    ROLL_RECOVERY_WINDOW_FRAMES, ROLL_PENALTY_WEIGHTS,
    PITCH_REVERSAL_NOISE_FLOOR, PITCH_OSCILLATION_FLOOR, PITCH_OSCILLATION_CEILING,
    PITCH_JERK_FLOOR, PITCH_JERK_CEILING,
    PITCH_SPIKE_RATE_THRESHOLD, PITCH_STABLE_RATE_THRESHOLD,
    PITCH_RECOVERY_WINDOW_FRAMES, PITCH_PENALTY_WEIGHTS,
    YAW_REVERSAL_NOISE_FLOOR, YAW_OSCILLATION_FLOOR, YAW_OSCILLATION_CEILING,
    YAW_JERK_FLOOR, YAW_JERK_CEILING,
    YAW_SPIKE_RATE_THRESHOLD, YAW_STABLE_RATE_THRESHOLD,
    YAW_RECOVERY_WINDOW_FRAMES, YAW_PENALTY_WEIGHTS,
    YAW_COORDINATION_ROLL_ACTIVE_THRESHOLD, YAW_COORDINATION_YAW_ACTIVE_THRESHOLD,
    YAW_COORDINATION_CEILING,
    THROTTLE_LENIENCY_FACTOR, ROLL_LENIENCY_FACTOR,
    PITCH_LENIENCY_FACTOR, YAW_LENIENCY_FACTOR,
    SCORE_CONTROL_MAX, CONTROLLER_SAMPLE_HZ,
    PSI1_HISTORY_WINDOW, PSI1_RECENCY_EXPONENT,
    PSI1_SAVGOL_WINDOW, PSI1_SAVGOL_POLYORDER,
    PSI1_SHARPNESS, PSI1_REFERENCE_ROUGHNESS, PSI1_AXIS_WEIGHTS,
    PSI1_YAW_COORDINATION_WEIGHT, PSI1_MIN_ACTIVE_SAMPLES,
    PSI1_QUALITY_DEAD_STD, PSI1_QUALITY_DEADBAND,
    PSI1_QUALITY_MIN_USED, PSI1_QUALITY_MIN_MINORITY,
)
from psi1 import analyse_axis as _psi1_axis, combine_axes as _psi1_combine


REQUIRED_COLUMNS = {"timestamp_ms", "throttle", "roll", "pitch", "yaw"}


# ══════════════════════════════════════════════════════════════════════════════
#  CSV LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_controller_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Controller CSV is missing columns: {missing}\n"
            f"Found: {list(df.columns)}\n"
            "Expected: timestamp_ms, throttle, roll, pitch, yaw"
        )
    # ── Normalise stick axes to canonical ±1 / 0..1 scale ──────────────────
    #
    # Velocidrone exports axes at different absolute scales in the same file:
    # yaw/throttle may reach ±0.9 while roll/pitch only reach ±0.12 because
    # Velocidrone applies internal rate-scaling before logging.
    #
    # Correct approach: scale each axis by its own max_abs so that the
    # maximum observed deflection maps to 1.0, keeping 0 as neutral.
    #
    # DO NOT re-centre around the midpoint of the observed range:
    # If roll is 0..0.12 (where 0 = neutral stick), centering at 0.06
    # makes 84% of neutral frames appear as |roll|=1.0 (full deflection),
    # producing a 100% roll penalty when the pilot is barely moving the stick.

    for col in ["roll", "pitch", "yaw"]:
        s       = df[col].astype(float)
        max_abs = float(s.abs().max())
        if max_abs < 1e-6:
            df[col] = 0.0
        else:
            df[col] = (s / max_abs).clip(-1.0, 1.0)

    # Throttle: scale by max_abs then convert to 0..1
    thr     = df["throttle"].astype(float)
    max_abs = float(thr.abs().max())
    if max_abs < 1e-6:
        df["throttle"] = 0.0
    else:
        thr_n = (thr / max_abs).clip(-1.0, 1.0)
        if float(thr_n.min()) < -0.1:
            # Bipolar (negative = idle/reverse) → shift to 0..1
            df["throttle"] = ((thr_n + 1.0) / 2.0).clip(0.0, 1.0)
        else:
            df["throttle"] = thr_n.clip(0.0, 1.0)

    return df.sort_values("timestamp_ms").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame,
                      rolling_window: int = 30) -> pd.DataFrame:
    df = df.copy()
    df["total_deflection"] = np.sqrt(
        df["throttle"]**2 + df["roll"]**2 +
        df["pitch"]**2   + df["yaw"]**2
    )
    for col in ["throttle", "roll", "pitch", "yaw"]:
        df[f"{col}_rate"] = df[col].diff().abs().fillna(0.0)
    df["total_rate"] = (df["throttle_rate"] + df["roll_rate"] +
                        df["pitch_rate"]    + df["yaw_rate"])
    df["is_spike"] = df["total_rate"] > STICK_SPIKE_THRESHOLD
    df["throttle_variance"] = (
        df["throttle"].rolling(window=rolling_window, min_periods=1)
        .var().fillna(0.0)
    )
    df["multi_axis_count"] = (
        (df["roll"].abs()     > 0.3).astype(int) +
        (df["pitch"].abs()    > 0.3).astype(int) +
        (df["yaw"].abs()      > 0.2).astype(int) +
        (df["throttle"].abs() > 0.3).astype(int)
    )
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SYNC / FUSE
# ══════════════════════════════════════════════════════════════════════════════

def sync_and_fuse(frames: List[FrameData], controller_df: pd.DataFrame,
                  sync_offset_ms: float = 0.0, fps: float = 60.0) -> List[FrameData]:
    ctrl_ts = controller_df["timestamp_ms"].values
    for fd in frames:
        target_ms = (fd.frame_idx / fps) * 1000.0 - sync_offset_ms
        idx = int(np.argmin(np.abs(ctrl_ts - target_ms)))
        row = controller_df.iloc[idx]
        fd.throttle          = float(row["throttle"])
        fd.roll              = float(row["roll"])
        fd.pitch             = float(row["pitch"])
        fd.yaw               = float(row["yaw"])
        fd.total_deflection  = float(row["total_deflection"])
        fd.throttle_rate     = float(row["throttle_rate"])
        fd.roll_rate         = float(row["roll_rate"])
        fd.pitch_rate        = float(row["pitch_rate"])
        fd.yaw_rate          = float(row["yaw_rate"])
        fd.is_spike          = bool(row["is_spike"])
        fd.throttle_variance = float(row["throttle_variance"])
        fd.multi_axis_count  = int(row["multi_axis_count"])
        denom                = fd.total_deflection + 1e-6
        fd.motion_per_stick  = round(fd.motion / denom, 4)
        fd.unexplained_motion = max(0.0, fd.motion - fd.total_deflection * 30)
    return frames


def detect_sync_offset(frames: List[FrameData], controller_df: pd.DataFrame,
                        fps: float = 60.0) -> float:
    video_ts    = np.array([f.frame_idx / fps * 1000 for f in frames])
    motion      = np.array([f.motion for f in frames])
    ctrl_ts     = controller_df["timestamp_ms"].values
    ctrl_rate   = controller_df["total_rate"].values
    ctrl_interp = np.interp(video_ts, ctrl_ts, ctrl_rate)
    corr        = np.correlate(motion - motion.mean(),
                               ctrl_interp - ctrl_interp.mean(), mode="full")
    lag_idx     = int(np.argmax(corr)) - (len(motion) - 1)
    return round(lag_idx * 1000.0 / fps, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  CONTROLLER-BASED CONTROL SCORE  (replaces video proxy when CSV is present)
# ══════════════════════════════════════════════════════════════════════════════
#
# _axis_reversal_and_jerk() and _axis_recovery_penalty() (imported above from
# signal_utils.py) live outside this package on purpose — see signal_utils.py's
# module docstring. Do not redefine them here; both controller/features.py and
# training/scoring.py must stay on the exact same implementation.


def _yaw_coordination_penalty(
    df: pd.DataFrame,
    roll_active_threshold: float,
    yaw_active_threshold: float,
    ceiling: float,
    active_mask: np.ndarray,
) -> float:
    """
    Rate of frames showing the "yaw-steering instead of roll-steering"
    signature: yaw pushed past `yaw_active_threshold` while roll stays
    near-neutral (≤ half of `roll_active_threshold`). Expert pilots turn
    with roll; yaw substituting for roll is a well-known bad habit that
    a per-axis-only penalty can't see, because roll on its own looks
    fine (it's simply absent, not extreme).

    `active_mask` restricts this to actual flight — pre-arm/idle frames
    (drone stationary, throttle ~0) were found to sit at extreme yaw
    values on real Velocidrone logs (e.g. an idle/arm-switch channel
    quirk), which alone could push this penalty toward maximum before
    the pilot had even taken off. Excluded exactly like throttle already
    excludes idle frames from its own residual calculation.
    """
    df_active = df.loc[active_mask]
    total = max(len(df_active), 1)
    roll  = df_active["roll"].abs().values
    yaw   = df_active["yaw"].abs().values

    compensatory = (
        (yaw > yaw_active_threshold) & (roll <= roll_active_threshold * 0.5)
    ).sum()

    rate = compensatory / total
    return float(min(1.0, rate / ceiling))


def _compute_penalties(df: pd.DataFrame) -> dict:
    """
    Shared helper — computes the four per-axis control penalties (0-1) used
    by BOTH compute_controller_control_score() and the four technique tile
    functions, so a tile and the score can never disagree about an axis.

    THE PENALTIES  (these produce the control score)
    ------------------------------------------------
    throttle_penalty / roll_penalty / pitch_penalty / yaw_penalty
        1 − S_a, where S_a is the ψ1 axis smoothness computed by
        psi1.py: the recency-weighted deviation of the stick's
        RATE OF CHANGE from its own recent history, bounded into (0,1] and
        referenced against PSI1_REFERENCE_ROUGHNESS[axis].

        All four axes run through an identical measurement, so the four
        numbers are directly comparable — which is what makes the radar
        chart and the "weakest axis" logic mean anything. In v4 they were
        not: throttle came from a Holt residual and the others from an
        oscillation blend, two different algorithms in different units.

        yaw additionally carries the cross-axis coordination penalty (see
        PSI1_YAW_COORDINATION_WEIGHT), the one fault a per-axis smoothness
        measure structurally cannot see.

    THE DIAGNOSTICS  (these describe a score, they never produce one)
    -----------------------------------------------------------------
    avg_thr_std, extreme_roll_pct, *_jerk, *_recovery_penalty, *_events
        Carried over from v4 and still accurate descriptions of the stick
        signal. The feedback text, mistake log and drill recommender quote
        them to tell a pilot what their stick was actually doing — "your
        roll reversed direction 4% of the time" is more actionable than a
        bare roughness figure. They no longer feed the score. Do not
        reintroduce them into it without reading psi1.py's docstring
        first: measuring ONE thing well is the entire point of the change.

    Also returns avg_axes (mean simultaneous active axes), descriptive.
    """
    total = max(len(df), 1)

    # ── ACTIVE-FLIGHT MASK — shared by throttle, roll, pitch, yaw ──────────────
    # Pre-arm / idle / post-land frames (drone stationary, throttle near zero)
    # are NOT flight and must not feed any penalty calculation. Real Velocidrone
    # logs were found to sit at extreme yaw values during this idle period (an
    # arm-switch/channel quirk on the yaw column) — left unfiltered, ~330 idle
    # frames alone pushed the yaw-coordination penalty toward maximum before
    # the pilot had even taken off. One shared mask keeps every axis consistent
    # instead of each penalty silently deciding its own definition of "flying".
    active_mask = (df["throttle"].abs() > FLIGHT_ACTIVE_THROTTLE_THRESHOLD).values

    # ══════════════════════════════════════════════════════════════════════════
    #  ψ1 PER-AXIS SMOOTHNESS  —  this, and only this, produces the score
    # ══════════════════════════════════════════════════════════════════════════
    #
    # Real timestamps are passed rather than an assumed 60 Hz. The logger sleeps
    # for whatever remains of each interval, so actual sample spacing drifts
    # under CPU load; a rate in deflection-per-second has to be divided by the
    # time that really elapsed, or a stuttering log reads as jerky flying.
    #
    # NOTE the mask is passed IN rather than used to slice the frame first.
    # analyse_axis() differentiates the COMPLETE signal and applies the mask
    # only when aggregating — see its docstring. Slicing first (what v4 did)
    # puts samples that are seconds apart next to each other and reads the
    # join as a violent stick movement.
    t_seconds  = df["timestamp_ms"].values.astype(float) / 1000.0
    nominal_dt = 1.0 / float(CONTROLLER_SAMPLE_HZ)

    axis_result = {
        axis: _psi1_axis(
            df[axis].values,
            t_seconds,
            active_mask,
            reference_roughness = PSI1_REFERENCE_ROUGHNESS[axis],
            history_window      = PSI1_HISTORY_WINDOW,
            recency_exponent    = PSI1_RECENCY_EXPONENT,
            sharpness           = PSI1_SHARPNESS,
            savgol_window       = PSI1_SAVGOL_WINDOW,
            savgol_polyorder    = PSI1_SAVGOL_POLYORDER,
            min_samples         = PSI1_MIN_ACTIVE_SAMPLES,
            nominal_dt          = nominal_dt,
            # Throttle is normalised to 0..1 by load_controller_csv(), so it
            # is one-sided by construction and must skip the one-sided fault
            # test — otherwise every log ever recorded would be flagged.
            bipolar              = (axis != "throttle"),
            quality_dead_std     = PSI1_QUALITY_DEAD_STD,
            quality_deadband     = PSI1_QUALITY_DEADBAND,
            quality_min_used     = PSI1_QUALITY_MIN_USED,
            quality_min_minority = PSI1_QUALITY_MIN_MINORITY,
        )
        for axis in ("throttle", "roll", "pitch", "yaw")
    }

    # ── YAW COORDINATION — the one cross-axis fault ψ1 cannot see ─────────────
    # ψ1 scores each signal in isolation, so a pilot who steers with yaw
    # instead of roll can produce a perfectly smooth yaw trace and score well
    # on it. The input is smooth; it is also the wrong input. Folded into the
    # yaw axis score as a multiplier, so it lands on the axis it describes,
    # and weighted so it modulates that axis rather than dominating it. Set
    # PSI1_YAW_COORDINATION_WEIGHT to 0.0 for a strictly paper-faithful score.
    yaw_coordination_penalty = _yaw_coordination_penalty(
        df, YAW_COORDINATION_ROLL_ACTIVE_THRESHOLD,
        YAW_COORDINATION_YAW_ACTIVE_THRESHOLD, YAW_COORDINATION_CEILING,
        active_mask)
    if axis_result["yaw"]["reliable"]:
        axis_result["yaw"]["smoothness"] *= (
            1.0 - PSI1_YAW_COORDINATION_WEIGHT * yaw_coordination_penalty)
        axis_result["yaw"]["penalty"] = 1.0 - axis_result["yaw"]["smoothness"]

    # ── Per-axis leniency factors ─────────────────────────────────────────────
    # Internal tuning knobs, never surfaced in the dashboard — see
    # THROTTLE_LENIENCY_FACTOR and friends in config/settings.py. 1.0 = no
    # change; <1.0 reduces that axis's penalty (more forgiving). Clamped back
    # into [0,1], since a factor could otherwise push a penalty out of range.
    # Skipped for an unreliable axis, which has no penalty to soften.
    _leniency = {
        "throttle": THROTTLE_LENIENCY_FACTOR,
        "roll":     ROLL_LENIENCY_FACTOR,
        "pitch":    PITCH_LENIENCY_FACTOR,
        "yaw":      YAW_LENIENCY_FACTOR,
    }
    for axis, res in axis_result.items():
        if res["reliable"]:
            res["penalty"]    = float(min(1.0, max(0.0,
                                    res["penalty"] * _leniency[axis])))
            res["smoothness"] = 1.0 - res["penalty"]

    throttle_penalty = axis_result["throttle"]["penalty"]
    roll_penalty     = axis_result["roll"]["penalty"]
    pitch_penalty    = axis_result["pitch"]["penalty"]
    yaw_penalty      = axis_result["yaw"]["penalty"]

    # ══════════════════════════════════════════════════════════════════════════
    #  DESCRIPTIVE DIAGNOSTICS  —  reported, never scored
    # ══════════════════════════════════════════════════════════════════════════
    # Nothing below this line influences the control score. It exists so the
    # feedback text can say what the stick was doing, not just how rough it was.

    # Throttle steadiness — residual from a Holt double-exponentially smoothed
    # expected throttle. Holt models both LEVEL and TREND at every sample, so a
    # smooth intentional ramp leaves a near-zero residual while pumping at the
    # same average level leaves a large one. That property is why it survives
    # as a diagnostic: it separates deliberate throttle changes from unintended
    # ones, which is exactly the distinction a pilot needs described to them.
    #   level[t] = α·thr[t] + (1−α)·(level[t−1] + trend[t−1])
    #   trend[t] = β·(level[t] − level[t−1]) + (1−β)·trend[t−1]
    #   residual = |thr[t] − level[t]|
    _THR_ALPHA = 0.14
    _THR_BETA  = 0.05
    thr_vals   = df["throttle"].values.astype(float)
    if active_mask.sum() > 30 and len(thr_vals) >= 2:
        _lv    = np.zeros(len(thr_vals))
        _tr    = np.zeros(len(thr_vals))
        _lv[0] = thr_vals[0]
        _tr[0] = thr_vals[1] - thr_vals[0]
        for _t in range(1, len(thr_vals)):
            _lv[_t] = (_THR_ALPHA * thr_vals[_t]
                       + (1 - _THR_ALPHA) * (_lv[_t-1] + _tr[_t-1]))
            _tr[_t] = (_THR_BETA * (_lv[_t] - _lv[_t-1])
                       + (1 - _THR_BETA) * _tr[_t-1])
        avg_thr_std = float(np.abs(thr_vals - _lv)[active_mask].mean())
    else:
        avg_thr_std = 0.0

    # Oscillation / jerk / recovery per axis, through the shared helpers in
    # signal_utils.py — the same implementation Training Mode's live drill
    # scoring uses, so the offline and live views can never drift apart.
    diag: Dict[str, dict] = {}
    for axis, noise_floor, spike_thr, stable_thr, window in (
        ("roll",  ROLL_REVERSAL_NOISE_FLOOR,  ROLL_SPIKE_RATE_THRESHOLD,
         ROLL_STABLE_RATE_THRESHOLD,  ROLL_RECOVERY_WINDOW_FRAMES),
        ("pitch", PITCH_REVERSAL_NOISE_FLOOR, PITCH_SPIKE_RATE_THRESHOLD,
         PITCH_STABLE_RATE_THRESHOLD, PITCH_RECOVERY_WINDOW_FRAMES),
        ("yaw",   YAW_REVERSAL_NOISE_FLOOR,   YAW_SPIKE_RATE_THRESHOLD,
         YAW_STABLE_RATE_THRESHOLD,   YAW_RECOVERY_WINDOW_FRAMES),
    ):
        vals = df.loc[active_mask, axis].values.astype(float)
        osc_rate, _, avg_jerk, signed_rate = _axis_reversal_and_jerk(
            vals, noise_floor)
        rec_penalty, events = _axis_recovery_penalty(
            signed_rate, spike_thr, stable_thr, window)
        diag[axis] = {"osc": osc_rate, "jerk": avg_jerk,
                      "recovery": rec_penalty, "events": events}

    avg_axes = float(df["multi_axis_count"].mean())

    return {
        # ── Penalties — these produce the control score ────────────────────
        "throttle_penalty":  throttle_penalty,
        "roll_penalty":      roll_penalty,
        "pitch_penalty":     pitch_penalty,
        "yaw_penalty":       yaw_penalty,

        # ── ψ1 internals — the numbers those penalties are made of ─────────
        # axis_result carries the full per-axis dict (roughness, smoothness,
        # rate_rms, worst_index, samples_used, reliable) so the explainers in
        # core/scoring.py can describe a score using the exact values that
        # produced it rather than recomputing an approximation.
        "axis_result":        axis_result,
        "throttle_roughness": axis_result["throttle"]["roughness"],
        "roll_roughness":     axis_result["roll"]["roughness"],
        "pitch_roughness":    axis_result["pitch"]["roughness"],
        "yaw_roughness":      axis_result["yaw"]["roughness"],

        # ── Descriptive diagnostics — reported, never scored ───────────────
        "avg_axes":          avg_axes,
        "avg_thr_std":       avg_thr_std,
        "extreme_roll_pct":  diag["roll"]["osc"]  * 100,   # direction-reversal rate
        "pitch_spike_pct":   diag["pitch"]["osc"] * 100,
        "large_yaw_pct":     diag["yaw"]["osc"]   * 100,
        "roll_jerk":                diag["roll"]["jerk"],
        "roll_recovery_penalty":    diag["roll"]["recovery"],
        "roll_events":              diag["roll"]["events"],
        "pitch_jerk":               diag["pitch"]["jerk"],
        "pitch_recovery_penalty":   diag["pitch"]["recovery"],
        "pitch_events":             diag["pitch"]["events"],
        "yaw_jerk":                 diag["yaw"]["jerk"],
        "yaw_recovery_penalty":     diag["yaw"]["recovery"],
        "yaw_events":               diag["yaw"]["events"],
        "yaw_coordination_penalty": yaw_coordination_penalty,
    }


def compute_controller_control_score(df: pd.DataFrame,
                                      crash_count: int = 0) -> dict:
    """
    Compute the 0–50 control score from controller stick data, following the
    ψ1 methodology of Doroftei et al. (drone_performance.pdf, eq. 6). No
    video quality factor is applied — the score is 100% stick-based.

    FORMULA
    -------
        S_a  = 1 / (1 + (D_a / D_ref_a)^p)      per axis, from _compute_penalties()
        S    = Π_a S_a^{w_a}                    weighted geometric mean, Σw = 1
        CONTROL = SCORE_CONTROL_MAX × S

    where D_a is the axis's ψ1 roughness — the recency-weighted deviation of
    the stick's rate of change from its own recent history (eq. 3). See
    psi1.py for the derivation of every step.

    WHY THE COMBINATION IS MULTIPLICATIVE
    --------------------------------------
    Because eq. (6) is: ψ1 divides by a PRODUCT of the per-signal gradients,
    not a sum. That is not incidental. Under a weighted sum, a pilot who
    cannot hold throttle at all (S = 0.05) but is fine on the other three
    still collects ~60% of the points — three good axes dilute one
    catastrophic one into a mild deduction. Under a product they do not:
    as any S_a → 0, the total → 0. A pilot who cannot hold throttle is not
    a good pilot with one weak axis.

    The weighted geometric mean is that product, with the exponents
    normalised to sum to 1 so four respectable axes do not collapse (a raw
    Π of four 0.8s is 0.41). It is computed in log space, so it stays
    stable however small an individual axis score gets.

    AXIS EXPONENTS  (PSI1_AXIS_WEIGHTS in config/settings.py)
    ----------------------------------------------------------
    Throttle 0.40 — dominant consistency signal
    Roll     0.30 — gate accuracy and cornering; most impactful on lap time
    Pitch    0.20 — porpoising
    Yaw      0.10 — minor corrective input; experts use very little

    Carried over unchanged from the previous implementation, which had
    validated the relative importance of the four axes against real pilots.
    The combination rule changed; which axes matter most did not. Note that
    a small exponent does not make an axis ignorable — because the
    combination is multiplicative, a yaw score near zero still pulls the
    total down hard at w = 0.10.

    UNRELIABLE AXES
    ---------------
    An axis with too little observed active flight (PSI1_MIN_ACTIVE_SAMPLES)
    is DROPPED from the product and its exponent redistributed across the
    rest, rather than being scored. Scoring an unobserved axis as 0 would
    invent a fault; scoring it as 1 would invent competence. If no axis at
    all is reliable the session cannot be scored and this returns 0 with
    reliable=False, for the caller to handle.

    CRASHES
    -------
    Not deducted here. compute_scores() applies the crash penalty once, to
    the final total; deducting here as well would double-count it. The
    parameter is accepted and echoed into `detail` for diagnostics only.
    """
    p           = _compute_penalties(df)
    axis_result = p["axis_result"]

    smoothness = {axis: res["smoothness"]
                  for axis, res in axis_result.items() if res["reliable"]}

    if smoothness:
        # combine_axes() renormalises the exponents over whatever axes it is
        # given, so dropping an unreliable axis redistributes its weight
        # across the survivors automatically.
        base = _psi1_combine(smoothness, PSI1_AXIS_WEIGHTS)
    else:
        base = 0.0

    total_score = float(max(0.0, min(SCORE_CONTROL_MAX,
                                     SCORE_CONTROL_MAX * base)))

    return {
        "total":            round(total_score,           1),
        "tilt_penalty":     round(p["roll_penalty"],     3),   # legacy field name
        "pitch_penalty":    round(p["pitch_penalty"],    3),
        "yaw_penalty":      round(p["yaw_penalty"],      3),
        "throttle_penalty": round(p["throttle_penalty"], 3),
        "base_score":       round(base,                  3),
        "coord_multiplier": 1.0,                               # removed in v4
        "crash_deduction":  0.0,                               # applied in compute_scores()
        "axes_scored":      sorted(smoothness),
        "reliable":         bool(smoothness),
        "detail": {
            # ── ψ1 — the numbers that produced this score ──────────────────
            # Each axis's roughness alongside the reference it was judged
            # against, so a reader can see not just "roll was rough" but how
            # rough relative to what. The explainers in core/scoring.py read
            # exactly these, never a recomputed approximation.
            "psi1_base":        round(base, 4),
            "throttle_roughness": round(p["throttle_roughness"], 4),
            "roll_roughness":     round(p["roll_roughness"],     4),
            "pitch_roughness":    round(p["pitch_roughness"],    4),
            "yaw_roughness":      round(p["yaw_roughness"],      4),
            "roughness_ref":      dict(PSI1_REFERENCE_ROUGHNESS),
            "axis_smoothness":  {a: round(s, 3) for a, s in smoothness.items()},
            # Savitzky-Golay deriv=1/2/3 off the same polynomial fit. Only
            # the velocity feeds the score (eq. 3 is defined on rates);
            # accel and jerk are consistent descriptions of the same fitted
            # signal rather than separately-filtered second opinions.
            "axis_rate_rms":    {a: round(r["rate_rms"], 4)
                                 for a, r in axis_result.items()},
            "axis_accel_rms":   {a: round(r["accel_rms"], 3)
                                 for a, r in axis_result.items()},
            "axis_jerk_rms":    {a: round(r["jerk_rms"], 2)
                                 for a, r in axis_result.items()},
            # False if the log's sample spacing varies enough to perturb a
            # fixed-sample-count polynomial window — dropped samples, a
            # paused log, a clock reset.
            "axis_spacing_uniform": {a: r["spacing_uniform"]
                                     for a, r in axis_result.items()},
            # Why any axis was dropped from the score. An empty string means
            # the axis was scored normally. A dead or one-sided channel
            # reads as PERFECTLY SMOOTH to psi1, so it is excluded rather
            # than scored — see axis_quality() in psi1.py.
            "axis_unreliable_reason": {a: r["unreliable_reason"]
                                       for a, r in axis_result.items()
                                       if r["unreliable_reason"]},
            "axis_longest_frozen":  {a: r["quality"]["longest_frozen"]
                                     for a, r in axis_result.items()},
            "axis_minority_share":  {a: (None
                                         if r["quality"]["minority_share"] != r["quality"]["minority_share"]
                                         else round(r["quality"]["minority_share"], 4))
                                     for a, r in axis_result.items()},
            "axis_samples":     {a: r["samples_used"]
                                 for a, r in axis_result.items()},
            "axis_worst_index": {a: r["worst_index"]
                                 for a, r in axis_result.items()},

            # ── Descriptive diagnostics — reported, never scored ───────────
            "extreme_roll_pct": round(p["extreme_roll_pct"], 1),   # direction-reversal rate
            "pitch_spike_pct":  round(p["pitch_spike_pct"],  1),
            "large_yaw_pct":    round(p["large_yaw_pct"],    1),
            "avg_thr_std":      round(p["avg_thr_std"],      4),
            "avg_axes":         round(p["avg_axes"],         2),
            "crash_count":      crash_count,
            "roll_jerk":                round(p["roll_jerk"],                4),
            "roll_recovery_penalty":    round(p["roll_recovery_penalty"],    3),
            "roll_events":              p["roll_events"],
            "pitch_jerk":               round(p["pitch_jerk"],               4),
            "pitch_recovery_penalty":   round(p["pitch_recovery_penalty"],   3),
            "pitch_events":             p["pitch_events"],
            "yaw_jerk":                 round(p["yaw_jerk"],                 4),
            "yaw_recovery_penalty":     round(p["yaw_recovery_penalty"],     3),
            "yaw_events":               p["yaw_events"],
            "yaw_coordination_penalty": round(p["yaw_coordination_penalty"], 3),
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PER-AXIS TECHNIQUE SCORES  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def score_throttle_management(df: pd.DataFrame) -> dict:
    """
    Throttle technique tile score.

    Calls _compute_penalties() — the same shared helper used by
    compute_controller_control_score() — so tile and control score are
    guaranteed to use identical raw numbers.

    Tile score = 1 − throttle_penalty = the ψ1 throttle smoothness S_a
    directly, so 100% means "throttle rate never deviated from its own
    recent trend" and the tile is on the same scale as the other three.

    avg_thr_std (Holt residual) is returned for the feedback text only —
    it describes throttle steadiness but no longer scores it.
    """
    p = _compute_penalties(df)
    composite = float(max(0.0, 1.0 - p["throttle_penalty"]))
    return {
        "throttle_penalty": round(p["throttle_penalty"], 3),
        "avg_thr_std":      round(p["avg_thr_std"],      4),
        "composite":        round(composite,              3),
    }


def analyse_roll_technique(df: pd.DataFrame) -> dict:
    """
    Roll technique tile score.

    Calls _compute_penalties() — shared with compute_controller_control_score().

    Tile score = 1 − roll_penalty = the ψ1 roll smoothness S_a.

    extreme_roll_pct / roll_jerk / recovery_penalty / events are
    DESCRIPTIVE only — they explain what the roll stick was doing but no
    longer contribute to the score. See the "New in v5" module docstring.
    """
    p = _compute_penalties(df)
    composite = float(max(0.0, 1.0 - p["roll_penalty"]))
    return {
        "tilt_penalty":     round(p["roll_penalty"],       3),
        "extreme_roll_pct": round(p["extreme_roll_pct"],   1),   # oscillation rate %
        "roll_jerk":        round(p["roll_jerk"],           4),
        "recovery_penalty": round(p["roll_recovery_penalty"], 3),
        "events":           p["roll_events"],
        "composite":        round(composite,               3),
    }


def score_yaw_discipline(df: pd.DataFrame) -> dict:
    """
    Yaw discipline tile score.

    Calls _compute_penalties() — shared with compute_controller_control_score().

    Score = 1 − yaw_penalty = the ψ1 yaw smoothness, after the cross-axis
    coordination penalty has been folded in (PSI1_YAW_COORDINATION_WEIGHT).
    Yaw is the one axis whose score is not purely ψ1, because steering with
    yaw instead of roll produces a perfectly smooth yaw trace that a
    per-axis smoothness measure cannot fault — see the "New in v5" module
    docstring.

    yaw_active_pct, compensatory_pct, large_yaw_pct, yaw_jerk and
    recovery_penalty are DESCRIPTIVE only.
    """
    p     = _compute_penalties(df)
    yaw   = df["yaw"].abs()
    roll  = df["roll"].abs()
    total = max(len(yaw), 1)
    yaw_active        = float((yaw > 0.15).sum() / total)
    yaw_while_rolling = float(
        ((yaw > 0.15) & (roll > 0.4)).sum() / max((roll > 0.4).sum(), 1)
    )
    discipline_score = float(max(0.0, 1.0 - p["yaw_penalty"]))
    return {
        "yaw_active_pct":       round(yaw_active        * 100, 1),
        "compensatory_pct":     round(yaw_while_rolling * 100, 1),
        "large_yaw_pct":        round(p["large_yaw_pct"],      1),   # oscillation rate %
        "yaw_jerk":             round(p["yaw_jerk"],            4),
        "recovery_penalty":     round(p["yaw_recovery_penalty"], 3),
        "coordination_penalty": round(p["yaw_coordination_penalty"], 3),
        "events":               p["yaw_events"],
        "discipline_score":     round(discipline_score,        3),
    }


def score_pitch_control(df: pd.DataFrame) -> dict:
    """
    Pitch control tile score.

    Calls _compute_penalties() — shared with compute_controller_control_score().

    Tile score = 1 − pitch_penalty = the ψ1 pitch smoothness S_a.

    pitch_spike_pct / pitch_jerk / recovery_penalty / events are
    DESCRIPTIVE only — see the "New in v5" module docstring.
    """
    p = _compute_penalties(df)
    composite = float(max(0.0, 1.0 - p["pitch_penalty"]))
    return {
        "pitch_penalty":    round(p["pitch_penalty"],   3),
        "pitch_spike_pct":  round(p["pitch_spike_pct"], 1),   # oscillation rate %
        "pitch_jerk":       round(p["pitch_jerk"],       4),
        "recovery_penalty": round(p["pitch_recovery_penalty"], 3),
        "events":           p["pitch_events"],
        "composite":        round(composite,            3),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  TIMESTAMPED MISTAKE LOG  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def build_timestamped_mistakes(frames: List[FrameData]) -> List[dict]:
    """
    Scan every sampled frame and emit a timestamped mistake record for
    any notable event.  Returns list sorted by timestamp.

    Uses 3-signal crash confirmation:
      - sharpness < 50 AND motion > 30 AND previous frame was normal (>100)
    """
    if not frames:
        return []

    motions  = [f.motion for f in frames]
    m_mean   = statistics.mean(motions)
    m_std    = statistics.stdev(motions) if len(motions) > 1 else 1.0
    spike_th = m_mean + 2.5 * m_std

    mistakes = []
    for i, f in enumerate(frames):
        m, s = divmod(int(f.timestamp), 60)
        ts   = f"{m:02d}:{s:02d}"

        # ── Input spike ───────────────────────────────────────────────────────
        if f.motion > spike_th and f.motion > 20:
            severity = "SEVERE" if f.motion > m_mean + 4 * m_std else "MODERATE"
            tip = ("Feather inputs — avoid sudden stick movements."
                   if severity == "MODERATE"
                   else "Extremely aggressive input — slow down and breathe.")
            mistakes.append({
                "timestamp": f.timestamp,
                "time_str":  ts,
                "type":      "INPUT_SPIKE",
                "severity":  severity,
                "lap":       f.lap_number,
                "detail":    f"Motion={f.motion:.1f}  (avg={m_mean:.1f})",
                "tip":       tip,
            })

        # ── Crash (3-signal: blur + motion + was-normal) ─────────────────────
        prev_sharp = frames[i - 1].sharpness if i > 0 else 300.0
        if (f.sharpness < 50 and f.motion > 30 and prev_sharp > 100):
            mistakes.append({
                "timestamp": f.timestamp,
                "time_str":  ts,
                "type":      "CRASH",
                "severity":  "CRITICAL",
                "lap":       f.lap_number,
                "detail":    f"Sharpness={f.sharpness:.0f}  Motion={f.motion:.1f}",
                "tip":       "Reduce speed in this section and widen the racing line.",
            })

        # ── Extreme bank ──────────────────────────────────────────────────────
        if f.extreme_tilt:
            angle_str = (f"{abs(f.horizon_angle):.0f}°"
                         if f.horizon_angle is not None
                         else f"tilt={f.tilt:.1f}")
            mistakes.append({
                "timestamp": f.timestamp,
                "time_str":  ts,
                "type":      "EXTREME_BANK",
                "severity":  "WARNING",
                "lap":       f.lap_number,
                "detail":    angle_str,
                "tip":       "Initiate the turn 0.3 s earlier to reduce bank angle.",
            })

        # ── Controller spike (when available) ─────────────────────────────────
        if f.is_spike and f.roll_rate is not None:
            worst_axis = max(
                [("Roll", f.roll_rate or 0),
                 ("Pitch", f.pitch_rate or 0),
                 ("Yaw", f.yaw_rate or 0),
                 ("Throttle", f.throttle_rate or 0)],
                key=lambda x: x[1]
            )
            mistakes.append({
                "timestamp": f.timestamp,
                "time_str":  ts,
                "type":      "STICK_SPIKE",
                "severity":  "MODERATE",
                "lap":       f.lap_number,
                "detail":    f"{worst_axis[0]} rate={worst_axis[1]:.3f}",
                "tip":       f"Reduce {worst_axis[0].lower()} aggression here.",
            })

    return sorted(mistakes, key=lambda x: x["timestamp"])


# ══════════════════════════════════════════════════════════════════════════════
#  GATE-CONTEXTUAL FEEDBACK  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def generate_gate_contextual_feedback(gate_scores: dict,
                                       timestamped_mistakes: List[dict]) -> List[dict]:
    """
    For each gate, attach the timestamped mistakes that happened
    within 1.5 seconds before or after the gate pass.
    """
    feedback = []
    for gid in sorted(gate_scores.keys()):
        gs = gate_scores[gid]
        gate_mistakes = []
        for ev in gs.events:
            nearby = [m for m in timestamped_mistakes
                      if abs(m["timestamp"] - ev.timestamp) <= 1.5]
            gate_mistakes.extend(nearby)

        # Deduplicate by timestamp
        seen_ts = set()
        unique_mistakes = []
        for m in gate_mistakes:
            if m["timestamp"] not in seen_ts:
                seen_ts.add(m["timestamp"])
                unique_mistakes.append(m)

        types   = list({m["type"] for m in unique_mistakes})
        status  = "CLEAN" if not unique_mistakes else "PROBLEM"
        message = (
            f"Gate {gid}: clean pass — cleanliness {gs.cleanliness:.0f}/100"
            if status == "CLEAN"
            else f"Gate {gid}: {len(unique_mistakes)} issues — "
                 f"{', '.join(types)} — cleanliness {gs.cleanliness:.0f}/100"
        )
        feedback.append({
            "gate":     gid,
            "status":   status,
            "mistakes": unique_mistakes,
            "message":  message,
            "cleanliness": gs.cleanliness,
        })
    return feedback


# ══════════════════════════════════════════════════════════════════════════════
#  LAP TREND ANALYSIS  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def analyse_lap_trends(lap_scores: dict, frames: List[FrameData]) -> dict:
    """
    Classify performance trend across laps and diagnose the cause.
    Returns dict with trend, cause, recommendation, slope_per_lap.
    """
    if len(lap_scores) < 2:
        return {
            "trend": "insufficient_data",
            "cause": "",
            "recommendation": "Fly at least 2 laps for trend analysis.",
            "slope_per_lap": 0.0,
            "scores": [],
        }

    laps   = sorted(lap_scores.keys())
    scores = [lap_scores[ln].final_score for ln in laps]

    # Linear slope
    if len(scores) >= 3:
        x     = np.arange(len(scores), dtype=float)
        slope = float(np.polyfit(x, scores, 1)[0])
    else:
        slope = float(scores[-1] - scores[0])

    # Per-lap metrics
    by_lap = defaultdict(list)
    for f in frames:
        by_lap[f.lap_number].append(f)

    lap_avg_motion = {ln: float(statistics.mean(f.motion for f in by_lap[ln]))
                      for ln in laps if by_lap[ln]}
    lap_crashes    = {ln: sum(1 for f in by_lap[ln]
                              if f.sharpness < 50 and f.motion > 30)
                      for ln in laps}

    motion_trend = (lap_avg_motion.get(laps[-1], 0) -
                    lap_avg_motion.get(laps[0],  0))
    crash_trend  = (lap_crashes.get(laps[-1], 0) -
                    lap_crashes.get(laps[0],  0))

    # Classify
    if slope > 3:
        trend = "improving"
        if motion_trend < -2:
            cause = "Throttle control improving — motion getting smoother each lap"
            rec   = "Keep same approach and build muscle memory. Increase speed 5% next session."
        else:
            cause = "General adaptation — pilot getting comfortable with the track"
            rec   = "Push speed 5% and see if improvement continues."
    elif slope < -3:
        trend = "degrading"
        if motion_trend > 3:
            cause = "Fatigue causing increasingly aggressive inputs later in session"
            rec   = "Take a 5-minute break, then fly 3 slow laps to reset technique."
        elif crash_trend > 0:
            cause = "Increasing crashes — pilot pushing too hard as session continues"
            rec   = "Drop speed 10% and focus on crash-free laps, not fast ones."
        else:
            cause = "General fatigue or loss of concentration"
            rec   = "End the session here — quality practice beats tired practice."
    elif max(scores) - min(scores) > 15:
        trend = "erratic"
        cause = "Inconsistent approach — some laps good, some poor"
        rec   = "Pick ONE thing to focus on per lap (e.g. only throttle). Eliminate variables."
    else:
        trend = "consistent"
        cause = "Stable performance maintained across all laps"
        rec   = "Consistency is good — now raise the consistent level. Add 5% speed."

    return {
        "trend":          trend,
        "cause":          cause,
        "recommendation": rec,
        "slope_per_lap":  round(slope, 2),
        "scores":         scores,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  GATE MISS RATE  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def estimate_gate_miss_rate(gate_events: list,
                             lap_scores: dict) -> dict:
    """
    Estimate how many gates the pilot passed per lap vs expected.
    The lap with the most passes is taken as the ground-truth gate count.
    """
    by_lap = defaultdict(list)
    for ev in gate_events:
        by_lap[ev.lap].append(ev)

    if not by_lap:
        return {}

    max_passes = max((len(v) for v in by_lap.values()), default=0)
    expected   = max(max_passes, 1)
    results    = {}
    for ln, evs in by_lap.items():
        passed    = len(evs)
        miss_rate = max(0.0, 1.0 - passed / expected)
        results[int(ln)] = {
            "passed":    passed,
            "expected":  expected,
            "miss_rate": round(miss_rate, 3),
        }
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  LAP TIME SCORE  (new in v3)
# ══════════════════════════════════════════════════════════════════════════════

def score_lap_time(frames: List[FrameData]) -> float:
    """
    Score based on lap time consistency and speed.
    Returns 0-10.  Added to the total score as a 5th sub-score.
    """
    by_lap = defaultdict(list)
    for f in frames:
        by_lap[f.lap_number].append(f)

    lap_durations = {}
    for ln, lf in by_lap.items():
        if len(lf) < 3:
            continue
        dur = lf[-1].timestamp - lf[0].timestamp
        if dur > 5:
            lap_durations[int(ln)] = dur

    if not lap_durations:
        return 5.0

    best_lap = min(lap_durations.values())
    avg_lap  = statistics.mean(lap_durations.values())
    lap_cv   = (statistics.stdev(lap_durations.values()) / avg_lap
                if len(lap_durations) > 1 else 0.0)

    consistency_score = float(max(0.0, 1.0 - lap_cv * 3))
    speed_score       = float(max(0.0, 1.0 - (best_lap - 20) / 70))
    return round(10 * (0.5 * consistency_score + 0.5 * speed_score), 1)


# ══════════════════════════════════════════════════════════════════════════════
#  PRECISE FEEDBACK  (original + per-axis technique)
# ══════════════════════════════════════════════════════════════════════════════

def generate_precise_feedback(controller_df: pd.DataFrame,
                               fps: float = 60.0) -> List[str]:
    """
    Generate exact, timestamped per-axis feedback.
    Now includes technique sub-scores and yaw discipline analysis.
    """
    feedback = []
    df = controller_df

    # ── Throttle ──────────────────────────────────────────────────────────────
    throttle_mean = max(float(df["throttle"].mean()), 0.01)
    throttle_cv   = df["throttle"].std() / (throttle_mean + 0.001)
    if throttle_cv > 0.4:
        worst_idx = df["throttle_rate"].idxmax()
        worst_ms  = df.loc[worst_idx, "timestamp_ms"]
        m, s      = divmod(int(worst_ms / 1000), 60)
        t_min     = df["throttle"].min()
        t_max     = df["throttle"].max()
        feedback.append(
            f"<b>THROTTLE:</b> High variance ({throttle_cv:.2f}). "
            f"Worst spike at {m:02d}:{s:02d}. "
            f"Range: {t_min:.0%} → {t_max:.0%} (ideal &lt;0.15)."
        )

    # Throttle management composite
    tm = score_throttle_management(df)
    if tm["composite"] < 0.5:
        # avg_thr_std is the Holt residual — the deviation of throttle from
        # its own smoothed level-and-trend. Descriptive only; the score above
        # comes from ψ1 roughness. Labelled accurately here: it was previously
        # called a "rolling std", which it has not been for some time.
        feedback.append(
            f"<b>THROTTLE TECHNIQUE:</b> Management score {tm['composite']:.0%}. "
            f"Throttle wobble (deviation from your own intended throttle "
            f"trend) = {tm['avg_thr_std']:.3f} — hold a steady cruise throttle."
        )

    # ── Roll ──────────────────────────────────────────────────────────────────
    roll_spikes = df[df["roll_rate"] > 0.5]
    if len(roll_spikes) > 10:
        feedback.append(
            f"<b>ROLL:</b> {len(roll_spikes)} sharp roll inputs. "
            f"Avg spike rate: {roll_spikes['roll_rate'].mean():.3f} "
            f"(expert target: &lt;0.3)."
        )

    rt = analyse_roll_technique(df)
    if rt["composite"] < 0.55:
        feedback.append(
            f"<b>ROLL TECHNIQUE:</b> Score {rt['composite']:.0%}. "
            f"Direction-reversal rate: {rt['extreme_roll_pct']:.1f}% of frames "
            f"(target &lt;1% — smooth, decisive roll inputs). "
            f"Jerk: {rt['roll_jerk']:.3f}. "
            f"Recovery penalty: {rt['recovery_penalty']:.2f} "
            f"({rt['events']} disturbance event(s))."
        )

    # ── Pitch ─────────────────────────────────────────────────────────────────
    pitch_cv = df["pitch"].std() / (df["pitch"].abs().mean() + 0.001)
    if pitch_cv > 0.6:
        feedback.append(
            f"<b>PITCH:</b> Inconsistent pitch (CV={pitch_cv:.2f}). "
            f"Nose is bobbing — set a fixed cruise pitch and hold it."
        )

    # ── Yaw ───────────────────────────────────────────────────────────────────
    yd = score_yaw_discipline(df)
    if yd["yaw_active_pct"] > 30:
        feedback.append(
            f"<b>YAW:</b> Active {yd['yaw_active_pct']:.0f}% of flight. "
            f"Compensatory yaw (while rolling): {yd['compensatory_pct']:.0f}%. "
            f"Direction-reversal rate: {yd['large_yaw_pct']:.0f}%. "
            f"Yaw-steering-instead-of-roll penalty: {yd['coordination_penalty']:.2f}. "
            f"Discipline score: {yd['discipline_score']:.0%} "
            f"(experts yaw &lt;15% — use roll for cornering)."
        )

    # ── Coordination ──────────────────────────────────────────────────────────
    avg_multi = float(df["multi_axis_count"].mean())
    if avg_multi > 2.5:
        feedback.append(
            f"<b>COORDINATION:</b> Avg {avg_multi:.1f} simultaneous axes — "
            f"well-coordinated inputs (positive sign)."
        )
    elif avg_multi < 1.2:
        feedback.append(
            f"<b>COORDINATION:</b> Avg only {avg_multi:.1f} axes at once. "
            f"Practise smooth simultaneous roll + throttle through turns."
        )

    return feedback
