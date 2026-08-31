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

New in v4 — control score redesign (roll / pitch / yaw)
---------------------------------------------------------
Roll, pitch and yaw penalties previously measured "how often a fixed
threshold was exceeded" (e.g. rate of frames where |roll| > 0.66). That
rewards a pilot who flies badly for short bursts as long as most of the
flight stays under the threshold — it measures rule-breaking, not flying
quality. They are replaced with a continuous, quality-based composite of:

  1. Oscillation intensity — direction-reversal rate on the raw stick
     signal (magnitude-floored to ignore sensor jitter), the same family
     of signal already validated for vertical path accuracy on sky_ratio.
  2. Jerk (smoothness) — mean |second derivative| of the stick signal,
     catching abrupt-but-non-reversing motion that oscillation misses.
  3. Recovery behaviour — after a stick-rate spike, how many frames it
     takes to settle back under a stable-rate band. Slow/overshooting
     recovery is penalised even if the pilot rarely crosses a hard limit.
  4. Stick coordination (yaw only) — rate of frames where yaw is doing
     the steering work roll should be doing (yaw high, roll near-neutral),
     the "yaw-steering instead of roll-steering" bad-habit signature.

NOTE: Holt-residual smoothing (used for throttle) was deliberately NOT
reused for roll/pitch here — that approach previously produced false
positives on vertical path accuracy (sky_ratio) because it flags
intentional maneuvers (e.g. cornering) as noise. Oscillation-intensity
avoids that trap since it targets direction *reversals*, not magnitude.
"""

import pandas as pd
import numpy as np
import statistics
from collections import defaultdict
from typing import List, Optional, Tuple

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
)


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
    Shared helper — computes the four normalised penalties (0-1) used by
    BOTH compute_controller_control_score() and the four technique tile
    functions.  Every tile and the control score are therefore guaranteed
    to use identical raw metrics.

    Penalties
    ---------
    throttle_penalty : mean absolute residual from Holt-smoothed throttle
                       (intentional ramps score ~0; pumping scores high)
                       residual ≤ 0.003 → 0.0,  residual ≥ 0.080 → 1.0

    roll_penalty / pitch_penalty / yaw_penalty (v4 — quality-based, not
    threshold-exceedance-rate based):
        weighted blend of oscillation-intensity + jerk + recovery-penalty
        (yaw also includes a stick-coordination component). Each
        sub-metric is 0-1 normalised via its own floor/ceiling, then
        combined via the per-axis weights in config/settings.py. See the
        module docstring ("New in v4") for the full rationale.

    Also returns avg_axes (avg simultaneous active axes) used by the
    coordination multiplier.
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

    # ── THROTTLE PENALTY — residual from Holt-smoothed expected throttle ───────
    #
    # WHAT IS MEASURED
    # Rather than penalising ALL throttle variation (raw rolling std), we
    # measure only the UNINTENDED wobble — the deviation from the pilot's
    # own intended throttle trajectory.
    #
    # A centred moving average cannot distinguish a smooth intentional ramp
    # from noise, because the ramp residual depends on ramp length vs window.
    # Holt's double exponential smoothing explicitly models both the current
    # LEVEL and the current TREND at every sample, adapting in real time.
    # A smooth linear ramp produces near-zero residual; rapid pumping at the
    # same average level produces large residual.
    #
    # FORMULA
    #   level[t] = α × thr[t] + (1−α) × (level[t−1] + trend[t−1])
    #   trend[t] = β × (level[t] − level[t−1]) + (1−β) × trend[t−1]
    #   smooth[t] = level[t]
    #   residual[t] = |thr[t] − smooth[t]|
    #   throttle_instability = mean(residual) during active flight
    #
    # CALIBRATION (validated on synthetic pilot data)
    #   α = 0.15, β = 0.05  — adapts over ~7 / ~20 samples respectively
    #   residual ≤ 0.003 → penalty 0.0  (expert — smooth ramps, tiny noise)
    #   residual = 0.041 → penalty 0.5  (moderate pumping)
    #   residual ≥ 0.080 → penalty 1.0  (constant rapid throttle changes)
    #
    # WHY THIS IS MORE ACCURATE THAN ROLLING STD
    #   Rolling std penalises a pilot who smoothly increases throttle through
    #   a corner (intentional, correct technique) the same as one who pumps
    #   throttle randomly (unintentional, incorrect). The residual approach
    #   correctly gives near-zero penalty to the former and large penalty to
    #   the latter.

    _THR_ALPHA   = 0.14   # Holt level smoothing factor
    _THR_BETA    = 0.05   # Holt trend smoothing factor
    _THR_FLOOR   = 0.002  # residual at or below this → 0.0 penalty
    _THR_CEILING = 0.03  # residual at or above this → 1.0 penalty (was 0.080;
                           # tightened because the old ceiling let moderate throttle
                           # pumping (residual ~0.06) register only a 71% penalty
                           # when it should be near-maximum; at 0.045 typical
                           # pumping reaches full penalty accurately)

    thr_vals = df["throttle"].values.astype(float)
    active   = active_mask

    if active.sum() > 30 and len(thr_vals) >= 2:
        # Holt double exponential smoothing
        _lv = np.zeros(len(thr_vals))   # level
        _tr = np.zeros(len(thr_vals))   # trend
        _lv[0] = thr_vals[0]
        _tr[0] = thr_vals[1] - thr_vals[0]
        for _t in range(1, len(thr_vals)):
            _lv[_t] = (_THR_ALPHA * thr_vals[_t]
                       + (1 - _THR_ALPHA) * (_lv[_t-1] + _tr[_t-1]))
            _tr[_t] = (_THR_BETA  * (_lv[_t] - _lv[_t-1])
                       + (1 - _THR_BETA)  * _tr[_t-1])
        _residuals    = np.abs(thr_vals - _lv)
        avg_thr_std   = float(_residuals[active].mean())   # kept for display/compat
    else:
        avg_thr_std = _THR_CEILING   # penalise fully if no active flight

    throttle_penalty = float(min(1.0, max(0.0,
        (avg_thr_std - _THR_FLOOR) / (_THR_CEILING - _THR_FLOOR))))
    # Internal tuning knob, not surfaced anywhere in the dashboard — see
    # THROTTLE_LENIENCY_FACTOR in config/settings.py. 1.0 = no change;
    # <1.0 reduces the penalty (more forgiving); clamped back to [0,1]
    # since a factor could otherwise push it outside the valid range.
    throttle_penalty = float(min(1.0, max(0.0, throttle_penalty * THROTTLE_LENIENCY_FACTOR)))

    # ── ROLL PENALTY (v4 — oscillation + jerk + recovery) ──────────────────────
    # Replaces the old "% of frames with |roll| > 0.66" exceedance rate, which
    # let a pilot fly badly in short bursts and still score well as long as
    # most frames stayed under the line. Now measures HOW the stick moves,
    # not just whether it crossed a limit. Restricted to active_mask (see
    # above) so idle/pre-arm time cannot contaminate the reading.
    roll_vals = df.loc[active_mask, "roll"].values.astype(float)
    (roll_osc_rate, roll_avg_reversal_mag,
     roll_avg_jerk, roll_signed_rate) = _axis_reversal_and_jerk(
        roll_vals, ROLL_REVERSAL_NOISE_FLOOR)

    roll_osc_penalty = float(min(1.0, max(0.0,
        (roll_osc_rate - ROLL_OSCILLATION_FLOOR) /
        (ROLL_OSCILLATION_CEILING - ROLL_OSCILLATION_FLOOR))))
    roll_jerk_penalty = float(min(1.0, max(0.0,
        (roll_avg_jerk - ROLL_JERK_FLOOR) /
        (ROLL_JERK_CEILING - ROLL_JERK_FLOOR))))
    roll_recovery_penalty, roll_events = _axis_recovery_penalty(
        roll_signed_rate, ROLL_SPIKE_RATE_THRESHOLD,
        ROLL_STABLE_RATE_THRESHOLD, ROLL_RECOVERY_WINDOW_FRAMES)

    _r_w_osc, _r_w_jerk, _r_w_rec = ROLL_PENALTY_WEIGHTS
    roll_penalty = float(min(1.0,
        _r_w_osc  * roll_osc_penalty +
        _r_w_jerk * roll_jerk_penalty +
        _r_w_rec  * roll_recovery_penalty))
    # Internal tuning knob, not surfaced anywhere in the dashboard — see
    # ROLL_LENIENCY_FACTOR in config/settings.py.
    roll_penalty = float(min(1.0, max(0.0, roll_penalty * ROLL_LENIENCY_FACTOR)))

    # ── PITCH PENALTY (v4 — oscillation + jerk + recovery) ─────────────────────
    # Replaces the old "% of frames with pitch_rate > 0.10" exceedance rate.
    # Restricted to active_mask, same reasoning as roll above.
    pitch_vals = df.loc[active_mask, "pitch"].values.astype(float)
    (pitch_osc_rate, pitch_avg_reversal_mag,
     pitch_avg_jerk, pitch_signed_rate) = _axis_reversal_and_jerk(
        pitch_vals, PITCH_REVERSAL_NOISE_FLOOR)

    pitch_osc_penalty = float(min(1.0, max(0.0,
        (pitch_osc_rate - PITCH_OSCILLATION_FLOOR) /
        (PITCH_OSCILLATION_CEILING - PITCH_OSCILLATION_FLOOR))))
    pitch_jerk_penalty = float(min(1.0, max(0.0,
        (pitch_avg_jerk - PITCH_JERK_FLOOR) /
        (PITCH_JERK_CEILING - PITCH_JERK_FLOOR))))
    pitch_recovery_penalty, pitch_events = _axis_recovery_penalty(
        pitch_signed_rate, PITCH_SPIKE_RATE_THRESHOLD,
        PITCH_STABLE_RATE_THRESHOLD, PITCH_RECOVERY_WINDOW_FRAMES)

    _p_w_osc, _p_w_jerk, _p_w_rec = PITCH_PENALTY_WEIGHTS
    pitch_penalty = float(min(1.0,
        _p_w_osc  * pitch_osc_penalty +
        _p_w_jerk * pitch_jerk_penalty +
        _p_w_rec  * pitch_recovery_penalty))
    # Internal tuning knob, not surfaced anywhere in the dashboard — see
    # PITCH_LENIENCY_FACTOR in config/settings.py.
    pitch_penalty = float(min(1.0, max(0.0, pitch_penalty * PITCH_LENIENCY_FACTOR)))

    # ── YAW PENALTY (v4 — oscillation + jerk + coordination + recovery) ────────
    # Replaces the old "% of frames with |yaw| > 0.77" exceedance rate. Also
    # folds in the yaw-steering-instead-of-roll-steering signature, which a
    # per-axis-only penalty structurally cannot see. Restricted to
    # active_mask — this is the fix for the idle-frame yaw-coordination bug.
    yaw_vals = df.loc[active_mask, "yaw"].values.astype(float)
    (yaw_osc_rate, yaw_avg_reversal_mag,
     yaw_avg_jerk, yaw_signed_rate) = _axis_reversal_and_jerk(
        yaw_vals, YAW_REVERSAL_NOISE_FLOOR)

    yaw_osc_penalty = float(min(1.0, max(0.0,
        (yaw_osc_rate - YAW_OSCILLATION_FLOOR) /
        (YAW_OSCILLATION_CEILING - YAW_OSCILLATION_FLOOR))))
    yaw_jerk_penalty = float(min(1.0, max(0.0,
        (yaw_avg_jerk - YAW_JERK_FLOOR) /
        (YAW_JERK_CEILING - YAW_JERK_FLOOR))))
    yaw_recovery_penalty, yaw_events = _axis_recovery_penalty(
        yaw_signed_rate, YAW_SPIKE_RATE_THRESHOLD,
        YAW_STABLE_RATE_THRESHOLD, YAW_RECOVERY_WINDOW_FRAMES)
    yaw_coordination_penalty = _yaw_coordination_penalty(
        df, YAW_COORDINATION_ROLL_ACTIVE_THRESHOLD,
        YAW_COORDINATION_YAW_ACTIVE_THRESHOLD, YAW_COORDINATION_CEILING,
        active_mask)

    _y_w_osc, _y_w_jerk, _y_w_coord, _y_w_rec = YAW_PENALTY_WEIGHTS
    yaw_penalty = float(min(1.0,
        _y_w_osc   * yaw_osc_penalty +
        _y_w_jerk  * yaw_jerk_penalty +
        _y_w_coord * yaw_coordination_penalty +
        _y_w_rec   * yaw_recovery_penalty))
    # Internal tuning knob, not surfaced anywhere in the dashboard — see
    # YAW_LENIENCY_FACTOR in config/settings.py.
    yaw_penalty = float(min(1.0, max(0.0, yaw_penalty * YAW_LENIENCY_FACTOR)))

    # ── COORDINATION (overall, unrelated to yaw-specific penalty above) ────────
    avg_axes = float(df["multi_axis_count"].mean())

    return {
        "throttle_penalty":  throttle_penalty,
        "roll_penalty":      roll_penalty,
        "pitch_penalty":     pitch_penalty,
        "yaw_penalty":       yaw_penalty,
        "avg_axes":          avg_axes,
        # raw values for display / backward-compat field names
        "avg_thr_std":       avg_thr_std,
        "extreme_roll_pct":  roll_osc_rate  * 100,   # now: oscillation rate
        "pitch_spike_pct":   pitch_osc_rate * 100,   # now: oscillation rate
        "large_yaw_pct":     yaw_osc_rate   * 100,   # now: oscillation rate
        # new v4 diagnostics
        "roll_jerk":               roll_avg_jerk,
        "roll_recovery_penalty":   roll_recovery_penalty,
        "roll_events":             roll_events,
        "pitch_jerk":              pitch_avg_jerk,
        "pitch_recovery_penalty":  pitch_recovery_penalty,
        "pitch_events":            pitch_events,
        "yaw_jerk":                yaw_avg_jerk,
        "yaw_recovery_penalty":    yaw_recovery_penalty,
        "yaw_events":              yaw_events,
        "yaw_coordination_penalty": yaw_coordination_penalty,
    }


def compute_controller_control_score(df: pd.DataFrame,
                                      crash_count: int = 0) -> dict:
    """
    Compute a 0-50 control score purely from controller stick data.
    No video quality factor is applied — score is 100% stick-based.

    Formula
    -------
        BASE  = 1 − (0.45 × Throttle²)
                  − (0.30 × Roll²)
                  − (0.15 × Pitch²)
                  − (0.10 × Yaw²)

        CONTROL = min(50, 50 × BASE) − CRASH_DEDUCTION

        Note: coordination multiplier removed — it inflated scores by up to
        ×1.15 and masked real axis penalties in the BASE calculation.

    Penalty thresholds (tightened for higher sensitivity)
    ------------------------------------------------------
    Throttle : Holt residual 0.003–0.080.  Expert < 0.003; severe pumping > 0.080.
               A real throttle oscillation (std ≈ 0.10) now gives 58% penalty
               instead of the old 20%.
    Roll / Pitch / Yaw (v4): no longer a simple exceedance rate. Each is a
               weighted blend of oscillation-intensity (direction reversals),
               jerk (smoothness), recovery-behaviour after stick-rate spikes,
               and — for yaw only — a stick-coordination penalty for
               yaw-steering instead of roll-steering. See _compute_penalties()
               and the module "New in v4" docstring for the full formula.

    Differentiated weights
    ----------------------
    Throttle 0.45 — highest.  Throttle consistency is the dominant factor.
    Roll     0.30 — gate accuracy and cornering speed.
    Pitch    0.15 — porpoising penalised less than roll.
    Yaw      0.10 — minor corrective input; expert pilots use very little.

    Quadratic penalties — small mistakes cost almost nothing, large ones
    cost heavily.  Consistent moderate errors score appropriately (~30/50)
    rather than being clamped to zero.

    Crash deduction — −5 pts per crash, maximum −25 pts.
    """
    p = _compute_penalties(df)

    # Penalty exponent 1.3 — intermediate between linear (1.0) and quadratic (2.0).
    # Exponent 2 was too forgiving: a 0.5 penalty cost only 0.5²=0.25 × weight,
    # meaning moderate-bad flying was compressed toward the top of the scale.
    # Exponent 1.3 gives moderate penalties roughly 40% more impact than quadratic
    # while still rewarding very good pilots slightly over a pure linear formula,
    # producing realistic separation across skill levels:
    #   Expert (all penalties near 0)  → ~48/50
    #   Competent (moderate penalties) → ~34-40/50
    #   Poor (high penalties)          → ~14-22/50
    #   Very bad (max penalties)       → ~8-14/50
    #
    # Axis weights (must sum to 1.0):
    #   Throttle 0.40 — primary consistency signal; Holt residual is the most
    #                    reliable per-axis metric from the validated calibration
    #   Roll     0.30 — gate accuracy and cornering; most impactful on lap time
    #   Pitch    0.20 — porpoising now weighted higher (was 0.15) because
    #                    pitch spike rate is a reliable bad-pilot indicator
    #   Yaw      0.10 — minor corrective input; expert pilots rarely exceed threshold
    _EXP = 1.1
    base = (
        1.0
        - 0.40 * p["throttle_penalty"] ** _EXP
        - 0.30 * p["roll_penalty"]     ** _EXP
        - 0.20 * p["pitch_penalty"]    ** _EXP
        - 0.10 * p["yaw_penalty"]      ** _EXP
    )
    base = float(max(0.0, base))

    raw_score   = 50.0 * base
    total_score = float(max(0.0, min(50.0, raw_score)))
    # Crash penalty NOT deducted here — applied once in compute_scores()
    # final = control + gate − crash_penalty. Deducting here too would
    # subtract crash penalty twice, halving the score unfairly.
    crash_ded   = 0.0

    return {
        "total":            round(total_score,           1),
        "tilt_penalty":     round(p["roll_penalty"],     3),   # kept for compat
        "pitch_penalty":    round(p["pitch_penalty"],    3),
        "yaw_penalty":      round(p["yaw_penalty"],      3),
        "throttle_penalty": round(p["throttle_penalty"], 3),
        "base_score":       round(base,                  3),
        "coord_multiplier": 1.0,                               # removed
        "crash_deduction":  round(crash_ded,             1),
        "detail": {
            "extreme_roll_pct": round(p["extreme_roll_pct"], 1),   # oscillation rate %
            "pitch_spike_pct":  round(p["pitch_spike_pct"],  1),   # oscillation rate %
            "large_yaw_pct":    round(p["large_yaw_pct"],    1),   # oscillation rate %
            "avg_thr_std":      round(p["avg_thr_std"],      4),
            "avg_axes":         round(p["avg_axes"],         2),
            "crash_count":      crash_count,
            # v4 diagnostics — useful for debugging anomalous scores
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
    compute_controller_control_score() — so tile and control score
    are guaranteed to use identical raw numbers.

    Tile score = 1 − throttle_penalty
    (penalty is quadratic in the control formula, but the tile shows
    the linear penalty inverted so 0% penalty = 100% tile score)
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

    Tile score = 1 − roll_penalty, where roll_penalty (v4) is a blend of
    oscillation-intensity, jerk, and recovery-behaviour — see the "New in
    v4" module docstring.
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
    Score = 1 − yaw_penalty, where yaw_penalty (v4) blends oscillation-
    intensity, jerk, recovery-behaviour, and the yaw-steering-instead-of-
    roll-steering coordination penalty — see the "New in v4" module docstring.

    yaw_active_pct and compensatory_pct shown for display only (raw
    descriptive stats, independent of the penalty weighting above).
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

    Tile score = 1 − pitch_penalty, where pitch_penalty (v4) is a blend of
    oscillation-intensity, jerk, and recovery-behaviour — see the "New in
    v4" module docstring.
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
        feedback.append(
            f"<b>THROTTLE TECHNIQUE:</b> Management score {tm['composite']:.0%}. "
            f"Rolling std = {tm['avg_thr_std']:.3f} "
            f"(expert target: &lt;0.03 — hold a steady cruise throttle)."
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
