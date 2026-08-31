"""
core/data_models.py
===================
Shared dataclasses used across every module in the project.
Import from here — never redefine these elsewhere.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class FrameData:
    """
    Features extracted from a single sampled video frame.
    Extended to include controller stick values and horizon angle.
    """
    # ── Identity ────────────────────────────────────────────────────────────
    frame_idx:    int
    timestamp:    float          # seconds from session start

    # ── Visual features (always present) ────────────────────────────────────
    red_pixels:   int            # gate arch pixels in frame
    motion:       float          # inter-frame mean absolute difference
    sharpness:    float          # Laplacian variance
    tilt:         float          # left-right brightness asymmetry (proxy)
    sky_ratio:    float          # fraction of frame that is sky

    # ── Derived booleans ─────────────────────────────────────────────────────
    near_gate:    bool
    high_motion:  bool
    extreme_tilt: bool

    # ── Lap tracking ─────────────────────────────────────────────────────────
    lap_number:   int = 1

    # ── HUD horizon angle (degrees, from Hough-line detection) ───────────────
    horizon_angle:        Optional[float] = None  # None if not detectable

    # ── Crash icon detection (from Velocidrone HUD red broken-drone icon) ────
    crash_icon_detected:  bool = False  # True when red crash icon found in HUD

    # ── Controller features (present only when CSV log is loaded) ────────────
    throttle:           Optional[float] = None
    roll:               Optional[float] = None
    pitch:              Optional[float] = None
    yaw:                Optional[float] = None
    total_deflection:   Optional[float] = None
    throttle_rate:      Optional[float] = None
    roll_rate:          Optional[float] = None
    pitch_rate:         Optional[float] = None
    yaw_rate:           Optional[float] = None
    is_spike:           Optional[bool]  = None
    throttle_variance:  Optional[float] = None
    multi_axis_count:   Optional[int]   = None

    # ── Cross-modal derived features ─────────────────────────────────────────
    motion_per_stick:    Optional[float] = None
    unexplained_motion:  Optional[float] = None

    # ── Ground path-dot tracking (path accuracy scoring) ──────────────────────
    # Normalised horizontal deviation of the nearest path dots from frame
    # centre: 0.0 = dots dead-centre (perfectly on line), ±1.0 = at frame edge.
    # None when too few dots were detected in this frame to form a reading.
    #
    # NOTE: vertical/altitude stability does NOT use a path-dot-derived field
    # (an earlier version tried this via a "path_vertical_y" field and found
    # it fundamentally unreliable — the tracked dot SET changes identity every
    # frame as the drone advances, producing spurious instability readings
    # even at perfectly constant altitude). Vertical stability is instead
    # computed in scoring.py directly from the existing sky_ratio field
    # below, which is a whole-frame measurement with no per-object identity
    # to churn, and is available on every sampled frame regardless of
    # whether path dots are visible.
    path_deviation:       Optional[float] = None

    # ── Ground speed (HUD OCR) ─────────────────────────────────────────────────
    # Read from the Velocidrone "SPEED KPH" HUD readout via OCR, sampled every
    # SPEED_OCR_INTERVAL frames and held between samples (see
    # video_features.py — same pattern as lap-number OCR). None if OCR has
    # not yet produced a confirmed reading (e.g. very start of the session).
    speed_kph:            Optional[float] = None

    @property
    def has_controller(self) -> bool:
        return self.throttle is not None


@dataclass
class GateEvent:
    gate_id:   int
    timestamp: float
    motion:    float
    tilt:      float
    lap:       int
    red_px:    int


@dataclass
class GateScore:
    gate_id:     int
    passes:      int
    avg_motion:  float
    avg_tilt:    float
    cleanliness: float
    laps:        List[int]
    events:      List[GateEvent]


@dataclass
class SessionStats:
    """
    Aggregated statistics and scores for a full session.
    Produced by core/scoring.py.
    """
    # ── Metadata ─────────────────────────────────────────────────────────────
    total_frames_analyzed: int   = 0
    duration_seconds:      float = 0.0
    fps:                   float = 60.0
    has_controller_data:   bool  = False

    # ── Raw metrics ──────────────────────────────────────────────────────────
    avg_motion:            float = 0.0
    peak_motion:           float = 0.0
    motion_spikes:         int   = 0
    avg_tilt:              float = 0.0
    extreme_tilt_count:    int   = 0
    gate_frames:           int   = 0
    gate_proximity_events: int   = 0
    crash_count:           int   = 0

    # ── Gate miss metrics ─────────────────────────────────────────────────────
    gate_miss_rate:        float = 0.0   # 0.0 = no misses, 1.0 = all missed
    gates_per_lap:         Dict  = field(default_factory=dict)  # {lap: {"passed":n,"expected":n}}
    gates_missed_total:    int   = 0    # total gates missed across all laps (-5 pts each)

    # ── Path accuracy metrics (ground path-dot tracking) ───────────────────────
    path_accuracy_score:   float = 0.0    # 0-25 pts, contributes to final score
    avg_path_deviation:    float = 0.0    # mean |deviation| across valid frames (degrees)
    rms_path_deviation:    float = 0.0    # kept for display continuity
    path_frames_detected:  int   = 0      # frames with a valid path reading
    path_frames_total:     int   = 0      # total sampled frames considered
    path_data_reliable:    bool  = False  # False → neutral score was used
    path_horizontal_quality: float = 0.0  # 0-1, mean horizontal on-line quality
    path_vertical_residual:  float = 0.0  # Holt residual — altitude instability
    path_vertical_penalty:   float = 0.0  # 0-1, multiplied into the path score
    path_vertical_reliable:  bool  = False  # False → too few readings to judge

    # ── Controller metrics ────────────────────────────────────────────────────
    avg_throttle_variance: Optional[float] = None
    total_stick_spikes:    Optional[int]   = None
    avg_multi_axis:        Optional[float] = None

    # ── Per-axis technique scores (0-1, controller mode only) ─────────────────
    throttle_management:      Optional[float] = None  # cruise+corner+recovery
    roll_technique:           Optional[float] = None  # overcorrection+exit+bank
    pitch_control:            Optional[float] = None  # consistency+stability+recovery
    yaw_discipline:           Optional[float] = None  # how sparingly yaw is used

    # ── Controller-based control score (replaces video proxy when CSV present) ─
    controller_control_score: Optional[float] = None  # 0-50 pts from stick data
    control_source:           str   = "video"
    #   "video"      — no CSV, sharpness/tilt proxy used
    #   "controller" — CSV only (no video instability correction)
    #   "combined"   — CSV × video_quality_factor (most accurate)

    # ── Video instability correction (used in combined mode) ─────────────────
    video_instability_penalty: float = 0.0   # 0=smooth, 1=very unstable
    video_quality_factor:      float = 1.0   # multiplier on controller score

    # ── Lap trend analysis ────────────────────────────────────────────────────
    lap_trend:             str   = "insufficient_data"  # improving/degrading/consistent/erratic
    lap_trend_cause:       str   = ""
    lap_trend_rec:         str   = ""
    lap_time_score:        float = 0.0   # /10  (speed + lap consistency)

    # ── Sub-scores ────────────────────────────────────────────────────────────
    smoothness_score:      float = 0.0   # /40
    control_score:         float = 0.0   # /50
    gate_score:            float = 0.0   # /25
    consistency_score:     float = 0.0   # /10

    # ── Internal cache (not for display) ────────────────────────────────────
    _ctrl_df_cache: object = None   # holds engineered controller DataFrame
                                    # injected by compute_scores(), used by
                                    # detect_mistakes() for error diagnosis.
                                    # Excluded from JSON serialisation.
    _axis_detail_cache: object = None   # holds compute_controller_control_score()'s
                                    # "detail" dict (per-axis oscillation %, jerk,
                                    # recovery penalty, yaw coordination penalty) —
                                    # injected by compute_scores(), used by
                                    # detect_mistakes() and recommend_drills() so
                                    # Mistakes/Feedback/Drills describe the EXACT
                                    # same numbers that produced the control score,
                                    # instead of a separately-computed approximation.
                                    # Excluded from JSON serialisation.

    # ── Final output ─────────────────────────────────────────────────────────
    final_score:  float = 0.0
    grade:        str   = "C"
    mistakes:     List[str] = field(default_factory=list)
    feedback:     List[str] = field(default_factory=list)

    # ── "Without Path" scoring variant ──────────────────────────────────────
    # For sessions with no defined ground path, or where the pilot isn't
    # expected to follow one (freestyle practice, etc.) — Path Accuracy is
    # dropped entirely and Gate Score's point budget doubles to fill the
    # freed 25 points, keeping the total at /100:
    #   final_score_no_path = Control (/50) + Gate Score (/50) − Crash Penalty
    # Computed unconditionally alongside final_score (both are cheap to
    # compute from already-derived sub-scores) so the dashboard can show
    # both without re-running analysis. See core/scoring.py compute_scores().
    gate_score_no_path:   float = 0.0   # gate_score rescaled to /50
    final_score_no_path:  float = 0.0
    grade_no_path:        str   = "C"

    # ── Timestamped mistake log ───────────────────────────────────────────────
    timestamped_mistakes: List[dict] = field(default_factory=list)

    # ── Gate-contextual feedback ──────────────────────────────────────────────
    gate_feedback: List[dict] = field(default_factory=list)


@dataclass
class TimelineEvent:
    timestamp:  float
    event_type: str
    detail:     str
    color:      str
    icon:       str
