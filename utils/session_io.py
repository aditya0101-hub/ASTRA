"""
utils/session_io.py
====================
Save and load complete analysis session results to/from disk.
Enables session history, trend analysis, and re-opening past reports
without re-running the full analysis.

File format: JSON (human-readable, no binary dependencies).
"""

import json
import os
from datetime import datetime
from pathlib  import Path
from typing   import List, Dict, Optional

from core.data_models import FrameData, SessionStats, GateScore, GateEvent


# ── Serialisation helpers ─────────────────────────────────────────────────────

def _frame_to_dict(f: FrameData) -> dict:
    return {
        "frame_idx": f.frame_idx, "timestamp": f.timestamp,
        "red_pixels": f.red_pixels, "motion": f.motion,
        "sharpness": f.sharpness, "tilt": f.tilt,
        "sky_ratio": f.sky_ratio, "near_gate": f.near_gate,
        "high_motion": f.high_motion, "extreme_tilt": f.extreme_tilt,
        "lap_number": f.lap_number,
        "throttle": f.throttle, "roll": f.roll,
        "pitch": f.pitch, "yaw": f.yaw,
        "total_deflection": f.total_deflection,
        "throttle_rate": f.throttle_rate, "roll_rate": f.roll_rate,
        "pitch_rate": f.pitch_rate, "yaw_rate": f.yaw_rate,
        "is_spike": f.is_spike,
        "throttle_variance": f.throttle_variance,
        "multi_axis_count": f.multi_axis_count,
        "motion_per_stick": f.motion_per_stick,
        "unexplained_motion": f.unexplained_motion,
    }


def _dict_to_frame(d: dict) -> FrameData:
    return FrameData(**{k: d.get(k) for k in FrameData.__dataclass_fields__})


def _stats_to_dict(s: SessionStats) -> dict:
    return {k: getattr(s, k)
            for k in SessionStats.__dataclass_fields__}


def _dict_to_stats(d: dict) -> SessionStats:
    return SessionStats(**{k: d.get(k, v.default)
                            for k, v in SessionStats.__dataclass_fields__.items()
                            if not isinstance(v.default,
                                              type(SessionStats.__dataclass_fields__[k]))})


# ── Public API ────────────────────────────────────────────────────────────────

def save_session(
    video_name:  str,
    stats:       SessionStats,
    frames:      List[FrameData],
    gate_scores: Dict,
    lap_scores:  Dict,
    output_dir:  str,
) -> str:
    """
    Serialise a complete analysis session to a JSON file.

    Returns
    -------
    Path to the saved JSON file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"{timestamp}_{Path(video_name).stem}.json"
    filepath  = os.path.join(output_dir, filename)

    payload = {
        "version":    "2.0",
        "saved_at":   datetime.now().isoformat(),
        "video_name": video_name,
        "stats":      _stats_to_dict(stats),
        "frames":     [_frame_to_dict(f) for f in frames],
        "gate_scores": {
            str(gid): {
                "gate_id":     gs.gate_id,
                "passes":      gs.passes,
                "avg_motion":  gs.avg_motion,
                "avg_tilt":    gs.avg_tilt,
                "cleanliness": gs.cleanliness,
                "laps":        gs.laps,
            }
            for gid, gs in gate_scores.items()
        },
        "lap_scores": {
            str(ln): _stats_to_dict(ls)
            for ln, ls in lap_scores.items()
        },
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return filepath


def load_session(json_path: str) -> dict:
    """
    Load a previously saved session JSON.

    Returns
    -------
    dict with keys: video_name, stats, frames, gate_scores, lap_scores
    """
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    stats  = SessionStats(**payload["stats"])
    frames = [_dict_to_frame(d) for d in payload["frames"]]

    gate_scores = {
        int(gid): GateScore(
            gate_id     = d["gate_id"],
            passes      = d["passes"],
            avg_motion  = d["avg_motion"],
            avg_tilt    = d["avg_tilt"],
            cleanliness = d["cleanliness"],
            laps        = d["laps"],
            events      = [],   # events not serialised to keep file small
        )
        for gid, d in payload["gate_scores"].items()
    }

    lap_scores = {
        int(ln): SessionStats(**ls)
        for ln, ls in payload["lap_scores"].items()
    }

    return {
        "video_name":  payload["video_name"],
        "saved_at":    payload.get("saved_at", "unknown"),
        "stats":       stats,
        "frames":      frames,
        "gate_scores": gate_scores,
        "lap_scores":  lap_scores,
    }


def list_saved_sessions(sessions_dir: str) -> List[dict]:
    """
    Return a list of saved session summaries sorted newest-first.
    Each dict has: filepath, video_name, saved_at, final_score, grade.
    """
    summaries = []
    sessions_path = Path(sessions_dir)
    if not sessions_path.exists():
        return summaries
    for jf in sorted(sessions_path.glob("*.json"), reverse=True):
        try:
            with open(jf, "r") as f:
                payload = json.load(f)
            summaries.append({
                "filepath":    str(jf),
                "video_name":  payload.get("video_name", jf.stem),
                "saved_at":    payload.get("saved_at", ""),
                "final_score": payload["stats"].get("final_score", 0),
                "grade":       payload["stats"].get("grade", "?"),
            })
        except Exception:
            pass
    return summaries
