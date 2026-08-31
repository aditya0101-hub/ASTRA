"""
batch_analyze_library.py
=========================
Runs the existing analysis pipeline (identical to run_dashboard.py's
run_analysis()) across an entire folder of pilot sessions, and writes a
single comparison table — one row per session — covering every sub-score
and the underlying raw feature values that drive Control and Path Accuracy.

WHY THIS EXISTS
---------------
This table is the ground-truth-building and ML-training artifact described
in the project roadmap: once you fill in the (initially empty)
`expert_rating_*` columns with a coach's independent skill assessment per
session, this becomes:
  1. A validation set — compare expert_rating vs the automated score to
     find sessions where the pipeline disagrees with a human judgement.
  2. A recalibration dataset — plot the raw feature columns (throttle
     technique, path deviation, etc.) against expert_rating to find where
     the real skilled/unskilled distributions actually separate, rather
     than relying on the synthetic calibration currently in
     config/settings.py.
  3. A training set for the planned ML classifier (Chapter 11 of the
     Technical Compendium) — every column left of expert_rating is already
     a clean numeric feature vector.
  4. A permanent regression suite — re-run this script after any scoring
     change and diff the output against a saved baseline to catch
     unintended regressions across every session at once.

FOLDER LAYOUT SUPPORTED
------------------------
Either of these is auto-detected — no configuration needed:

  (A) One subfolder per session, each containing exactly one video and
      at most one CSV:
          library/
            pilot1_session1/  session.mp4  controller.csv
            pilot1_session2/  session.mp4  controller.csv
            pilot2_session1/  flight.mp4                    <- video-only OK

  (B) A flat folder with matching filenames (video + CSV share the same
      base name, or the CSV has a "_controller" suffix):
          library/
            pilot1_session1.mp4
            pilot1_session1.csv
            pilot2_session1.mp4
            pilot2_session1_controller.csv

USAGE
-----
    python batch_analyze_library.py --library ./sessions
    python batch_analyze_library.py --library ./sessions --output my_table.csv
    python batch_analyze_library.py --library ./sessions --sample-interval 15

OUTPUT
------
A CSV file (default: library_comparison.csv) with one row per session.
Open it in Excel, Google Sheets, or pandas to fill in expert_rating_*
columns and begin the analysis described above.
"""

import os
import sys
import argparse
import traceback
from datetime import datetime
from typing import Optional, List, Dict

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from core.video_features import extract_visual_features
from core.gate_tracker    import GateTracker, score_gates
from core.scoring         import compute_scores
from controller.features  import (load_controller_csv, engineer_features,
                                   sync_and_fuse, detect_sync_offset)
from config.settings      import SAMPLE_INTERVAL_NORMAL


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════

def discover_sessions(library_path: str) -> List[Dict[str, Optional[str]]]:
    """
    Finds every session in the library folder, supporting both layout
    conventions described in the module docstring. Returns a list of
    {"session_id": str, "video_path": str, "ctrl_path": str or None}.
    """
    sessions = []

    entries = sorted(os.listdir(library_path))
    subfolders = [e for e in entries
                  if os.path.isdir(os.path.join(library_path, e))]

    if subfolders:
        # Layout (A) — one subfolder per session
        for folder in subfolders:
            folder_path = os.path.join(library_path, folder)
            files = os.listdir(folder_path)
            videos = [f for f in files if f.lower().endswith(VIDEO_EXTENSIONS)]
            csvs   = [f for f in files if f.lower().endswith(".csv")]

            if len(videos) == 0:
                print(f"  ⚠ Skipping '{folder}' — no video file found")
                continue
            if len(videos) > 1:
                print(f"  ⚠ '{folder}' has {len(videos)} video files — "
                      f"using the first one ({videos[0]})")
            if len(csvs) > 1:
                print(f"  ⚠ '{folder}' has {len(csvs)} CSV files — "
                      f"using the first one ({csvs[0]})")

            sessions.append({
                "session_id": folder,
                "video_path": os.path.join(folder_path, videos[0]),
                "ctrl_path":  os.path.join(folder_path, csvs[0]) if csvs else None,
            })
    else:
        # Layout (B) — flat folder, pair by matching base filename
        files = entries
        videos = [f for f in files if f.lower().endswith(VIDEO_EXTENSIONS)]
        csvs   = [f for f in files if f.lower().endswith(".csv")]

        def base_name(fname: str) -> str:
            stem = os.path.splitext(fname)[0]
            if stem.endswith("_controller"):
                stem = stem[: -len("_controller")]
            return stem

        csv_by_base = {base_name(c): c for c in csvs}

        for v in videos:
            vbase = base_name(v)
            ctrl_file = csv_by_base.get(vbase)
            sessions.append({
                "session_id": vbase,
                "video_path": os.path.join(library_path, v),
                "ctrl_path":  os.path.join(library_path, ctrl_file) if ctrl_file else None,
            })

    return sessions


# ══════════════════════════════════════════════════════════════════════════════
#  PER-SESSION PIPELINE  (mirrors run_dashboard.py's run_analysis(), headless)
# ══════════════════════════════════════════════════════════════════════════════

def analyze_session(video_path: str, ctrl_path: Optional[str],
                    sample_interval: int) -> dict:
    """
    Runs the identical pipeline steps used by the live dashboard
    (run_dashboard.py: run_analysis()), minus the Streamlit progress UI and
    minus the feedback-text generation steps that aren't useful as table
    columns (mistake lists, drill recommendations, gate-contextual text).
    Returns the raw SessionStats object plus a couple of extra values
    needed for the table.
    """
    frames, fps, duration = extract_visual_features(video_path, sample_interval)

    ctrl_df = None
    if ctrl_path:
        ctrl_df = load_controller_csv(ctrl_path)
        ctrl_df = engineer_features(ctrl_df)
        offset_ms = detect_sync_offset(frames, ctrl_df, fps)
        frames = sync_and_fuse(frames, ctrl_df, offset_ms, fps)

    tracker = GateTracker()
    for fd in frames:
        tracker.update(fd)
    gate_events = tracker.gate_events

    stats = compute_scores(frames, fps, duration,
                            gate_events=gate_events,
                            controller_df=ctrl_df if ctrl_path else None)

    return {"stats": stats, "duration": duration, "fps": fps,
            "n_frames": len(frames)}


# ══════════════════════════════════════════════════════════════════════════════
#  TABLE ROW EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def stats_to_row(session_id: str, video_path: str, ctrl_path: Optional[str],
                 result: Optional[dict], error: Optional[str]) -> dict:
    """
    Flattens one session's SessionStats (plus identifying info) into a
    single flat dict — one row of the output table. If the session failed
    to process, most fields are left blank and the error is recorded.
    """
    row = {
        "session_id":       session_id,
        "video_file":       os.path.basename(video_path),
        "ctrl_file":        os.path.basename(ctrl_path) if ctrl_path else "",
        "has_controller":   ctrl_path is not None,
        "processed_at":     datetime.now().strftime("%Y-%m-%d %H:%M"),
        "error":            error or "",
    }

    if result is None:
        # Processing failed — leave every score/feature column blank so the
        # row is still visible in the table (not silently dropped) but
        # obviously incomplete.
        for col in _SCORE_COLUMNS:
            row[col] = None
        for col in _EXPERT_COLUMNS:
            row[col] = None
        return row

    s = result["stats"]

    row.update({
        "duration_s":       round(result["duration"], 1),
        "fps":              round(result["fps"], 1),
        "n_frames_sampled": result["n_frames"],

        # ── Overall ──────────────────────────────────────────────────────
        "final_score":      s.final_score,
        "grade":            s.grade,
        "crash_count":      s.crash_count,

        # ── Control score + underlying feature vector ───────────────────
        "control_score":         s.control_score,          # /50
        "control_source":        s.control_source,          # "controller" or "video"
        "throttle_management":   s.throttle_management,     # 0-1 quality (None if video-only)
        "roll_technique":        s.roll_technique,          # 0-1 quality
        "pitch_control":         s.pitch_control,            # 0-1 quality
        "yaw_discipline":        s.yaw_discipline,           # 0-1 quality

        # ── Gate score ────────────────────────────────────────────────────
        "gate_score":            s.gate_score,               # /25
        "gates_missed_total":    s.gates_missed_total,

        # ── Path accuracy score + underlying feature vector ─────────────
        "path_accuracy_score":       s.path_accuracy_score,        # /25
        "path_data_reliable":        s.path_data_reliable,
        "path_horizontal_quality":   s.path_horizontal_quality,    # 0-1
        "avg_path_deviation_deg":    s.avg_path_deviation,
        "path_frames_detected":      s.path_frames_detected,
        "path_frames_total":         s.path_frames_total,
        "path_vertical_reliable":    s.path_vertical_reliable,
        "path_vertical_residual":    s.path_vertical_residual,
        "path_vertical_penalty":     s.path_vertical_penalty,     # 0-1, capped
    })

    # ── Expert-labelling columns — left EMPTY for you to fill in ────────────
    # This is the ground-truth workflow: have a coach independently rate
    # each session (ideally before looking at the automated score, to avoid
    # anchoring), then use these columns to compute rank correlation against
    # the automated scores, recalibrate thresholds, and/or train a
    # classifier — see the module docstring for the full workflow.
    for col in _EXPERT_COLUMNS:
        row[col] = ""

    return row


_SCORE_COLUMNS = [
    "duration_s", "fps", "n_frames_sampled",
    "final_score", "grade", "crash_count",
    "control_score", "control_source", "throttle_management",
    "roll_technique", "pitch_control", "yaw_discipline",
    "gate_score", "gates_missed_total",
    "path_accuracy_score", "path_data_reliable", "path_horizontal_quality",
    "avg_path_deviation_deg", "path_frames_detected", "path_frames_total",
    "path_vertical_reliable", "path_vertical_residual", "path_vertical_penalty",
]

_EXPERT_COLUMNS = [
    "expert_rating_overall",   # e.g. 1-5 or A/B/C — coach's independent judgement
    "expert_rating_control",   # coach's rating of stick-input quality specifically
    "expert_rating_path",      # coach's rating of path-following specifically
    "notes",                   # free text — pilot name, track, anything worth flagging
]


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Batch-run the analysis pipeline across a library of "
                    "pilot sessions and produce a single comparison table.")
    parser.add_argument("--library", required=True,
                        help="Path to the folder containing session "
                             "subfolders or video/CSV file pairs.")
    parser.add_argument("--output", default="library_comparison.csv",
                        help="Output CSV path (default: library_comparison.csv)")
    parser.add_argument("--sample-interval", type=int, default=SAMPLE_INTERVAL_NORMAL,
                        help=f"Frame sampling interval (default: "
                             f"{SAMPLE_INTERVAL_NORMAL}, matches the "
                             f"dashboard's 'Normal' speed setting)")
    args = parser.parse_args()

    if not os.path.isdir(args.library):
        print(f"ERROR: library folder not found: {args.library}")
        sys.exit(1)

    print(f"Scanning library: {args.library}")
    sessions = discover_sessions(args.library)
    print(f"Found {len(sessions)} session(s)\n")

    if not sessions:
        print("No sessions found. Check the folder layout — see the "
              "module docstring for the two supported conventions.")
        sys.exit(1)

    rows = []
    n_ok, n_failed = 0, 0

    for i, sess in enumerate(sessions, 1):
        sid = sess["session_id"]
        print(f"[{i}/{len(sessions)}] {sid} "
              f"({'with controller CSV' if sess['ctrl_path'] else 'video only'})...",
              end=" ", flush=True)

        try:
            result = analyze_session(sess["video_path"], sess["ctrl_path"],
                                     args.sample_interval)
            row = stats_to_row(sid, sess["video_path"], sess["ctrl_path"],
                               result, error=None)
            print(f"OK — final={row['final_score']}  "
                  f"control={row['control_score']}  "
                  f"path={row['path_accuracy_score']}")
            n_ok += 1
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            print(f"FAILED — {err_msg}")
            traceback.print_exc(limit=2, file=sys.stderr)
            row = stats_to_row(sid, sess["video_path"], sess["ctrl_path"],
                               result=None, error=err_msg)
            n_failed += 1

        rows.append(row)

    # ── Assemble and save the table ───────────────────────────────────────────
    id_cols     = ["session_id", "video_file", "ctrl_file", "has_controller",
                   "processed_at", "error"]
    column_order = id_cols + _SCORE_COLUMNS + _EXPERT_COLUMNS
    df = pd.DataFrame(rows)
    df = df.reindex(columns=column_order)   # consistent column order even if some rows are all-blank

    df.to_csv(args.output, index=False)

    print(f"\n{'='*70}")
    print(f"Done: {n_ok} session(s) processed successfully, {n_failed} failed")
    print(f"Table written to: {args.output}")
    print(f"{'='*70}")

    if n_ok > 0:
        ok_df = df[df["error"] == ""]
        print(f"\nQuick summary (successfully processed sessions):")
        print(f"  Mean final score:          {ok_df['final_score'].mean():.1f}")
        print(f"  Mean control score:        {ok_df['control_score'].mean():.1f} / 50")
        print(f"  Mean path accuracy score:  {ok_df['path_accuracy_score'].mean():.1f} / 25")
        print(f"  Sessions with controller CSV: {ok_df['has_controller'].sum()} / {len(ok_df)}")
        n_unreliable_path = (~ok_df['path_data_reliable'].astype(bool)).sum()
        if n_unreliable_path > 0:
            print(f"  ⚠ {n_unreliable_path} session(s) had no reliable path "
                  f"detection (neutral score given) — check these tracks "
                  f"have visible ground markings")

    print(f"\nNext step: open {args.output}, fill in the expert_rating_* "
          f"columns for each session, then use them to validate and "
          f"recalibrate the scoring system (see the script's module "
          f"docstring for the full workflow).")


if __name__ == "__main__":
    main()
