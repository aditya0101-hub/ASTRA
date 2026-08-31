"""
ml/trainer.py
=============
End-to-end training pipeline.

Workflow
--------
1. Point it at a folder of session pairs: (video.mp4, controller.csv)
   with a labels.csv mapping each session to a skill score.
2. Runs video + controller feature extraction on all sessions.
3. Builds the combined feature dataset.
4. Trains and saves the GBT (and optionally LSTM) model.

Usage
-----
    python -m ml.trainer --sessions data/training_sessions \
                         --labels   data/training_sessions/labels.csv \
                         --model    gbt
"""

import argparse
import os
import sys
import csv
import numpy as np
from pathlib import Path
from typing import List, Tuple

from core.video_features import extract_visual_features
from controller.features  import (load_controller_csv, engineer_features,
                                  sync_and_fuse, detect_sync_offset)
from ml.feature_builder   import build_flat_features, build_sequences
from ml.models            import train_gbt, train_lstm
from config.settings      import (SAMPLE_INTERVAL_NORMAL, ML_SEQUENCE_LENGTH,
                                   MODELS_DIR)


def load_labels(labels_csv: str) -> dict:
    """
    Load session labels from a CSV file.

    Expected format (no header required but accepted):
        session_name, skill_score
        session_01,   0.9
        session_02,   0.3
        ...

    Returns
    -------
    dict {session_name: float_score_0_to_1}
    """
    labels = {}
    with open(labels_csv, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            name  = row[0].strip()
            score = row[1].strip()
            if name.lower() in ("session_name", "name", "session"):
                continue   # skip header row
            try:
                labels[name] = float(score)
            except ValueError:
                pass
    return labels


def extract_session(video_path: str,
                    controller_csv: str = None,
                    sample_interval: int = SAMPLE_INTERVAL_NORMAL):
    """
    Extract features from one session (video + optional controller CSV).

    Returns
    -------
    (frames, fps, duration)
    """
    print(f"  Extracting: {os.path.basename(video_path)}")

    frames, fps, dur = extract_visual_features(
        video_path, sample_interval,
        progress_cb=None   # silent during batch training
    )

    if controller_csv and os.path.isfile(controller_csv):
        print(f"  Fusing controller: {os.path.basename(controller_csv)}")
        ctrl_df  = load_controller_csv(controller_csv)
        ctrl_df  = engineer_features(ctrl_df)
        offset   = detect_sync_offset(frames, ctrl_df, fps)
        print(f"  Auto-detected sync offset: {offset:.0f} ms")
        frames   = sync_and_fuse(frames, ctrl_df, offset, fps)

    return frames, fps, dur


def run_training(sessions_dir: str, labels_csv: str,
                 model_type: str = "gbt",
                 sample_interval: int = SAMPLE_INTERVAL_NORMAL) -> None:
    """
    Full training pipeline.

    Parameters
    ----------
    sessions_dir    : folder containing session sub-folders, each with
                      a video.mp4 and (optionally) controller.csv
    labels_csv      : CSV mapping session folder name → skill score 0-1
    model_type      : "gbt" or "lstm"
    sample_interval : video sampling rate
    """
    labels = load_labels(labels_csv)
    if not labels:
        print("ERROR: No labels loaded. Check labels.csv format.")
        sys.exit(1)
    print(f"Loaded {len(labels)} session labels.")

    all_frames: List = []
    all_labels: List[float] = []

    sessions_path = Path(sessions_dir)
    for session_name, skill_score in labels.items():
        session_dir = sessions_path / session_name

        # Find video file
        video_path = None
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            candidate = session_dir / f"video{ext}"
            if candidate.exists():
                video_path = str(candidate)
                break
        if video_path is None:
            print(f"  SKIP {session_name}: no video file found")
            continue

        # Optional controller CSV
        ctrl_csv = str(session_dir / "controller.csv")
        if not os.path.isfile(ctrl_csv):
            ctrl_csv = None

        try:
            frames, fps, dur = extract_session(video_path, ctrl_csv,
                                               sample_interval)
            all_frames.append(frames)
            all_labels.append(skill_score)
            print(f"  ✓ {session_name}: {len(frames)} frames, "
                  f"label={skill_score:.2f}")
        except Exception as e:
            print(f"  FAILED {session_name}: {e}")

    if not all_frames:
        print("No sessions processed. Exiting.")
        sys.exit(1)

    print(f"\nBuilding feature dataset from {len(all_frames)} sessions...")

    if model_type == "lstm":
        from ml.feature_builder import build_sequences, build_training_dataset
        X, y = build_training_dataset(all_frames, all_labels,
                                       seq_len=ML_SEQUENCE_LENGTH,
                                       use_sequences=True)
        print(f"Dataset shape: X={X.shape}  y={y.shape}")
        train_lstm(X, y, model_save_path=str(MODELS_DIR / "pilot_lstm.pt"))
    else:
        from ml.feature_builder import build_flat_features, build_training_dataset
        X, y = build_training_dataset(all_frames, all_labels,
                                       use_sequences=False)
        print(f"Dataset shape: X={X.shape}  y={y.shape}")
        train_gbt(X, y)

    print("\nTraining complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the drone pilot performance ML model"
    )
    parser.add_argument("--sessions",  required=True,
                        help="Path to training sessions directory")
    parser.add_argument("--labels",    required=True,
                        help="Path to labels CSV file")
    parser.add_argument("--model",     default="gbt",
                        choices=["gbt", "lstm"],
                        help="Model type: gbt (default) or lstm")
    parser.add_argument("--interval",  type=int,
                        default=SAMPLE_INTERVAL_NORMAL,
                        help="Frame sampling interval")
    args = parser.parse_args()
    run_training(args.sessions, args.labels, args.model, args.interval)
