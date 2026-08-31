"""
ml/feature_builder.py
=====================
Converts a list of fused FrameData objects into numpy feature matrices
suitable for training or inference with scikit-learn or PyTorch models.

Supports both:
  - Flat feature vectors (one row per frame) → GBT / RF / SVM
  - Sliding-window sequences (one tensor per window) → LSTM
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

from core.data_models import FrameData
from config.settings  import ML_ALL_FEATURES, ML_SEQUENCE_LENGTH


def frames_to_dataframe(frames: List[FrameData]) -> pd.DataFrame:
    """
    Convert a list of FrameData to a pandas DataFrame.
    Controller columns are NaN when not available.

    Returns
    -------
    pd.DataFrame with one row per frame and columns = ML_ALL_FEATURES
    """
    rows = []
    for f in frames:
        row = {
            # Video features
            "motion":           f.motion,
            "tilt":             f.tilt,
            "sharpness":        f.sharpness,
            "red_pixels":       f.red_pixels,
            "sky_ratio":        f.sky_ratio,
            # Controller features
            "throttle":         f.throttle,
            "roll":             f.roll,
            "pitch":            f.pitch,
            "yaw":              f.yaw,
            "total_deflection": f.total_deflection,
            "throttle_rate":    f.throttle_rate,
            "roll_rate":        f.roll_rate,
            "pitch_rate":       f.pitch_rate,
            "yaw_rate":         f.yaw_rate,
            "is_spike":         int(f.is_spike) if f.is_spike is not None else np.nan,
            "throttle_variance":f.throttle_variance,
            "multi_axis_count": f.multi_axis_count,
            "motion_per_stick": f.motion_per_stick,
            "unexplained_motion":f.unexplained_motion,
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=ML_ALL_FEATURES)


def build_flat_features(frames: List[FrameData],
                        fill_missing: bool = True) -> np.ndarray:
    """
    Build a flat 2-D feature matrix (n_frames × n_features).
    Missing controller values are filled with column medians when
    fill_missing=True, or left as NaN otherwise.

    Returns
    -------
    np.ndarray shape (n_frames, len(ML_ALL_FEATURES))
    """
    df = frames_to_dataframe(frames)

    if fill_missing:
        # Fill NaN controller columns with their median (or 0)
        for col in df.columns:
            if df[col].isna().any():
                median = df[col].median()
                df[col] = df[col].fillna(0.0 if np.isnan(median) else median)

    return df.values.astype(np.float32)


def build_sequences(frames: List[FrameData],
                    seq_len: int = ML_SEQUENCE_LENGTH,
                    stride:  int = 1) -> np.ndarray:
    """
    Build sliding-window sequences for LSTM training/inference.

    Parameters
    ----------
    frames  : list of FrameData (all from one session, in order)
    seq_len : number of consecutive frames per sequence
    stride  : step between sequence start positions

    Returns
    -------
    np.ndarray shape (n_sequences, seq_len, n_features)
    """
    flat = build_flat_features(frames)
    n    = len(flat)
    seqs = []
    for start in range(0, n - seq_len + 1, stride):
        seqs.append(flat[start:start + seq_len])
    if not seqs:
        # Session shorter than one window — pad with zeros
        pad  = np.zeros((seq_len - n, flat.shape[1]), dtype=np.float32)
        seqs.append(np.vstack([flat, pad]))
    return np.stack(seqs, axis=0)


def build_training_dataset(
    session_frames: List[List[FrameData]],
    session_labels: List[float],          # 0.0 → 1.0 skill level
    seq_len: int = ML_SEQUENCE_LENGTH,
    use_sequences: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build X, y arrays from multiple labelled sessions.

    Parameters
    ----------
    session_frames : one list of FrameData per session
    session_labels : one float label per session (0=beginner, 1=expert)
    seq_len        : window length for sequence mode
    use_sequences  : True → LSTM format, False → flat GBT format

    Returns
    -------
    (X, y) numpy arrays
    """
    X_all, y_all = [], []

    for frames, label in zip(session_frames, session_labels):
        if use_sequences:
            seqs = build_sequences(frames, seq_len)
            X_all.append(seqs)
            y_all.extend([label] * len(seqs))
        else:
            flat = build_flat_features(frames)
            X_all.append(flat)
            y_all.extend([label] * len(flat))

    X = np.vstack(X_all).astype(np.float32)
    y = np.array(y_all, dtype=np.float32)
    return X, y
