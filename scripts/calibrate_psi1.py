"""
scripts/calibrate_psi1.py
=========================
Derive PSI1_REFERENCE_ROUGHNESS (and sanity-check PSI1_SHARPNESS) from real
controller logs, instead of hand-tuning them one session at a time.

WHY THIS EXISTS
---------------
The ψ1 control score needs exactly one calibration constant per axis:
D_ref, the control-rate roughness at which that axis scores 0.5. The values
currently in config/settings.py are first-principles estimates, NOT
measurements — they are the single biggest source of uncertainty in the
control score, and they will be wrong for your controller, your rates and
your track until they are measured.

The previous scoring implementation accumulated roughly a dozen fitted
constants per axis, each adjusted against whichever log happened to be open
at the time, which is how thresholds end up disagreeing with each other.
Measuring all of them at once from a labelled set avoids that.

USAGE
-----
Skilled and unskilled logs, which is what you want:

    python scripts/calibrate_psi1.py \\
        --skilled   logs/ashok.csv logs/sourav.csv \\
        --unskilled logs/amol.csv  logs/pushpnarayan.csv

Unlabelled — reports the distribution only, no recommendation:

    python scripts/calibrate_psi1.py --logs logs/

WHAT IT PRINTS
--------------
1. Per-axis roughness for every log, so an outlier is visible rather than
   averaged away.
2. A recommended D_ref per axis, placed at the geometric midpoint between
   the skilled and unskilled groups — the roughness at which a pilot is
   genuinely borderline is the roughness that should score 0.5, which is
   what D_ref means.
3. The scores those recommendations would produce for every input log, so
   the calibration can be checked before it is committed.

Requires labelled groups for step 2 and 3; with --logs it stops after 1.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from psi1 import analyse_axis, bounded_score, combine_axes   # noqa: E402
from config.settings import (                                # noqa: E402
    CONTROLLER_SAMPLE_HZ, FLIGHT_ACTIVE_THROTTLE_THRESHOLD,
    PSI1_HISTORY_WINDOW, PSI1_RECENCY_EXPONENT,
    PSI1_SAVGOL_WINDOW, PSI1_SAVGOL_POLYORDER,
    PSI1_SHARPNESS, PSI1_REFERENCE_ROUGHNESS, PSI1_AXIS_WEIGHTS,
    PSI1_MIN_ACTIVE_SAMPLES,
    PSI1_QUALITY_DEAD_STD, PSI1_QUALITY_DEADBAND,
    PSI1_QUALITY_MIN_USED, PSI1_QUALITY_MIN_MINORITY,
)

AXES = ("throttle", "roll", "pitch", "yaw")


def load_log(path: Path) -> Dict[str, np.ndarray]:
    """
    Read a controller CSV and normalise it exactly as
    controller/features.py load_controller_csv() does.

    Deliberately reimplemented with the stdlib csv module rather than
    importing that function: this script must run without pandas, OpenCV or
    any of the assessment pipeline, so it can be pointed at a directory of
    logs on any machine. The normalisation MUST stay in step with
    load_controller_csv() — if that changes, change this too, or the
    constants derived here will not match the ones the scorer uses.
    """
    cols: Dict[str, List[float]] = {c: [] for c in
                                    ("timestamp_ms",) + AXES}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for c in cols:
                cols[c].append(float(row[c]))

    out = {c: np.asarray(v, dtype=float) for c, v in cols.items()}

    # Per-axis max_abs normalisation (Velocidrone rate-scales axes
    # differently before logging, so raw ranges are not comparable).
    for axis in ("roll", "pitch", "yaw"):
        max_abs = float(np.abs(out[axis]).max())
        out[axis] = (out[axis] / max_abs).clip(-1, 1) if max_abs > 1e-6 \
            else np.zeros_like(out[axis])

    thr     = out["throttle"]
    max_abs = float(np.abs(thr).max())
    if max_abs <= 1e-6:
        out["throttle"] = np.zeros_like(thr)
    else:
        thr_n = (thr / max_abs).clip(-1, 1)
        out["throttle"] = (((thr_n + 1.0) / 2.0).clip(0, 1)
                           if thr_n.min() < -0.1 else thr_n.clip(0, 1))
    return out


def measure(path: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Roughness per axis for one log, plus why any axis was rejected.

    NaN roughness means the axis could not be judged. That is a REFUSAL,
    not a zero: a dead or one-sided channel reads as perfectly smooth to
    psi1, so letting one through here would drag D_ref toward the value of
    a broken transmitter and quietly mis-score every session afterwards.
    """
    log    = load_log(path)
    t      = log["timestamp_ms"] / 1000.0
    active = np.abs(log["throttle"]) > FLIGHT_ACTIVE_THROTTLE_THRESHOLD

    result, rejected = {}, {}
    for axis in AXES:
        r = analyse_axis(
            log[axis], t, active,
            # Reference is irrelevant here — we want the raw roughness, not
            # the score it maps to. Any positive value gives the same D.
            reference_roughness = 1.0,
            history_window      = PSI1_HISTORY_WINDOW,
            recency_exponent    = PSI1_RECENCY_EXPONENT,
            sharpness           = PSI1_SHARPNESS,
            savgol_window       = PSI1_SAVGOL_WINDOW,
            savgol_polyorder    = PSI1_SAVGOL_POLYORDER,
            min_samples         = PSI1_MIN_ACTIVE_SAMPLES,
            nominal_dt          = 1.0 / float(CONTROLLER_SAMPLE_HZ),
            bipolar              = (axis != "throttle"),
            quality_dead_std     = PSI1_QUALITY_DEAD_STD,
            quality_deadband     = PSI1_QUALITY_DEADBAND,
            quality_min_used     = PSI1_QUALITY_MIN_USED,
            quality_min_minority = PSI1_QUALITY_MIN_MINORITY,
        )
        result[axis] = r["roughness"] if r["reliable"] else float("nan")
        if not r["reliable"]:
            rejected[axis] = r["unreliable_reason"]
    return result, rejected


def geometric_mean(values: List[float]) -> float:
    vals = [v for v in values if v > 0 and np.isfinite(v)]
    return float(np.exp(np.mean(np.log(vals)))) if vals else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skilled",   nargs="*", default=[], type=Path,
                    help="controller CSVs from pilots known to be good")
    ap.add_argument("--unskilled", nargs="*", default=[], type=Path,
                    help="controller CSVs from pilots known to be weak")
    ap.add_argument("--logs", type=Path,
                    help="directory of unlabelled CSVs — reports distribution only")
    args = ap.parse_args()

    groups: List[Tuple[str, List[Path]]] = []
    if args.logs:
        groups.append(("unlabelled", sorted(args.logs.glob("*.csv"))))
    if args.skilled:
        groups.append(("skilled", list(args.skilled)))
    if args.unskilled:
        groups.append(("unskilled", list(args.unskilled)))

    if not groups or not any(paths for _, paths in groups):
        ap.error("no logs given — pass --logs, or --skilled/--unskilled")

    # ── 1. Per-log measurements ──────────────────────────────────────────────
    measured: Dict[str, List[Dict[str, float]]] = {}
    print(f"\n{'ROUGHNESS PER LOG':─^76}")
    print(f"{'log':<34} " + "".join(f"{a:>10}" for a in AXES))
    for label, paths in groups:
        measured[label] = []
        print(f"\n[{label}]")
        for path in paths:
            try:
                r, rejected = measure(path)
            except Exception as exc:                    # noqa: BLE001
                print(f"  {path.name:<32} SKIPPED — {exc}")
                continue
            measured[label].append(r)
            print(f"  {path.name:<32} " +
                  "".join("       ---" if r[a] != r[a] else f"{r[a]:>10.3f}"
                          for a in AXES))
            for axis, why in rejected.items():
                print(f"      !! {axis} REJECTED — {why}")

    if not (measured.get("skilled") and measured.get("unskilled")):
        print("\nLabelled skilled AND unskilled logs are needed to recommend "
              "reference values.\nRe-run with --skilled and --unskilled.")
        return 0

    # ── 2. Recommended D_ref ─────────────────────────────────────────────────
    #
    # D_ref is defined as the roughness scoring 0.5 — i.e. the borderline
    # pilot. The geometric midpoint between the two groups is that point:
    # geometric because roughness is a positive scale quantity where a
    # doubling matters equally wherever you start, so the halfway point
    # between 0.4 and 3.2 is 1.13, not 1.8.
    print(f"\n{'RECOMMENDED PSI1_REFERENCE_ROUGHNESS':─^76}")
    print("Copy into config/settings.py, replacing the provisional values.\n")

    recommended: Dict[str, float] = {}
    print("PSI1_REFERENCE_ROUGHNESS = {")
    for axis in AXES:
        good = geometric_mean([m[axis] for m in measured["skilled"]])
        bad  = geometric_mean([m[axis] for m in measured["unskilled"]])
        if not (np.isfinite(good) and np.isfinite(bad)) or good <= 0 or bad <= 0:
            recommended[axis] = PSI1_REFERENCE_ROUGHNESS[axis]
            print(f'    "{axis}":{" " * (9 - len(axis))}'
                  f'{recommended[axis]:.2f},   # UNCHANGED — no usable readings')
            continue
        if bad <= good:
            recommended[axis] = PSI1_REFERENCE_ROUGHNESS[axis]
            print(f'    "{axis}":{" " * (9 - len(axis))}'
                  f'{recommended[axis]:.2f},   # UNCHANGED — skilled group is '
                  f'ROUGHER ({good:.2f}) than unskilled ({bad:.2f}) on this '
                  f'axis; the labels or this axis need investigating first')
            continue
        recommended[axis] = float(np.sqrt(good * bad))
        print(f'    "{axis}":{" " * (9 - len(axis))}'
              f'{recommended[axis]:.2f},   # skilled {good:.2f} → '
              f'unskilled {bad:.2f}  (separation ×{bad / good:.1f})')
    print("}")

    # A group separation under about ×2 means the two populations overlap and
    # no choice of D_ref will cleanly separate them — worth knowing before
    # trusting the numbers above.
    print("\nSeparation below ×2 on an axis means skilled and unskilled pilots "
          "\nlook alike there; raising PSI1_SHARPNESS will not fix genuinely "
          "\noverlapping data, it will only amplify the noise.")

    # ── 3. Resulting scores ──────────────────────────────────────────────────
    print(f"\n{'CONTROL SCORE UNDER THE RECOMMENDED VALUES':─^76}")
    print(f"(sharpness p = {PSI1_SHARPNESS}, weights {PSI1_AXIS_WEIGHTS})\n")
    for label in ("skilled", "unskilled"):
        print(f"[{label}]")
        for m in measured[label]:
            axis_scores = {
                a: bounded_score(m[a], recommended[a], PSI1_SHARPNESS)
                for a in AXES if np.isfinite(m[a])
            }
            base = combine_axes(axis_scores, PSI1_AXIS_WEIGHTS)
            print(f"  control {base * 50:5.1f} / 50   " +
                  "  ".join(f"{a[:3]} {axis_scores.get(a, float('nan')):.2f}"
                            for a in AXES))
    print("\nAdjust PSI1_SHARPNESS if the two groups are ordered correctly but "
          "\ntoo close together, then re-run.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
