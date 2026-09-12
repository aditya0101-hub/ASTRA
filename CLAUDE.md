# CLAUDE.md — ASTRA (AI for Drone Simulation Training and Assessment)

This file provides instructions for Claude Code to build the ASTRA project from scratch. Follow this document as the authoritative specification for architecture, folder structure, and scoring formulae.

---

## 1. Project Overview

**ASTRA** is a dual-mode FPV drone pilot analysis and training system for the **Velocidrone** simulator. It serves two purposes:

1. **Practical use** — analyzing real simulator sessions across multiple pilots to produce objective, component-level skill scores.
2. **Hackathon submission** — a polished, demonstrable pipeline with clear outputs (annotated video, scores, charts).

### Core Success Criteria
- Skilled pilots must score **95+**
- Weaker pilots must score **below 65**
- Calibration must be done against **real footage**, never synthetic/theoretical assumptions
- The system must provide **actionable, component-level feedback**, not just an aggregate score

### Reference Pilots (for calibration)
- **Skilled**: Ashok, Sourav
- **Unskilled**: Amol, Pushpnarayan

---

## 2. Dual-Mode Architecture

### 2.1 Assessment Mode
Analyzes a completed simulator session (screen recording + controller CSV telemetry) and produces an objective score.

**Inputs:**
- Velocidrone screen recording (`.mp4`)
- Controller CSV telemetry log (RC input traces)

**Outputs:**
- Annotated video
- Per-component numerical scores
- Radar chart (per-axis: Throttle/Roll/Pitch/Yaw)
- `disagreements.csv` (scoring vs. expected calibration mismatches)
- Plotly charts (dashboard/charts.py): score gauge, radar of sub-scores, motion trace with lap bands and spike markers, bank angle, gate proximity, sharpness, throttle, stick rates, per-gate cleanliness bars, lap comparison

### 2.2 Training Mode
A live, adaptive, tkinter-based practice environment that identifies the pilot's weakest-scoring component (from Assessment Mode history) and generates targeted drills in real time.

---

## 3. Scoring System

**Formula: Total = Control (50) + Path (30) + Gate (20) = 100**

The scoring formulae below are adapted directly from Doroftei et al., *"Quantitative Assessment of Drone Pilot Performance"* (Preprints.org, 2024, ALPHONSE project) — do **not** substitute alternate formulae unless explicitly instructed. Each raw formula must be normalized into a bounded **[0, 1]** range before the point-weight is applied, since the source paper's raw equations are not natively bounded (except where noted).

### 3.1 Control Score (50 pts)

Based on the paper's **ψ₁** (control command smoothness), computed from the gradient of **20 telemetry signals**:

```
ψ1 = ω1 / Π(∇v_i)      for i = 1...4
```

**Required signals (v_i):**
- Roll, pitch, yaw angles
- Throttle level

`∇v_i` = gradient (rate of change) of signal i over the flight duration. `ω1` = weight constant.

**⚠️ Implementation requirement:** This formula divides by a *product* of 4 gradients. Any near-zero gradient sample (extremely common — e.g. a moment of near-zero roll-rate) will cause the denominator to approach zero, producing numerical instability or divide-by-zero errors. Add a small epsilon `ε` to each `∇v_i` term before the product:

```
ψ1 = ω1 / Π(∇v_i + ε)
```

Derive all 4 signals from the **controller CSV telemetry**, not from video — video-derived jerk/motion signals have been empirically shown (in prior ASTRA validation rounds) to introduce noise amplification and saturation, causing directionally wrong scores.

### 3.2 Path Score (30 pts)

Combines two formulae from the paper: the **video quality metric ϕ** (repurposed here as a path-quality metric) and the **collision penalty ψ₂**.

**3.2.1 — ϕ_p: Proximity/coverage component**
```
ϕ_p = λ / |x_i − x_t|
```
`x_i` = drone position at time i, `x_t` = reference/target path position, `λ` = normalization constant bounding 0 ≤ ϕ_p ≤ 1.

**3.2.2 — ϕ_d: Data innovation component**
```
ϕ_d = min_{j=1}^{i-1} |θ_i − θ_j|
```
`θ_j` = viewpoint/position history memory (normalized incident angles of prior positions relative to path). Measures how distinct the current position/viewpoint is from all previously visited ones.

**3.2.3 — ϕ_t: Trajectory smoothness component**
```
ϕ_t = (1/(i−1)) * Σ_{j=i−n}^{i−1} [ (1/(i−n)) * |ẋ_j − ẋ_i| ]
```
`ẋ_j` = velocity history memory over the n most recent samples, recency-weighted.

**3.2.4 — Combined path quality:**
```
ϕ = ‖(ϕ_p, ϕ_d, ϕ_t)‖   (Euclidean norm)
```

**3.2.5 — Collision penalty ψ₂:**
```
ψ2 = ω2 / (1 + κ)
```
`κ` = number of collisions with the environment during the flight (measured via existing path/gate geometry detection), `ω2` = weight constant.

**Path Score = normalize(ϕ, ψ2)** combined and scaled to the 30-point allocation.

Use the existing **fixed corridor width** (`PATHGEO_CORRIDOR_WIDTH_PX = 55.0`) as the normalization reference for any cross-track-style distance terms feeding into ϕ_p.

### 3.3 Gate Score (20 pts)

Based directly on the paper's **ψ₃** (target/camp detection accuracy), structurally identical to gate-passage scoring:

```
ψ3 = ω3 * (γ / δ_C)
```

- `γ` = boolean (1 if the pilot passed within the required proximity of the gate center, 0 otherwise)
- `δ_C` = measured distance error from the gate center at the moment of passage (initialize to a very high value if the gate was never passed)
- `ω3` = weight constant

For multi-gate tracks, compute per-gate and average:
```
ψ3_total = (1/N) * Σ_{k=1}^{N} ω3 * (γ_k / δ_C,k)
```

### 3.4 Aggregate Formula

```
Total = 50 * normalize(ψ1) + 30 * normalize(ϕ, ψ2) + 20 * normalize(ψ3_total)
```

Do **not** use the paper's own aggregate formula (`ψ = √(Σψⱼ)`) — it assumes all sub-scores are pre-bounded to [0,1], which only holds for ψ2 and ϕ, not the raw ψ1/ψ3 forms. Use the weighted linear combination above instead, matching ASTRA's existing 50/30/20 structure.

### 3.5 Calibration Principles (mandatory)

- **Median, not mean**, for severity/outlier-prone aggregations — a single outlier flight event should not skew a score.
- **Exclude `None`/unknown-OCR speed readings** from any progress/severity scoring.
- **Time-based cooldown**, not sample-count-based, for crash detection.
- **Empirically-driven weights**: component weights (`ω1`, `ω2`, `ω3`, and any internal sub-weighting) must be calibrated against real pilot footage (Ashok/Sourav vs. Amol/Pushpnarayan), not assigned theoretically. Re-validate after every change using `validate_and_recalibrate.py`.
- **Never accept synthetic test success as validation** — every scoring change must be verified against real footage before being considered complete.
- Normalize any unbounded distance/reference term (e.g. `λ` in ϕ_p, or an epsilon-guarded denominator in ψ1) against **empirically observed percentile ranges** from the calibration pilot set, not arbitrary constants, wherever feasible.

---

## 4. Project Folder Structure

Build the project using this structure (organized by pipeline stage, not file type):

```
ASTRA/
│
├── config/
│   └── settings.py                 # All thresholds, weights, constants — with rationale comments
│
├── data/
│   ├── raw/
│   │   ├── recordings/             # .mp4 screen recordings, per pilot/session
│   │   └── telemetry/              # Controller CSV logs, per pilot/session
│   ├── ground_truth/
│   │   └── pilot_calibration.csv   # Ashok/Sourav (skilled), Amol/Pushpnarayan (unskilled)
│   └── cache/                      # Intermediate extracted frames, OCR caches (gitignored)
│
├── ingest/
│   ├── video_loader.py             # Reads/frames the screen recording
│   └── telemetry_loader.py         # Parses controller CSV into structured data
│
├── detection/
│   ├── path_geometry.py            # Layer 1: Lab-colour contrast path detection
│   ├── gate_detection.py           # Gate-passage detection
│   └── crash_detection.py          # Time-based crash/cooldown detection
│
├── scoring/
│   ├── control_score.py            # ψ1 — control command smoothness (20-signal gradient product)
│   ├── path_score.py               # ϕ (ϕp, ϕd, ϕt) + ψ2 — path quality + collision penalty
│   ├── gate_score.py               # ψ3 — gate/target detection accuracy
│   └── aggregate_score.py          # Combines Control(50)+Path(30)+Gate(20) → final score
│
├── core/
│   ├── data_models.py              # Shared dataclasses/schemas (Session, PilotScore, etc.)
│   ├── video_features.py           # Low-level video feature extraction helpers
│   └── annotator.py                # Draws overlays/annotations on output video
│
├── validation/
│   ├── validate_and_recalibrate.py # Runs scoring against ground truth, flags disagreements
│   ├── export_path_diagnostics.py  # Path-detection diagnostic exports
│   └── batch_analyze_library.py    # Batch-runs the whole pilot library
│
├── training/
│   ├── live_trainer.py             # Main tkinter training loop
│   ├── drills.py                   # Drill generation targeting weak components
│   ├── crosshair.py                # Crosshair/target overlay
│   ├── motion.py                   # Drill motion pattern generation
│   └── live_scoring.py             # Real-time scoring feedback during training
│
├── dashboard/
│   ├── run_dashboard.py            # Streamlit entrypoint
│   └── charts.py                   # Radar charts, scatter plots, etc.
│
├── outputs/                        # Generated artifacts (gitignored except structure)
│   ├── annotated_videos/
│   ├── scores/                     # Per-session JSON/CSV score breakdowns
│   ├── disagreements/              # disagreements.csv per validation run
│   └── validation_report/
│       └── feature_plots/
│
├── scripts/
│   ├── batch_analyze_library.py
│   ├── SETUP_CONTROLLER.bat
│   ├── START_ASTRA.bat
│   └── START_RECORDING.bat
│
├── tests/                          # Mirrors package structure (test_control_score.py, etc.)
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── SCORING_METHODOLOGY.md      # Formula, weights, calibration rationale
│   └── CHANGELOG.md                # Fix history across validation rounds
│
├── requirements.txt
└── README.md
```

**Design rationale:**
- `ingest/ → detection/ → scoring/` mirrors the actual data pipeline order.
- `detection/` (finding the path/gate/crash) is separated from `scoring/` (judging quality relative to what was detected) — these are distinct concerns.
- `validation/` is isolated from `scoring/` since recalibration tooling operates *on* scoring outputs, not as part of the live pipeline.
- `training/` is fully separate from Assessment Mode — different runtime (tkinter live loop vs. batch video analysis).
- `outputs/` is centralized so generated artifacts never mix with source code or inputs.
- `data/ground_truth/` is explicit — the calibration reference set is a first-class artifact.

---

## 5. Technology Stack

- **Language**: Python 3.11
- **Environment**: `drone_env` virtual environment
- **Core libraries**: OpenCV, Streamlit, tkinter, pygame
- **Version control**: GitHub

---

## 6. Build Order (recommended sequence for Claude Code)

1. Scaffold the full folder structure above (empty `__init__.py` where needed).
2. `config/settings.py` — define all constants first, including `PATHGEO_CORRIDOR_WIDTH_PX = 55.0`, epsilon values, and placeholder weights (`ω1`, `ω2`, `ω3`) with comments marking them as **provisional until calibrated**.
3. `core/data_models.py` — define `Session`, `TelemetryFrame`, `PilotScore`, `ComponentScore` dataclasses.
4. `ingest/` — video and telemetry loaders.
5. `detection/` — path geometry (Layer 1), gate detection, crash detection.
6. `scoring/` — implement `control_score.py` (ψ1), `path_score.py` (ϕ + ψ2), `gate_score.py` (ψ3), then `aggregate_score.py` combining them per Section 3.4.
7. `core/annotator.py` + `core/video_features.py`.
8. `dashboard/` — Streamlit visualization.
9. `validation/` — `validate_and_recalibrate.py` against the ground-truth pilot set (Section 1, Reference Pilots) before considering scoring "done."
10. `training/` — Training Mode, built after Assessment Mode scoring is validated (Training Mode depends on knowing which component is weakest).
11. `tests/` — unit tests per scoring module, especially edge cases for the ψ1 epsilon-guarded division.
12. `docs/SCORING_METHODOLOGY.md` — document final calibrated weights and rationale once validation converges.

---

## 7. Non-Negotiable Principles

- Every scoring change must be validated against real pilot footage before being considered complete — synthetic test passes are not sufficient evidence.
- Derive smoothness/motion metrics from **controller CSV**, never from video pixel traces.
- Use **median** over mean for any severity/outlier-sensitive aggregation.
- Document architectural decisions and rationale as inline comments in `config/settings.py`.
- Weight assignments must reflect **measured reliability** across real pilots, not assumed theoretical importance.
