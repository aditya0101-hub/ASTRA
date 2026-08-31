"""
run_dashboard.py
================
Main entry point — ASTRA: AI FOR DRONE SIMULATION TRAINING & ASSESSMENT.

Run
---
    streamlit run run_dashboard.py

Upload Zone (STATE A)
---------------------
A single card where the user drops BOTH files at once:
  • Screen recording  (.mp4 / .avi / .mov / .mkv / .wmv)
  • Controller CSV    (.csv)
The dashboard detects file type by extension and routes each file
correctly — no separate upload steps, no radio buttons.
"""

import os
import sys
import tempfile
import shutil
import json
from typing import Optional

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st

from core.video_features  import extract_visual_features
from core.gate_tracker    import GateTracker, score_gates
from core.scoring         import (compute_scores, compute_lap_scores,
                                   detect_mistakes, recommend_drills,
                                   build_timeline)
from core.annotator       import annotate_video
from controller.features  import (load_controller_csv, engineer_features,
                                   sync_and_fuse, detect_sync_offset,
                                   generate_precise_feedback,
                                   build_timestamped_mistakes,
                                   generate_gate_contextual_feedback,
                                   analyse_lap_trends)
from dashboard.charts     import (chart_motion, chart_tilt,
                                   chart_gates, chart_sharpness,
                                   chart_throttle, chart_stick_rates,
                                   chart_radar, chart_score_gauge)
from dashboard.training_ui import render_training_mode
from config.settings      import (SAMPLE_INTERVAL_FAST, SAMPLE_INTERVAL_NORMAL,
                                   SAMPLE_INTERVAL_DETAILED, DASHBOARD_TITLE)

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title=DASHBOARD_TITLE,
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
_css_path = os.path.join(PROJECT_ROOT, "dashboard", "styles.css")
if os.path.exists(_css_path):
    with open(_css_path, encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def grade_color(grade: str) -> str:
    return {"A": "#00c853", "B": "#ffd740", "C": "#ff6d00"}.get(grade, "#ff6d00")


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
CTRL_EXTS  = {".csv"}


def _classify_uploaded_files(files: list):
    """
    Given a list of UploadedFile objects, return (video_file, csv_file).
    Detection is purely by file extension.
    """
    video = None
    ctrl  = None
    for f in files:
        ext = os.path.splitext(f.name)[1].lower()
        if ext in VIDEO_EXTS:
            video = f
        elif ext in CTRL_EXTS:
            ctrl = f
    return video, ctrl


def _save_upload_to_tmp(uploaded_file) -> str:
    """Write an UploadedFile to a temp file and return its path."""
    ext = os.path.splitext(uploaded_file.name)[1]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(uploaded_file.read())
    tmp.flush()
    tmp.close()
    return tmp.name


def _try_load_sync_meta(session_folder: str) -> Optional[float]:
    """
    If the session folder contains a session_meta.json written by
    scripts/launcher.py, read the sync_offset_ms from it.
    Returns offset in ms or None.
    """
    meta_path = os.path.join(session_folder, "session_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            return float(meta.get("sync_offset_ms", 0))
        except Exception:
            pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_analysis(video_path: str,
                 ctrl_path: Optional[str],
                 sample_interval: int,
                 known_offset_ms: Optional[float] = None) -> dict:
    """
    Full pipeline: video features → controller fusion → scoring → drills.

    Parameters
    ----------
    video_path       : path to screen recording
    ctrl_path        : path to controller CSV (None = video-only mode)
    sample_interval  : frame sampling interval
    known_offset_ms  : pre-known sync offset from session_meta.json;
                       None = auto-detect via cross-correlation
    """
    prog  = st.progress(0.0)
    label = st.empty()

    def _set(p: float, msg: str) -> None:
        """Update progress bar (0-1) and status label."""
        prog.progress(min(max(p, 0.0), 1.0))
        label.markdown(
            f'<p style="color:#3a6a3a;font-size:0.85rem">{msg}</p>',
            unsafe_allow_html=True,
        )

    def _video_cb(fraction: float, status: str) -> None:
        """Map video extraction progress into the 0-60% band."""
        _set(fraction * 0.60, f"[1/8] Extracting frames — {status}")

    # ── 1. Visual features  (0 → 60%) ────────────────────────────────────────
    _set(0.0, "[1/8] Extracting visual features from video…")
    frames, fps, duration = extract_visual_features(
        video_path, sample_interval, progress_cb=_video_cb)
    _set(0.60, "[1/8] Frame extraction complete.")

    # ── 2. Controller fusion  (60 → 68%) ─────────────────────────────────────
    ctrl_precise_feedback = []
    ctrl_df = None
    if ctrl_path:
        _set(0.60, "[2/8] Loading controller CSV…")
        ctrl_df = load_controller_csv(ctrl_path)
        _set(0.62, "[2/8] Engineering controller features…")
        ctrl_df = engineer_features(ctrl_df)

        if known_offset_ms is not None:
            offset_ms = known_offset_ms
            _set(0.64, f"[2/8] Sync offset from launcher: {offset_ms:.0f} ms (exact)")
        else:
            _set(0.64, "[2/8] Auto-detecting sync offset via cross-correlation…")
            offset_ms = detect_sync_offset(frames, ctrl_df, fps)
            _set(0.65, f"[2/8] Sync offset detected: {offset_ms:.0f} ms")

        _set(0.66, "[2/8] Fusing controller data into frame records…")
        frames = sync_and_fuse(frames, ctrl_df, offset_ms, fps)
        _set(0.68, "[2/8] Generating per-axis feedback…")
        ctrl_precise_feedback = generate_precise_feedback(ctrl_df, fps)

    # ── 3. Gate tracking  (68 → 74%) ─────────────────────────────────────────
    _set(0.68, "[3/8] Detecting gate passes…")
    tracker = GateTracker()
    for fd in frames:
        tracker.update(fd)
    gate_events = tracker.gate_events
    gate_scores = score_gates(gate_events)
    _set(0.74, f"[3/8] {len(gate_events)} gate passes detected.")

    # ── 4. Scoring  (74 → 82%) ───────────────────────────────────────────────
    _set(0.74, "[4/8] Computing scores and technique analysis…")
    stats = compute_scores(frames, fps, duration,
                            gate_events=gate_events,
                            controller_df=ctrl_df if ctrl_path else None)
    _set(0.78, "[4/8] Detecting mistakes and generating feedback…")
    stats = detect_mistakes(frames, stats)
    if ctrl_precise_feedback:
        stats.feedback.extend(ctrl_precise_feedback)
    _set(0.82, "[4/8] Scoring complete.")

    # ── 5. Lap breakdown  (82 → 88%) ─────────────────────────────────────────
    _set(0.82, "[5/8] Computing per-lap scores…")
    lap_scores = compute_lap_scores(frames, fps,
                                     gate_events=gate_events,
                                     controller_df=ctrl_df if ctrl_path else None)
    _set(0.88, f"[5/8] {len(lap_scores)} lap(s) scored.")

    # ── 6. Lap trend analysis  (88 → 92%) ────────────────────────────────────
    _set(0.88, "[6/8] Analysing lap trends…")
    trend_data = analyse_lap_trends(lap_scores, frames)
    stats.lap_trend       = trend_data.get("trend", "insufficient_data")
    stats.lap_trend_cause = trend_data.get("cause", "")
    stats.lap_trend_rec   = trend_data.get("recommendation", "")
    _set(0.92, f"[6/8] Trend: {stats.lap_trend}.")

    # ── 7. Gate-contextual feedback  (92 → 96%) ──────────────────────────────
    _set(0.92, "[7/8] Building gate-contextual feedback…")
    if gate_scores and stats.timestamped_mistakes:
        stats.gate_feedback = generate_gate_contextual_feedback(
            gate_scores, stats.timestamped_mistakes)
    _set(0.96, "[7/8] Gate feedback ready.")

    # ── 8. Timeline + drills  (96 → 100%) ────────────────────────────────────
    _set(0.96, "[8/8] Building event timeline and drill recommendations…")
    events = build_timeline(frames)
    drills = recommend_drills(stats, gate_scores)
    _set(1.00, "[8/8] Analysis complete!")
    label.empty()

    return {
        "stats": stats, "frames": frames, "events": events,
        "lap_scores": lap_scores, "gate_scores": gate_scores,
        "gate_events": gate_events, "drills": drills, "fps": fps,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD RENDER
# ══════════════════════════════════════════════════════════════════════════════

def generate_print_report(stats, lap_scores: dict,
                            video_name: str, drills: list) -> str:
    """
    Generate a clean, self-contained HTML page suitable for printing
    or saving as a PDF via the browser's Print → Save as PDF function.
    Returns the full HTML string.
    """
    from datetime import datetime
    import re

    def strip_html(text: str) -> str:
        """Remove HTML tags for plain-text sections."""
        return re.sub(r'<[^>]+>', '', text)

    now       = datetime.now().strftime("%d %b %Y  %H:%M")
    grade_col = {"A": "#1b5e20", "B": "#e65100", "C": "#b71c1c"}.get(
        stats.grade, "#333")
    ctrl_src  = getattr(stats, "control_source", "video")
    ctrl_icon = "Controller CSV" if ctrl_src == "controller" else "Video only"
    crashes   = getattr(stats, "crash_count",        0)
    missed    = getattr(stats, "gates_missed_total",  0)
    cpen      = min(crashes * 5, 25)

    # ── Score table rows ───────────────────────────────────────────────────────
    def score_row(label, val, mx, color):
        pct = min(val / mx * 100, 100)
        return (f"<tr>"
                f"<td style='padding:6px 10px;color:#333'>{label}</td>"
                f"<td style='padding:6px 10px'>"
                f"<div style='background:#e8f5e9;border-radius:4px;height:12px;width:180px;display:inline-block'>"
                f"<div style='background:{color};width:{pct:.0f}%;height:100%;border-radius:4px'></div>"
                f"</div></td>"
                f"<td style='padding:6px 10px;font-weight:700;color:{color}'>"
                f"{val:.1f} / {mx}</td>"
                f"</tr>")

    # ── Technique tiles ────────────────────────────────────────────────────────
    def tech_tile(label, val, emoji):
        if val is None:
            return ""
        pct     = int(val * 100)
        col     = "#00c853" if pct >= 70 else "#ffd740" if pct >= 45 else "#ff6d00"
        return (f"<div style='display:inline-block;width:130px;margin:6px;"
                f"border:1px solid #a5d6a7;border-radius:8px;padding:10px;"
                f"text-align:center;background:#f9fbe7'>"
                f"<div style='font-size:1.3rem'>{emoji}</div>"
                f"<div style='font-size:1.5rem;font-weight:700;color:{col}'>"
                f"{pct}%</div>"
                f"<div style='font-size:0.7rem;color:#555;text-transform:uppercase;"
                f"letter-spacing:1px'>{label}</div></div>")

    tech_block = ""
    if getattr(stats, "throttle_management", None) is not None:
        tech_block = (
            tech_tile("Throttle", stats.throttle_management, "") +
            tech_tile("Roll",     stats.roll_technique,      "") +
            tech_tile("Pitch",    stats.pitch_control,       "") +
            tech_tile("Yaw",      stats.yaw_discipline,      "")
        )

    # ── Mistakes list ──────────────────────────────────────────────────────────
    mistakes_html = ""
    for m in stats.mistakes:
        clean = strip_html(m)
        mistakes_html += (f"<li style='margin:6px 0;padding:6px 10px;"
                          f"background:#fff3e0;border-left:3px solid #ff6d00;"
                          f"border-radius:0 4px 4px 0'>{clean}</li>")
    if not mistakes_html:
        mistakes_html = ("<li style='color:#2e7d32;font-weight:700'>"
                         "No significant issues detected — excellent session.</li>")

    # ── Feedback list ──────────────────────────────────────────────────────────
    feedback_html = ""
    for fb in stats.feedback:
        clean = strip_html(fb)
        feedback_html += (f"<li style='margin:8px 0;padding:8px 10px;"
                          f"background:#e8f5e9;border-left:3px solid #43a047;"
                          f"border-radius:0 4px 4px 0'>{clean}</li>")

    # ── Drills ─────────────────────────────────────────────────────────────────
    drills_html = ""
    for pri, drill in drills[:4]:
        pri_col = "#c62828" if "HIGH" in pri else "#e65100"
        steps   = "".join(f"<li>{s}</li>" for s in drill.get("steps", []))
        drills_html += (
            f"<div style='margin:10px 0;padding:10px 14px;"
            f"border:1px solid #a5d6a7;border-radius:6px;background:#f9fbe7'>"
            f"<div style='font-weight:700;color:#1b5e20'>{drill['name']}"
            f"<span style='float:right;font-size:0.75rem;color:{pri_col};'>"
            f"{pri}</span></div>"
            f"<div style='font-size:0.82rem;color:#555;margin:3px 0'>"
            f"Goal: {drill.get('goal','')}  |  Duration: {drill.get('duration','')}"
            f"</div>"
            f"<ol style='margin:6px 0 0 0;padding-left:1.2rem;"
            f"font-size:0.82rem'>{steps}</ol></div>"
        )
    if not drills_html:
        drills_html = "<p style='color:#555'>No specific drills recommended — maintain current practice.</p>"

    # ── Per-lap table ──────────────────────────────────────────────────────────
    lap_rows_html = ""
    for ln, ls in sorted(lap_scores.items()):
        gc  = {"A":"#1b5e20","B":"#e65100","C":"#b71c1c"}.get(ls.grade,"#333")
        lap_rows_html += (
            f"<tr>"
            f"<td style='padding:5px 10px'>Lap {ln}</td>"
            f"<td style='padding:5px 10px;text-align:center;font-weight:700;"
            f"color:{gc}'>{ls.final_score:.0f}</td>"
            f"<td style='padding:5px 10px;text-align:center;color:{gc}'>"
            f"Grade {ls.grade}</td>"
            f"<td style='padding:5px 10px;text-align:center'>"
            f"{ls.control_score:.1f}/50</td>"
            f"<td style='padding:5px 10px;text-align:center'>"
            f"{ls.gate_score:.1f}/25</td>"
            f"<td style='padding:5px 10px;text-align:center'>"
            f"{getattr(ls, 'path_accuracy_score', 0.0):.1f}/25</td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Pilot Report — {video_name}</title>
  <style>
    body   {{ font-family: Arial, sans-serif; margin: 0; padding: 24px;
              color: #222; background: #fff; font-size: 13px; }}
    h1     {{ font-size: 1.4rem; color: #1b5e20; margin: 0 0 4px 0; }}
    h2     {{ font-size: 1.0rem; color: #2e7d32; border-bottom: 1px solid #a5d6a7;
              padding-bottom: 4px; margin: 18px 0 8px 0; }}
    table  {{ border-collapse: collapse; width: 100%; }}
    @media print {{
      .no-print {{ display: none; }}
      body {{ margin: 0; padding: 12px; }}
    }}
  </style>
</head>
<body>
  <!-- Print button (hidden when printing) -->
  <div class="no-print" style="text-align:right;margin-bottom:16px">
    <button onclick="window.print()"
            style="background:#2e7d32;color:#fff;border:none;padding:10px 24px;
                   border-radius:6px;font-size:1rem;cursor:pointer">
      Print / Save as PDF
    </button>
  </div>

  <!-- Header -->
  <h1>Drone Pilot Performance Report</h1>
  <p style="color:#555;margin:2px 0 16px 0">
    File: <b>{video_name}</b> &nbsp;|&nbsp;
    Generated: {now} &nbsp;|&nbsp;
    Control source: {ctrl_icon}
  </p>

  <!-- Score summary -->
  <div style="display:flex;gap:24px;align-items:flex-start;
              flex-wrap:wrap;margin-bottom:20px">
    <div style="border:2px solid #a5d6a7;border-radius:10px;padding:16px 24px;
                text-align:center;min-width:140px">
      <div style="font-size:0.75rem;color:#555;text-transform:uppercase;
                  letter-spacing:2px">Overall Score</div>
      <div style="font-size:3rem;font-weight:900;color:{grade_col};line-height:1.1">
        {stats.final_score:.0f}</div>
      <div style="font-size:1.1rem;font-weight:700;color:{grade_col}">
        Grade {stats.grade}</div>
    </div>
    <div style="flex:1;min-width:260px">
      <table>
        {score_row("Control", stats.control_score, 50, "#FFFFFF")}
        {score_row("Gate Score", stats.gate_score, 25, "#FFFFFF")}
        {score_row("Path Accuracy", getattr(stats, "path_accuracy_score", 0.0), 25, "#FFFFFF")}
        <tr>
          <td style="padding:6px 10px;color:#c62828">
            Crash Penalty</td>
          <td colspan="2" style="padding:6px 10px;font-weight:700;color:#c62828">
            −{cpen} pts &nbsp;({crashes} crash{'es' if crashes!=1 else ''}
            × 5)</td>
        </tr>
      </table>
    </div>
    <div style="min-width:200px">
      <table>
        <tr><td style="color:#555;padding:3px 10px">Duration</td>
            <td style="font-weight:700;padding:3px 10px">
            {stats.duration_seconds:.0f} s</td></tr>
        <tr><td style="color:#555;padding:3px 10px">Crashes</td>
            <td style="font-weight:700;color:#c62828;padding:3px 10px">
            {crashes}</td></tr>
        <tr><td style="color:#555;padding:3px 10px">Gates missed</td>
            <td style="font-weight:700;padding:3px 10px;
            color:{'#c62828' if missed>0 else '#2e7d32'}">{missed}</td></tr>
        <tr><td style="color:#555;padding:3px 10px">Avg motion</td>
            <td style="font-weight:700;padding:3px 10px">
            {stats.avg_motion:.1f}</td></tr>
      </table>
    </div>
  </div>

  <!-- Technique scores -->
  {f'<h2>Technique Scores (Per Axis)</h2><div>{tech_block}</div>'
    if tech_block else ''}

  <!-- Lap breakdown -->
  {f'''<h2>Lap Breakdown</h2>
  <table>
    <tr style="background:#2e7d32;color:#fff">
      <th style="padding:6px 10px;text-align:left">Lap</th>
      <th style="padding:6px 10px">Score</th>
      <th style="padding:6px 10px">Grade</th>
      <th style="padding:6px 10px">Control</th>
      <th style="padding:6px 10px">Gate</th>
      <th style="padding:6px 10px">Path</th>
    </tr>
    {lap_rows_html}
  </table>''' if lap_rows_html else ''}

  <!-- What went wrong -->
  <h2>Issues Detected</h2>
  <ul style="margin:0;padding-left:0;list-style:none">{mistakes_html}</ul>

  <!-- Coaching feedback -->
  <h2>Coaching Feedback</h2>
  <ul style="margin:0;padding-left:0;list-style:none">{feedback_html}</ul>

  <!-- Recommended drills -->
  <h2>Recommended Training Drills</h2>
  {drills_html}

  <p style="margin-top:24px;font-size:0.75rem;color:#999;border-top:1px solid #eee;
             padding-top:8px">
    Pilot Performance — Automated report
  </p>
</body>
</html>"""
    return html


def _build_report_html(stats, drills: list,
                        pilot_name: str = "Pilot",
                        session_name: str = "Session") -> str:
    """
    Build a self-contained HTML performance report.
    No external libraries needed — pure Python string formatting.

    The user downloads the .html file, opens it in any browser,
    and presses Ctrl+P → Save as PDF to get a print-quality PDF.
    """
    import re
    from datetime import datetime

    def strip(html: str) -> str:
        """Strip HTML tags for plain-text contexts."""
        return re.sub(r"<[^>]+>", "", html or "").strip()

    # ── Colours ────────────────────────────────────────────────────────────
    grade_colors = {"A": "#2e7d32", "B": "#e65100", "C": "#c62828"}
    grade_bg     = {"A": "#e8f5e9", "B": "#fff3e0", "C": "#ffebee"}
    g_col = grade_colors.get(stats.grade, "#333")
    g_bg  = grade_bg.get(stats.grade,  "#f5f5f5")

    def score_color(v):
        if v is None: return "#757575"
        if v >= 0.70: return "#2e7d32"
        if v >= 0.45: return "#e65100"
        return "#c62828"

    def pct(v):
        return f"{int(v*100)}%" if v is not None else "N/A"

    # ── Technique rows ─────────────────────────────────────────────────────
    axes = [
        ("Throttle", getattr(stats,"throttle_management",None),
         "Rolling std of throttle — steady cruise = high score"),
        ("Roll",     getattr(stats,"roll_technique",None),
         "Extreme roll rate — staying below 70% deflection"),
        ("Pitch",    getattr(stats,"pitch_control",None),
         "Abrupt pitch changes — smooth transitions = high score"),
        ("Yaw",      getattr(stats,"yaw_discipline",None),
         "Large yaw inputs (>60%) — less = higher score"),
    ]
    tech_rows = ""
    for name, val, desc in axes:
        if val is None:
            continue
        col = score_color(val)
        bar = int(val * 100)
        tech_rows += f"""
        <tr>
          <td style="padding:7px 10px;font-weight:600">{name}</td>
          <td style="padding:7px 10px;text-align:center;
                     font-weight:700;color:{col}">{pct(val)}</td>
          <td style="padding:7px 20px">
            <div style="background:#e0e0e0;border-radius:4px;height:10px;width:100%">
              <div style="background:{col};width:{bar}%;height:10px;
                          border-radius:4px"></div>
            </div>
          </td>
          <td style="padding:7px 10px;color:#555;font-size:12px">{desc}</td>
        </tr>"""

    # ── Score breakdown ────────────────────────────────────────────────────
    crash_pen = min(getattr(stats,"crash_count",0)*5, 25)
    ctrl_src  = "controller CSV" if getattr(stats,"control_source","")=="controller"                 else "video (no CSV)"

    # ── Mistakes list ──────────────────────────────────────────────────────
    mistakes_html = ""
    for m in (stats.mistakes or []):
        mistakes_html += (f"<li style='margin:6px 0;padding:4px 0;"
                          f"border-bottom:1px solid #ffcdd2'>{strip(m)}</li>")
    if not mistakes_html:
        mistakes_html = "<li style='color:#2e7d32'>No major issues detected.</li>"

    # ── Feedback items ─────────────────────────────────────────────────────
    feedback_html = ""
    for fb in (stats.feedback or []):
        text = strip(fb)
        if not text:
            continue
        # Bold the first line (title)
        parts = text.split("  ", 1)
        title = f"<b>{parts[0]}</b>"
        rest  = f"<br>{parts[1]}" if len(parts) > 1 else ""
        feedback_html += f"""
        <div style="background:#f1f8e9;border-left:4px solid #558b2f;
                    border-radius:0 6px 6px 0;padding:10px 14px;
                    margin:8px 0;font-size:13px;line-height:1.6">
          {title}{rest}
        </div>"""

    # ── Timestamped mistakes table ─────────────────────────────────────────
    tms = getattr(stats, "timestamped_mistakes", [])[:25]
    tm_rows = ""
    sev_colors = {"CRITICAL":"#c62828","SEVERE":"#d84315",
                  "MODERATE":"#e65100","WARNING":"#1565c0"}
    for ev in tms:
        sc = sev_colors.get(ev.get("severity",""), "#555")
        tm_rows += f"""
        <tr>
          <td style="padding:5px 8px;font-family:monospace;font-weight:600">
            {ev.get("time_str","")}</td>
          <td style="padding:5px 8px;text-align:center">{ev.get("lap","")}</td>
          <td style="padding:5px 8px">{ev.get("type","").replace("_"," ")}</td>
          <td style="padding:5px 8px;font-weight:700;color:{sc}">
            {ev.get("severity","")}</td>
          <td style="padding:5px 8px;color:#555;font-size:11px">
            {ev.get("detail","")}</td>
          <td style="padding:5px 8px;color:#2e7d32;font-size:11px">
            {ev.get("tip","")}</td>
        </tr>"""

    # ── Drill rows ─────────────────────────────────────────────────────────
    drill_html = ""
    for priority, drill in (drills or []):
        pri_color = ("#c62828" if "HIGH"   in priority else
                     "#e65100" if "MEDIUM" in priority else "#2e7d32")
        steps = "".join(
            f"<li style='margin:4px 0;font-size:12px'>{s}</li>"
            for s in drill.get("steps", []))
        drill_html += f"""
        <div style="border:1px solid #c8e6c9;border-radius:8px;
                    padding:12px 16px;margin:8px 0">
          <div style="display:flex;justify-content:space-between;
                      align-items:center;margin-bottom:6px">
            <b style="font-size:14px">{drill.get("name","")}</b>
            <span style="background:{pri_color};color:#fff;
                         padding:2px 8px;border-radius:4px;font-size:11px">
              {priority}</span>
          </div>
          <div style="color:#555;font-size:12px;margin-bottom:4px">
            🎯 {drill.get("goal","")} &nbsp;|&nbsp;
            ⏱ {drill.get("duration","")}</div>
          <ol style="margin:4px 0 0 0;padding-left:18px">{steps}</ol>
        </div>"""
    if not drill_html:
        drill_html = "<p style='color:#2e7d32'>No drills recommended — excellent session!</p>"

    now = datetime.now().strftime("%Y-%m-%d  %H:%M")

    # ── Pre-compute conditional blocks to avoid backslash-in-f-string ─────
    # Python < 3.12 forbids backslashes inside f-string expressions.
    # Build these strings before the f-string so no backslash escapes needed.
    if tech_rows:
        _tech_section = (
            "<h2>Technique Scores (Per Axis)</h2>"
            "<table><tr><th>Axis</th><th>Score</th>"
            "<th style='min-width:120px'>Bar</th>"
            "<th>What it measures</th></tr>"
            + tech_rows + "</table>"
        )
    else:
        _tech_section = ""

    _feedback_section = (feedback_html if feedback_html
                         else "<p style='color:#2e7d32'>No specific feedback.</p>")

    if tm_rows:
        _tm_section = (
            "<h2>Timestamped Mistake Log</h2>"
            "<table><tr><th>Time</th><th>Lap</th><th>Type</th>"
            "<th>Severity</th><th>Detail</th><th>Coaching Tip</th></tr>"
            + tm_rows + "</table>"
        )
    else:
        _tm_section = ""

    # ── Assemble full HTML ─────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Pilot Report — {pilot_name}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 13px; color: #212121;
      background: #fff; padding: 24px;
    }}
    h1 {{ font-size: 22px; color: #1b5e20; text-align: center; margin-bottom: 4px; }}
    h2 {{ font-size: 15px; color: #1b5e20; margin: 20px 0 8px 0;
          border-bottom: 2px solid #c8e6c9; padding-bottom: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 6px 0; }}
    th {{ background: #2e7d32; color: #fff; padding: 7px 10px;
          font-size: 12px; text-align: left; }}
    td {{ border-bottom: 1px solid #e8f5e9; vertical-align: middle; }}
    tr:nth-child(even) td {{ background: #f9fbe7; }}
    .score-box {{
      text-align: center; background: {g_bg};
      border: 2px solid {g_col}; border-radius: 12px;
      padding: 16px; margin: 16px 0;
      display: inline-block; min-width: 200px;
    }}
    .score-num  {{ font-size: 56px; font-weight: 900; color: {g_col}; line-height:1; }}
    .score-grade{{ font-size: 22px; font-weight: 700; color: {g_col}; }}
    .center     {{ text-align: center; }}
    .subtitle   {{ color: #555; text-align: center; margin: 6px 0 16px; font-size:13px; }}
    ul {{ list-style: disc; padding-left: 18px; }}
    @media print {{
      body {{ padding: 10px; font-size: 12px; }}
      h2   {{ font-size: 13px; }}
      .score-num {{ font-size: 44px; }}
      .no-print  {{ display: none; }}
    }}
  </style>
</head>
<body>

<h1>Drone Pilot Performance Report</h1>
<p class="subtitle">
  Pilot: <b>{pilot_name}</b> &nbsp;|&nbsp;
  Session: <b>{session_name}</b> &nbsp;|&nbsp;
  Duration: <b>{stats.duration_seconds:.0f}s</b> &nbsp;|&nbsp;
  Generated: {now}
</p>

<div class="center">
  <div class="score-box">
    <div class="score-num">{stats.final_score:.1f}</div>
    <div class="score-grade">GRADE &nbsp;{stats.grade}</div>
    <div style="font-size:12px;color:#555;margin-top:4px">out of 100</div>
  </div>
</div>

<h2>Score Breakdown</h2>
<table>
  <tr>
    <th>Component</th><th>Score</th><th>Maximum</th><th>Notes</th>
  </tr>
  <tr>
    <td style="padding:7px 10px">Control</td>
    <td style="padding:7px 10px;font-weight:700">{stats.control_score:.1f}</td>
    <td style="padding:7px 10px">50</td>
    <td style="padding:7px 10px;color:#555">Source: {ctrl_src}</td>
  </tr>
  <tr>
    <td style="padding:7px 10px">Gate Score</td>
    <td style="padding:7px 10px;font-weight:700">{stats.gate_score:.1f}</td>
    <td style="padding:7px 10px">25</td>
    <td style="padding:7px 10px;color:#555">
      {getattr(stats,"gates_missed_total",0)} gate(s) missed
      &times; &minus;5 pts each</td>
  </tr>
  <tr>
    <td style="padding:7px 10px">Path Accuracy</td>
    <td style="padding:7px 10px;font-weight:700">
      {getattr(stats,"path_accuracy_score",0.0):.1f}</td>
    <td style="padding:7px 10px">25</td>
    <td style="padding:7px 10px;color:#555">
      {"Deviation index " + f"{getattr(stats,'rms_path_deviation',0.0):.2f}"
       if getattr(stats,"path_data_reliable",False)
       else "path not reliably visible — neutral score"}</td>
  </tr>
  <tr style="background:#ffebee">
    <td style="padding:7px 10px">Crash Penalty</td>
    <td style="padding:7px 10px;font-weight:700;color:#c62828">
      &minus;{crash_pen:.0f}</td>
    <td style="padding:7px 10px">&minus;25 max</td>
    <td style="padding:7px 10px;color:#555">
      {getattr(stats,"crash_count",0)} crash(es) &times; &minus;5 pts each</td>
  </tr>
  <tr style="background:#e8f5e9;font-weight:700">
    <td style="padding:8px 10px">FINAL SCORE</td>
    <td style="padding:8px 10px;font-size:15px;color:{g_col}">
      {stats.final_score:.1f}</td>
    <td style="padding:8px 10px">100</td>
    <td style="padding:8px 10px">Grade {stats.grade}</td>
  </tr>
</table>

<h2>Session Metrics</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td style="padding:6px 10px">Duration</td>
      <td style="padding:6px 10px">{stats.duration_seconds:.0f} s</td></tr>
  <tr><td style="padding:6px 10px">Crashes</td>
      <td style="padding:6px 10px;font-weight:700;
          color:{'#c62828' if getattr(stats,'crash_count',0)>0 else '#2e7d32'}">
          {getattr(stats,"crash_count",0)}</td></tr>
  <tr><td style="padding:6px 10px">Gates missed</td>
      <td style="padding:6px 10px">{getattr(stats,"gates_missed_total",0)}</td></tr>
  <tr><td style="padding:6px 10px">Gate events detected</td>
      <td style="padding:6px 10px">{stats.gate_proximity_events}</td></tr>
  <tr><td style="padding:6px 10px">Extreme banks</td>
      <td style="padding:6px 10px">{stats.extreme_tilt_count}</td></tr>
</table>

{_tech_section}

<h2>Issues Found</h2>
<ul style="margin:6px 0;line-height:1.8">{mistakes_html}</ul>

<h2>Coaching Feedback</h2>
{_feedback_section}

{_tm_section}

<h2>Recommended Drills</h2>
{drill_html}

<div class="no-print" style="margin-top:32px;padding:16px;background:#e8f5e9;
     border-radius:8px;text-align:center;font-size:13px;color:#1b5e20">
  <b>To save as PDF:</b> press <b>Ctrl + P</b> (Windows/Linux)
  or <b>Cmd + P</b> (Mac), then choose <b>"Save as PDF"</b>
  as the destination.
</div>

<hr style="margin:20px 0;border-color:#c8e6c9">
<p style="text-align:center;color:#999;font-size:11px">
  AI FOR DRONE SIMULATION, TRAINING, RATING & ASSESSMENT &nbsp;|&nbsp; {now}
</p>

</body>
</html>"""
    return html


def render_dashboard(results: dict, video_name: str) -> None:
    stats       = results["stats"]
    frames      = results["frames"]
    lap_scores  = results["lap_scores"]
    gate_scores = results["gate_scores"]
    gate_events = results["gate_events"]
    drills      = results["drills"]

    # ── Stale-state guard ─────────────────────────────────────────────────────
    # If SessionStats was cached before crash_count was added to the dataclass,
    # the attribute will be missing. Detect this and reset to re-run analysis
    # rather than crashing with AttributeError.
    if not hasattr(stats, "crash_count"):
        st.warning(
            "⚠️ Cached session data is from an older version of the analyzer. "
            "Please re-run the analysis to get the updated results including "
            "crash detection."
        )
        if st.button("  Re-run Analysis", key="rerun_stale"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        return

    gc          = grade_color(stats.grade)

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
      <p class="hero-title">ASTRA \n AI FOR DRONE SIMULATION TRAINING & ASSESSMENT</p>
    </div>""", unsafe_allow_html=True)

    if stats.has_controller_data:
        st.success("**Combined mode** — screen recording + controller CSV ")
    else:
        st.info("**Video-only mode**")

    # ── With-Path / Without-Path summary — always both visible ────────────────
    # Some sessions have a marked ground path to follow (race-track style);
    # others are freestyle/no-path practice where Path Accuracy shouldn't
    # count against the pilot at all. Both totals are always computed (see
    # core/scoring.py), so both are always shown here — no need to re-run
    # analysis to see the other one.
    gc_np = grade_color(stats.grade_no_path)
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(f"""
        <div class="metric-tile">
          <div class="metric-val" style="color:{gc}">{stats.final_score:.1f} <span style="font-size:1rem">/100</span></div>
          <div class="metric-lbl">Score With Path &nbsp;·&nbsp; Grade {stats.grade}</div>
        </div>""", unsafe_allow_html=True)
    with sc2:
        st.markdown(f"""
        <div class="metric-tile">
          <div class="metric-val" style="color:{gc_np}">{stats.final_score_no_path:.1f} <span style="font-size:1rem">/100</span></div>
          <div class="metric-lbl">Score Without Path &nbsp;·&nbsp; Grade {stats.grade_no_path}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Toggle controlling which mode the detailed gauge/radar/breakdown below
    # reflects — defaults to "With Path" (unchanged existing behaviour).
    score_mode = st.radio(
        "Detailed breakdown for:",
        ["Score With Path", "Score Without Path"],
        horizontal=True, key="score_mode_toggle",
    )
    use_path = (score_mode == "Score With Path")

    display_final_score = stats.final_score       if use_path else stats.final_score_no_path
    display_grade        = stats.grade             if use_path else stats.grade_no_path
    display_grade_color  = gc                      if use_path else gc_np
    display_gate_score    = stats.gate_score       if use_path else stats.gate_score_no_path
    display_gate_max      = 25                     if use_path else 50

    # ── Score / Radar / Breakdown ─────────────────────────────────────────────
    cg, cr, cs = st.columns([1.1, 1.1, 1.2])
    with cg:
        st.markdown('<p class="section-header">Overall Score</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(chart_score_gauge(display_final_score),
                        use_container_width=True,
                        config={"displayModeBar": False})
        st.markdown(
            f'<div style="text-align:center;margin-top:-1rem">'
            f'<span style="font-family:Orbitron;font-size:2rem;'
            f'font-weight:900;color:{display_grade_color};letter-spacing:4px">'
            f'GRADE {display_grade}</span></div>',
            unsafe_allow_html=True,
        )
    with cr:
        st.markdown('<p class="section-header">Performance Radar</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(chart_radar(stats), use_container_width=True,
                        config={"displayModeBar": False})
    with cs:
        st.markdown('<p class="section-header">Score Breakdown</p>',
                    unsafe_allow_html=True)
        _ctrl_src   = getattr(stats, "control_source", "video")
        _ctrl_label = ("Control  " if _ctrl_src == "controller"
                       else "Control  ")
        _gmissed    = getattr(stats, "gates_missed_total", 0)
        _gate_label = ("Gate Score  " if _gmissed == 0
                       else f"Gate Score  {_gmissed} miss")
        _path_reliable = getattr(stats, "path_data_reliable", False)
        _path_label = ("Path Accuracy  " if _path_reliable
                       else "Path Accuracy   n/a")
        _crashes    = getattr(stats, "crash_count", 0)
        _cpen       = min(_crashes * 5, 25)

        _rows = [
            (_ctrl_label, stats.control_score, 50, "#ab47bc"),
            (_gate_label, display_gate_score, display_gate_max, "#00e676"),
        ]
        if use_path:
            # Path Accuracy only shown/counted in "With Path" mode — in
            # "Without Path" mode it plays no role in the total at all,
            # so showing it here would be misleading.
            _rows.append((_path_label, stats.path_accuracy_score, 25, "#29b6f6"))

        for lbl, val, mx, col in _rows:
            pct = val / mx * 100
            bar_html = (
                '<div style="margin:0.8rem 0">'
                '<div style="display:flex;justify-content:space-between;margin-bottom:4px">'
                f'<span style="color:#FFFFFF;font-weight:600">{lbl}</span>'
                f'<span style="color:{col};font-weight:700">{val:.1f}'
                f'<span style="color:#4a6a8a;font-size:0.7rem">/{mx}</span></span>'
                '</div>'
                '<div style="background:#c8e6c9;border-radius:6px;height:10px">'
                f'<div style="background:{col};width:{pct:.1f}%;height:100%;border-radius:6px"></div>'
                '</div></div>'
            )
            st.markdown(bar_html, unsafe_allow_html=True)

        _cp_col = "#c62828" if _crashes > 0 else "#2e7d32"
        _cp_txt = (f"−{_cpen} pts  ({_crashes} crash × 5)"
                   if _crashes > 0 else "0 crashes  ✅")
        st.markdown(
            '<div style="margin:0.8rem 0;padding:0.5rem 0.8rem;border-radius:6px;'
            f'background:{"#ffebee" if _crashes>0 else "#e8f5e9"};'
            'display:flex;justify-content:space-between">'
            f'<span style="color:{_cp_col};font-weight:700">Crash Penalty</span>'
            f'<span style="color:{_cp_col};font-weight:700">{_cp_txt}</span>'
            '</div>',
            unsafe_allow_html=True)

        if use_path and not _path_reliable:
            st.markdown(
                '<div style="margin:0.4rem 0;font-size:0.76rem;color:#8a6d00;'
                'background:#fff8e1;border-radius:6px;padding:0.4rem 0.7rem">'
                'Ground path dots were visible in too few frames to score '
                'reliably — a neutral 12.5/25 was given instead of penalising.'
                '</div>',
                unsafe_allow_html=True)

        _formula_text = (
            'Score = Control (/50) + Gate (/25) + Path Accuracy (/25) '
            '− Crash Penalty (5 × crashes)'
            if use_path else
            'Score = Control (/50) + Gate (/50) '
            '− Crash Penalty (5 × crashes)  ·  no path required'
        )
        st.markdown(
            '<div style="margin-top:0.5rem;font-size:0.78rem;color:#3a6a3a;'
            'border-top:1px solid #a5d6a7;padding-top:0.5rem">'
            f'{_formula_text}'
            '</div>',
            unsafe_allow_html=True)

    # ── Control source info banner ───────────────────────────────────────────
    _ctrl_src2 = getattr(stats, "control_source", "video")
    if _ctrl_src2 == "controller":
        st.success(
            "Overall Score: Control + Gate + Path Accuracy − Crash Penalty (5 per crash)."
        )
    else:
        st.warning(
            "**Control score from video only** (no controller CSV uploaded). "
            "Upload a controller CSV alongside the video for a more accurate score."
        )

    # ── Session metrics ───────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Session Metrics</p>',
                unsafe_allow_html=True)
    mc = st.columns(8)
    # Safe access — getattr fallback handles any stale SessionStats object
    crash_val   = getattr(stats, "crash_count", 0)
    crash_color = "#c62828" if crash_val > 0 else "#1b5e20"
    _rms_dev    = getattr(stats, "rms_path_deviation", 0.0)
    _path_ok    = getattr(stats, "path_data_reliable", False)
    _dev_color  = ("#1b5e20" if not _path_ok else
                   "#1b5e20" if _rms_dev < 0.15 else
                   "#e65100" if _rms_dev < 0.28 else "#c62828")
    _dev_display = f"{_rms_dev:.2f}" if _path_ok else "n/a"
    for c, v, l, special_color in [
        (mc[0], f"{stats.duration_seconds:.0f}s", "Duration",       None),
        (mc[3], str(stats.extreme_tilt_count),     "Extreme Banks",  None),
        (mc[7], str(crash_val),                    "Crashes",        crash_color),
    ]:
        with c:
            val_color = special_color if special_color else "#1b5e20"
            st.markdown(f"""
            <div class="metric-tile">
              <div class="metric-val" style="color:{val_color}">{v}</div>
              <div class="metric-lbl">{l}</div>
            </div>""", unsafe_allow_html=True)

    # ── Per-axis technique scores (controller mode) ─────────────────────────
    if stats.has_controller_data and any(
        x is not None for x in [
            getattr(stats, "throttle_management", None),
            getattr(stats, "roll_technique",      None),
            getattr(stats, "pitch_control",       None),
            getattr(stats, "yaw_discipline",      None),
        ]
    ):
        st.markdown('<p class="section-header">Technique Scores (Per Axis)</p>',
                    unsafe_allow_html=True)
        tc1, tc2, tc3, tc4 = st.columns(4)
        def _tech_tile(col, lbl, val, emoji, tip=""):
            if val is None:
                return
            pct     = int(val * 100)
            col_hex = ("#00c853" if pct >= 70 else
                       "#ffd740" if pct >= 45 else "#ff6d00")
            with col:
                st.markdown(
                    f'<div style="background:#d0ebd1;border:1px solid #81c784;'
                    f'border-radius:12px;padding:1.2rem;text-align:center">'
                    f'<div style="font-size:1.5rem">{emoji}</div>'
                    f'<div style="font-family:Orbitron;font-size:1.8rem;'
                    f'font-weight:900;color:{col_hex}">{pct}%</div>'
                    f'<div style="font-size:0.75rem;color:#3a6a3a;'
                    f'text-transform:uppercase;letter-spacing:2px">{lbl}</div>'
                    f'<div style="font-size:0.7rem;color:#5a8a5a;margin-top:4px">'
                    f'{tip}</div></div>',
                    unsafe_allow_html=True)

        # Show penalty breakdown for controller control score
        _ccs = getattr(stats, "controller_control_score", None)
        if _ccs is not None:
            # We need the raw penalty values — they are stored
            # on the stats object only if control_source == controller.
            # Re-derive labels from available technique scores.
            _tm  = getattr(stats, "throttle_management",  None)
            _rt  = getattr(stats, "roll_technique",        None)
            _pc  = getattr(stats, "pitch_control",         None)
            _yd  = getattr(stats, "yaw_discipline",        None)

            def _pen_bar(label, score_01, color):
                """Convert a 0-1 technique score to a penalty bar."""
                if score_01 is None:
                    return ""
                pen_pct = round((1.0 - score_01) * 100)
                # weights: throttle=0.35, roll=0.25, pitch=0.25, yaw=0.15
                _wt_map = {'Tilt (Roll)':0.25,'Pitch':0.25,'Yaw':0.15,'Throttle':0.35}
                _wt     = _wt_map.get(label, 0.25)
                pts_off = round((1.0 - score_01)**2 * _wt * 50, 1)
                bar_w   = pen_pct
                return (
                    f'<div style="margin:3px 0">'
                    f'<span style="display:inline-block;width:120px;'
                    f'font-size:0.8rem;color:#2e7d32">{label}</span>'
                    f'<span style="display:inline-block;width:{bar_w}%;'
                    f'height:10px;background:{color};border-radius:3px;'
                    f'vertical-align:middle"></span>'
                    f'<span style="font-size:0.78rem;color:#c62828;'
                    f'margin-left:6px">−{pts_off}pts</span>'
                    f'</div>'
                )

            penalty_bars = (
                _pen_bar("Tilt (Roll)",  _rt,  "#ff5252") +
                _pen_bar("Pitch",        _pc,  "#ab47bc") +
                _pen_bar("Yaw",          _yd,  "#ffa726") +
                _pen_bar("Throttle",     _tm,  "#2979ff")
            )
            crashed = getattr(stats, "crash_count", 0)
            crash_line = (
                f'<div style="margin:3px 0;font-size:0.8rem;color:#c62828">'
                f'Crash penalty (applied to final score): −{min(crashed*5,25):.0f} pts '
                f'({crashed} crash(es) × 5)</div>'
                if crashed > 0 else ""
            )
            st.markdown(
                f'''<div style="background:#e8f5e9;border:1px solid #81c784;
                    border-radius:8px;padding:0.9rem 1rem;margin-bottom:0.8rem">
                  <div style="font-weight:700;color:#2e7d32;margin-bottom:6px">
                    Controller Control Score: {_ccs:.1f} / 50 pts
                    &nbsp;|&nbsp;
                    BASE = 1 − 0.45×Thr² − 0.30×Roll² − 0.15×Pitch² − 0.10×Yaw²  ×  COORD
                  </div>
                  <div style="font-size:0.8rem;color:#555;margin-bottom:6px">
                    Each bar shows how much that axis is reducing your score.
                    Shorter bar = smaller penalty = better control.
                  </div>
                  {penalty_bars}
                  {crash_line}
                </div>''', unsafe_allow_html=True)

        _tech_tile(tc1, "Throttle Management",
                   getattr(stats, "throttle_management", None), "",
                   "Rolling std of throttle — same as Throttle Penalty in Control score")
        _tech_tile(tc2, "Roll Technique",
                   getattr(stats, "roll_technique",      None), "",
                   "Extreme roll rate (|roll|>0.7) — same as Tilt Penalty in Control score")
        _tech_tile(tc3, "Pitch Control",
                   getattr(stats, "pitch_control",       None), "",
                   "Pitch spike rate — same as Pitch Penalty in Control score")
        _tech_tile(tc4, "Yaw Discipline",
                   getattr(stats, "yaw_discipline",      None), "",
                   "Large yaw rate (|yaw|>0.6) — same as Yaw Penalty in Control score")


    # ── Lap trend banner ─────────────────────────────────────────────────────
    if getattr(stats, "lap_trend", "") not in ("insufficient_data", ""):
        trend_icons  = {"improving":"📈","consistent":"📊","degrading":"📉","erratic":"🔀"}
        trend_fgs    = {"improving":"#1b5e20","consistent":"#1b5e20",
                        "degrading":"#b71c1c","erratic":"#e65100"}
        trend_bgs    = {"improving":"#e8f5e9","consistent":"#e8f5e9",
                        "degrading":"#ffebee","erratic":"#fff3e0"}
        tc  = trend_fgs.get(stats.lap_trend, "#1b5e20")
        bg  = trend_bgs.get(stats.lap_trend, "#e8f5e9")
        ico = trend_icons.get(stats.lap_trend, "")
        st.markdown(
            f'''<div style="background:{bg};border-left:4px solid {tc};
                border-radius:0 8px 8px 0;padding:0.9rem 1.2rem;margin:0.6rem 0">
              <span style="font-weight:700;color:{tc}">{ico}
                LAP TREND — {stats.lap_trend.upper()}:</span>
              <span style="color:#333;margin-left:0.5rem">{stats.lap_trend_cause}</span>
              <div style="color:#555;font-size:0.9rem;margin-top:0.3rem">
                {stats.lap_trend_rec}</div>
            </div>''', unsafe_allow_html=True)

    # ── Lap breakdown ─────────────────────────────────────────────────────────
    # ── Print / Export button ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="section-header">Print / Export Report</p>',
                unsafe_allow_html=True)
    col_print, col_info = st.columns([1, 3])
    with col_print:
        if st.button("Generate Printable Report", key="btn_print",
                     use_container_width=True):
            html_report = generate_print_report(
                stats, lap_scores, video_name, drills)
            st.download_button(
                label="Download Report (HTML)",
                data=html_report.encode("utf-8"),
                file_name=f"pilot_report_{video_name.replace(' ','_')}.html",
                mime="text/html",
                key="btn_download_report",
            )
            st.components.v1.html(html_report, height=900, scrolling=True)
    with col_info:
        st.caption(
            "Click **Generate** to create a full pilot performance report. "
            "You can download it as an HTML file and open it in any browser, "
            "then use **File → Print → Save as PDF** to get a PDF copy."
        )

    # ── Gate-contextual feedback ─────────────────────────────────────────────
    gate_fb = getattr(stats, "gate_feedback", [])
    if gate_fb:
        with st.expander("Gate-by-Gate Feedback  (click to expand)"):
            for gf in gate_fb:
                sc2 = "#c62828" if gf["status"]=="PROBLEM" else "#2e7d32"
                bg2 = "#ffebee" if gf["status"]=="PROBLEM" else "#e8f5e9"
                ico2 = "" if gf["status"]=="PROBLEM" else ""
                extra = "".join(
                    f"<div style='font-size:0.85rem;color:#555;margin-top:3px'>"
                    f"  {m['time_str']} — {m['type'].replace('_',' ')} — "
                    f"{m['tip']}</div>"
                    for m in gf.get("mistakes",[])[:3]
                )
                st.markdown(
                    f"<div style='border-left:3px solid {sc2};"
                    f"padding:0.5rem 1rem;margin:0.4rem 0;background:{bg2}'>"
                    f"<b style='color:{sc2}'>{ico2} {gf['message']}</b>"
                    f"{extra}</div>",
                    unsafe_allow_html=True)

    # ── Telemetry charts ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Flight Telemetry Charts</p>',
                unsafe_allow_html=True)
    tabs_labels = ["Motion", "Bank Angle",
                   "Gate Proximity", "Sharpness"]
    if stats.has_controller_data:
        tabs_labels += ["Throttle", "Stick Rates"]
    if getattr(stats, "timestamped_mistakes", []):
        tabs_labels += ["Mistake Log"]
    tabs = st.tabs(tabs_labels)

    with tabs[0]:
        st.plotly_chart(chart_motion(frames, lap_scores),
                        use_container_width=True,
                        config={"displayModeBar": False})
        st.caption("Lower = smoother. Orange diamonds = input spikes. "
                   "Shaded bands = individual laps.")
    with tabs[1]:
        st.plotly_chart(chart_tilt(frames),
                        use_container_width=True,
                        config={"displayModeBar": False})
    with tabs[2]:
        st.plotly_chart(chart_gates(frames),
                        use_container_width=True,
                        config={"displayModeBar": False})
    with tabs[3]:
        st.plotly_chart(chart_sharpness(frames),
                        use_container_width=True,
                        config={"displayModeBar": False})
    if stats.has_controller_data and len(tabs) > 4:
        with tabs[4]:
            st.plotly_chart(chart_throttle(frames),
                            use_container_width=True,
                            config={"displayModeBar": False})
        with tabs[5]:
            st.plotly_chart(chart_stick_rates(frames),
                            use_container_width=True,
                            config={"displayModeBar": False})

    # ── Timestamped mistake log tab ──────────────────────────────────────────
    tm_list = getattr(stats, "timestamped_mistakes", [])
    if tm_list and tabs_labels[-1] == "Mistake Log":
        with tabs[-1]:
            st.caption("Every notable event with its exact timestamp. "
                       "Use these to find the moment in your annotated video.")
            sev_color = {"CRITICAL":"#c62828","SEVERE":"#d84315",
                         "MODERATE":"#f57f17","WARNING":"#1565c0"}
            type_icon = {"CRASH":"","INPUT_SPIKE":"",
                         "EXTREME_BANK":"","STICK_SPIKE":""}
            header = ("<table style='width:100%;border-collapse:collapse;"
                      "font-size:0.88rem'>"
                      "<tr style='background:#2e7d32;color:#fff'>"
                      "<th style='padding:6px 10px'>Time</th><th>Lap</th>"
                      "<th>Type</th><th>Severity</th>"
                      "<th>Detail</th><th>Tip</th></tr>")
            rows = ""
            for ev in tm_list[:120]:
                sev = ev.get("severity","WARNING")
                sc  = sev_color.get(sev,"#555")
                ico = type_icon.get(ev.get("type",""),"•")
                rows += (
                    "<tr style='border-bottom:1px solid #a5d6a7'>"
                    f"<td style='padding:5px 10px;font-family:monospace;"
                    f"font-weight:700'>{ev['time_str']}</td>"
                    f"<td style='text-align:center'>{ev.get('lap','-')}</td>"
                    f"<td>{ico} {ev.get('type','').replace('_',' ')}</td>"
                    f"<td style='color:{sc};font-weight:700'>{sev}</td>"
                    f"<td style='color:#555'>{ev.get('detail','')}</td>"
                    f"<td style='color:#2e7d32;font-size:0.82rem'>"
                    f"{ev.get('tip','')}</td></tr>"
                )
            st.markdown(header+rows+"</table>", unsafe_allow_html=True)
            if len(tm_list) > 120:
                st.caption(f"Showing 120 of {len(tm_list)} events.")

    # ── Mistakes + Feedback ───────────────────────────────────────────────────
    cm, cf = st.columns(2)
    with cm:
        st.markdown('<p class="section-header">Mistakes Detected</p>',
                    unsafe_allow_html=True)
        for m in (stats.mistakes or ["No critical mistakes detected."]):
            cls = "mistake-card" if stats.mistakes else "feedback-card"
            st.markdown(f'<div class="{cls}">{m}</div>',
                        unsafe_allow_html=True)
    with cf:
        st.markdown('<p class="section-header">Coaching Feedback</p>',
                    unsafe_allow_html=True)
        for fb in stats.feedback:
            st.markdown(f'<div class="feedback-card">{fb}</div>',
                        unsafe_allow_html=True)

    # ── Print / Download HTML Report (no extra libraries needed) ────────────
    st.markdown('<p class="section-header">Print Performance Report</p>',
                unsafe_allow_html=True)

    # ── Text inputs are always visible so the pilot can type their name ────────
    # They live OUTSIDE any button block so they never disappear on re-render.
    pr1, pr2 = st.columns(2)
    with pr1:
        rpt_pilot = st.text_input(
            "Pilot name",
            value = st.session_state.get("rpt_pilot_val", ""),
            placeholder = "Type pilot name here…",
            key   = "rpt_pilot",
        )
        # Mirror the typed value into session_state so it persists
        st.session_state["rpt_pilot_val"] = rpt_pilot
    with pr2:
        rpt_label = st.text_input(
            "Session label",
            value = st.session_state.get("rpt_label_val", video_name),
            key   = "rpt_label",
        )
        st.session_state["rpt_label_val"] = rpt_label

    # Live name preview — always visible so the pilot can confirm what
    # will appear on the report before clicking Generate.
    _display_name = rpt_pilot.strip() if rpt_pilot.strip() else "Pilot"
    _display_label = rpt_label.strip() if rpt_label.strip() else video_name
    st.markdown(
        f'''<div style="background:#e8f5e9;border:1px solid #a5d6a7;
            border-radius:8px;padding:0.65rem 1rem;font-size:0.9rem;color:#2e7d32">
          Report will show: &nbsp;
          <b>Pilot:</b> {_display_name} &nbsp;|&nbsp;
          <b>Session:</b> {_display_label}
        </div>''',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Generate button — always enabled. The HTML is generated on click and
    # stored in session_state so the download button persists across rerenders.
    if st.button("Generate Report", key="gen_rpt_btn"):
        _html = _build_report_html(
            stats, drills,
            pilot_name   = _display_name,
            session_name = _display_label,
        )
        st.session_state["rpt_html"]  = _html
        st.session_state["rpt_fname"] = (
            _display_name.replace(" ", "_") + "_performance_report.html"
        )

    # Download button — shown whenever a report has been generated in this
    # session, regardless of whether Generate was just clicked.
    if st.session_state.get("rpt_html"):
        st.download_button(
            label     = "Download Report (HTML)",
            data      = st.session_state["rpt_html"].encode("utf-8"),
            file_name = st.session_state.get("rpt_fname",
                            "pilot_performance_report.html"),
            mime      = "text/html",
            key       = "dl_rpt_btn",
        )
        st.info(
            "**How to save as PDF:**  "
            "Open the downloaded file in Chrome or Edge, "
            "press **Ctrl + P** (or **Cmd + P** on Mac), "
            "then choose **Save as PDF** as the destination."
        )

    # ── Drills ────────────────────────────────────────────────────────────────
    if drills:
        st.markdown('<p class="section-header">Recommended Drills</p>',
                    unsafe_allow_html=True)
        for priority, drill in drills:
            pc = ("#e53935" if "HIGH"   in priority else
                  "#ffa726" if "MEDIUM" in priority else "#66bb6a")
            steps_html = "".join(
                f"<li style='margin:5px 0;color:#d0dce8'>{s}</li>"
                for s in drill["steps"]
            )
            st.markdown(f"""
            <div class="drill-card">
              <div style="display:flex;justify-content:space-between;
                          margin-bottom:0.5rem">
                <span style="font-weight:700;font-size:1rem;color:#fff">
                  {drill['name']}</span>
                <span style="background:{pc};color:#fff;padding:2px 14px;
                             border-radius:12px;font-size:0.75rem;
                             font-weight:700">{priority}</span>
              </div>
              <div style="color:#a8c9b4;font-size:0.82rem;
                          margin-bottom:0.6rem">
                ⏱ {drill['duration']}
              </div>
              <ol style="padding-left:1.4rem;margin:0">{steps_html}</ol>
            </div>""", unsafe_allow_html=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-top:3rem;text-align:center;color:#2e7d32;
                font-size:0.8rem;border-top:1px solid #a5d6a7;
                padding-top:1.5rem">
      AI FOR DRONE SIMULATION, TRAINING, RATING & ASSESSMENT · v2.0 ·
      Python + OpenCV + Streamlit + Plotly
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  ANNOTATION SECTION
# ══════════════════════════════════════════════════════════════════════════════

def render_annotation_section() -> None:
    ss = st.session_state
    st.markdown('<p class="section-header"> Annotated Video Export</p>',
                unsafe_allow_html=True)
    st.markdown(
        "Generate a copy of your recording with overlaid annotations — "
        "motion spikes in red, gate passes in green, steep banks in orange, "
        "live motion bar and lap label on every frame.",
    )
    if st.button("GENERATE ANNOTATED VIDEO", key="ann_btn"):
        base = os.path.splitext(ss["video_name"])[0]
        out  = os.path.join(tempfile.gettempdir(),
                            f"{base}_annotated.mp4")
        prog = st.progress(0.0)
        info = st.empty()
        info.info("Writing annotated video — this may take 1–3 minutes…")
        try:
            annotate_video(
                ss["video_path_persist"], out,
                ss["frames"], ss["gate_events"], ss["lap_scores"],
                progress_cb=lambda p: prog.progress(min(p, 1.0)),
            )
            prog.progress(1.0)
            if not os.path.isfile(out):
                raise RuntimeError("Output file not created.")
            mb = os.path.getsize(out) / 1_048_576
            info.success(f" Annotated video ready — {mb:.1f} MB")
            with open(out, "rb") as fh:
                data = fh.read()
            st.download_button("  Download Annotated Video",
                               data=data,
                               file_name=f"{base}_annotated.mp4",
                               mime="video/mp4",
                               key="ann_dl")
        except Exception as e:
            info.error(f" Annotation failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — two-state architecture
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ss = st.session_state

    # ──────────────────────────────────────────────────────────────────────────
    # MODE SWITCHER — Analysis (existing two-state flow, unchanged below) vs
    # Training (drill selection, launches training/live_trainer.py). Shown
    # first, above everything else, so it's reachable from both Analysis
    # states (upload screen AND the results dashboard).
    # ──────────────────────────────────────────────────────────────────────────
    if "astra_mode" not in ss:
        ss["astra_mode"] = "Analysis"

    mcol1, mcol2, _ = st.columns([1, 1, 4])
    with mcol1:
        if st.button("   Assessment", key="mode_analysis_btn", use_container_width=True,
                     type="primary" if ss["astra_mode"] == "Assessment" else "secondary"):
            ss["astra_mode"] = "Assessment"
            st.rerun()
    with mcol2:
        if st.button("   Training", key="mode_training_btn", use_container_width=True,
                     type="primary" if ss["astra_mode"] == "Training" else "secondary"):
            ss["astra_mode"] = "Training"
            st.rerun()

    if ss["astra_mode"] == "Training":
        render_training_mode()
        return

    # ──────────────────────────────────────────────────────────────────────────
    # STATE B — Analysis done: always render dashboard (survives button clicks)
    # ──────────────────────────────────────────────────────────────────────────
    if ss.get("analysis_done", False):
        render_dashboard(
            {k: ss[k] for k in ("stats", "frames", "events", "lap_scores",
                                  "gate_scores", "gate_events", "drills")},
            ss["video_name"],
        )
        render_annotation_section()
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("  Analyse a New Session", key="reset_btn"):
            for key in list(ss.keys()):
                del ss[key]
            st.rerun()
        return

    # ──────────────────────────────────────────────────────────────────────────
    # STATE A — Upload screen
    # ──────────────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
      <p class="hero-title">AI FOR DRONE SIMULATION TRAINING AND ASSESSMENT</p>
    </div>""", unsafe_allow_html=True)

    # ── Single combined upload card ───────────────────────────────────────────
    st.markdown('<p class="section-header">Upload Session Files</p>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#d0ebd1;border:2px dashed #81c784;
                border-radius:16px;padding:1.6rem 2rem;margin-bottom:1rem">
      <p style="font-family:Orbitron;font-size:0.85rem;font-weight:700;
                color:#2e7d32;letter-spacing:2px;margin:0 0 0.4rem">
        DROP BOTH FILES HERE — VIDEO + CONTROLLER CSV
      </p>
      <p style="font-size:0.88rem;color:#4a7a4a;margin:0">
        Select your <b>screen recording</b> (.mp4 / .avi / .mov / .mkv / .wmv)
        <b>and</b> your <b>controller log</b> (.csv) together in one upload.
        The dashboard automatically detects which file is which by extension.
        <br><br>
        If no controller CSV, upload the video alone — the analyzer will use
        video-only mode.
      </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload screen recording and controller CSV",
        type=["mp4", "avi", "mov", "mkv", "wmv", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    # ── Parse what was uploaded ───────────────────────────────────────────────
    video_file, ctrl_file = _classify_uploaded_files(uploaded_files or [])

    video_path: Optional[str] = None
    ctrl_path:  Optional[str] = None
    video_name: str           = ""
    tmp_video   = None
    tmp_ctrl    = None
    known_offset_ms: Optional[float] = None

    if video_file:
        if video_file.size / 1_048_576 > 300:
            st.error(
                f"❌ {video_file.name} is "
                f"{video_file.size/1_048_576:.0f} MB — exceeds the 300 MB limit. "
                "Save it to disk and use the path-entry option below instead."
            )
        else:
            tmp_video  = _save_upload_to_tmp(video_file)
            video_path = tmp_video
            video_name = video_file.name

    if ctrl_file:
        tmp_ctrl   = _save_upload_to_tmp(ctrl_file)
        ctrl_path  = tmp_ctrl
        # If both were launched together via scripts/launcher.py the
        # session_meta.json will be next to the files on disk — but we
        # can't access that path from an upload. Offset defaults to
        # auto-detect (cross-correlation), which is accurate enough.

    # ── Status feedback ───────────────────────────────────────────────────────
    if video_file or ctrl_file:
        col_v, col_c = st.columns(2)
        with col_v:
            if video_file:
                mb = video_file.size / 1_048_576
                st.success(f" **Video:**  {video_file.name}  ({mb:.1f} MB)")
            else:
                st.warning(" Waiting for screen recording  (.mp4 / .avi …)")
        with col_c:
            if ctrl_file:
                st.success(f" **Controller CSV:**  {ctrl_file.name}")
            else:
                st.info("ℹ No controller CSV — video-only mode")

    # ── OR: enter a file path (large videos > 300 MB) ─────────────────────────
    with st.expander("  Large video? Enter a file path instead  (> 300 MB)"):
        path_v = st.text_input(
            "Full path to video file",
            placeholder=r"C:\Users\You\Videos\session.mp4",
            key="path_video",
        )
        path_c = st.text_input(
            "Full path to controller CSV  (optional)",
            placeholder=r"C:\Users\You\data\controller_logs\session.csv",
            key="path_ctrl",
        )
        if path_v:
            pv = path_v.strip().strip('"').strip("'")
            if os.path.isfile(pv):
                video_path = pv
                video_name = os.path.basename(pv)
                st.success(f" {video_name}")
                # Check for launcher-generated sync metadata
                folder         = os.path.dirname(pv)
                known_offset_ms = _try_load_sync_meta(folder)
                if known_offset_ms is not None:
                    st.info(f" Launcher sync metadata found — "
                            f"offset = {known_offset_ms:.0f} ms (exact)")
            else:
                st.error(" Video file not found.")
        if path_c:
            pc = path_c.strip().strip('"').strip("'")
            if os.path.isfile(pc):
                ctrl_path = pc
                st.success(f" Controller CSV: {os.path.basename(pc)}")
            else:
                st.error(" Controller CSV not found.")

    # ── Launcher hint ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:#e8f5e9;border:1px solid #a5d6a7;
                border-radius:10px;padding:1rem 1.2rem;margin:1rem 0">
      <p style="font-size:0.88rem;color:#2e7d32;margin:0">
         <b>Tip — Simultaneous Recording:</b>
        Use <code>python scripts/launcher.py</code> to start OBS screen
        recording and controller logging at the <b>exact same moment</b>.
        The launcher saves a <code>session_meta.json</code> with a shared
        t=0 timestamp so the sync offset is always precisely <b>0 ms</b>.
        Both files are saved to <code>data/sessions/&lt;session_name&gt;/</code>.
      </p>
    </div>""", unsafe_allow_html=True)

    # ── Analysis settings + run ───────────────────────────────────────────────
    if video_path:
        st.markdown('<p class="section-header">Analysis Settings</p>',
                    unsafe_allow_html=True)
        col_s, _ = st.columns([1, 3])
        with col_s:
            mode = st.selectbox(
                "Speed / Accuracy",
                ["Fast  (≈2 samples/sec)",
                 "Normal  (≈4 samples/sec) — recommended",
                 "Detailed  (≈7 samples/sec)"],
                index=1,
            )
        interval = (SAMPLE_INTERVAL_FAST     if "Fast"     in mode else
                    SAMPLE_INTERVAL_DETAILED  if "Detailed" in mode else
                    SAMPLE_INTERVAL_NORMAL)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("ANALYSE SESSION", key="run_btn"):
            try:
                results = run_analysis(video_path, ctrl_path,
                                       interval, known_offset_ms)
            except Exception as e:
                st.error(f" Analysis failed: {e}")
                for t in [tmp_video, tmp_ctrl]:
                    if t:
                        try: os.unlink(t)
                        except Exception: pass
                return

            # Persist video for annotation (temp files are cleaned up)
            _persist = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(video_name)[1] or ".mp4")
            _persist.close()
            shutil.copy2(video_path, _persist.name)

            for k, v in results.items():
                ss[k] = v
            ss["video_name"]         = video_name
            ss["video_path_persist"] = _persist.name
            ss["analysis_done"]      = True

            for t in [tmp_video, tmp_ctrl]:
                if t and os.path.isfile(t):
                    try: os.unlink(t)
                    except Exception: pass

            st.rerun()


if __name__ == "__main__":
    main()
