"""
core/annotator.py
=================
Writes an annotated copy of the input video with overlaid
performance markers on every frame.

Overlays
--------
- Red flash    : input spike (high-motion frame)
- Orange tint  : extreme bank angle
- Purple flash : crash detected (sharpness collapse)
- Green banner : gate-pass with gate ID
- Lap label    : current lap + score, top-left
- Motion bar   : live motion gauge, bottom-right
- Stick panel  : Throttle / Roll / Pitch / Yaw / Speed bars (controller mode)
- "OVER CONTROL" pop-up : any stick past its overcontrol threshold
                          (OVERCONTROL_* in config/settings.py — same
                          definition used by scoring.py's stick-error
                          diagnosis, so this matches the coaching feedback)
- "OVER SPEED" pop-up   : ground speed above OVER_SPEED_THRESHOLD_KPH
                          (read from the HUD "SPEED KPH" readout via OCR)
"""

import cv2
import numpy as np
import os
from typing import List, Dict, Optional, Callable

from core.data_models import FrameData, GateEvent, SessionStats
from config.settings import (
    ANNOTATION_CODEC, MOTION_SPIKE_ALPHA, TILT_OVERLAY_ALPHA,
    OVERCONTROL_ROLL_THRESHOLD, OVERCONTROL_PITCH_THRESHOLD,
    OVERCONTROL_THROTTLE_THRESHOLD, OVER_SPEED_THRESHOLD_KPH,
)

# Crash sharpness threshold — same as scoring.py
CRASH_SHARPNESS_THRESHOLD = 50.0

# Display range for the speed bar gauge (kmph). Not a hard limit — values
# above this simply fill the bar completely.
SPEED_BAR_MAX_KPH = 80.0


# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

# ── Controller-layout geometry constants ─────────────────────────────────────
# Left stick:  Throttle (vertical) | Yaw (horizontal)
# Right stick: Pitch    (vertical) | Roll (horizontal)
#
#  ┌──────────────┐        ┌──────────────┐
#  │ THR▲         │        │ PCH▲         │
#  │  │           │        │  │           │
#  │ ─┼──  YAW──  │        │ ─┼──  ROLL── │
#  │  │           │        │  │           │
#  └──────────────┘        └──────────────┘
#    LEFT STICK               RIGHT STICK

CTRL_VBAR_W   = 22     # width  of the vertical bar (Throttle / Pitch)
CTRL_VBAR_H   = 80     # height of the vertical bar
CTRL_HBAR_W   = 110    # width  of the horizontal bar (Yaw / Roll)
CTRL_HBAR_H   = 14     # height of the horizontal bar
CTRL_GAP      = 10     # gap between vertical and horizontal bars in one stick
CTRL_PANEL_W  = CTRL_VBAR_W + CTRL_GAP + CTRL_HBAR_W  # 142 px
CTRL_LABEL_H  = 30     # height below the bars for labels


def _vbar(frame: np.ndarray,
          x: int, y: int, w: int, h: int,
          value: float, v_min: float, v_max: float,
          label: str, color_lo: tuple, color_hi: tuple,
          bidirectional: bool = False) -> None:
    """
    Vertical bar: fills from BOTTOM to TOP.
      - Throttle: v_min=0, v_max=1, bidirectional=False (no centre mark)
      - Pitch:    v_min=-1, v_max=1, bidirectional=True  (centre mark at 50%)
    """
    bg = (35, 35, 35)
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), bg, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    pct = (value - v_min) / max(v_max - v_min, 1e-9)
    pct = max(0.0, min(1.0, pct))
    filled_h = int(pct * h)
    colour = color_hi if pct > 0.5 else color_lo
    if filled_h > 0:
        cv2.rectangle(frame, (x, y + h - filled_h), (x + w, y + h), colour, -1)

    # Centre tick for bi-directional bars (Pitch)
    if bidirectional:
        mid_y = y + h // 2
        cv2.rectangle(frame,
                      (x - 1, mid_y - 1), (x + w + 1, mid_y + 1),
                      (200, 200, 200), -1)

    # Thin border
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)

    # Label centred above bar
    font = cv2.FONT_HERSHEY_SIMPLEX
    (lw, lh), _ = cv2.getTextSize(label, font, 0.35, 1)
    cv2.putText(frame, label, (x + (w - lw) // 2, y - 4),
                font, 0.35, (160, 160, 160), 1, cv2.LINE_AA)

    # Value centred below bar
    val_str = f"{value:+.2f}"
    (vw, _), _ = cv2.getTextSize(val_str, font, 0.32, 1)
    cv2.putText(frame, val_str, (x + (w - vw) // 2, y + h + 14),
                font, 0.32, (220, 220, 220), 1, cv2.LINE_AA)


def _hbar(frame: np.ndarray,
          x: int, y: int, w: int, h: int,
          value: float,
          label: str, color_lo: tuple, color_hi: tuple) -> None:
    """
    Horizontal bi-directional bar, centred.
    value < 0 → fills left (color_lo); value > 0 → fills right (color_hi).
    Used for Yaw and Roll.
    """
    bg = (35, 35, 35)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), bg, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    mid = x + w // 2
    colour = color_hi if value >= 0 else color_lo
    filled = int(abs(value) * (w // 2))
    filled = min(filled, w // 2)
    if value >= 0 and filled > 0:
        cv2.rectangle(frame, (mid, y), (mid + filled, y + h), colour, -1)
    elif value < 0 and filled > 0:
        cv2.rectangle(frame, (mid - filled, y), (mid, y + h), colour, -1)

    # Centre tick
    cv2.rectangle(frame,
                  (mid - 1, y - 1), (mid + 1, y + h + 1),
                  (200, 200, 200), -1)

    # Thin border
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Label left of bar
    cv2.putText(frame, label, (x, y - 4),
                font, 0.35, (160, 160, 160), 1, cv2.LINE_AA)
    # Value right of bar
    val_str = f"{value:+.2f}"
    cv2.putText(frame, val_str, (x + w + 3, y + h - 1),
                font, 0.32, (220, 220, 220), 1, cv2.LINE_AA)


def _draw_motion_bar(frame: np.ndarray, motion: float,
                     x: int, y: int, w: int, h: int) -> None:
    bg = (35, 35, 35)
    color = ((40, 180, 60) if motion < 15
             else (0, 160, 255) if motion < 30
             else (0, 60, 230))
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    filled = int(min(motion / 60.0, 1.0) * w)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)
    cv2.putText(frame, "MOTION", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{motion:.1f}", (x + w + 3, y + h - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1, cv2.LINE_AA)


def _draw_speed_bar(frame: np.ndarray, speed_kph: float,
                    x: int, y: int, bar_w: int, bar_h: int) -> None:
    """Speed gauge: green under threshold, red at/above. Horizontal, 0-based."""
    over   = speed_kph > OVER_SPEED_THRESHOLD_KPH
    color  = (0, 60, 230) if over else (0, 210, 80)
    bg     = (35, 35, 35)
    pct    = min(speed_kph / SPEED_BAR_MAX_KPH, 1.0)
    filled = int(pct * bar_w)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), bg, -1)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + bar_h), color, -1)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (80, 80, 80), 1)
    cv2.putText(frame, "SPD", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{speed_kph:.0f}", (x + bar_w + 3, y + bar_h - 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1, cv2.LINE_AA)


def _draw_controller_panels(frame: np.ndarray, fd: FrameData,
                             panel_y: int) -> None:
    """
    Combined Controller HUD displayed in the bottom-right corner.
    """
    H, W = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if not (fd.has_controller or fd.speed_kph is not None):
        return

    thr   = fd.throttle if fd.throttle is not None else 0.0
    pitch = fd.pitch    if fd.pitch    is not None else 0.0
    roll  = fd.roll     if fd.roll     is not None else 0.0
    yaw   = fd.yaw      if fd.yaw      is not None else 0.0

    HUD_W = 320
    HUD_H = 220
    hud_x = W - HUD_W - 20
    hud_y = panel_y - 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (hud_x, hud_y),
                  (hud_x + HUD_W, hud_y + HUD_H),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (hud_x, hud_y),
                  (hud_x + HUD_W, hud_y + HUD_H),
                  (70, 180, 70), 1)

    cv2.putText(frame, "CONTROLLER HUD",
                (hud_x + 10, hud_y + 18),
                font, 0.5, (255,255,255), 1, cv2.LINE_AA)

    left_x = hud_x + 18
    right_x = hud_x + 170
    top_y = hud_y + 40
    bottom_y = top_y + 95

    _vbar(frame, left_x, top_y, CTRL_VBAR_W, CTRL_VBAR_H,
          max(-1,min(1,thr)), 0.0, 1.0, "THR",
          (0,120,255), (0,210,80), False)

    _vbar(frame, right_x, top_y, CTRL_VBAR_W, CTRL_VBAR_H,
          max(-1,min(1,pitch)), -1.0, 1.0, "PCH",
          (0,120,255), (0,220,220), True)

    _hbar(frame, left_x, bottom_y, CTRL_HBAR_W, CTRL_HBAR_H,
          max(-1,min(1,yaw)), "YAW",
          (200,0,200), (0,200,255))

    _hbar(frame, right_x, bottom_y, CTRL_HBAR_W, CTRL_HBAR_H,
          max(-1,min(1,roll)), "ROLL",
          (0,140,255), (255,200,0))

    spd_y = bottom_y + 42
    if fd.speed_kph is not None:
        _draw_speed_bar(frame, fd.speed_kph,
                        left_x, spd_y,
                        HUD_W - 40, 12)

    info_y = spd_y + 32
    cv2.putText(frame,
                f"SPEED : {fd.speed_kph:.0f} km/h" if fd.speed_kph is not None else "SPEED : --",
                (left_x, info_y),
                font, 0.42, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(frame,
                "CONTROL QUALITY : --",
                (left_x, info_y + 20),
                font, 0.42, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(frame,
                "STICK SMOOTHNESS : --",
                (left_x, info_y + 40),
                font, 0.42, (255,255,255), 1, cv2.LINE_AA)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN ANNOTATE FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def annotate_video(
    input_path:  str,
    output_path: str,
    frames_data: List[FrameData],
    gate_events: List[GateEvent],
    lap_scores:  Dict[int, SessionStats],
    progress_cb: Optional[Callable[[float], None]] = None,
) -> None:
    """
    Write an annotated copy of ``input_path`` to ``output_path``.

    Parameters
    ----------
    input_path   : original MP4 session recording
    output_path  : destination MP4 (overwritten if exists)
    frames_data  : FrameData list from extract_visual_features()
    gate_events  : GateEvent list from GateTracker
    lap_scores   : {lap_number: SessionStats}
    progress_cb  : optional callable(fraction 0-1)
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS)
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*ANNOTATION_CODEC)
    out    = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    if not out.isOpened():
        cap.release()
        raise RuntimeError(
            f"VideoWriter could not open: {output_path}\n"
            "Ensure opencv-contrib-python is installed."
        )

    # ── Lookup tables ─────────────────────────────────────────────────────────
    fd_map:     Dict[int,   FrameData]  = {f.frame_idx: f for f in frames_data}
    sorted_keys = sorted(fd_map.keys())
    gate_ts:    Dict[float, GateEvent]  = {
        round(ev.timestamp, 1): ev for ev in gate_events
    }

    # ── Layout constants ──────────────────────────────────────────────────────
    # Controller panels sit bottom-left and bottom-right, leaving the centre
    # clear for pop-ups. Panel height = CTRL_VBAR_H + CTRL_LABEL_H + speed bar.
    MOTION_BAR_Y    = H - 26
    MOTION_BAR_X    = W // 2 - 80       # centred — not right-edge any more
    MOTION_BAR_W    = 160
    CTRL_PANEL_Y    = H - CTRL_VBAR_H - CTRL_LABEL_H - 58   # above speed + pop-up zone

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        ts = round(frame_idx / fps, 1)

        # Find nearest sampled FrameData
        fd: Optional[FrameData] = None
        if sorted_keys:
            nk = min(sorted_keys, key=lambda k: abs(k - frame_idx))
            fd = fd_map.get(nk)

        # ── CRASH flash (purple) — highest priority overlay ────────────────
        if fd and fd.sharpness < CRASH_SHARPNESS_THRESHOLD:
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (160, 0, 160), -1)
            cv2.addWeighted(ov, 0.18, frame, 0.82, 0, frame)
            cv2.putText(frame, "CRASH",
                        (W // 2 - 70, H // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.8,
                        (80, 0, 255), 3, cv2.LINE_AA)

        # ── INPUT SPIKE flash (red) ────────────────────────────────────────
        elif fd and fd.high_motion:
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 200), -1)
            cv2.addWeighted(ov, MOTION_SPIKE_ALPHA, frame,
                            1 - MOTION_SPIKE_ALPHA, 0, frame)
            cv2.putText(frame, "INPUT SPIKE",
                        (W - 250, H - 55),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85,
                        (60, 80, 255), 2, cv2.LINE_AA)

        # ── STEEP BANK tint (orange) ────────────────────────────────────────
        if fd and fd.extreme_tilt and fd.sharpness >= CRASH_SHARPNESS_THRESHOLD:
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, H), (0, 130, 255), -1)
            cv2.addWeighted(ov, TILT_OVERLAY_ALPHA, frame,
                            1 - TILT_OVERLAY_ALPHA, 0, frame)
            cv2.putText(frame, "STEEP BANK",
                        (W - 230, H - 55),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8,
                        (0, 160, 255), 2, cv2.LINE_AA)

        # ── GATE PASS banner (green) ────────────────────────────────────────
        gate_ev = gate_ts.get(ts)
        if gate_ev:
            bx1, by1 = W // 2 - 195, 78
            bx2, by2 = W // 2 + 195, 118
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (25, 140, 55), -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (70, 210, 80), 2)
            cv2.putText(frame,
                        f"GATE {gate_ev.gate_id}   "
                        f"motion={gate_ev.motion:.0f}",
                        (bx1 + 14, by1 + 28),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75,
                        (255, 255, 255), 2, cv2.LINE_AA)

        # ── LAP label (top-left) ────────────────────────────────────────────
        if fd:
            ls  = lap_scores.get(fd.lap_number)
            lbl = (f"LAP {fd.lap_number}"
                   + (f"  {ls.final_score:.0f}pts" if ls else ""))
            cv2.rectangle(frame, (0, 0), (235, 44), (18, 18, 18), -1)
            cv2.putText(frame, lbl, (8, 31),
                        cv2.FONT_HERSHEY_DUPLEX, 0.78,
                        (70, 215, 70), 2, cv2.LINE_AA)

        # ── MOTION BAR (bottom-centre) ───────────────────────────────────────
        if fd:
            _draw_motion_bar(frame, fd.motion,
                             MOTION_BAR_X, MOTION_BAR_Y,
                             MOTION_BAR_W, 10)

        # ── OVER CONTROL pop-up (any stick past its overcontrol threshold) ───
        # Uses the exact same OVERCONTROL_* thresholds as scoring.py's stick-
        # error diagnosis, so this matches the pilot's post-session coaching
        # feedback rather than being a separate, potentially inconsistent
        # judgement call.
        if fd and fd.has_controller:
            over_control = (
                (fd.roll     is not None and abs(fd.roll)     > OVERCONTROL_ROLL_THRESHOLD) or
                (fd.pitch    is not None and abs(fd.pitch)    > OVERCONTROL_PITCH_THRESHOLD) or
                (fd.throttle is not None and abs(fd.throttle) > OVERCONTROL_THROTTLE_THRESHOLD)
            )
            if over_control:
                tx, ty = W // 2 - 130, H - 96
                cv2.rectangle(frame, (tx - 12, ty - 30), (tx + 262, ty + 8),
                              (0, 40, 150), -1)
                cv2.rectangle(frame, (tx - 12, ty - 30), (tx + 262, ty + 8),
                              (0, 90, 255), 2)
                cv2.putText(frame, "OVER CONTROL",
                            (tx, ty),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9,
                            (0, 140, 255), 2, cv2.LINE_AA)

        # ── OVER SPEED pop-up (ground speed above threshold) ─────────────────
        # Speed comes from HUD OCR (video-derived), so this fires regardless
        # of whether a controller CSV was supplied.
        if fd and fd.speed_kph is not None and fd.speed_kph > OVER_SPEED_THRESHOLD_KPH:
            tx, ty = W // 2 - 100, H - 52
            cv2.rectangle(frame, (tx - 12, ty - 30), (tx + 222, ty + 8),
                          (0, 0, 160), -1)
            cv2.rectangle(frame, (tx - 12, ty - 30), (tx + 222, ty + 8),
                          (0, 0, 255), 2)
            cv2.putText(frame,
                        f"OVER SPEED  {fd.speed_kph:.0f} KPH",
                        (tx, ty),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85,
                        (60, 60, 255), 2, cv2.LINE_AA)

        # ── CONTROLLER PANELS: Left stick (THR+YAW) / Right stick (PCH+ROLL) ─
        # Both panels drawn in bottom corners. Speed bar appears below
        # the left panel whenever a HUD speed reading is available.
        if fd and (fd.has_controller or fd.speed_kph is not None):
            _draw_controller_panels(frame, fd, panel_y=CTRL_PANEL_Y)

        out.write(frame)
        frame_idx += 1

        if progress_cb and frame_idx % 60 == 0:
            progress_cb(min(frame_idx / max(total, 1), 1.0))

    cap.release()
    out.release()
