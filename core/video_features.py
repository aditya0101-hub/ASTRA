"""
core/video_features.py
=======================
Frame extraction and visual feature computation from screen recordings.

Improvements in v3
------------------
- Horizon angle detection via Hough line on HUD artificial horizon bar
  (replaces pure brightness-asymmetry tilt proxy)
- 3-signal crash confirmation (sharpness + motion + was-normal-before)
  to reduce false positives from motion blur / compression
"""

import cv2
import numpy as np
import re
from typing import List, Tuple, Optional

try:
    import pytesseract
    _TESSERACT_OK = True
except ImportError:
    _TESSERACT_OK = False

from core.data_models import FrameData
from config.settings import (
    GATE_HSV_LOWER_1, GATE_HSV_UPPER_1,
    GATE_HSV_LOWER_2, GATE_HSV_UPPER_2,
    GATE_NEAR_THRESHOLD, HIGH_MOTION_THRESHOLD,
    EXTREME_TILT_THRESHOLD, LAP_OCR_INTERVAL, SPEED_OCR_INTERVAL,
    PATH_DOT_HSV_LOWER, PATH_DOT_HSV_UPPER,
    PATH_DOT_COLOR_S_MIN, PATH_DOT_COLOR_V_MIN,
    PATH_DOT_GREEN_HUE_LOW, PATH_DOT_GREEN_HUE_HIGH,
    PATH_DOT_GREEN_S_MIN, PATH_DOT_GREEN_V_MIN,
    PATH_DOT_NEUTRAL_MAX_BLUE_RED_DIFF, PATH_DOT_NEUTRAL_MAX_GREEN_RED_DIFF,
    PATH_DOT_EDGE_BG_MIN_AREA,
    PATH_DOT_MIN_AREA, PATH_DOT_MAX_AREA, PATH_DOT_MIN_CIRCULARITY,
    PATH_REGION_X_RANGE, PATH_REGION_Y_RANGE,
    PATH_NEAREST_N, PATH_MIN_DOTS_REQUIRED,
)


# ── Gate mask ────────────────────────────────────────────────────────────────

def _hsv_red_mask(hsv: np.ndarray) -> np.ndarray:
    m1 = cv2.inRange(hsv, np.array(GATE_HSV_LOWER_1), np.array(GATE_HSV_UPPER_1))
    m2 = cv2.inRange(hsv, np.array(GATE_HSV_LOWER_2), np.array(GATE_HSV_UPPER_2))
    mask = cv2.bitwise_or(m1, m2)
    mask[:70,  :] = 0
    mask[620:, :] = 0
    mask[:, :100] = 0
    return mask


# ── Ground path-dot detection (path accuracy) ─────────────────────────────────

def _path_dot_color_mask(hsv: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
    """
    Path markers are rendered in whatever colour a given Velocidrone track
    uses — white was the original design assumption, but tracks also use
    red, orange, purple/magenta, or green dots.

    v2 of this function (previous version) used a green-EXCLUSION approach:
    "any sufficiently saturated hue that isn't green". Real footage with a
    steep camera pitch/bank exposed a serious flaw in that: hazy sky near
    a mountain horizon frequently has hue ~90-100 with saturation just
    over 100, which sits OUTSIDE the excluded green band and so matched
    the catch-all — sky was being read as coloured path markers. Worse,
    the ORIGINAL white/light mask (low saturation, high value) matches
    hazy sky directly too, and some fragments of that survived area+
    circularity filtering, becoming false "dots" that actively corrupted
    the deviation reading rather than just diluting it — verified against
    real footage where the two dots actually selected for scoring were
    confirmed sky-haze pixels, not track markers.

    v3 (this version) fixes both:
      1. General coloured dots now use an EXPLICIT WHITELIST of
         marker-plausible hue bands (red, orange/yellow, magenta/purple)
         rather than "anything but green" — the blue/cyan band where sky
         haze actually lives is simply never matched in the first place.
      2. The white/light band gets an additional NEUTRAL-COLOUR check
         using the raw BGR channels: real light-coloured markers render
         close to true grey/white (channels roughly balanced), while sky
         haze consistently carries a cool blue/green cast (blue and green
         channels visibly above red) even at low HSV saturation where hue
         becomes unstable and unreliable to filter on directly.
      3. Green-hued dots keep the same stricter saturation/value floor as
         before (grass is green too, so this band alone can't be widened).

    Any residual false-positive blobs that survive all of the above are
    still filtered out downstream by area + circularity, by an edge-
    connected-background removal pass (see _detect_path_deviation()), and
    at the session level by outlier dilution across many frames.
    """
    mask_white = cv2.inRange(hsv, np.array(PATH_DOT_HSV_LOWER),
                                   np.array(PATH_DOT_HSV_UPPER))

    # Neutral-colour check, applied only to the white/light band: reject
    # pixels with a cool blue or green cast (sky/terrain haze) even though
    # their saturation is low enough to otherwise pass as "white".
    b = frame_bgr[:, :, 0].astype(np.int16)
    g = frame_bgr[:, :, 1].astype(np.int16)
    r = frame_bgr[:, :, 2].astype(np.int16)
    is_neutral = (((b - r) < PATH_DOT_NEUTRAL_MAX_BLUE_RED_DIFF) &
                  ((g - r) < PATH_DOT_NEUTRAL_MAX_GREEN_RED_DIFF))
    mask_white = cv2.bitwise_and(mask_white, (is_neutral.astype(np.uint8) * 255))

    # Explicit marker-hue whitelist — red, orange/yellow, magenta/purple.
    # Deliberately does NOT include the blue/cyan band (roughly hue 86-139)
    # where sky and atmospheric haze actually live.
    mask_red_lo = cv2.inRange(
        hsv, np.array((0, PATH_DOT_COLOR_S_MIN, PATH_DOT_COLOR_V_MIN)),
        np.array((10, 255, 255)))
    mask_red_hi = cv2.inRange(
        hsv, np.array((165, PATH_DOT_COLOR_S_MIN, PATH_DOT_COLOR_V_MIN)),
        np.array((180, 255, 255)))
    mask_orange = cv2.inRange(
        hsv, np.array((11, PATH_DOT_COLOR_S_MIN, PATH_DOT_COLOR_V_MIN)),
        np.array((PATH_DOT_GREEN_HUE_LOW - 1, 255, 255)))
    mask_magenta = cv2.inRange(
        hsv, np.array((140, PATH_DOT_COLOR_S_MIN, PATH_DOT_COLOR_V_MIN)),
        np.array((164, 255, 255)))

    mask_green = cv2.inRange(
        hsv,
        np.array((PATH_DOT_GREEN_HUE_LOW, PATH_DOT_GREEN_S_MIN, PATH_DOT_GREEN_V_MIN)),
        np.array((PATH_DOT_GREEN_HUE_HIGH, 255, 255)),
    )

    return mask_white | mask_red_lo | mask_red_hi | mask_orange | mask_magenta | mask_green


def _remove_edge_connected_background(mask: np.ndarray, min_area: int) -> np.ndarray:
    """
    Removes any connected component that touches the EDGE of the given
    mask (already cropped to the ground search region) and is larger than
    `min_area`. Targets sky/distant-terrain contamination directly: real
    path dots are always small, isolated blobs well within the interior
    of the search region, while sky/mountain background is the only thing
    large enough to span from a region edge. A steep camera pitch/bank can
    expose sky within the configured ground region (see
    _path_dot_color_mask()'s docstring) — this is the second, shape-based
    layer of defence against that, independent of the colour-based one.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    edge_labels = (set(labels[0, :].tolist()) | set(labels[-1, :].tolist()) |
                   set(labels[:, 0].tolist()) | set(labels[:, -1].tolist()))
    edge_labels.discard(0)
    cleaned = mask.copy()
    for lbl in edge_labels:
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == lbl] = 0
    return cleaned


def _detect_path_deviation(frame: np.ndarray) -> Optional[float]:
    """
    Measure how far the marked ground path (row of white/light dots) has
    drifted from the drone's forward heading in this frame.

    Returns horizontal_deviation: 0.0 = dead-centre (on line), ±1.0 = at
    the frame edge (far off line). None when fewer than
    PATH_MIN_DOTS_REQUIRED dots were detected.

    Method
    ------
    1. Threshold the frame for path-marker-coloured blobs — white/light
       dots, plus red/orange/purple/magenta/blue/green (see
       _path_dot_color_mask()) — restricted to the ground region, which
       excludes side HUD panels and the sky/horizon band where clouds and
       mountain snow-caps cause false positives.
    2. Filter blobs by area and circularity to keep only genuine dot markers
       (excludes HUD text, gate structure fragments, terrain texture).
    3. Take the PATH_NEAREST_N dots with the largest y (closest to the
       camera / bottom of frame) — these best represent the immediate
       heading the pilot needs to correct toward.
    4. Compute their area-weighted horizontal centroid, offset from frame
       centre, normalised to the half-width: 0.0 = dots directly ahead
       (on line), ±1.0 = dots at the frame edge (far off line).

    DESIGN HISTORY — trail-slope signal (removed).
    A prior version additionally fit a line through the tracked dots and
    measured how far the path visually swept sideways across the depth of
    field, specifically to catch a pilot who yaws the camera to keep the
    nearest marker centred while flying beside (not along) the path. This
    was found to have a serious, common false-positive: it cannot
    distinguish that specific failure mode from a pilot CORRECTLY
    following a genuinely curving section of track — every turn causes the
    path to visually sweep across the frame as it recedes into the bend,
    exactly like the yaw-evasion pattern it was designed to catch. Since
    curves exist on essentially every track while deliberate yaw-evasion is
    a narrower edge case, this produced false "off path" readings on
    ordinary, correctly-flown turns — including for skilled pilots who were
    genuinely following the path — which is a more damaging failure mode
    than the narrower case the signal was added to catch. It has been
    removed; horizontal deviation is measured by centroid alone.

    A single frame's reading can occasionally be thrown off by an unrelated
    white blob (terrain highlight, distant structure) being mistaken for a
    path dot. Rather than trying to perfectly filter every false positive
    at the single-frame level — which risks discarding genuine readings —
    outlier suppression is done at the session level in scoring.py, which
    averages per-frame quality across the whole lap. Genuine misalignment
    persists across many consecutive frames; single-frame detection
    glitches do not, so they are naturally diluted rather than dominating.

    Returns None when fewer than PATH_MIN_DOTS_REQUIRED dots are found —
    this happens when the ground path is out of view (steep bank, looking
    at sky, mid-gate) and should not be scored as either good or bad.

    ROBUSTNESS: some screen recordings capture the full desktop rather than
    just the game window, leaving the OS taskbar visible at the very bottom
    of the frame. The taskbar's light background can be mistaken for path
    dots. We detect a sharp brightness jump near the bottom of the search
    region (the taskbar's edge) and clip the search region above it.
    """
    h, w = frame.shape[:2]
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    x_lo = int(w * PATH_REGION_X_RANGE[0])
    x_hi = int(w * PATH_REGION_X_RANGE[1])
    y_lo = int(h * PATH_REGION_Y_RANGE[0])
    y_hi = int(h * PATH_REGION_Y_RANGE[1])

    # Guard against OS taskbar / window chrome: scan the last 15% of the
    # frame height for a sharp brightness jump (taskbar background is
    # usually much brighter/flatter than grass). If found, clip y_hi to
    # just above it.
    scan_start = max(y_lo, int(h * 0.85))
    prev_row = gray[scan_start, :].mean() if scan_start < h else None
    if prev_row is not None:
        for y in range(scan_start + 1, min(y_hi + 1, h)):
            cur_row = gray[y, :].mean()
            if cur_row - prev_row > 25:   # sharp brightness step = chrome edge
                y_hi = min(y_hi, y - 2)
                break
            prev_row = cur_row

    mask = _path_dot_color_mask(hsv, frame)

    # Crop to the actual search rectangle (rather than zero-padding a
    # full-frame-sized array) so "touches the edge" is well-defined for
    # the background-removal step below — the sky/terrain contamination
    # this guards against is exactly a large mass spanning from the edge
    # of this rectangle, not from the edge of the full video frame.
    sub_mask = mask[y_lo:y_hi, x_lo:x_hi]
    sub_mask = _remove_edge_connected_background(sub_mask, PATH_DOT_EDGE_BG_MIN_AREA)

    contours, _ = cv2.findContours(
        sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dots = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (PATH_DOT_MIN_AREA < area < PATH_DOT_MAX_AREA):
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < PATH_DOT_MIN_CIRCULARITY:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"] + x_lo   # map back to full-frame coordinates
        cy = M["m01"] / M["m00"] + y_lo
        dots.append((cx, cy, area))

    if len(dots) < PATH_MIN_DOTS_REQUIRED:
        return None

    # Closest dots first (largest y = nearest the camera)
    dots.sort(key=lambda d: -d[1])
    nearest = dots[:PATH_NEAREST_N]

    weight_sum = sum(d[2] for d in nearest)
    if weight_sum <= 0:
        return None

    frame_centre_x = w / 2.0
    weighted_x = sum(d[0] * d[2] for d in nearest) / weight_sum
    deviation = (weighted_x - frame_centre_x) / (w / 2.0)
    deviation = max(-1.0, min(1.0, deviation))

    return float(deviation)


# ── HUD horizon angle ─────────────────────────────────────────────────────────

def _read_horizon_angle(frame: np.ndarray) -> Optional[float]:
    """
    Detect the artificial horizon bar angle from the Velocidrone HUD.
    The horizon bar is displayed in the lower-centre of the screen.
    Returns angle in degrees (-90 to +90), or None if not detectable.

    This replaces the brightness-asymmetry tilt proxy and gives the
    actual roll angle even on overcast or bright ground scenes.
    """
    h, w = frame.shape[:2]

    # Crop to the HUD region where Velocidrone draws the horizon bar.
    # Typical location: lower-centre, roughly 60% down the screen.
    y1 = int(h * 0.55)
    y2 = int(h * 0.80)
    x1 = int(w * 0.30)
    x2 = int(w * 0.70)
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # The horizon bar is a bright (white/yellow) line on dark background.
    # Threshold to isolate bright elements.
    _, binary = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY)

    # Hough line detection
    lines = cv2.HoughLinesP(
        binary, rho=1, theta=np.pi/180,
        threshold=35, minLineLength=50, maxLineGap=12
    )
    if lines is None:
        return None

    # Collect angles of all detected lines
    #
    # cv2.HoughLinesP is documented to return shape (N, 1, 4), and this
    # used to slice lines[:, 0] to get (N, 4) rows of [x1, y1, x2, y2].
    # That assumption isn't safe across every OpenCV build/version — some
    # return (N, 4) directly, in which case [:, 0] silently selects the x1
    # COLUMN instead of each row, and iterating it hands single int32
    # scalars to a 4-value unpack ("cannot unpack non-iterable numpy.int32
    # object"). reshape(-1, 4) normalises either shape to (N, 4) without
    # assuming which one this particular OpenCV build produced.
    angles = []
    for x1l, y1l, x2l, y2l in lines.reshape(-1, 4):
        dx = x2l - x1l
        dy = y2l - y1l
        if abs(dx) < 5:   # ignore vertical lines
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Only consider near-horizontal lines (±45°)
        if abs(angle) <= 45:
            angles.append(angle)

    if not angles:
        return None

    # Return median angle (robust to noise)
    return float(np.median(angles))


# ── Lap OCR ───────────────────────────────────────────────────────────────────

def _ocr_lap_number(frame: np.ndarray) -> Optional[int]:
    if not _TESSERACT_OK:
        return None
    try:
        crop = frame[95:140, 1170:1280]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        up   = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        _, t = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(t, config="--psm 7 --oem 3").strip()
        m = re.search(r"(\d+)\s*/\s*\d+", text)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return None


# ── Speed OCR ─────────────────────────────────────────────────────────────────

def _ocr_speed_kph(frame: np.ndarray) -> Optional[int]:
    """
    Read the Velocidrone "SPEED KPH" HUD readout (bottom-left of the HUD,
    directly below the "SPEED KPH:" label) via OCR.

    Calibrated by directly inspecting real session footage: the numeric
    value sits at pixel region y=[550:606], x=[2:125] on a 1280x720 frame.
    OTSU auto-thresholding (adaptive per-frame) handles the varying
    backgrounds (sky, grass, terrain) behind the semi-transparent HUD text
    far better than a fixed brightness threshold. Morphological closing was
    tested and rejected — it erodes the thin '1' digit stroke, causing
    two-digit speeds starting with '1' to misread as a single trailing
    digit.

    OCR on small HUD text at this resolution is inherently imperfect —
    expect an appreciable single-frame miss/misread rate. Callers should
    NOT trust a single reading; see the debounce-confirmation logic in
    extract_visual_features(), which only accepts a new value once two
    consecutive OCR attempts agree exactly, filtering out one-off
    misreads while still tracking genuine speed changes within a few
    samples.
    """
    if not _TESSERACT_OK:
        return None
    try:
        crop = frame[550:606, 2:125]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        up   = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_LANCZOS4)
        _, t = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t    = cv2.medianBlur(t, 3)
        for psm in (7, 8, 6):
            text = pytesseract.image_to_string(
                t, config=f"--psm {psm} --oem 3 "
                          f"-c tessedit_char_whitelist=0123456789").strip()
            m = re.search(r"(\d{1,3})", text)
            if m:
                val = int(m.group(1))
                if 0 <= val <= 200:   # plausible FPV speed range — reject junk
                    return val
    except Exception:
        pass
    return None


# ── Crash icon detection ─────────────────────────────────────────────────────

def _detect_crash_icon(frame: np.ndarray) -> bool:
    """
    Detect the Velocidrone crash icon: a red square with a white broken-drone
    symbol that appears in the TOP-CENTRE of the HUD when the drone crashes.

    Method
    ------
    1. Crop the top-centre region where the icon always appears:
       - Y: 14% – 30% of frame height
       - X: 46% – 54% of frame width
    2. Convert to HSV and count red pixels (hue 0-15 or 155-180, high sat/val)
    3. If red pixels cover > 10% of the crop → crash icon detected

    Validated against actual Velocidrone crash screenshot:
    - During crash: ~26% red ratio in the scan region
    - During normal flight: 0-3% red ratio (no red objects at that position)

    Resolution-independent: all coordinates are fractions of frame size.
    """
    h, w = frame.shape[:2]

    # Crop to the icon zone (top-centre HUD strip)
    y1 = int(h * 0.14)
    y2 = int(h * 0.30)
    x1 = int(w * 0.46)
    x2 = int(w * 0.54)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Red in HSV spans two hue ranges (wraps around 0/180)
    mask_lo = cv2.inRange(hsv,
                           np.array([0,   100, 100]),
                           np.array([15,  255, 255]))
    mask_hi = cv2.inRange(hsv,
                           np.array([155, 100, 100]),
                           np.array([180, 255, 255]))
    red_pixels = int(np.sum(cv2.bitwise_or(mask_lo, mask_hi) > 0))
    total_pixels = crop.shape[0] * crop.shape[1]

    # Threshold: > 10% of crop region is red = crash icon present
    # (26% measured on actual crash frame; 0-3% on normal flight)
    return (red_pixels / max(total_pixels, 1)) > 0.10


# ── Public API ────────────────────────────────────────────────────────────────

def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    info = {
        "fps":          cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width":        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height":       int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_seconds"] = info["total_frames"] / max(info["fps"], 1)
    cap.release()
    return info


def extract_visual_features(
    video_path:      str,
    sample_interval: int,
    progress_cb=None,
) -> Tuple[List[FrameData], float, float]:
    """
    Sample video at ``sample_interval`` source frames and compute visual
    features for each sampled frame.

    New in v3:
    - horizon_angle from HUD detection (replaces pure tilt proxy)
    - extreme_tilt now uses horizon_angle when available, falls back to
      brightness asymmetry otherwise
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps      = cap.get(cv2.CAP_PROP_FPS)
    total    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    duration = total / max(fps, 1)
    expected = total // sample_interval + 1

    LS = np.array([90,  20, 150])
    US = np.array([140, 255, 255])

    frames:   List[FrameData] = []
    prev_gray = None
    frame_idx = 0
    processed = 0
    cur_lap   = 1

    # Speed OCR debounce state: a new reading is only accepted once two
    # consecutive OCR attempts agree exactly, filtering out one-off
    # misreads while genuine speed changes are confirmed within a few
    # samples. See _ocr_speed_kph()'s docstring for why this is necessary.
    cur_speed:     Optional[float] = None
    pending_speed: Optional[int]   = None

    # Horizon detection: only run every N samples (it's slow)
    HORIZON_INTERVAL = 3

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            ts   = frame_idx / fps

            # Gate proximity
            red_px = int(np.sum(_hsv_red_mask(hsv) > 0))

            # Motion
            motion = 0.0
            if prev_gray is not None:
                motion = float(np.mean(cv2.absdiff(gray, prev_gray)))

            # Sharpness
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            # Tilt proxy (brightness asymmetry — always computed as fallback)
            left_b  = float(np.mean(gray[80:500,  :80]))
            right_b = float(np.mean(gray[80:500, -80:]))
            tilt    = abs(left_b - right_b)

            # HUD horizon angle (more accurate than tilt proxy)
            horizon_angle: Optional[float] = None
            if processed % HORIZON_INTERVAL == 0:
                horizon_angle = _read_horizon_angle(frame)

            # extreme_tilt: prefer horizon angle when available
            if horizon_angle is not None:
                extreme_tilt_flag = abs(horizon_angle) > 35.0  # degrees
            else:
                extreme_tilt_flag = tilt > EXTREME_TILT_THRESHOLD

            # Sky ratio
            sky_mask  = cv2.inRange(hsv[70:400, :], LS, US)
            sky_ratio = float(np.sum(sky_mask > 0)) / (330 * w)

            # Lap OCR
            if processed % LAP_OCR_INTERVAL == 0:
                ocr_lap = _ocr_lap_number(frame)
                if ocr_lap is not None and ocr_lap >= cur_lap:
                    cur_lap = ocr_lap

            # Speed OCR (debounce-confirmed — see _ocr_speed_kph docstring).
            # Even the FIRST reading requires two consecutive matching OCR
            # attempts before being trusted — a single unconfirmed initial
            # misread would otherwise anchor the whole session incorrectly.
            if processed % SPEED_OCR_INTERVAL == 0:
                ocr_speed = _ocr_speed_kph(frame)
                if ocr_speed is not None and ocr_speed != cur_speed:
                    if pending_speed == ocr_speed:
                        cur_speed     = float(ocr_speed)   # confirmed by 2nd match
                        pending_speed = None
                    else:
                        pending_speed = ocr_speed          # awaiting confirmation

            # Crash icon detection (Velocidrone red broken-drone HUD icon)
            crash_icon = _detect_crash_icon(frame)

            # Ground path-dot deviation (path accuracy — horizontal only;
            # vertical/altitude stability is derived from sky_ratio instead,
            # in scoring.py — see _detect_path_deviation()'s docstring)
            path_dev = _detect_path_deviation(frame)

            frames.append(FrameData(
                frame_idx           = frame_idx,
                timestamp           = round(ts, 2),
                red_pixels          = red_px,
                motion              = round(motion, 2),
                sharpness           = round(sharpness, 1),
                tilt                = round(tilt, 1),
                sky_ratio           = round(sky_ratio, 4),
                near_gate           = red_px > GATE_NEAR_THRESHOLD,
                high_motion         = motion > HIGH_MOTION_THRESHOLD,
                extreme_tilt        = extreme_tilt_flag,
                lap_number          = cur_lap,
                horizon_angle       = round(horizon_angle, 1) if horizon_angle is not None else None,
                crash_icon_detected = crash_icon,
                path_deviation      = round(path_dev, 4) if path_dev is not None else None,
                speed_kph           = cur_speed,
            ))

            prev_gray = gray.copy()
            processed += 1

            if progress_cb:
                progress_cb(min(processed / expected, 1.0),
                            f"Frame {frame_idx:,}/{total:,}  {ts:.1f}s  Lap {cur_lap}")

        frame_idx += 1

    cap.release()
    return frames, fps, duration

def compute_visual_instability(frames) -> dict:
    """
    Compute three video-based instability metrics from sampled FrameData.

    These are used to validate and correct the controller control score when
    the video shows instability that the stick data alone misses
    (e.g. throttle oscillation that is smooth in stick position but
    produces visible bobbing in the video).

    Metrics
    -------
    motion_cv        : coefficient of variation of inter-frame motion
                       (std / mean).  Expert < 0.30,  Moderate 0.30–0.50,
                       High > 0.50.

    local_motion_std : mean of rolling 5-frame std of motion values.
                       Measures local speed oscillation — the drone bobbing
                       up and down.  Expert < 3.0,  Moderate 3–8,  High > 8.

    oscillation_rate : fraction of frames where motion changes direction
                       by more than 5 units (alternating high-low pattern).
                       Expert < 5%,  Moderate 5–15%,  High > 15%.

    Returns
    -------
    dict with motion_cv, local_motion_std, oscillation_rate (all floats)
    and combined_penalty (0-1, higher = more instability).
    """
    import numpy as np

    motions = np.array([f.motion for f in frames], dtype=float)
    if len(motions) < 5:
        return {
            "motion_cv":        0.0,
            "local_motion_std": 0.0,
            "oscillation_rate": 0.0,
            "combined_penalty": 0.0,
        }

    # 1. Motion coefficient of variation
    mean_m = float(motions.mean())
    std_m  = float(motions.std())
    cv     = std_m / (mean_m + 1e-6)

    # 2. Local motion std (5-frame rolling window)
    local_stds = []
    for i in range(len(motions) - 4):
        local_stds.append(float(np.std(motions[i:i+5])))
    local_std_mean = float(np.mean(local_stds)) if local_stds else 0.0

    # 3. Oscillation rate — alternating high/low motion pattern
    osc_count = sum(
        1 for i in range(1, len(motions) - 1)
        if (((motions[i] > motions[i-1]) and (motions[i] > motions[i+1])) or
            ((motions[i] < motions[i-1]) and (motions[i] < motions[i+1])))
        and abs(float(motions[i]) - float(motions[i-1])) > 5.0
    )
    osc_rate = osc_count / max(len(motions) - 2, 1)

    # Combined instability penalty (0-1)
    # Each sub-metric is normalised to 0-1 against calibrated thresholds
    cv_pen  = min(1.0, max(0.0, (cv          - 0.20) / 0.35))
    std_pen = min(1.0, max(0.0, (local_std_mean - 2.0) / 8.0))
    osc_pen = min(1.0, max(0.0, (osc_rate    - 0.05) / 0.25))

    combined = 0.40 * cv_pen + 0.35 * std_pen + 0.25 * osc_pen

    return {
        "motion_cv":        round(cv,             4),
        "local_motion_std": round(local_std_mean, 3),
        "oscillation_rate": round(osc_rate,       4),
        "combined_penalty": round(combined,        4),
    }

