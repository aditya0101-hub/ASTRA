"""
controller/logger.py
====================
Records controller stick input to CSV, alongside Velocidrone.

Usage
-----
    python -m controller.logger --output data/controller_logs/s1.csv
    python -m controller.logger --output s1.csv --hz 60
    python -m controller.logger --list            # show attached devices
    python -m controller.logger --find-axes       # live axis readout
    python -m controller.logger --calibrate       # assign axes, save the map

WHAT WENT WRONG WITH THE PREVIOUS VERSION
------------------------------------------
Three real sessions were recorded with the old logger and could not be
compared with each other afterwards. Diagnosis of those files (see the
per-defect notes below) found the recording loop itself was faithful —
it wrote down what SDL reported — but that everything AROUND the loop
made a corrupt recording indistinguishable from a good one:

  1. ONLY THE FOUR MAPPED AXES WERE SAVED. CONTROLLER_AXIS_MAP is a
     hand-written default in config/settings.py, and the tool meant to
     calibrate it (scripts/find_axes.py) cannot accept a keypress on
     Linux at all — it imports msvcrt, swallows the ImportError, and
     silently returns "no key pressed" forever, so no axis can ever be
     assigned or saved. If that map was wrong, the correct signal was
     never written to disk and the session had to be re-flown.
     FIX: every axis the device exposes is now recorded, plus buttons and
     hats. A wrong map becomes a relabelling job on existing data instead
     of a lost session. The four named columns are still written, in the
     same order, so the rest of the pipeline is unaffected.

  2. NO PROVENANCE. The device name was printed to the console and then
     thrown away. Nothing in the CSV said which transmitter produced it,
     which axis map was in force, or what sample rate was achieved — so
     logs from different hardware were silently incomparable.
     FIX: a sidecar "<name>.meta.json" records device identity, the axis
     map used, achieved timing, and the health report below.

  3. NO VALIDATION, EVER. Two of the three logs contained a roll channel
     whose positive half was entirely absent (max exactly +0.0000 across
     thousands of samples — not flying, a clamped channel). The logger
     printed only a row count and exited 0.
     FIX: check_health() inspects every axis at save time and prints
     explicit FAIL/WARN lines. A bad recording is now visible while the
     pilot is still at the sim.

Smaller defects, also fixed:

  4. `except pygame.error: continue` skipped the sleep, turning a
     persistent read error into a 100%-CPU busy loop, and dropped samples
     were never counted. Reads are now counted and reported, and the
     schedule is never skipped.

  5. TIMING DRIFT. `sleep(interval - elapsed)` cannot correct for sleep
     overshoot, so the error accumulated in one direction: all three logs
     landed at 58.8 Hz against a nominal 60 (a consistent 2% deficit).
     Derivatives scale directly with dt, so that feeds straight into the
     control score. Sampling now runs on an absolute deadline schedule
     against a monotonic clock, so overshoot on one sample is corrected
     on the next rather than accumulating.

NOT a defect, checked and cleared: round(value, 4). The hardware grid is
1/1024 ≈ 0.00098 and four decimal places resolve 0.0001, so no two
distinct hardware steps collapse. Precision is kept at 6 dp anyway, since
the raw axis columns are meant to be re-derivable.

STILL OUTSTANDING, NOT FIXED HERE
  scripts/launcher.py carries its OWN copy of this recording loop (class
  ControllerLogger) with the same defects plus `except Exception: pass`,
  and START_RECORDING.bat drives the launcher, not this module. Sessions
  recorded that way get none of the above. ControllerRecorder below is
  written to be reusable from a thread precisely so the launcher can be
  switched over to it.
"""

import argparse
import csv
import json
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

from config.settings import CONTROLLER_AXIS_MAP, CONTROLLER_SAMPLE_HZ

AXES: Tuple[str, ...] = ("throttle", "roll", "pitch", "yaw")

# ── Health-check thresholds ───────────────────────────────────────────────────
# Deliberately loose: these exist to catch a BROKEN channel, not to judge
# flying. Every threshold below was chosen against the three real logs in
# data/training_sessions, where the known-faulty roll channels sat at 0.0%
# minority travel and the healthy ones at 16.9% or better.
HEALTH_DEAD_RANGE      = 0.02   # peak-to-peak below this = channel never moved
HEALTH_DEADBAND        = 0.02   # |value| under this counts as "centred"
HEALTH_MIN_USED        = 0.10   # axis must be deflected this often to be judged
HEALTH_MIN_MINORITY    = 0.02   # ...and this share of it in the minority direction
HEALTH_PINNED_FRACTION = 0.50   # share of samples at an extreme = likely clamped
HEALTH_RATE_TOLERANCE  = 0.05   # achieved vs requested sample rate


# ══════════════════════════════════════════════════════════════════════════════
#  DEVICE
# ══════════════════════════════════════════════════════════════════════════════

def init_pygame() -> None:
    """
    Bring up pygame for joystick use without requiring a window.

    pygame.init() is used rather than joystick.init() alone because the
    event subsystem has to be running: axis state is refreshed by
    SDL_PumpEvents, which is what event.get() drives. A headless machine
    has no video device, and pygame.init() reports that as a failed
    subsystem rather than raising — which is fine here and must not be
    treated as fatal.
    """
    pygame.init()
    pygame.joystick.init()


def list_devices() -> List[dict]:
    """Every attached controller, with the identity fields worth recording."""
    init_pygame()
    out = []
    for i in range(pygame.joystick.get_count()):
        j = pygame.joystick.Joystick(i)
        j.init()
        info = {
            "index":       i,
            "name":        j.get_name(),
            "guid":        getattr(j, "get_guid", lambda: "")(),
            "num_axes":    j.get_numaxes(),
            "num_buttons": j.get_numbuttons(),
            "num_hats":    j.get_numhats(),
        }
        out.append(info)
    return out


def open_controller(index: int = 0) -> Tuple[pygame.joystick.Joystick, dict]:
    """
    Open one controller and return it with its identity.

    Fails loudly and specifically. The old version printed a generic
    "No controller detected" and exited; when several devices are attached
    it silently took device 0, which on a machine with a webcam or a
    gamepad plugged in is not necessarily the transmitter.
    """
    init_pygame()
    count = pygame.joystick.get_count()
    if count == 0:
        raise RuntimeError(
            "No controller detected. Connect the transmitter, put it in "
            "joystick/HID mode, and try again."
        )
    if index >= count:
        names = "\n".join(f"  [{d['index']}] {d['name']}" for d in list_devices())
        raise RuntimeError(
            f"Requested device {index} but only {count} attached:\n{names}"
        )
    joy = pygame.joystick.Joystick(index)
    joy.init()
    info = {
        "index":       index,
        "name":        joy.get_name(),
        "guid":        getattr(joy, "get_guid", lambda: "")(),
        "num_axes":    joy.get_numaxes(),
        "num_buttons": joy.get_numbuttons(),
        "num_hats":    joy.get_numhats(),
    }
    return joy, info


def validate_axis_map(axis_map: Dict[str, int], num_axes: int) -> None:
    """
    Check the axis map against the device BEFORE recording starts.

    The old logger indexed straight into get_axis() with hard-coded
    indices. On a device with fewer axes that raised mid-loop, was caught
    by a bare `except pygame.error: continue`, and span at 100% CPU
    producing an empty file. Catching it up front costs nothing and turns
    a wasted session into a one-line message.
    """
    missing = set(AXES) - set(axis_map)
    if missing:
        raise ValueError(f"CONTROLLER_AXIS_MAP is missing: {sorted(missing)}")

    bad = {n: i for n, i in axis_map.items() if not 0 <= i < num_axes}
    if bad:
        raise ValueError(
            f"CONTROLLER_AXIS_MAP points at axes this device does not have "
            f"({bad}); it reports {num_axes} axes (valid 0..{num_axes - 1}).\n"
            f"Run:  python -m controller.logger --calibrate"
        )

    seen: Dict[int, str] = {}
    for name in AXES:
        idx = axis_map[name]
        if idx in seen:
            raise ValueError(
                f"CONTROLLER_AXIS_MAP maps both '{seen[idx]}' and '{name}' to "
                f"axis {idx}. Two controls cannot share one channel.\n"
                f"Run:  python -m controller.logger --calibrate"
            )
        seen[idx] = name


# ══════════════════════════════════════════════════════════════════════════════
#  RECORDER
# ══════════════════════════════════════════════════════════════════════════════

class ControllerRecorder:
    """
    Samples a controller at a fixed rate and writes CSV + sidecar metadata.

    Usable two ways: run() blocks until Ctrl+C (the CLI path), or
    start()/stop() drive it on a background thread (so scripts/launcher.py
    can share this implementation instead of keeping its own copy).

    `epoch` is a time.time() value shared with whatever else is recording
    — OBS, in the launcher's case — so timestamps line up with the video.
    Scheduling still runs on perf_counter(): a monotonic clock cannot jump
    backwards mid-session the way the wall clock can, and the two are
    reconciled once at startup.
    """

    def __init__(self,
                 output_path: str,
                 sample_hz: int = CONTROLLER_SAMPLE_HZ,
                 axis_map: Optional[Dict[str, int]] = None,
                 device_index: int = 0,
                 record_extras: bool = True):
        self.output_path   = str(output_path)
        self.sample_hz     = int(sample_hz)
        self.axis_map      = dict(axis_map or CONTROLLER_AXIS_MAP)
        self.device_index  = device_index
        self.record_extras = record_extras

        self.rows: List[list] = []
        self.info: dict       = {}
        self.error: str       = ""
        self.read_failures    = 0
        self.disconnected     = False
        self._achieved_hz     = 0.0
        self._wall_start      = 0.0

        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── column layout ────────────────────────────────────────────────────────
    def header(self) -> List[str]:
        """
        The four named columns come first and keep their historical order,
        so controller/features.py load_controller_csv() reads these files
        unchanged (it checks for a REQUIRED_COLUMNS subset, so the extra
        columns after them are ignored by the existing pipeline).

        The ax* columns are the raw truth: every axis the device exposes,
        unmapped and unrenamed. The named columns are copies of four of
        them. That duplication is the point — if the map turns out to be
        wrong, the session is relabelled from the ax* columns rather than
        re-flown.
        """
        cols = ["timestamp_ms", *AXES]
        if not self.record_extras:
            return cols
        cols += [f"ax{i}" for i in range(self.info.get("num_axes", 0))]
        cols += [f"btn{i}" for i in range(self.info.get("num_buttons", 0))]
        for i in range(self.info.get("num_hats", 0)):
            cols += [f"hat{i}x", f"hat{i}y"]
        return cols

    # ── main loop ────────────────────────────────────────────────────────────
    def _run(self, epoch: Optional[float] = None) -> None:
        try:
            joy, self.info = open_controller(self.device_index)
            validate_axis_map(self.axis_map, self.info["num_axes"])
        except (RuntimeError, ValueError) as exc:
            self.error = str(exc)
            return

        n_ax  = self.info["num_axes"]
        n_btn = self.info["num_buttons"] if self.record_extras else 0
        n_hat = self.info["num_hats"]    if self.record_extras else 0
        idx   = [self.axis_map[a] for a in AXES]

        interval        = 1.0 / self.sample_hz
        perf_start      = time.perf_counter()
        self._wall_start = time.time()
        # Timestamps are reported against `epoch` when one is supplied, so a
        # video started at the same moment lines up; otherwise against this
        # recorder's own start.
        offset = (self._wall_start - epoch) if epoch else 0.0

        i = 0
        consecutive_failures = 0
        try:
            while not self._stop.is_set():
                # Absolute deadline, not "sleep the remainder". Overshoot on
                # one sample is absorbed by the next instead of accumulating
                # into the systematic rate deficit the old loop produced.
                deadline = perf_start + i * interval
                now      = time.perf_counter()
                if now < deadline:
                    time.sleep(deadline - now)
                i += 1

                # event.get() drains the queue as well as pumping it, which
                # is what makes device removal observable. The old loop used
                # pump() alone and could not tell a unplugged transmitter
                # from a pilot holding perfectly still.
                for ev in pygame.event.get():
                    if ev.type == pygame.JOYDEVICEREMOVED:
                        self.disconnected = True
                if self.disconnected:
                    self.error = "Controller disconnected during recording"
                    break

                elapsed = time.perf_counter() - perf_start
                ts_ms   = round((elapsed + offset) * 1000)

                try:
                    axis_vals = [joy.get_axis(k) for k in range(n_ax)]
                    btn_vals  = [joy.get_button(k) for k in range(n_btn)]
                    hat_vals  = [joy.get_hat(k) for k in range(n_hat)]
                    consecutive_failures = 0
                except pygame.error:
                    # Counted, never silent, and the schedule is NOT skipped.
                    self.read_failures   += 1
                    consecutive_failures += 1
                    if consecutive_failures >= self.sample_hz:
                        self.error = ("Controller stopped responding "
                                      f"({self.read_failures} failed reads)")
                        break
                    continue

                row = [ts_ms] + [round(axis_vals[k], 6) for k in idx]
                if self.record_extras:
                    row += [round(v, 6) for v in axis_vals]
                    row += list(btn_vals)
                    for hx, hy in hat_vals:
                        row += [hx, hy]
                self.rows.append(row)

        except KeyboardInterrupt:
            pass
        finally:
            total = time.perf_counter() - perf_start
            self._achieved_hz = (len(self.rows) / total) if total > 0 else 0.0
            try:
                pygame.joystick.quit()
                pygame.quit()
            except Exception:
                pass

    # ── threading API (for scripts/launcher.py) ──────────────────────────────
    def start(self, epoch: Optional[float] = None) -> None:
        self._thread = threading.Thread(target=self._run, args=(epoch,),
                                        daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.save()

    def run(self, epoch: Optional[float] = None) -> dict:
        """Blocking record until Ctrl+C, then save."""
        self._run(epoch)
        return self.save()

    # ── output ───────────────────────────────────────────────────────────────
    def save(self) -> dict:
        report = check_health(self.rows, self.header(), self.axis_map,
                              self.sample_hz, self._achieved_hz)

        out = Path(self.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(self.header())
            w.writerows(self.rows)

        meta = {
            "recorded_utc":   time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime(self._wall_start)),
            "wall_start":     self._wall_start,
            "device":         self.info,
            "axis_map":       self.axis_map,
            "requested_hz":   self.sample_hz,
            "achieved_hz":    round(self._achieved_hz, 3),
            "samples":        len(self.rows),
            "duration_s":     round(self.rows[-1][0] / 1000, 2) if self.rows else 0.0,
            "read_failures":  self.read_failures,
            "disconnected":   self.disconnected,
            "error":          self.error,
            "record_extras":  self.record_extras,
            "platform":       platform.platform(),
            "python":         sys.version.split()[0],
            "pygame":         pygame.version.ver,
            "sdl":            ".".join(str(x) for x in pygame.get_sdl_version()),
            "health":         report,
        }
        meta_path = out.with_suffix(out.suffix + ".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2))
        report["_meta_path"] = str(meta_path)
        report["_csv_path"]  = str(out)
        return report


# ══════════════════════════════════════════════════════════════════════════════
#  HEALTH CHECK
# ══════════════════════════════════════════════════════════════════════════════

def check_health(rows: Sequence[Sequence], header: Sequence[str],
                 axis_map: Dict[str, int], requested_hz: int,
                 achieved_hz: float) -> dict:
    """
    Inspect a finished recording and say plainly whether it is usable.

    This is the check whose absence let two unusable sessions sit on disk
    looking exactly like good ones. It judges the SIGNAL, never the
    flying: a channel that never moved, or that only ever travels one side
    of centre, is broken hardware or a wrong map — no pilot input produces
    it. How smoothly someone flew is the scorer's business, not this.
    """
    issues: List[str] = []
    axis_stats: Dict[str, dict] = {}

    if not rows:
        return {"ok": False, "axes": {}, "issues": ["No samples recorded."],
                "requested_hz": requested_hz, "achieved_hz": round(achieved_hz, 2),
                "samples": 0}

    col = {name: k for k, name in enumerate(header)}

    for name in AXES:
        vals = [r[col[name]] for r in rows]
        n    = len(vals)
        lo, hi = min(vals), max(vals)
        span   = hi - lo
        pos    = sum(1 for v in vals if v >  HEALTH_DEADBAND) / n
        neg    = sum(1 for v in vals if v < -HEALTH_DEADBAND) / n
        used   = pos + neg
        minority = (min(pos, neg) / used) if used > 0 else 0.0
        at_zero  = sum(1 for v in vals if v == 0.0) / n
        pinned   = max(sum(1 for v in vals if v == hi),
                       sum(1 for v in vals if v == lo)) / n

        verdict = "ok"
        if span < HEALTH_DEAD_RANGE:
            verdict = "DEAD"
            issues.append(
                f"{name} (axis {axis_map[name]}) never moved — peak-to-peak "
                f"{span:.4f}. Wrong axis index, or the channel is not "
                f"connected. Run --calibrate.")
        # Throttle is a non-centring control and is one-sided by nature, so
        # the minority-travel test does not apply to it.
        elif name != "throttle" and used >= HEALTH_MIN_USED \
                and minority < HEALTH_MIN_MINORITY:
            verdict = "ONE-SIDED"
            issues.append(
                f"{name} (axis {axis_map[name]}) is deflected on "
                f"{used*100:.0f}% of samples but {minority*100:.1f}% of that "
                f"is in the minority direction — range [{lo:+.4f},{hi:+.4f}]. "
                f"Half the travel is missing: check transmitter endpoints/"
                f"subtrim and the OS joystick calibration.")
        elif pinned > HEALTH_PINNED_FRACTION:
            verdict = "PINNED"
            issues.append(
                f"{name} (axis {axis_map[name]}) sits at one extreme for "
                f"{pinned*100:.0f}% of the session — likely clamped.")

        axis_stats[name] = {
            "axis_index": axis_map[name], "min": round(lo, 4), "max": round(hi, 4),
            "span": round(span, 4), "used_share": round(used, 4),
            "minority_share": round(minority, 4), "exact_zero_share": round(at_zero, 4),
            "pinned_share": round(pinned, 4), "verdict": verdict,
        }

    if requested_hz > 0 and achieved_hz > 0:
        drift = abs(achieved_hz - requested_hz) / requested_hz
        if drift > HEALTH_RATE_TOLERANCE:
            issues.append(
                f"Sample rate {achieved_hz:.1f} Hz against {requested_hz} Hz "
                f"requested ({drift*100:.1f}% off). Timestamps are still "
                f"correct — the scorer derives dt from them — but the machine "
                f"could not keep up.")

    return {
        "ok": not issues,
        "axes": axis_stats,
        "issues": issues,
        "requested_hz": requested_hz,
        "achieved_hz": round(achieved_hz, 2),
        "samples": len(rows),
    }


def print_health(report: dict) -> None:
    print()
    print(f"  {'channel':<10}{'axis':>5}{'min':>10}{'max':>10}"
          f"{'used':>8}{'minority':>10}{'@zero':>8}   verdict")
    for name, s in report.get("axes", {}).items():
        print(f"  {name:<10}{s['axis_index']:>5}{s['min']:>10.4f}{s['max']:>10.4f}"
              f"{s['used_share']*100:>7.0f}%{s['minority_share']*100:>9.1f}%"
              f"{s['exact_zero_share']*100:>7.0f}%   {s['verdict']}")
    print(f"\n  {report['samples']:,} samples at {report['achieved_hz']} Hz "
          f"(requested {report['requested_hz']})")
    if report.get("issues"):
        print("\n  PROBLEMS FOUND — this recording is probably not usable:")
        for msg in report["issues"]:
            print(f"    * {msg}")
    else:
        print("\n  All channels look healthy.")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  KEYBOARD  (cross-platform — the reason scripts/find_axes.py is inert here)
# ══════════════════════════════════════════════════════════════════════════════

class KeyReader:
    """
    Non-blocking single-keypress reader that works on Linux/macOS as well
    as Windows.

    scripts/find_axes.py does this Windows-only: it imports msvcrt inside
    a try, swallows the ImportError on every other platform, and then
    returns "no key" forever — so its calibration UI renders perfectly and
    can never be used. Here POSIX gets a raw-mode termios path, and the
    terminal is always restored, including on exception.
    """

    def __init__(self) -> None:
        self.windows = (platform.system() == "Windows")
        self._fd = None
        self._saved = None

    def __enter__(self) -> "KeyReader":
        if not self.windows:
            import termios, tty
            self._fd    = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if not self.windows and self._saved is not None:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def get(self) -> str:
        if self.windows:
            import msvcrt
            if msvcrt.kbhit():
                try:
                    return msvcrt.getch().decode("utf-8", "ignore").upper()
                except Exception:
                    return ""
            return ""
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).upper()
        return ""


# ══════════════════════════════════════════════════════════════════════════════
#  AXIS DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════

def find_axes(joy: pygame.joystick.Joystick = None) -> None:
    """
    Print live axis values so the pilot can see which index moves.

    Signature kept from the previous version (it took an already-open
    joystick) but the argument is now optional, so it can be called
    directly. Read-only — use calibrate() to actually save a map.
    """
    if joy is None:
        joy, _ = open_controller(0)
    n = joy.get_numaxes()
    print(f"\nController: {joy.get_name()}")
    print(f"Axes: {n}   Buttons: {joy.get_numbuttons()}   "
          f"Hats: {joy.get_numhats()}")
    print("\nMove each stick to identify its axis index. Ctrl+C to exit.\n")
    try:
        while True:
            pygame.event.get()
            line = "  ".join(f"A{i}:{joy.get_axis(i):+.3f}" for i in range(n))
            print(f"\r{line}  ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def calibrate(device_index: int = 0,
              settings_path: Optional[str] = None) -> Optional[Dict[str, int]]:
    """
    Assign each control to an axis index and write CONTROLLER_AXIS_MAP.

    Works on every platform, unlike scripts/find_axes.py. Detects the axis
    currently moving most, and the pilot presses T/R/P/Y to claim it.
    """
    joy, info = open_controller(device_index)
    n = info["num_axes"]
    assign: Dict[str, Optional[int]] = {a: None for a in AXES}
    KEYS = {"T": "throttle", "R": "roll", "P": "pitch", "Y": "yaw"}

    print(f"\nController: {info['name']}   ({n} axes)")
    print("Move ONE stick at a time; the axis that moves is highlighted.")
    print("  T=throttle  R=roll  P=pitch  Y=yaw   S=save  Q=quit\n")

    prev   = [joy.get_axis(i) for i in range(n)]
    active = None
    try:
        with KeyReader() as keys:
            while True:
                pygame.event.get()
                vals   = [joy.get_axis(i) for i in range(n)]
                deltas = [abs(vals[i] - prev[i]) for i in range(n)]
                if deltas and max(deltas) > 0.03:
                    active = deltas.index(max(deltas))
                prev = vals

                claimed = {i: nm for nm, i in assign.items() if i is not None}
                cells = []
                for i in range(n):
                    tag = claimed.get(i, "")
                    mark = "*" if i == active else " "
                    cells.append(f"{mark}A{i}:{vals[i]:+.2f}{('='+tag[:3]) if tag else ''}")
                print("\r" + " ".join(cells) + "   ", end="", flush=True)

                k = keys.get()
                if k in KEYS and active is not None:
                    for nm in assign:
                        if assign[nm] == active:
                            assign[nm] = None
                    assign[KEYS[k]] = active
                    print(f"\n  axis {active} -> {KEYS[k]}")
                elif k == "S":
                    if any(v is None for v in assign.values()):
                        missing = [a for a, v in assign.items() if v is None]
                        print(f"\n  not yet assigned: {', '.join(missing)}")
                        continue
                    break
                elif k == "Q":
                    print("\n  quit — nothing saved.")
                    return None
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n  interrupted — nothing saved.")
        return None
    finally:
        pygame.quit()

    result = {a: int(assign[a]) for a in AXES}
    path = Path(settings_path or
                Path(__file__).resolve().parent.parent / "config" / "settings.py")
    block = ("CONTROLLER_AXIS_MAP   = {"
             + ", ".join(f'"{a}": {result[a]}' for a in AXES) + "}")
    try:
        import re
        text = path.read_text(encoding="utf-8")
        pattern = r"CONTROLLER_AXIS_MAP\s*=\s*\{[^}]*\}"
        if re.search(pattern, text):
            path.write_text(re.sub(pattern, block, text), encoding="utf-8")
            print(f"\n  saved to {path}\n    {block}\n")
        else:
            print(f"\n  could not find CONTROLLER_AXIS_MAP in {path}; add:\n"
                  f"    {block}\n")
    except OSError as exc:
        print(f"\n  could not write {path}: {exc}\n    {block}\n")
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC ENTRY POINT  (name and signature preserved — controller/__init__.py
#  imports log_controller, and scripts/launcher.py relies on the same shape)
# ══════════════════════════════════════════════════════════════════════════════

def log_controller(output_path: str,
                   sample_hz: int = CONTROLLER_SAMPLE_HZ,
                   axis_map: dict = CONTROLLER_AXIS_MAP,
                   device_index: int = 0,
                   record_extras: bool = True,
                   epoch: Optional[float] = None) -> dict:
    """
    Record until Ctrl+C, then write the CSV, the sidecar metadata and a
    health report. Returns the report.
    """
    rec = ControllerRecorder(output_path, sample_hz, axis_map,
                             device_index, record_extras)
    try:
        joy, info = open_controller(device_index)
        validate_axis_map(axis_map, info["num_axes"])
        print(f"Recording from : {info['name']}")
        print(f"Axes/buttons   : {info['num_axes']} / {info['num_buttons']}")
        print(f"Axis map       : " +
              ", ".join(f"{a}=A{axis_map[a]}" for a in AXES))
        print(f"Sample rate    : {sample_hz} Hz")
        print(f"Output         : {output_path}")
        print("\nPress Ctrl+C to stop and save.\n")
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    report = rec.run(epoch)
    if rec.error:
        print(f"\nWARNING: {rec.error}")
    print(f"\nSaved {report['samples']:,} rows -> {report.get('_csv_path')}")
    print(f"Metadata          -> {report.get('_meta_path')}")
    print_health(report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Controller input logger")
    ap.add_argument("--output", help="destination CSV path")
    ap.add_argument("--hz", type=int, default=CONTROLLER_SAMPLE_HZ,
                    help=f"sample rate (default {CONTROLLER_SAMPLE_HZ})")
    ap.add_argument("--device", type=int, default=0, help="controller index")
    ap.add_argument("--list", action="store_true", help="list controllers")
    ap.add_argument("--find-axes", action="store_true", help="live axis readout")
    ap.add_argument("--calibrate", action="store_true",
                    help="assign axes and save CONTROLLER_AXIS_MAP")
    ap.add_argument("--no-extras", action="store_true",
                    help="record only the four mapped axes (not recommended: "
                         "a wrong axis map then costs you the whole session)")
    args = ap.parse_args()

    # Every device-touching path funnels through here so a missing or
    # mis-mapped controller produces the same one-line message the
    # recording path already gave, rather than a traceback.
    try:
        if args.list:
            devices = list_devices()
            if not devices:
                print("No controllers detected. Connect the transmitter and "
                      "put it in joystick/HID mode.")
                return
            for d in devices:
                print(f"[{d['index']}] {d['name']}  axes={d['num_axes']} "
                      f"buttons={d['num_buttons']} hats={d['num_hats']} "
                      f"guid={d['guid']}")
            return
        if args.calibrate:
            calibrate(args.device)
            return
        if args.find_axes:
            find_axes()
            return
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    if not args.output:
        ap.error("--output is required when recording")

    log_controller(args.output, args.hz, CONTROLLER_AXIS_MAP,
                   args.device, not args.no_extras)


if __name__ == "__main__":
    main()
