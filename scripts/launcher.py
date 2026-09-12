"""
scripts/launcher.py
===================
Starts OBS screen recording AND controller input logging simultaneously.

If OBS WebSocket is not enabled, the script WAITS and retries instead
of exiting immediately — guiding the user step by step.
"""

import os, sys, time, json, argparse, threading, csv, socket
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CONTROLLER_AXIS_MAP, CONTROLLER_SAMPLE_HZ

try:
    from config.settings import OBS_HOST, OBS_PORT, OBS_PASSWORD
except ImportError:
    OBS_HOST, OBS_PORT, OBS_PASSWORD = "localhost", 4455, ""

OBS_HOST     = os.getenv("OBS_HOST",     str(OBS_HOST))
OBS_PORT     = int(os.getenv("OBS_PORT", str(OBS_PORT)))
OBS_PASSWORD = os.getenv("OBS_PASSWORD", str(OBS_PASSWORD))

# Windows ANSI colour support
if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(
        ctypes.windll.kernel32.GetStdHandle(-11), 7)

G  = "\033[92m";  Y = "\033[93m";  R = "\033[91m"
B  = "\033[94m";  W = "\033[97m";  NC = "\033[0m"


# ══════════════════════════════════════════════════════════════════════════════
#  TCP-LEVEL PORT CHECK
# ══════════════════════════════════════════════════════════════════════════════

def _port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    """Return True if something is listening on host:port at TCP level."""
    try:
        s = socket.create_connection((host, port), timeout=timeout)
        s.close()
        return True
    except (ConnectionRefusedError, OSError):
        return False


def _find_obs_port() -> tuple:
    """
    Try ports 4455 (v5) and 4444 (v4).
    Returns (port, legacy_bool) of the first open port, or (None, None).
    """
    for port, legacy in [(4455, False), (4444, True)]:
        if _port_open(OBS_HOST, port):
            return port, legacy
    return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  OBS CONNECTION  (with retry loop)
# ══════════════════════════════════════════════════════════════════════════════

def _obs_lib_ok() -> bool:
    try:
        import obswebsocket  # noqa
        return True
    except ImportError:
        return False


def obs_connect_with_retry() -> tuple:
    """
    Try to connect to OBS WebSocket.
    If the port is closed (WebSocket not enabled), print clear
    instructions and keep retrying every 5 seconds until it works.
    Returns (client, port_used, legacy_flag).
    """
    from obswebsocket import obsws

    attempt = 0
    while True:
        attempt += 1

        # 1. TCP-level check first — tells us WHY it failed
        port, legacy = _find_obs_port()

        if port is None:
            # Nothing listening on either port
            if attempt == 1:
                print(f"\n{R}  ✗ OBS WebSocket port is closed on both 4455 and 4444.{NC}")
                print(f"\n{Y}  ── HOW TO FIX ──────────────────────────────────────{NC}")
                print(f"  1. Switch to the OBS Studio window")
                print(f"  2. Click:  Tools  →  WebSocket Server Settings")
                print(f"  3. Tick:   ✅  Enable WebSocket server")
                print(f"  4. Port:   4455   (leave as default)")
                print(f"  5. Password:  leave blank")
                print(f"  6. Click:  OK")
                print(f"{Y}  ────────────────────────────────────────────────────{NC}")
                print()
            print(f"  Waiting for OBS WebSocket to open... "
                  f"(attempt {attempt})", end="\r", flush=True)
            time.sleep(5)
            continue

        # 2. Port is open — now try the WebSocket handshake
        print(f"\n{G}  ✓ Port {port} is open{NC}")
        try:
            cl = obsws(
                host     = OBS_HOST,
                port     = port,
                password = OBS_PASSWORD,
                legacy   = legacy,
                timeout  = 10,
            )
            cl.connect()
            proto = "v4 (legacy)" if legacy else "v5"
            print(f"{G}  ✓ Connected to OBS WebSocket ({proto}){NC}")
            return cl, port, legacy

        except Exception as e:
            err = str(e)

            # Wrong password
            if "Authentication" in err or "password" in err.lower() or "auth" in err.lower():
                print(f"\n{R}  ✗ OBS rejected the connection — wrong password.{NC}")
                print(f"\n{Y}  ── HOW TO FIX ──────────────────────────────────────{NC}")
                print(f"  Option A (easiest):")
                print(f"    In OBS: Tools → WebSocket Server Settings")
                print(f"    Clear the password field → click OK")
                print(f"  Option B:")
                print(f"    Open  config\\settings.py")
                print(f"    Set   OBS_PASSWORD = \"your_obs_password\"")
                print(f"{Y}  ────────────────────────────────────────────────────{NC}")
                print()
                print(f"  Retrying in 5 s... (attempt {attempt})", end="\r", flush=True)
                time.sleep(5)
                continue

            # Any other handshake error
            print(f"\n{Y}  ⚠ Port open but handshake failed: {err}{NC}")
            print(f"  Retrying in 5 s... (attempt {attempt})", end="\r", flush=True)
            time.sleep(5)


# ══════════════════════════════════════════════════════════════════════════════
#  OBS START / STOP
# ══════════════════════════════════════════════════════════════════════════════

def obs_start_recording(client, session_dir: str) -> None:
    from obswebsocket import requests as obs_req

    # Try to set the output folder (OBS 28+ v5)
    try:
        client.call(obs_req.SetRecordDirectory(
            recordDirectory=session_dir))
        print(f"{G}  ✓ OBS output folder → {session_dir}{NC}")
    except Exception:
        print(f"{Y}  ⚠ Could not set OBS output folder automatically.{NC}")
        print(f"    Set it manually: OBS → Settings → Output → Recording Path")

    # StartRecord (v5 OBS 28+) or StartRecording (v4 OBS 27)
    started = False
    for req_name in ("StartRecord", "StartRecording"):
        try:
            req_cls = getattr(obs_req, req_name)
            client.call(req_cls())
            print(f"{G}  ✓ OBS recording started  [{req_name}]{NC}")
            started = True
            break
        except Exception:
            continue

    if not started:
        raise RuntimeError(
            "OBS connected but could not start recording.\n"
            "Make sure OBS has a valid recording output configured:\n"
            "  Settings → Output → Recording"
        )


def obs_stop_recording(client) -> None:
    from obswebsocket import requests as obs_req
    for req_name in ("StopRecord", "StopRecording"):
        try:
            client.call(getattr(obs_req, req_name)())
            break
        except Exception:
            continue
    try:
        client.disconnect()
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  CONTROLLER LOGGER
# ══════════════════════════════════════════════════════════════════════════════

# The duplicate ControllerLogger that used to live here has been removed.
# It was a second, divergent copy of the recording loop, and every defect
# diagnosed in the old controller/logger.py was present in it as well —
# plus `except Exception: pass`, which swallowed axis-read errors entirely.
# Since START_RECORDING.bat drives THIS file, that copy is what actually
# produced the sessions in data/training_sessions; fixing only the module
# would have changed nothing about what gets recorded.
#
# controller.logger.ControllerRecorder is now the single implementation.
# It exposes the same start(epoch) / stop() / .error surface this launcher
# already used, and additionally records every axis, button and hat, writes
# a sidecar .meta.json with device provenance, samples on an absolute
# deadline schedule, and health-checks the result before it is trusted.
#
# Imported from the submodule rather than the package so that recording
# never depends on OpenCV (see controller/__init__.py).
from controller.logger import ControllerRecorder, print_health


# ══════════════════════════════════════════════════════════════════════════════
#  SYNC METADATA
# ══════════════════════════════════════════════════════════════════════════════

def write_sync_meta(folder, session_name, epoch, ctrl_path):
    meta = {
        "session_name":    session_name,
        "start_epoch":     epoch,
        "start_iso":       datetime.fromtimestamp(epoch).isoformat(),
        "controller_path": ctrl_path,
        "sync_offset_ms":  0,
    }
    path = os.path.join(folder, "session_meta.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    return path


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LAUNCHER
# ══════════════════════════════════════════════════════════════════════════════

def run_launcher(session_name=None, obs_only=False, ctrl_only=False):

    ts           = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = session_name or f"session_{ts}"
    session_dir  = PROJECT_ROOT / "data" / "sessions" / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    ctrl_path    = str(session_dir / f"{session_name}_controller.csv")

    print(f"\n{B}{'═'*62}{NC}")
    print(f"{B}{W}  DRONE PILOT PERFORMANCE ANALYZER — SESSION LAUNCHER{NC}")
    print(f"{B}{'═'*62}{NC}")
    print(f"  Session : {W}{session_name}{NC}")
    print(f"  Folder  : {session_dir}")
    print(f"  Ctrl CSV: {os.path.basename(ctrl_path)}")
    print()

    obs_client  = None
    ctrl_logger = None

    # ── Pre-flight: OBS library ────────────────────────────────────────────
    if not ctrl_only:
        if not _obs_lib_ok():
            print(f"{R}  ERROR: obs-websocket-py not installed.{NC}")
            print(f"  Run: pip install obs-websocket-py")
            sys.exit(1)

        # This call WAITS and retries until OBS WebSocket is reachable
        print(f"  Connecting to OBS ({OBS_HOST}:{OBS_PORT})...")
        obs_client, actual_port, legacy = obs_connect_with_retry()

    # ── Pre-flight: controller ─────────────────────────────────────────────
    if not obs_only:
        # Pre-flight through the SAME helpers the recorder uses, so the
        # launcher cannot disagree with it about which device is opened or
        # whether the axis map fits that device.
        #
        # Validating the map HERE, before the countdown, is the point: the
        # recorder rejects a bad map too, but by then the pilot has already
        # flown and the CSV is empty. A map that points at axes the
        # transmitter does not have must cost a message, not a session.
        try:
            from controller.logger import open_controller, validate_axis_map
        except ImportError:
            print(f"{R}  ERROR: pygame not installed.{NC}")
            print("  Run: pip install pygame")
            sys.exit(1)
        try:
            _joy, _info = open_controller(0)
            validate_axis_map(CONTROLLER_AXIS_MAP, _info["num_axes"])
            print(f"{G}  ✓ Controller: {_info['name']}  "
                  f"({_info['num_axes']} axes, {_info['num_buttons']} buttons){NC}")
            print(f"{G}    Axis map: " +
                  ", ".join(f"{a}=A{CONTROLLER_AXIS_MAP[a]}"
                            for a in ("throttle", "roll", "pitch", "yaw")) + NC)
        except (RuntimeError, ValueError) as exc:
            print(f"{R}  ERROR: {exc}{NC}")
            if obs_client:
                try: obs_client.disconnect()
                except Exception: pass
            sys.exit(1)

    # ── Countdown ──────────────────────────────────────────────────────────
    print(f"\n{Y}  Both recordings start in...{NC}")
    for i in (3, 2, 1):
        print(f"    {W}{i}...{NC}", flush=True)
        time.sleep(1)

    # ══════════════════════════════════════════════════════════════════════
    #  SIMULTANEOUS START
    # ══════════════════════════════════════════════════════════════════════
    shared_epoch = time.time()
    print(f"\n{G}  ▶  RECORDING STARTED "
          f"[{datetime.fromtimestamp(shared_epoch).strftime('%H:%M:%S')}]{NC}\n")

    if obs_client:
        try:
            obs_start_recording(obs_client, str(session_dir))
        except RuntimeError as e:
            print(f"{R}  OBS recording could not start:{NC}")
            print(f"  {e}")
            try: obs_client.disconnect()
            except Exception: pass
            sys.exit(1)

    if not obs_only:
        ctrl_logger = ControllerRecorder(
            ctrl_path,
            sample_hz=CONTROLLER_SAMPLE_HZ,
            axis_map=CONTROLLER_AXIS_MAP,
            # Record every axis/button/hat, not just the four mapped ones, so
            # a wrong CONTROLLER_AXIS_MAP can be corrected against the saved
            # raw columns instead of costing the pilot the whole session.
            record_extras=True,
        )
        ctrl_logger.start(shared_epoch)
        print(f"{G}  ✓ Controller logging started ({CONTROLLER_SAMPLE_HZ} Hz){NC}")

    # ── Fly ────────────────────────────────────────────────────────────────
    print()
    print(f"  {Y}{'─'*50}{NC}")
    print(f"  {W}  Fly your session now.{NC}")
    print(f"  {W}  Press  Enter  when finished.{NC}")
    print(f"  {Y}{'─'*50}{NC}\n")

    try:
        input()
    except KeyboardInterrupt:
        pass

    # ══════════════════════════════════════════════════════════════════════
    #  SIMULTANEOUS STOP
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{G}  ■  RECORDING STOPPED "
          f"[{datetime.now().strftime('%H:%M:%S')}]{NC}\n")

    if obs_client:
        obs_stop_recording(obs_client)
        print(f"{G}  ✓ OBS recording stopped{NC}")

    if ctrl_logger:
        report = ctrl_logger.stop()
        if ctrl_logger.error:
            print(f"{R}  Controller warning: {ctrl_logger.error}{NC}")
        print(f"{G}  ✓ Controller: {report['samples']:,} rows "
              f"({report['achieved_hz']:.1f} Hz) → {ctrl_path}{NC}")
        # Print the per-channel verdicts HERE, while the pilot is still at
        # the sim. A dead or one-sided channel is only cheap to fix before
        # they get up; two of the three existing sessions contain a roll
        # channel with half its travel missing and nothing said so.
        print_health(report)
        if not report["ok"]:
            print(f"{R}  ⚠  This recording has channel problems — see above. "
                  f"Fix the controller and re-record before analysing.{NC}")

    meta_path = write_sync_meta(
        str(session_dir), session_name, shared_epoch, ctrl_path)
    print(f"{G}  ✓ Sync metadata: {meta_path}{NC}")

    duration = round(time.time() - shared_epoch)
    m, s     = divmod(duration, 60)
    print(f"\n  {'─'*58}")
    print(f"  Duration      : {m:02d}:{s:02d}")
    print(f"  Session folder: {session_dir}")
    print(f"\n  {W}Next steps:{NC}")
    print(f"  1. Find your OBS recording (shown in OBS status bar).")
    print(f"  2. Copy it into:  {session_dir}")
    print(f"  3. Double-click START_DASHBOARD.bat")
    print(f"  4. Upload both files from the session folder.")
    print(f"  {'─'*58}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simultaneous OBS + controller session launcher")
    parser.add_argument("--session-name", default=None)
    parser.add_argument("--obs-only",  action="store_true")
    parser.add_argument("--ctrl-only", action="store_true")
    args = parser.parse_args()
    run_launcher(args.session_name, args.obs_only, args.ctrl_only)
