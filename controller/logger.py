"""
controller/logger.py
====================
Records raw controller stick inputs to a CSV file in real time using pygame.
Run this script ALONGSIDE Velocidrone to capture controller data.

Usage
-----
    python -m controller.logger --output data/controller_logs/session1.csv
    python -m controller.logger --output session.csv --hz 60
"""

import pygame
import csv
import time
import argparse
import sys
from pathlib import Path

from config.settings import CONTROLLER_AXIS_MAP, CONTROLLER_SAMPLE_HZ


def find_axes(joy: pygame.joystick.Joystick) -> None:
    """
    Print live axis readings so the user can identify which axis
    index corresponds to throttle, roll, pitch, and yaw.
    Press Ctrl+C to exit.
    """
    print(f"\nController: {joy.get_name()}")
    print(f"Number of axes: {joy.get_numaxes()}")
    print("\nMove each stick to identify axis indices.")
    print("Press Ctrl+C when done.\n")
    try:
        while True:
            pygame.event.pump()
            readings = "  ".join(
                f"Axis {i}: {joy.get_axis(i):+.3f}"
                for i in range(joy.get_numaxes())
            )
            print(f"\r{readings}  ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def log_controller(output_path: str, sample_hz: int = CONTROLLER_SAMPLE_HZ,
                   axis_map: dict = CONTROLLER_AXIS_MAP) -> None:
    """
    Record controller inputs to CSV at ``sample_hz`` Hz.
    Press Ctrl+C to stop recording and save.

    Parameters
    ----------
    output_path : destination CSV file path
    sample_hz   : samples per second (default 60)
    axis_map    : dict mapping axis names to joystick axis indices
    """
    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() == 0:
        print("ERROR: No controller detected. Connect your transmitter "
              "and try again.")
        sys.exit(1)

    joy = pygame.joystick.Joystick(0)
    joy.init()
    print(f"Recording from: {joy.get_name()}")
    print(f"Sample rate: {sample_hz} Hz")
    print(f"Output file: {output_path}")
    print("Press Ctrl+C to stop and save.\n")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    interval  = 1.0 / sample_hz
    start     = time.time()
    rows      = []

    try:
        while True:
            loop_start = time.time()
            pygame.event.pump()

            timestamp_ms = round((time.time() - start) * 1000)
            try:
                throttle = joy.get_axis(axis_map["throttle"])
                roll     = joy.get_axis(axis_map["roll"])
                pitch    = joy.get_axis(axis_map["pitch"])
                yaw      = joy.get_axis(axis_map["yaw"])
            except pygame.error as e:
                print(f"Warning: axis read error — {e}")
                continue

            rows.append([timestamp_ms,
                         round(throttle, 4),
                         round(roll,     4),
                         round(pitch,    4),
                         round(yaw,      4)])

            elapsed = time.time() - loop_start
            sleep   = max(0.0, interval - elapsed)
            time.sleep(sleep)

    except KeyboardInterrupt:
        pass

    finally:
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ms", "throttle", "roll",
                             "pitch", "yaw"])
            writer.writerows(rows)
        duration = rows[-1][0] / 1000 if rows else 0
        print(f"\nSaved {len(rows):,} rows "
              f"({duration:.1f} s) → {output_path}")
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-time controller input logger"
    )
    parser.add_argument("--output", required=True,
                        help="Output CSV file path")
    parser.add_argument("--hz", type=int, default=CONTROLLER_SAMPLE_HZ,
                        help=f"Sample rate in Hz (default {CONTROLLER_SAMPLE_HZ})")
    parser.add_argument("--find-axes", action="store_true",
                        help="Print live axis readings to identify indices")
    args = parser.parse_args()

    if args.find_axes:
        pygame.init()
        pygame.joystick.init()
        joy = pygame.joystick.Joystick(0)
        joy.init()
        find_axes(joy)
    else:
        log_controller(args.output, args.hz)
