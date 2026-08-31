"""
scripts/find_axes.py
====================
Interactive axis finder for your controller.

Displays all axis values in a clear, readable table that updates live.
You assign each axis to throttle / roll / pitch / yaw by pressing keys,
then the result is written directly into config/settings.py.

Usage
-----
    python scripts\find_axes.py

Controls inside the tool
------------------------
    T  — assign the currently MOVING axis to Throttle
    R  — assign the currently MOVING axis to Roll
    P  — assign the currently MOVING axis to Pitch
    Y  — assign the currently MOVING axis to Yaw
    S  — save assignments to config/settings.py and exit
    Q  — quit without saving
"""

import os
import sys
import time
import re

# ── Add project root to path ──────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ── Try to import pygame ──────────────────────────────────────────────────────
try:
    import pygame
except ImportError:
    print("ERROR: pygame is not installed.")
    print("Run:  pip install pygame")
    sys.exit(1)

# ── Colour codes (Windows CMD and most terminals) ────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

# ── Enable ANSI colours on Windows ───────────────────────────────────────────
if sys.platform == "win32":
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)


def clear_lines(n: int) -> None:
    """Move cursor up n lines and clear them."""
    for _ in range(n):
        sys.stdout.write("\033[F\033[K")   # move up, erase line
    sys.stdout.flush()


def read_key_nonblocking() -> str:
    """
    Read a single keypress without blocking on Windows.
    Returns the character pressed (uppercase), or '' if nothing pressed.
    """
    try:
        import msvcrt
        if msvcrt.kbhit():
            ch = msvcrt.getch()
            try:
                return ch.decode("utf-8").upper()
            except Exception:
                return ""
    except ImportError:
        # Non-Windows fallback — not interactive but won't crash
        pass
    return ""


def save_to_settings(axis_map: dict, settings_path: str) -> bool:
    """
    Write CONTROLLER_AXIS_MAP into config/settings.py.
    Replaces the existing entry if found, or appends if not.
    Returns True on success.
    """
    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            content = f.read()

        new_block = (
            f"CONTROLLER_AXIS_MAP = {{\n"
            f'    "throttle": {axis_map["throttle"]},\n'
            f'    "roll":     {axis_map["roll"]},\n'
            f'    "pitch":    {axis_map["pitch"]},\n'
            f'    "yaw":      {axis_map["yaw"]},\n'
            f"}}"
        )

        # Replace existing CONTROLLER_AXIS_MAP block
        pattern = r"CONTROLLER_AXIS_MAP\s*=\s*\{[^}]*\}"
        if re.search(pattern, content, re.DOTALL):
            content = re.sub(pattern, new_block, content, flags=re.DOTALL)
        else:
            content += f"\n\n{new_block}\n"

        with open(settings_path, "w", encoding="utf-8") as f:
            f.write(content)
        return True
    except Exception as e:
        print(f"{RED}Could not save: {e}{RESET}")
        return False


def main() -> None:
    # ── Initialise pygame ─────────────────────────────────────────────────────
    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() == 0:
        print(f"{RED}ERROR: No controller detected.{RESET}")
        print("Connect your transmitter and run this script again.")
        sys.exit(1)

    joy = pygame.joystick.Joystick(0)
    joy.init()
    num_axes = joy.get_numaxes()

    settings_path = os.path.join(PROJECT_ROOT, "config", "settings.py")

    # ── Current assignments ───────────────────────────────────────────────────
    assignments: dict = {
        "throttle": None,
        "roll":     None,
        "pitch":    None,
        "yaw":      None,
    }
    LABEL_KEY = {"T": "throttle", "R": "roll", "P": "pitch", "Y": "yaw"}

    # ── Header (printed once) ─────────────────────────────────────────────────
    os.system("cls" if sys.platform == "win32" else "clear")
    print(f"{BOLD}{CYAN}{'═'*62}{RESET}")
    print(f"{BOLD}{CYAN}  CONTROLLER AXIS FINDER{RESET}")
    print(f"{BOLD}{CYAN}{'═'*62}{RESET}")
    print(f"  Controller : {BOLD}{joy.get_name()}{RESET}")
    print(f"  Axes found : {BOLD}{num_axes}{RESET}")
    print(f"{CYAN}{'─'*62}{RESET}")
    print(f"  {YELLOW}HOW TO USE:{RESET}")
    print(f"  1. Move a stick slowly (e.g. push THROTTLE up/down).")
    print(f"  2. Watch which Axis number changes — it highlights in green.")
    print(f"  3. Press the matching key to assign it:")
    print(f"     {GREEN}T{RESET} = Throttle   {GREEN}R{RESET} = Roll")
    print(f"     {GREEN}P{RESET} = Pitch       {GREEN}Y{RESET} = Yaw")
    print(f"  4. Repeat for each stick.")
    print(f"  5. Press {GREEN}S{RESET} to save to config/settings.py and exit.")
    print(f"     Press {RED}Q{RESET} to quit without saving.")
    print(f"{CYAN}{'─'*62}{RESET}")
    print()   # blank line before live table starts

    HEADER_LINES = 18   # number of lines printed above (for clear_lines)
    TABLE_LINES  = num_axes + 6   # axis rows + assignment display + prompts

    prev_values  = [joy.get_axis(i) for i in range(num_axes)]
    active_axis  = None     # axis moving the most right now
    sample_count = 0

    try:
        while True:
            pygame.event.pump()
            sample_count += 1

            # ── Read all axes ─────────────────────────────────────────────────
            values = [joy.get_axis(i) for i in range(num_axes)]

            # ── Detect which axis is moving most ──────────────────────────────
            deltas      = [abs(values[i] - prev_values[i]) for i in range(num_axes)]
            max_delta   = max(deltas) if deltas else 0
            if max_delta > 0.03:
                active_axis = deltas.index(max_delta)

            # ── Clear and redraw the live table ───────────────────────────────
            if sample_count > 2:
                clear_lines(TABLE_LINES)

            # Axis table
            for i in range(num_axes):
                val       = values[i]
                delta     = abs(val - prev_values[i])
                is_active = (i == active_axis and max_delta > 0.01)
                bar_len   = int(abs(val) * 12)
                bar       = "█" * bar_len + "░" * (12 - bar_len)
                direction = "+" if val >= 0 else "-"

                # Find if this axis is already assigned
                assigned_to = ""
                for name, idx in assignments.items():
                    if idx == i:
                        assigned_to = f"  ← {name.upper()}"
                        break

                if is_active:
                    color = GREEN
                elif assigned_to:
                    color = CYAN
                else:
                    color = DIM

                print(f"  {color}Axis {i:2d}: "
                      f"{direction}{abs(val):.3f}  [{bar}]"
                      f"{assigned_to}{RESET}")

            # Assignment status bar
            print()
            status_parts = []
            for name in ("throttle", "roll", "pitch", "yaw"):
                idx = assignments[name]
                if idx is not None:
                    status_parts.append(f"{CYAN}{name.capitalize()[:4]}=Axis{idx}{RESET}")
                else:
                    status_parts.append(f"{DIM}{name.capitalize()[:4]}=?{RESET}")
            print(f"  Assigned: " + "   ".join(status_parts))

            # Active axis hint
            if active_axis is not None and max_delta > 0.01:
                print(f"  {GREEN}▶  Axis {active_axis} is moving  "
                      f"— press T/R/P/Y to assign{RESET}")
            else:
                print(f"  {DIM}Move a stick to identify its axis...{RESET}")

            # Key prompt
            done = all(v is not None for v in assignments.values())
            if done:
                print(f"  {GREEN}All axes assigned!  Press S to save, Q to quit.{RESET}")
            else:
                print(f"  {DIM}Keys: T=Throttle  R=Roll  P=Pitch  Y=Yaw  "
                      f"S=Save  Q=Quit{RESET}")

            sys.stdout.flush()
            prev_values = values

            # ── Handle keypresses ─────────────────────────────────────────────
            key = read_key_nonblocking()

            if key in LABEL_KEY and active_axis is not None:
                name = LABEL_KEY[key]
                # Remove any existing assignment to this axis
                for n in assignments:
                    if assignments[n] == active_axis:
                        assignments[n] = None
                assignments[name] = active_axis
                # Brief visual confirmation
                clear_lines(TABLE_LINES)
                print(f"\n  {GREEN}✓  Axis {active_axis} assigned to "
                      f"{BOLD}{name.upper()}{RESET}\n")
                for _ in range(TABLE_LINES - 2):
                    print()
                time.sleep(0.5)

            elif key == "S":
                if not all(v is not None for v in assignments.values()):
                    clear_lines(TABLE_LINES)
                    unset = [k for k, v in assignments.items() if v is None]
                    print(f"\n  {RED}Cannot save: {', '.join(unset)} not assigned yet.{RESET}\n")
                    for _ in range(TABLE_LINES - 2):
                        print()
                    time.sleep(1.5)
                else:
                    break   # exit loop → save

            elif key == "Q":
                print(f"\n  {YELLOW}Quit — no changes saved.{RESET}")
                pygame.quit()
                sys.exit(0)

            time.sleep(0.05)   # ~20 Hz refresh

    except KeyboardInterrupt:
        print(f"\n  {YELLOW}Interrupted — no changes saved.{RESET}")
        pygame.quit()
        sys.exit(0)

    finally:
        pygame.quit()

    # ── Save result ───────────────────────────────────────────────────────────
    print(f"\n{CYAN}{'─'*62}{RESET}")
    print(f"  {BOLD}Saving to config/settings.py...{RESET}")
    if save_to_settings(assignments, settings_path):
        print(f"  {GREEN}✓  Saved successfully!{RESET}")
        print()
        print(f"  {BOLD}Your CONTROLLER_AXIS_MAP:{RESET}")
        print(f"    throttle → Axis {assignments['throttle']}")
        print(f"    roll     → Axis {assignments['roll']}")
        print(f"    pitch    → Axis {assignments['pitch']}")
        print(f"    yaw      → Axis {assignments['yaw']}")
        print()
        print(f"  {GREEN}You can now run START_RECORDING.bat{RESET}")
    else:
        print(f"  {RED}Save failed — update config/settings.py manually:{RESET}")
        print()
        print(f"    CONTROLLER_AXIS_MAP = {{")
        for name, idx in assignments.items():
            print(f'        "{name}": {idx},')
        print(f"    }}")
    print(f"{CYAN}{'─'*62}{RESET}")
    print()
    input("  Press Enter to close...")


if __name__ == "__main__":
    main()
