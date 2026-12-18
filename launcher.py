#!/usr/bin/env python3
"""Global desktop hotkey launcher for the Linux MCP Agent compact web UI."""

import re
import shutil
import subprocess
import webbrowser

APP_URL = "http://127.0.0.1:8500?compact=1"
WINDOW_TITLE = "Linux MCP Agent"
WIN_WIDTH = 520
WIN_HEIGHT = 720


def focus_existing_window() -> bool:
    """Try to focus an already-open Linux MCP Agent window via wmctrl or xdotool."""
    if shutil.which("wmctrl"):
        res = subprocess.run(["wmctrl", "-a", WINDOW_TITLE], capture_output=True, text=True)
        if res.returncode == 0:
            return True
    if shutil.which("xdotool"):
        search = subprocess.run(
            ["xdotool", "search", "--name", WINDOW_TITLE],
            capture_output=True,
            text=True,
        )
        wids = [w for w in search.stdout.splitlines() if w.strip()]
        if wids:
            subprocess.run(["xdotool", "windowactivate", wids[0]], capture_output=True)
            return True
    return False


def get_centered_position() -> tuple[int, int] | None:
    """Compute (x, y) to center a 520x720 window on the primary display."""
    if shutil.which("xrandr"):
        res = subprocess.run(["xrandr", "--current"], capture_output=True, text=True)
        m = re.search(r"\bconnected(?:\s+primary)?\s+(\d+)x(\d+)\+(\d+)\+(\d+)", res.stdout)
        if m:
            sw, sh, ox, oy = map(int, m.groups())
            return (ox + max(0, (sw - WIN_WIDTH) // 2), oy + max(0, (sh - WIN_HEIGHT) // 2))
    return None


def launch_compact_app() -> None:
    """Launch Chrome/Brave/Chromium in --app popup mode, or fall back to default browser."""
    for browser in ("google-chrome", "google-chrome-stable", "brave-browser", "chromium", "chromium-browser"):
        exe = shutil.which(browser)
        if not exe:
            continue
        cmd = [
            exe,
            f"--app={APP_URL}",
            f"--window-size={WIN_WIDTH},{WIN_HEIGHT}",
        ]
        pos = get_centered_position()
        if pos:
            cmd.append(f"--window-position={pos[0]},{pos[1]}")
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    webbrowser.open(APP_URL)


def main() -> None:
    if not focus_existing_window():
        launch_compact_app()


if __name__ == "__main__":
    main()
