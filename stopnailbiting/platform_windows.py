"""Windows-specific helpers."""

import ctypes
import sys


def set_windows_dpi_awareness():
    """Enable DPI awareness on Windows so geometry matches real monitor pixels."""
    if sys.platform != "win32":
        return

    try:
        # Per-monitor v1 awareness (Windows 8.1+).
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        print("[Display] DPI awareness set (per-monitor)")
        return
    except Exception:
        pass

    try:
        # Legacy fallback for older systems.
        ctypes.windll.user32.SetProcessDPIAware()
        print("[Display] DPI awareness set (system)")
    except Exception as e:
        print(f"[Display] Failed to set DPI awareness: {e}")


def double_click_seconds():
    """Return the longest pause between two clicks that make a double-click."""
    if sys.platform != "win32":
        return 0.5
    return ctypes.windll.user32.GetDoubleClickTime() / 1000


def focus_window(title):
    """Restore the window with this title and bring it to the front."""
    user32 = ctypes.windll.user32
    window = user32.FindWindowW(None, title)
    if window:
        if user32.IsIconic(window):
            user32.ShowWindow(window, 9)  # SW_RESTORE
        user32.SetForegroundWindow(window)


def close_window(title):
    """Ask the window with this title to close."""
    window = ctypes.windll.user32.FindWindowW(None, title)
    if window:
        ctypes.windll.user32.PostMessageW(window, 0x0010, 0, 0)  # WM_CLOSE
