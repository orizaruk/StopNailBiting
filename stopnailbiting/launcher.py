"""Decides whether this process is the tray app or the dashboard window."""

import sys

DASHBOARD_FLAG = "--dashboard"


def main():
    """Run the dashboard if asked to, otherwise the tray app.

    Imports are deferred so that the dashboard opens without loading MediaPipe.
    """
    if DASHBOARD_FLAG in sys.argv[1:]:
        from .dashboard import main as run
    else:
        from .app import main as run
    run()
