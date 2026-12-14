"""Statistics dashboard, shown in its own window and process.

The detection loop already owns the main thread of the tray app, and the window
needs one too. So the dashboard runs as a second process (`--dashboard`) that
shares nothing with the tray app except the statistics database.
"""

import math
import os
import time
from datetime import datetime, timedelta

from . import insights
from .config import ConfigManager
from .resources import resource_path
from .stats import StatsStore
from .texts import format_duration, load_texts

WINDOW_TITLE = "Stop Nail Biting Dashboard"
HISTORY_DAYS = 30
RECENT_EPISODES = 10


def _streak_message(texts, streak):
    reached = [goal for goal in insights.MILESTONES if streak.current >= goal]
    upcoming = [goal for goal in insights.MILESTONES if streak.current < goal]
    if streak.is_record:
        return texts["streak_record"]
    if not upcoming:
        return texts["streak_480"]
    if reached and streak.current < streak.previous_best <= upcoming[0]:
        left = _time_left(streak.previous_best - streak.current)
        return texts["streak_near_record"].format(left=left)

    key = f"streak_{reached[-1] // 60}" if reached else "streak_start"
    return texts[key].format(
        goal=format_duration(upcoming[0]),
        left=_time_left(upcoming[0] - streak.current),
    )


def _time_left(seconds):
    return format_duration(math.ceil(seconds / 60) * 60)


def _goals(streak):
    """Return each milestone with how far it has been reached (0 to 1)."""
    goals = []
    previous = 0
    for goal in insights.MILESTONES:
        fill = (streak.current - previous) / (goal - previous)
        goals.append(
            {"label": format_duration(goal), "fill": max(0.0, min(1.0, fill))}
        )
        previous = goal
    return goals


def _day_name(texts, day, today):
    if day == today - timedelta(days=1):
        return texts["yesterday"]
    return texts["on_weekday"].format(weekday=texts["weekdays"][day.weekday()])


def _comparison(texts, comparison):
    values = {"percent": comparison.percent}
    if comparison.reference is not None:
        values["reference"] = _day_name(
            texts, comparison.reference.date, comparison.today.date
        )
        values["count"] = f"{comparison.reference.count}×"
    return {
        "text": texts[comparison.kind].format(**values),
        "good": comparison.kind in ("better", "clean", "both_clean"),
    }


def _patterns(texts, history, hardest):
    patterns = []
    percent = insights.week_improvement(history)
    if percent is not None:
        patterns.append((texts["week_better"].format(percent=percent), True))
    falling = insights.falling_days(history)
    if falling:
        patterns.append((texts["falling_days"].format(days=falling), True))
    clean = insights.clean_days(history)
    if clean:
        key = "clean_day" if clean == 1 else "clean_days"
        patterns.append((texts[key].format(days=clean), True))
    if hardest is not None:
        start, end = hardest
        patterns.append((texts["hardest"].format(start=start, end=end), False))
    return [{"text": text, "good": good} for text, good in patterns]


def _history_entry(texts, day):
    if not day.watched:
        detail = texts["day_empty"]
    else:
        detail = texts["day_detail" if day.comparable else "day_short"].format(
            count=day.count, duration=format_duration(day.watched)
        )
    return {
        "date": day.date.isoformat(),
        "rate": day.rate,
        "comparable": day.comparable,
        "detail": detail,
    }


def build_snapshot(store, texts, now):
    """Collect everything the dashboard page displays."""
    presence, episodes = store.presence(), store.episodes()
    today = datetime.fromtimestamp(now).date()
    history = insights.days(presence, episodes, today, HISTORY_DAYS)
    streak = insights.streak(presence, episodes, now)
    best = max(streak.current, streak.previous_best)
    return {
        "texts": texts,
        "streak": {
            "duration": format_duration(streak.current),
            "message": _streak_message(texts, streak),
            "record": texts["record"].format(duration=format_duration(best)),
            "goals": _goals(streak),
        },
        "comparison": _comparison(texts, insights.compare_today(history)),
        "patterns": _patterns(
            texts, history, insights.hardest_hours(presence, episodes, today)
        ),
        "history": [_history_entry(texts, day) for day in history],
        "recent": [
            {
                "id": episode.id,
                "start": episode.start * 1000,
                "duration": format_duration(max(1, episode.end - episode.start)),
                "dismissed": episode.dismissed,
            }
            for episode in reversed(episodes[-RECENT_EPISODES:])
        ],
    }


class DashboardApi:
    """Functions the dashboard page can call."""

    def __init__(self, store, texts):
        self._store = store
        self._texts = texts

    def get_snapshot(self):
        return build_snapshot(self._store, self._texts, time.time())

    def set_dismissed(self, episode_id, dismissed):
        self._store.set_dismissed(episode_id, dismissed)
        return self.get_snapshot()


def main():
    """Open the dashboard window and block until it is closed."""
    import webview

    store = StatsStore(ConfigManager().config_dir)
    page = resource_path(os.path.join("assets", "dashboard.html"))
    with open(page, encoding="utf-8") as f:
        html = f.read()
    webview.create_window(
        WINDOW_TITLE,
        html=html,
        js_api=DashboardApi(store, load_texts()),
        width=1040,
        height=860,
        min_size=(420, 560),
    )
    webview.start(gui="edgechromium")
    store.close()
