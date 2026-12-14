"""Pure calculations on the recorded statistics: streaks, trends, and praise.

All comparisons use biting episodes per watched hour, so a short day or a day
away from the desk does not look like progress.
"""

from datetime import date, datetime, time, timedelta
from typing import NamedTuple

MILESTONES = (30 * 60, 60 * 60, 2 * 60 * 60, 4 * 60 * 60, 8 * 60 * 60)

MIN_WATCHED = 60 * 60  # Watched seconds a day needs before it is compared
MAX_REFERENCE_AGE = 6  # Days to look back for a day to compare today with
SIMILAR_PERCENT = 5  # Changes smaller than this are reported as "about the same"
MIN_WEEK_DAYS = 3  # Comparable days each week needs for the week comparison
MIN_FALLING_DAYS = 2  # Consecutive improvements before they are pointed out
HARDEST_LOOKBACK = 30  # Days considered for the most difficult time of day
HARDEST_WINDOW = 2  # Length of that time of day in hours
HARDEST_MIN_EPISODES = 10  # Episodes needed before naming a difficult time


class Day(NamedTuple):
    """Totals of one calendar day."""

    date: date
    watched: float
    count: int

    @property
    def comparable(self):
        return self.watched >= MIN_WATCHED

    @property
    def rate(self):
        """Episodes per watched hour."""
        return self.count / (self.watched / 3600) if self.watched else 0.0


class Streak(NamedTuple):
    """Watched time since the last episode, and the best one before it."""

    current: float
    previous_best: float
    anchor: int  # Id of the episode the streak started after, 0 if there is none

    @property
    def is_record(self):
        return self.previous_best >= MILESTONES[0] and self.current > self.previous_best


class Comparison(NamedTuple):
    """Today compared with the most recent comparable day."""

    kind: str  # better, worse, same, clean, both_clean, too_early, no_reference
    today: Day
    reference: Day | None = None
    percent: int = 0


class Praise(NamedTuple):
    """Something worth celebrating. The key makes sure it happens only once."""

    key: str
    kind: str  # milestone, record, clean_day
    value: float


def _counted(episodes):
    return [episode for episode in episodes if not episode.dismissed]


def _watched_between(presence, start, end):
    return sum(
        max(0.0, min(stop, end) - max(begin, start)) for begin, stop in presence
    )


def _midnight(day):
    return datetime.combine(day, time.min).timestamp()


def days(presence, episodes, today, count):
    """Return totals for the last `count` days up to and including today."""
    result = []
    episodes = _counted(episodes)
    for offset in range(count - 1, -1, -1):
        day = today - timedelta(days=offset)
        start, end = _midnight(day), _midnight(day + timedelta(days=1))
        bites = sum(1 for episode in episodes if start <= episode.start < end)
        result.append(Day(day, _watched_between(presence, start, end), bites))
    return result


def streak(presence, episodes, now):
    """Return the current bite-free streak in watched seconds."""
    previous_best = 0.0
    start, anchor = 0.0, 0
    for episode in _counted(episodes):
        length = _watched_between(presence, start, episode.start)
        previous_best = max(previous_best, length)
        start, anchor = episode.end, episode.id
    return Streak(_watched_between(presence, start, now), previous_best, anchor)


def compare_today(history):
    """Compare the last day in `history` with the most recent comparable day."""
    today = history[-1]
    candidates = history[-1 - MAX_REFERENCE_AGE : -1]
    reference = next((day for day in reversed(candidates) if day.comparable), None)
    if reference is None:
        return Comparison("no_reference", today)
    if not today.comparable:
        return Comparison("too_early", today, reference)
    if today.count == 0:
        kind = "clean" if reference.count else "both_clean"
        return Comparison(kind, today, reference)
    if reference.count == 0:
        return Comparison("worse", today, reference)

    percent = round((1 - today.rate / reference.rate) * 100)
    if abs(percent) < SIMILAR_PERCENT:
        return Comparison("same", today, reference)
    return Comparison(
        "better" if percent > 0 else "worse", today, reference, abs(percent)
    )


def week_improvement(history):
    """Return by how many percent the last 7 days beat the 7 before, or None."""
    this_week = [day for day in history[-7:] if day.comparable]
    last_week = [day for day in history[-14:-7] if day.comparable]
    if min(len(this_week), len(last_week)) < MIN_WEEK_DAYS:
        return None

    def rate(week):
        return sum(day.count for day in week) / sum(day.watched for day in week)

    if rate(last_week) == 0:
        return None
    percent = round((1 - rate(this_week) / rate(last_week)) * 100)
    return percent if percent >= SIMILAR_PERCENT else None


def falling_days(history):
    """Return how many comparable days in a row were each better than the last."""
    tracked = [day for day in history if day.comparable]
    run = 0
    for previous, current in zip(reversed(tracked[:-1]), reversed(tracked)):
        if current.rate >= previous.rate:
            break
        run += 1
    return run if run >= MIN_FALLING_DAYS else 0


def clean_days(history):
    """Return how many completed comparable days in a row had no biting at all."""
    run = 0
    for day in reversed(history[:-1]):
        if not day.comparable:
            continue
        if day.count:
            break
        run += 1
    return run


def hardest_hours(presence, episodes, today):
    """Return (start, end) hours of the most difficult time of day, or None."""
    since = _midnight(today - timedelta(days=HARDEST_LOOKBACK - 1))
    recent = [episode for episode in _counted(episodes) if episode.start >= since]
    if len(recent) < HARDEST_MIN_EPISODES:
        return None

    bites = [0] * 24
    for episode in recent:
        bites[datetime.fromtimestamp(episode.start).hour] += 1

    watched = [0.0] * 24
    for start, end in presence:
        start = max(start, since)
        while start < end:
            moment = datetime.fromtimestamp(start)
            into_hour = moment.minute * 60 + moment.second + moment.microsecond / 1e6
            stop = min(end, start + 3600 - into_hour)
            watched[moment.hour] += stop - start
            start = stop

    best = None
    for hour in range(24 - HARDEST_WINDOW + 1):
        window = slice(hour, hour + HARDEST_WINDOW)
        if sum(watched[window]) < MIN_WATCHED:
            continue
        rate = sum(bites[window]) / sum(watched[window])
        if best is None or rate > best[0]:
            best = (rate, hour)
    if best is None or best[0] <= 1.25 * sum(bites) / sum(watched):
        return None  # No time of day stands out
    return best[1], best[1] + HARDEST_WINDOW


def earned_praise(presence, episodes, now):
    """Return all praise earned so far by the current state, best last."""
    earned = []

    today = datetime.fromtimestamp(now).date()
    history = days(presence, episodes, today, HARDEST_LOOKBACK)
    clean = clean_days(history)
    if clean:
        last = next(day for day in reversed(history[:-1]) if day.comparable)
        earned.append(Praise(f"clean_day:{last.date}", "clean_day", clean))

    current = streak(presence, episodes, now)
    for milestone in MILESTONES:
        if current.current >= milestone:
            key = f"milestone:{current.anchor}:{milestone}"
            earned.append(Praise(key, "milestone", milestone))
    if current.is_record:
        key = f"record:{current.anchor}"
        earned.append(Praise(key, "record", current.previous_best))
    return earned
