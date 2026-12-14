"""Local statistics: when the user was in view and when they bit their nails."""

import os
import sqlite3
from typing import NamedTuple

from . import insights

# Two sightings of the face further apart than this are separate stretches of
# watched time (the user left, the app was paused, or the PC was asleep).
PRESENCE_GAP = 10.0
# Alerts closer together than this count as one biting episode.
EPISODE_MERGE_GAP = 60.0
FLUSH_INTERVAL = 5.0  # Seconds between database writes while nothing changes
PRAISE_INTERVAL = 30.0  # Seconds between checks for newly earned praise


class Episode(NamedTuple):
    """One biting episode. Dismissed episodes were false alarms."""

    id: int
    start: float
    end: float
    dismissed: bool


class StatsStore:
    """SQLite storage for watched time, biting episodes, and praise already given.

    Only timestamps are stored, never images. The tray app writes while the
    dashboard process reads, so the database runs in WAL mode.
    """

    SCHEMA = """
        CREATE TABLE IF NOT EXISTS presence (
            id INTEGER PRIMARY KEY,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL,
            dismissed INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS praise (key TEXT PRIMARY KEY);
    """

    def __init__(self, directory):
        """Open (or create) stats.db in the given directory."""
        os.makedirs(directory, exist_ok=True)
        self._db = sqlite3.connect(
            os.path.join(directory, "stats.db"),
            timeout=5,
            isolation_level=None,
            check_same_thread=False,
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(self.SCHEMA)

    def add_presence(self, start, end):
        return self._db.execute(
            "INSERT INTO presence (started_at, ended_at) VALUES (?, ?)", (start, end)
        ).lastrowid

    def extend_presence(self, presence_id, end):
        self._db.execute(
            "UPDATE presence SET ended_at = ? WHERE id = ?", (end, presence_id)
        )

    def add_episode(self, start):
        return self._db.execute(
            "INSERT INTO episodes (started_at, ended_at) VALUES (?, ?)", (start, start)
        ).lastrowid

    def extend_episode(self, episode_id, end):
        self._db.execute(
            "UPDATE episodes SET ended_at = ? WHERE id = ?", (end, episode_id)
        )

    def set_dismissed(self, episode_id, dismissed):
        self._db.execute(
            "UPDATE episodes SET dismissed = ? WHERE id = ?",
            (int(dismissed), episode_id),
        )

    def presence(self):
        """Return all watched stretches as (start, end), oldest first."""
        return self._db.execute(
            "SELECT started_at, ended_at FROM presence ORDER BY started_at"
        ).fetchall()

    def episodes(self):
        """Return all episodes, oldest first."""
        rows = self._db.execute(
            "SELECT id, started_at, ended_at, dismissed FROM episodes ORDER BY started_at"
        )
        return [Episode(*row[:3], bool(row[3])) for row in rows]

    def last_episode(self):
        row = self._db.execute(
            "SELECT id, started_at, ended_at, dismissed FROM episodes "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return Episode(*row[:3], bool(row[3])) if row else None

    def claim_praise(self, key):
        """Mark praise as given. Returns False if it was given before."""
        cursor = self._db.execute("INSERT OR IGNORE INTO praise VALUES (?)", (key,))
        return cursor.rowcount == 1

    def close(self):
        self._db.close()


class StatsTracker:
    """Turns events from the detection loop into stored statistics.

    Statistics are a side feature: a database problem is logged and must never
    stop the detection loop. While the user has turned tracking off, nothing is
    recorded and the database is not even opened.
    """

    def __init__(self, config, on_praise):
        """Create a tracker. on_praise(praise) is called for newly earned praise."""
        self.config = config
        self.on_praise = on_praise
        self.store = None
        self._presence_id = None
        self._last_seen = 0.0
        self._last_flush = 0.0
        self._last_praise_check = 0.0
        self._episode_id = None

    @property
    def enabled(self):
        return self.config.get("tracking_enabled")

    def _ready(self):
        """Open or close the database to match the setting; True if tracking."""
        if not self.enabled:
            self.close()
            return False
        if self.store is None:
            self.store = StatsStore(self.config.config_dir)
        return True

    def face_seen(self, now):
        """Record that the user is in front of the camera."""
        try:
            if not self._ready():
                return
            if self._presence_id is None or not (
                0 <= now - self._last_seen <= PRESENCE_GAP
            ):
                self._close_presence()
                self._presence_id = self.store.add_presence(now, now)
                self._last_flush = now
            self._last_seen = now

            if now - self._last_flush >= FLUSH_INTERVAL:
                self._last_flush = now
                self.store.extend_presence(self._presence_id, now)
                if self._episode_id is not None:
                    self.store.extend_episode(self._episode_id, now)

            if abs(now - self._last_praise_check) >= PRAISE_INTERVAL:
                self._last_praise_check = now
                self._check_praise(now)
        except (sqlite3.Error, OSError) as e:
            print(f"[Stats] Failed to record presence: {e}")

    def biting_started(self, now):
        """Record the start of an alert, continuing the last episode if recent."""
        try:
            if not self._ready():
                return
            last = self.store.last_episode()
            if (
                last is not None
                and not last.dismissed
                and 0 <= now - last.end < EPISODE_MERGE_GAP
            ):
                self._episode_id = last.id
            else:
                self._episode_id = self.store.add_episode(now)
        except (sqlite3.Error, OSError) as e:
            print(f"[Stats] Failed to record episode: {e}")

    def biting_ended(self, now):
        """Record when biting was last seen in the alert that just ended."""
        try:
            if not self._ready() or self._episode_id is None:
                return
            self.store.extend_episode(self._episode_id, now)
        except (sqlite3.Error, OSError) as e:
            print(f"[Stats] Failed to record episode: {e}")
        self._episode_id = None

    def close(self):
        if self.store is None:
            return
        try:
            self._close_presence()
            self.store.close()
        except sqlite3.Error as e:
            print(f"[Stats] Failed to close statistics: {e}")
        self.store = None
        self._presence_id = None
        self._episode_id = None

    def _close_presence(self):
        if self._presence_id is not None:
            self.store.extend_presence(self._presence_id, self._last_seen)
            self._presence_id = None

    def _check_praise(self, now):
        if self._episode_id is not None:
            return
        earned = insights.earned_praise(
            self.store.presence(), self.store.episodes(), now
        )
        # Claim everything that was earned, but only announce the best of it
        new = [praise for praise in earned if self.store.claim_praise(praise.key)]
        if new:
            self.on_praise(new[-1])
