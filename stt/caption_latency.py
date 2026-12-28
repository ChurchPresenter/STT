"""How long a spoken word takes to reach the screen.

Four moments per caption, all on the server's own clock:

* **spoken**: when the sound of its last word reached the server. Each piece of sound is stamped
  as it arrives (``TimedQueue``), and the speech model says where in the sound the word ended
  (``AudioClock`` turns that into a time).
* **text**: the caption was written.
* **sent**: it left for the screens, translated if translation is on.
* **shown**: the first open viewer page said it had drawn all of it. The page only says so; the
  time is taken here, so its own clock does not matter.

They are kept in the session's own database, in ``caption_times``, so services can be compared.
What happens before the sound reaches this machine, and in a projector after it, is not seen.

Stdlib-only so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import bisect
import glob
import os
import queue
import sqlite3
import statistics
import threading
import time
from collections import deque
from contextlib import closing
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

TABLE = "caption_times"
#: Captions the live figure is taken over: about the last three minutes of speech.
RECENT = 30
#: Captions the graph shows, one bar each.
GRAPH = 60
#: Above this a caption was repaired later, not shown live.
MAX_SECONDS = 120.0
DEFAULT_WARN_SECONDS = 8.0


class TimedQueue(queue.Queue):  # type: ignore[type-arg]
    """A queue that remembers when the item last taken out was put in."""

    taken_put_at = 0.0

    def _put(self, item: Any) -> None:
        super()._put((time.time(), item))

    def _get(self) -> Any:
        self.taken_put_at, item = super()._get()
        return item


class AudioClock:
    """When a moment of the session's sound was heard."""

    def __init__(self, keep: int = 6000) -> None:
        self._marks: Deque[Tuple[float, float]] = deque(maxlen=keep)

    def mark(self, position: float, at: float) -> None:
        """The first ``position`` seconds of the session's sound had arrived by ``at``."""
        if self._marks and position < self._marks[-1][0]:
            self._marks.clear()  # a new session file: the sound is counted from zero again
        self._marks.append((position, at))

    def when(self, position: float) -> Optional[float]:
        if not self._marks or position < self._marks[0][0] - 1.0:
            return None
        i = bisect.bisect_left(self._marks, (position, 0.0))
        mark, at = self._marks[min(i, len(self._marks) - 1)]
        return at - max(0.0, mark - position)


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} (row_id INTEGER PRIMARY KEY, spoken_ms INTEGER NOT NULL, "
                 "text_ms INTEGER NOT NULL, sent_ms INTEGER, shown_ms INTEGER)")


class SpokenTimes:
    """The recorder's side: notes when the newest caption's last word was said."""

    def __init__(self) -> None:
        self.clock = AudioClock()
        self._database = ""
        self._last_id = 0

    def note(self, conn: sqlite3.Connection, database: str, spoken_end: Optional[float], now: float) -> bool:
        """Call after captions may have been saved. ``spoken_end`` is where the last one's last
        word ended, or None when that is not known. Only that caption is timed: one saved in
        the same moment ended earlier, and nothing says when."""
        if database != self._database:
            self._database, self._last_id = database, 0
            ensure_table(conn)
        row = conn.execute("SELECT id, COALESCE(denied, 0) FROM transcriptions WHERE id > ? AND is_final = 1 "
                           "ORDER BY id DESC LIMIT 1", (self._last_id,)).fetchone()
        if row is None:
            return False
        first = self._last_id == 0 and int(row[0]) <= 1  # the blank row every session starts with
        self._last_id = int(row[0])
        spoken = self.clock.when(spoken_end) if spoken_end is not None else None
        if first or row[1] or spoken is None or not 0 <= now - spoken <= MAX_SECONDS:
            return False
        conn.execute(f"INSERT OR IGNORE INTO {TABLE} (row_id, spoken_ms, text_ms) VALUES (?, ?, ?)",
                     (self._last_id, int(spoken * 1000), int(now * 1000)))
        conn.commit()
        return True


class ScreenTimes:
    """The web side: notes when captions were sent and drawn, on a thread of its own so that
    neither sending a caption nor a page's message ever waits for the database."""

    def __init__(self, write_every: float = 1.0) -> None:
        self._every = write_every
        self._lock = threading.Lock()
        self._database = ""
        self._sent: Dict[int, float] = {}
        self._shown: Set[int] = set()
        self._todo: List[Tuple[str, str, int, int]] = []
        self._thread: Optional[threading.Thread] = None

    def sent(self, database: Optional[str], ids: Iterable[int], now: float) -> None:
        """These captions are in the update going out now. Only the first time counts."""
        if not database:
            return
        with self._lock:
            if database != self._database:
                self._database, self._sent, self._shown = database, {}, set()
            for i in ids:
                if i not in self._sent:
                    self._sent[i] = now
                    self._add("sent_ms", i, now)

    def shown(self, database: Optional[str], ids: Any, now: float) -> None:
        """A page says these are on its screen. Anyone may open a viewer page, so only captions
        just sent are accepted, and only once."""
        if not isinstance(ids, list):
            return
        with self._lock:
            if not database or database != self._database:
                return
            for i in ids[:50]:
                if type(i) is int and i in self._sent and i not in self._shown and now - self._sent[i] <= MAX_SECONDS:
                    self._shown.add(i)
                    self._add("shown_ms", i, now)

    def _add(self, column: str, row_id: int, now: float) -> None:
        self._todo.append((self._database, column, row_id, int(now * 1000)))
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="CaptionTimes")
            self._thread.start()

    def _run(self) -> None:
        while True:
            time.sleep(self._every)
            with self._lock:
                if not self._todo:
                    self._thread = None
                    return
            self.write()

    def write(self) -> None:
        with self._lock:
            todo, self._todo = self._todo, []
        for database in {t[0] for t in todo}:
            try:
                with closing(sqlite3.connect(f"file:{_quote(database)}?mode=rw", uri=True, timeout=10)) as conn:
                    for name, column, row_id, ms in todo:
                        if name == database:
                            conn.execute(f"UPDATE {TABLE} SET {column} = ? WHERE row_id = ? AND {column} IS NULL",
                                         (ms, row_id))
                    conn.commit()
            except sqlite3.Error:
                pass  # a figure is missing; the caption is not


def _quote(path: str) -> str:
    from urllib.parse import quote

    return quote(os.path.abspath(path).replace(os.sep, "/"))


def summarise(rows: Sequence[Tuple[Any, ...]]) -> Optional[Dict[str, Any]]:
    """The figures for ``(spoken, text, translated, sent, shown)`` rows in milliseconds.

    When a page was open the end is when it was drawn, else when it was sent: ``on_screen``
    says which. The two are never mixed in one figure.
    """
    sent = [r for r in rows if r[3] is not None]
    shown = [r for r in sent if r[4] is not None]
    on_screen = len(shown) * 2 >= len(sent) and bool(shown)
    use, end = (shown, 4) if on_screen else (sent, 3)
    use = [r for r in use if 0 <= r[end] - r[0] <= MAX_SECONDS * 1000]
    if not use:
        return None

    def middle(values: Sequence[float]) -> Optional[float]:
        return round(statistics.median(values) / 1000, 2) if values else None

    totals = sorted(r[end] - r[0] for r in use)
    translated = [r for r in use if r[2] is not None and r[1] <= r[2] <= r[3]]
    return {
        "captions": len(use),
        "on_screen": on_screen,
        "median": middle(totals),
        "p90": round(totals[min(len(totals) - 1, int(len(totals) * 0.9))] / 1000, 2),
        "to_text": middle([r[1] - r[0] for r in use]),
        "to_translation": middle([r[2] - r[1] for r in translated]),
        "to_sent": middle([r[3] - (r[2] if r in translated else r[1]) for r in use]),
        "to_screen": middle([r[4] - r[3] for r in use]) if on_screen else None,
    }


def points(rows: Sequence[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
    """One bar of the graph per row of ``summarise``, in seconds.

    The steps add up to the total. One that did not happen, such as drawing when no page was
    open, is None.
    """
    out = []
    for spoken, text, translated, sent, shown in rows:
        end = shown if shown is not None else sent
        if end is None or not 0 <= end - spoken <= MAX_SECONDS * 1000:
            continue
        done = translated if translated is not None and text <= translated <= sent else None
        out.append({
            "at": spoken,
            "total": round((end - spoken) / 1000, 2),
            "to_text": round((text - spoken) / 1000, 2),
            "to_translation": round((done - text) / 1000, 2) if done is not None else None,
            "to_sent": round((sent - (done if done is not None else text)) / 1000, 2),
            "to_screen": round((shown - sent) / 1000, 2) if shown is not None else None,
        })
    return out


def _rows(conn: sqlite3.Connection, last: Optional[int]) -> List[Tuple[Any, ...]]:
    return conn.execute(
        f"SELECT c.spoken_ms, c.text_ms, t.translation_ts_ms, c.sent_ms, c.shown_ms FROM {TABLE} c "
        "JOIN transcriptions t ON t.id = c.row_id WHERE c.sent_ms IS NOT NULL ORDER BY c.row_id DESC LIMIT ?",
        (last if last is not None else -1,)).fetchall()


def read_points(database: str, last: int = GRAPH) -> List[Dict[str, Any]]:
    """The graph's bars for a session, oldest first."""
    try:
        with closing(sqlite3.connect(f"file:{_quote(database)}?mode=ro", uri=True, timeout=2)) as conn:
            return points(_rows(conn, last))[::-1]
    except sqlite3.Error:
        return []


def read(database: str, last: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A session's figures over its ``last`` captions, or all. None when it was not timed."""
    try:
        with closing(sqlite3.connect(f"file:{_quote(database)}?mode=ro", uri=True, timeout=2)) as conn:
            result = summarise(_rows(conn, last))
            if result is not None:
                model = conn.execute("SELECT mt_model FROM transcriptions WHERE mt_model IS NOT NULL "
                                     "ORDER BY id DESC LIMIT 1").fetchone()
                result["translation_model"] = str(model[0]) if model else ""
            return result
    except sqlite3.Error:
        return None


def recent_sessions(folder: str, limit: int = 8, look_at: int = 40) -> List[str]:
    """The newest session databases below ``folder``, newest first, at most ``look_at`` of them."""
    found = glob.glob(os.path.join(glob.escape(folder), "**", "*.db"), recursive=True)
    return sorted(found, key=lambda p: os.path.basename(p), reverse=True)[:look_at]
