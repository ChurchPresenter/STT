"""How long a word takes from being said to being on the screen.

Measured twice, for every word: until its transcription is on screen, and until a translation
that covers it is. A listener waits for the word, not for the caption: with a translation that
starts when the sentence is over, the first word waits for the whole sentence too. Each of the two
is also taken until the finished caption is there.

All times are the server's own:

* **said**: when the sound of the word reached the server. Each piece of sound is stamped as it
  arrives (``TimedQueue``), and the speech model says where in the sound a word ended
  (``AudioClock`` turns that into a time).
* **sent**: when text that reaches as far as that word first left for the screens, whether it was
  live text or a finished caption.
* **shown**: when the first open viewer page said it had drawn it. The page only says so; the time
  is taken here, so its own clock does not matter.

They are kept in the session's own database: ``caption_times`` has each caption's last word, and
``screen_times`` what was sent and drawn. What happens before the sound reaches this machine, and
in a projector after it, is not seen.

Stdlib-only so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import bisect
import glob
import json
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
SCREEN_TABLE = "screen_times"
MUSIC_TABLE = "music_times"
QUIET_TABLE = "quiet_times"
#: What is timed: the transcription, and its translation.
KINDS = TEXT, TRANSLATION = "text", "translation"
#: Captions the live figures are taken over, or those of the graph's width when they are more.
RECENT = 60
#: The graph's width. While transcribing it ends now, so it moves on when nothing is said.
GRAPH_SECONDS = 600.0
#: Music heard again within this many seconds is the same piece, and a shorter one is a slip.
MUSIC_GAP = 5.0
MUSIC_LEAST = 3.0
#: The same for nobody speaking. The break is short, or a speaker's pauses would run together; the
#: length is well past a pause, so a gap with no band can be speech that got no caption.
QUIET_GAP = 2.0
QUIET_LEAST = 10.0
_LEAST = {MUSIC_TABLE: MUSIC_LEAST, QUIET_TABLE: QUIET_LEAST}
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
                 "text_ms INTEGER NOT NULL)")
    conn.execute(f"CREATE TABLE IF NOT EXISTS {SCREEN_TABLE} (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, "
                 "row_id INTEGER, spoken_ms INTEGER, sent_ms INTEGER NOT NULL, shown_ms INTEGER)")
    for table in _LEAST:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (start_ms INTEGER PRIMARY KEY, end_ms INTEGER NOT NULL)")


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


class Stretches:
    """The recorder's side: notes when music was playing, or nobody spoke. There are no captions
    to time then, and the graph says so instead of standing still."""

    def __init__(self, table: str = MUSIC_TABLE, gap: float = MUSIC_GAP, write_every: float = 2.0) -> None:
        self._table = table
        self._gap = gap
        self._every = write_every
        self._database = ""
        self._start = self._heard = self._written = 0.0

    def heard(self, conn: sqlite3.Connection, database: str, now: float) -> None:
        """Call again and again while it lasts. The end is written as it goes on, so a
        session that is cut off keeps it."""
        if database != self._database:
            ensure_table(conn)
        if database != self._database or not 0 <= now - self._heard <= self._gap:
            self._database, self._start, self._written = database, now, 0.0
        self._heard = now
        if now - self._written >= self._every:
            self._written = now
            conn.execute(f"INSERT OR REPLACE INTO {self._table} (start_ms, end_ms) VALUES (?, ?)",
                         (int(self._start * 1000), int(now * 1000)))
            conn.commit()


class ScreenTimes:
    """The web side: notes when words were sent and drawn, on a thread of its own so that
    neither sending a caption nor a page's message ever waits for the database."""

    def __init__(self, write_every: float = 1.0) -> None:
        self._every = write_every
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        #: (database, kind, row id, spoken ms, sent ms, shown ms). The shown time comes later,
        #: as an entry of its own with the same first four.
        self._todo: List[Tuple[str, str, Optional[int], Optional[int], int, Optional[int]]] = []
        self._forget("")

    def _forget(self, database: str) -> None:
        self._database = database
        #: Finished captions (row ids) and live text (marks) sent, and not yet drawn.
        self._sent: Dict[Tuple[str, str, int], Tuple[float, Optional[int]]] = {}
        self._seen: Set[Tuple[str, int]] = set()
        self._reached: Dict[str, int] = {}
        self._mark = 0

    def sent(self, database: Optional[str], kind: str, ids: Iterable[int], spoken_ms: Optional[int],
             now: float) -> int:
        """An update of ``kind`` is going out with these finished captions, and with live text
        whose last word was said at ``spoken_ms``. Only the first time counts. Returns the mark
        a page sends back when it has drawn the live text, 0 for none."""
        if not database:
            return 0
        with self._lock:
            if database != self._database:
                self._forget(database)
            for i in ids:
                if (kind, i) not in self._seen:
                    self._seen.add((kind, i))
                    self._sent[kind, "row", i] = now, None
                    self._add(kind, i, None, now, None)
            if not spoken_ms or spoken_ms <= self._reached.get(kind, 0):
                return 0
            self._reached[kind] = spoken_ms
            self._mark += 1
            self._sent[kind, "mark", self._mark] = now, spoken_ms
            self._add(kind, None, spoken_ms, now, None)
            for old in [k for k, v in self._sent.items() if now - v[0] > MAX_SECONDS]:
                del self._sent[old]
            return self._mark

    def shown(self, database: Optional[str], kind: Any, ids: Any, mark: Any, now: float) -> None:
        """A page says these are on its screen. Anyone may open a viewer page, so only what was
        just sent is accepted, and only once."""
        with self._lock:
            if not database or database != self._database or kind not in KINDS:
                return
            said = [("row", i) for i in ids[:50]] if isinstance(ids, list) else []
            for what, i in [*said, ("mark", mark)]:
                sent = self._sent.pop((kind, what, i), None) if type(i) is int else None
                if sent is not None and now - sent[0] <= MAX_SECONDS:
                    self._add(kind, i if what == "row" else None, sent[1], sent[0], now)

    def _add(self, kind: str, row_id: Optional[int], spoken_ms: Optional[int], sent: float,
             shown: Optional[float]) -> None:
        self._todo.append((self._database, kind, row_id, spoken_ms, int(sent * 1000),
                           int(shown * 1000) if shown is not None else None))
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
                    ensure_table(conn)
                    for name, kind, row_id, spoken, sent, shown in todo:
                        if name != database:
                            continue
                        if shown is None:
                            conn.execute(f"INSERT INTO {SCREEN_TABLE} (kind, row_id, spoken_ms, sent_ms) "
                                         "VALUES (?, ?, ?, ?)", (kind, row_id, spoken, sent))
                        else:
                            conn.execute(f"UPDATE {SCREEN_TABLE} SET shown_ms = ? WHERE kind = ? AND row_id IS ? "
                                         "AND spoken_ms IS ?", (shown, kind, row_id, spoken))
                    conn.commit()
            except sqlite3.Error:
                pass  # a figure is missing; the caption is not


def _quote(path: str) -> str:
    from urllib.parse import quote

    return quote(os.path.abspath(path).replace(os.sep, "/"))


def word_times(spoken_ms: int, words_json: Optional[str], start: float, end: float, text: str) -> List[int]:
    """When each word of a caption was said. Its last one was at ``spoken_ms``.

    The speech model's own word times place the others. A model that keeps none gets its words
    spread evenly over the caption, which is right to a few tenths of a second.
    """
    try:
        ends = [int(w["e_ms"]) for w in json.loads(words_json)] if words_json else []
    except (ValueError, TypeError, KeyError):
        ends = []
    if ends:
        return [spoken_ms - max(0, ends[-1] - e) for e in ends]
    count = len(text.split())
    length = max(0.0, min(end - start, MAX_SECONDS)) * 1000
    return [int(spoken_ms - length * (count - 1 - i) / count) for i in range(count)]


class Reached:
    """Up to which spoken word the screen had got, and when."""

    def __init__(self, events: Iterable[Tuple[int, int]]) -> None:
        """``events`` are (last word said at, on screen at)."""
        self._words: List[int] = []
        self._times: List[int] = []
        for at, word in sorted((at, word) for word, at in events):
            if not self._words or word > self._words[-1]:
                self._words.append(word)
                self._times.append(at)

    def wait(self, word: int) -> Optional[float]:
        """Seconds from a word being said to its being on screen. None when it never was."""
        i = bisect.bisect_left(self._words, word - 1)
        if i == len(self._words):
            return None
        seconds = (self._times[i] - word) / 1000
        return max(0.0, seconds) if seconds <= MAX_SECONDS else None


def _middle(values: Sequence[float]) -> Optional[float]:
    return round(statistics.median(values), 2) if values else None


def _tenth(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))], 2)


def finished_waits(words: Sequence[int], sent: int, there: int) -> Optional[List[float]]:
    """Seconds until each word stood on the screen in its finished caption, which was complete at
    ``there``. A page can reveal a caption word by word: its first words are there well before."""
    if (there - max(words, default=there)) / 1000 > MAX_SECONDS:
        return None  # repaired later, not shown live
    return [max(0.0, (sent + (there - sent) * (i + 1) / len(words) - w) / 1000) for i, w in enumerate(words)]


def measure(captions: Sequence[Tuple[Any, ...]], screen: Sequence[Tuple[Any, ...]]) -> Optional[Dict[str, Any]]:
    """The figures and the graph's points.

    ``captions``: (row id, spoken, text saved, translated, words_json, start, end, text), oldest
    first. ``screen``: (kind, row id or None, spoken or None, sent, shown or None).

    Each kind has two waits for every word: until it is first there, live text included, and
    until its finished caption is (``finished``, ``<kind>_done``). They end when a page has drawn
    it. A caption no page drew has no point then: nobody was looking, and the time it was sent
    is another measure, which made the figure jump. Only when no page drew any of them are they
    all taken to when they were sent, and ``on_screen`` is False.

    ``live`` says whether live text counted, ``live_hidden`` that it was sent but no page showed it.
    """
    points = [{"at": c[1], "to_text": round((c[2] - c[1]) / 1000, 2),
               "to_translation": round((c[3] - c[2]) / 1000, 2) if c[3] is not None and c[3] >= c[2] else None}
              for c in captions]
    result: Dict[str, Any] = {}
    for kind in KINDS:
        rows = {s[1]: (s[3], s[4]) for s in screen if s[0] == kind and s[1] is not None}
        lives = [s for s in screen if s[0] == kind and s[1] is None]
        on_screen = any(rows.get(c[0], (0, None))[1] is not None for c in captions)
        shown_live = [(s[2], s[4] if on_screen else s[3]) for s in lives if s[4] is not None or not on_screen]
        reached = Reached(shown_live)
        first: List[float] = []
        done: List[float] = []
        for caption, point in zip(captions, points):
            point[kind] = point[f"{kind}_most"] = point[f"{kind}_done"] = None
            sent, shown = rows.get(caption[0], (None, None))
            there = shown if on_screen else sent
            words = word_times(caption[1], *caption[4:8])
            finished = finished_waits(words, sent, there) if there is not None and words else None
            if not finished:
                continue
            waits = [f if w is None else min(w, f) for w, f in zip(map(reached.wait, words), finished)]
            point[kind] = round(sum(waits) / len(waits), 2)
            point[f"{kind}_most"] = round(max(waits), 2)
            point[f"{kind}_done"] = round(sum(finished) / len(finished), 2)
            first += waits
            done += finished
        result[kind] = {"median": _middle(first), "p90": _tenth(first), "on_screen": on_screen,
                        "finished": {"median": _middle(done), "p90": _tenth(done)},
                        "live": bool(shown_live), "live_hidden": bool(lives) and not shown_live} if first else None
    points = [p for p in points if any(p[kind] is not None for kind in KINDS)]
    if not points:
        return None
    return {**result, "captions": len(points), "points": points,
            "to_text": _middle([p["to_text"] for p in points]),
            "to_translation": _middle([p["to_translation"] for p in points if p["to_translation"] is not None])}


def read_stretches(database: str, table: str, since_ms: int) -> List[List[int]]:
    """[start, end] of each stretch of music or quiet since then, oldest first."""
    try:
        with closing(sqlite3.connect(f"file:{_quote(database)}?mode=ro", uri=True, timeout=2)) as conn:
            return [list(r) for r in conn.execute(
                f"SELECT start_ms, end_ms FROM {table} WHERE end_ms >= ? AND end_ms - start_ms >= ? "
                "ORDER BY start_ms", (since_ms, int(_LEAST[table] * 1000)))]
    except sqlite3.Error:
        return []  # a session from before these were noted


def read(database: str, last: Optional[int] = None, since_ms: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A session's figures over its ``last`` captions, or all. ``since_ms`` adds the ones said
    since then when that is more. None when it was not timed."""
    try:
        with closing(sqlite3.connect(f"file:{_quote(database)}?mode=ro", uri=True, timeout=2)) as conn:
            newest = -1 if last is None else last
            if last is not None and since_ms is not None:
                newest = max(last, conn.execute(f"SELECT COUNT(*) FROM {TABLE} WHERE spoken_ms >= ?",
                                                (since_ms,)).fetchone()[0])
            captions = conn.execute(
                "SELECT c.row_id, c.spoken_ms, c.text_ms, t.translation_ts_ms, t.words_json, COALESCE(t.start_time, 0), "
                f"COALESCE(t.end_time, 0), t.text FROM {TABLE} c JOIN transcriptions t ON t.id = c.row_id "
                "ORDER BY c.row_id DESC LIMIT ?", (newest,)).fetchall()[::-1]
            if not captions:
                return None
            # Nothing said in these captions can have been on a screen before this.
            since = captions[0][1] - int(MAX_SECONDS * 1000) if last is not None else 0
            screen = conn.execute(f"SELECT kind, row_id, spoken_ms, sent_ms, shown_ms FROM {SCREEN_TABLE} "
                                  "WHERE sent_ms >= ?", (since,)).fetchall()
            result = measure(captions, screen)
            if result is not None:
                model = conn.execute("SELECT mt_model FROM transcriptions WHERE mt_model IS NOT NULL "
                                     "ORDER BY id DESC LIMIT 1").fetchone()
                result["translation_model"] = str(model[0]) if model else ""
            return result
    except sqlite3.Error:
        return None


def recent_sessions(folder: str, look_at: int = 40) -> List[str]:
    """The newest session databases below ``folder``, newest first, at most ``look_at`` of them."""
    found = glob.glob(os.path.join(glob.escape(folder), "**", "*.db"), recursive=True)
    return sorted(found, key=lambda p: os.path.basename(p), reverse=True)[:look_at]
