"""Timing a caption from the spoken word to the screen."""
import sqlite3
from types import SimpleNamespace

import pytest

from stt import caption_latency as cl
from stt import latency_routes


def session(path, rows=()):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE transcriptions (id INTEGER PRIMARY KEY, text TEXT, is_final INTEGER DEFAULT 1, "
                 "denied INTEGER, translation_ts_ms INTEGER, mt_model TEXT)")
    conn.execute("INSERT INTO transcriptions (text) VALUES (' ')")
    conn.executemany("INSERT INTO transcriptions (text, is_final, denied) VALUES (?, ?, ?)", rows)
    conn.commit()
    return conn


def times(conn):
    return conn.execute("SELECT * FROM caption_times ORDER BY row_id").fetchall()


def test_the_queue_says_when_an_item_was_put_in(monkeypatch):
    now = iter([10.0, 11.0])
    monkeypatch.setattr(cl.time, "time", lambda: next(now))
    q = cl.TimedQueue()
    q.put(b"a")
    q.put(b"b")
    assert (q.get(), q.taken_put_at) == (b"a", 10.0)
    assert (q.get(), q.taken_put_at) == (b"b", 11.0)
    assert q.empty()


def test_a_place_in_the_sound_becomes_a_time():
    clock = cl.AudioClock()
    assert clock.when(1.0) is None
    clock.mark(1.0, 101.0)
    clock.mark(2.0, 102.2)   # this piece came 0.2 s late
    assert clock.when(1.0) == 101.0
    assert clock.when(1.5) == pytest.approx(101.7)
    assert clock.when(2.4) == 102.2   # a word cannot have been heard later than its sound
    clock.mark(0.5, 300.0)            # a new file counts from zero
    assert clock.when(0.5) == 300.0


def test_sound_no_longer_remembered_has_no_time():
    clock = cl.AudioClock(keep=2)
    for i in range(1, 6):
        clock.mark(float(i), 100.0 + i)
    assert clock.when(1.0) is None and clock.when(5.0) == 105.0


def test_only_the_newest_shown_caption_is_timed(tmp_path):
    conn, spoken = session(tmp_path / "a.db"), cl.SpokenTimes()
    spoken.clock.mark(5.0, 100.0)
    assert not spoken.note(conn, "a", 5.0, 101.0)   # the blank first row
    conn.executemany("INSERT INTO transcriptions (text, is_final, denied) VALUES (?, ?, ?)",
                     [("one", 1, 0), ("two", 1, 0), ("live", 0, 0)])
    assert spoken.note(conn, "a", 4.0, 101.5)
    assert times(conn) == [(3, 99000, 101500, None, None)]
    assert not spoken.note(conn, "a", 4.0, 102.0)   # nothing new
    for text, denied, end in (("music", 1, 4.5), ("held", 0, None)):
        conn.execute("INSERT INTO transcriptions (text, denied) VALUES (?, ?)", (text, denied))
        assert not spoken.note(conn, "a", end, 102.0)
    assert len(times(conn)) == 1
    conn.close()


def test_a_new_session_file_starts_again(tmp_path):
    a, b, spoken = session(tmp_path / "a.db", [("x", 1, 0)] * 5), session(tmp_path / "b.db", [("y", 1, 0)]), cl.SpokenTimes()
    spoken.clock.mark(1.0, 100.0)
    assert spoken.note(a, "a", 1.0, 101.0) and spoken.note(b, "b", 1.0, 102.0)
    assert [r[0] for r in times(b)] == [2]
    a.close()
    b.close()


@pytest.fixture
def timed(tmp_path):
    path = str(tmp_path / "2026-01-04_100000.db")
    conn = session(path, [("one", 1, 0), ("two", 1, 0)])
    cl.ensure_table(conn)
    conn.executemany("INSERT INTO caption_times (row_id, spoken_ms, text_ms) VALUES (?, ?, ?)",
                     [(2, 100_000, 101_000), (3, 200_000, 201_000)])
    conn.execute("UPDATE transcriptions SET translation_ts_ms = 102000, mt_model = 'gemma' WHERE id = 2")
    conn.commit()
    yield path, conn
    conn.close()


def test_sent_and_shown_are_kept_once(timed):
    path, conn = timed
    screens = cl.ScreenTimes(write_every=60)
    screens.sent(path, [2], 102.5)
    screens.sent(path, [2, 3], 103.0)
    screens.shown(path, [2, 99, "3", True, None], 104.0)
    screens.shown(path, [2], 109.0)
    screens.shown(path, "2", 109.0)
    screens.shown("other", [3], 104.0)
    screens.shown(path, [3], 103.0 + cl.MAX_SECONDS + 1)   # far too late to be live
    screens.write()
    assert times(conn) == [(2, 100000, 101000, 102500, 104000), (3, 200000, 201000, 103000, None)]


def test_a_new_session_forgets_the_old_ids(timed):
    path, _conn = timed
    screens = cl.ScreenTimes(write_every=60)
    screens.sent("before", [2], 1.0)
    screens.sent(None, [3], 1.0)
    screens.sent(path, [2], 102.5)
    assert screens._sent == {2: 102.5}


def test_they_are_written_without_being_asked(timed):
    path, conn = timed
    screens = cl.ScreenTimes(write_every=0.01)
    screens.sent(path, [2], 102.5)
    thread = screens._thread
    assert thread is not None
    thread.join(10)
    assert times(conn)[0][3] == 102500
    screens.sent(path, [3], 103.0)   # and again after it has rested
    screens._thread.join(10)
    assert times(conn)[1][3] == 103000


def test_a_database_that_is_gone_is_no_trouble(tmp_path):
    screens = cl.ScreenTimes(write_every=60)
    screens.sent(str(tmp_path / "gone.db"), [1], 1.0)
    screens.write()
    assert not (tmp_path / "gone.db").exists() and cl.read(str(tmp_path / "gone.db")) is None


def test_the_figures_add_up_step_by_step():
    row = (0, 1000, 3000, 3200, 3500)
    assert cl.summarise([row] * 10) == {
        "captions": 10, "on_screen": True, "median": 3.5, "p90": 3.5,
        "to_text": 1.0, "to_translation": 2.0, "to_sent": 0.2, "to_screen": 0.3}


def test_without_a_page_it_ends_at_sending():
    got = cl.summarise([(0, 1000, None, 1200, None)] * 3 + [(0, 1000, None, 1200, 1300)])
    assert (got["on_screen"], got["median"], got["to_translation"], got["to_screen"]) == (False, 1.2, None, None)


def test_a_repaired_caption_is_not_live_and_nothing_gives_nothing():
    assert cl.summarise([]) is None and cl.summarise([(0, 1000, None, 999_000, None)]) is None


def test_reading_a_session(timed):
    path, conn = timed
    assert cl.read(path) is None
    conn.execute("UPDATE caption_times SET sent_ms = 102100 WHERE row_id = 2")
    conn.commit()
    got = cl.read(path, 30)
    assert (got["captions"], got["median"], got["translation_model"]) == (1, 2.1, "gemma")


@pytest.fixture
def server(tmp_path, timed):
    flask = pytest.importorskip("flask")
    path, conn = timed
    conn.execute("UPDATE caption_times SET sent_ms = 102100 WHERE row_id = 2")
    conn.commit()
    session(tmp_path / "2026-01-05_100000.db").close()   # from before captions were timed
    box = SimpleNamespace(config={}, allowed=True, saved=0, state={"db_name": path, "running": True})

    def save(_config):
        box.saved += 1

    app = flask.Flask(__name__)
    latency_routes.register(app, latency_routes.Host(
        config=lambda: box.config, save_config=save, state_get=lambda k, d=None: box.state.get(k, d),
        check_ip_whitelist=lambda: box.allowed, sessions_dir=str(tmp_path)))
    box.http = app.test_client()
    return box


def test_the_page_gets_the_running_session_and_the_earlier_ones(server):
    now = server.http.get("/api/latency").json
    assert now["running"] and now["latency"]["median"] == 2.1 and now["warn_seconds"] == cl.DEFAULT_WARN_SECONDS
    assert [s["session"] for s in server.http.get("/api/latency/sessions").json["sessions"]] == ["2026-01-04_100000"]
    server.state = {}
    assert server.http.get("/api/latency").json["latency"] is None


def test_the_limit_is_saved(server):
    assert server.http.post("/api/latency/limit", json={"warn_seconds": 5}).json["success"]
    assert server.config == {"latency": {"warn_seconds": 5.0}} and server.saved == 1
    assert server.http.get("/api/latency").json["warn_seconds"] == 5.0
    for bad in ({}, {"warn_seconds": "x"}, {"warn_seconds": 0}, {"warn_seconds": 999}):
        assert server.http.post("/api/latency/limit", json=bad).status_code == 400
    assert server.saved == 1


def test_only_the_operator_may_look(server):
    server.allowed = False
    assert server.http.get("/api/latency").status_code == 403
    assert server.http.get("/api/latency/sessions").status_code == 403
    assert server.http.post("/api/latency/limit", json={"warn_seconds": 5}).status_code == 403


def test_a_bar_is_made_of_steps_that_add_up():
    rows = [(0, 1000, 3000, 3200, 3500), (0, 1000, 900, 1200, None), (0, 1000, None, None, None), (0, 1000, None, 999_000, None)]
    first, second = cl.points(rows)
    assert first == {"at": 0, "total": 3.5, "to_text": 1.0, "to_translation": 2.0, "to_sent": 0.2, "to_screen": 0.3}
    # A translation stamped before the text cannot be shown as a step.
    assert second == {"at": 0, "total": 1.2, "to_text": 1.0, "to_translation": None, "to_sent": 0.2, "to_screen": None}


def test_the_graph_runs_from_oldest_to_newest(timed, server):
    path, conn = timed
    conn.execute("UPDATE caption_times SET sent_ms = 201500 WHERE row_id = 3")
    conn.commit()
    assert [b["at"] for b in cl.read_points(path)] == [100_000, 200_000]
    assert [b["at"] for b in cl.read_points(path, 1)] == [200_000]
    assert len(server.http.get("/api/latency").json["captions"]) == 2
    assert cl.read_points("/nowhere.db") == []
