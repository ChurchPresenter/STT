"""Timing a caption from the spoken word to the screen."""
import sqlite3
from types import SimpleNamespace

import pytest

from stt import caption_latency as cl
from stt import latency_routes


def session(path, rows=()):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE transcriptions (id INTEGER PRIMARY KEY, text TEXT, is_final INTEGER DEFAULT 1, "
                 "denied INTEGER, translation_ts_ms INTEGER, mt_model TEXT, start_time REAL, end_time REAL, words_json TEXT)")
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
    assert times(conn) == [(3, 99000, 101500)]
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


def caption(row_id=1, spoken=10_000, text_at=10_500, translated=None, words=None, length=4.0, text="a b c d"):
    return (row_id, spoken, text_at, translated, words, 0.0, length, text)


def test_words_are_placed_by_the_models_own_times():
    assert cl.word_times(10_000, '[{"e_ms": 500}, {"e_ms": 1200}, {"e_ms": 3000}]', 0, 9, "x") == [7500, 8200, 10_000]
    for none in (None, "", "[]", "{", '[{"w": "a"}]'):   # else evenly over the caption
        assert cl.word_times(10_000, none, 0.0, 4.0, "a b c d") == [7000, 8000, 9000, 10_000]
    assert cl.word_times(10_000, None, 0, 4, "") == []


def test_a_word_waits_for_the_first_text_that_reaches_it():
    reached = cl.Reached([(5000, 6000), (3000, 3500), (3000, 9000), (9000, 9400)])
    assert [reached.wait(w) for w in (2000, 3000, 4000, 9000)] == [1.5, 0.5, 2.0, 0.4]
    assert reached.wait(9500) is None and cl.Reached([(1000, 900_000)]).wait(1000) is None
    assert cl.Reached([(5000, 4000)]).wait(5000) == 0.0   # the clocks disagree by a little


def test_a_translation_after_the_sentence_makes_its_first_word_wait_longest():
    # Said at 7, 8, 9 and 10 s. Live text follows each by half a second; the finished caption
    # comes at 10.8 and the translation at 11.
    live = [("text", None, w, w + 500, None) for w in (7000, 8000, 9000, 10_000)]
    got = cl.measure([caption(translated=10_900)],
                     [*live, ("text", 1, None, 10_800, None), ("translation", 1, None, 11_000, None)])
    point = got["points"][0]
    assert (point["text"], point["text_done"]) == (0.5, 2.3)
    assert (point["translation"], point["translation_most"], point["translation_done"]) == (2.5, 4.0, 2.5)
    assert (point["to_text"], point["to_translation"]) == (0.5, 0.4)
    assert got["text"] == {"median": 0.5, "p90": 0.5, "on_screen": False, "live": True, "live_hidden": False,
                           "finished": {"median": 2.3, "p90": 3.8}}
    assert got["translation"] == {"median": 2.5, "p90": 4.0, "on_screen": False, "live": False, "live_hidden": False,
                                  "finished": {"median": 2.5, "p90": 4.0}}


def test_live_translation_shortens_the_first_wait_only():
    got = cl.measure([caption()], [("translation", None, 8000, 8600, None), ("translation", 1, None, 11_000, None)])
    assert got["points"][0]["translation"] == pytest.approx((1.6 + 0.6 + 2 + 1) / 4)
    assert got["points"][0]["translation_done"] == 2.5


def test_a_caption_revealed_word_by_word_is_there_word_by_word():
    # Sent at 11 s and complete at 13: its four words appear at 11.5, 12, 12.5 and 13.
    got = cl.measure([caption()], [("text", 1, None, 11_000, 13_000)])
    assert (got["points"][0]["text_done"], got["points"][0]["text_most"]) == (3.75, 4.5)


def test_what_no_page_drew_leaves_a_gap_and_never_changes_the_measure():
    captions = [caption(n, n * 10_000, n * 10_000 + 500) for n in (1, 2, 3, 4)]
    live = [("translation", None, n * 10_000, n * 10_000 + 600, None) for n in (1, 2, 3, 4)]
    rows = [("translation", n, None, n * 10_000 + 1000, n * 10_000 + 1000 if n in (1, 4) else None) for n in (1, 2, 3, 4)]
    got = cl.measure(captions, live + rows)
    # The page hides live text and was itself hidden for the second and third caption.
    assert [p["at"] for p in got["points"]] == [10_000, 40_000]
    assert [p["translation"] for p in got["points"]] == [2.5, 2.5]
    assert got["translation"]["on_screen"] and got["translation"]["live_hidden"] and not got["translation"]["live"]
    # Nobody was looking at all: everything is taken to when it was sent.
    got = cl.measure(captions, [(*s[:4], None) for s in live + rows])
    assert got["captions"] == 4 and not got["translation"]["on_screen"] and got["translation"]["live"]


def test_a_caption_repaired_much_later_is_not_a_wait():
    assert cl.measure([caption()], [("text", 1, None, 200_000, None)]) is None


def test_nothing_sent_gives_nothing():
    assert cl.measure([caption()], []) is None and cl.measure([], []) is None


@pytest.fixture
def timed(tmp_path):
    path = str(tmp_path / "2026-01-04_100000.db")
    conn = session(path, [("one two", 1, 0), ("three", 1, 0)])
    cl.ensure_table(conn)
    conn.executemany("INSERT INTO caption_times (row_id, spoken_ms, text_ms) VALUES (?, ?, ?)",
                     [(2, 100_000, 101_000), (3, 200_000, 201_000)])
    conn.execute("UPDATE transcriptions SET translation_ts_ms = 102000, mt_model = 'gemma', start_time = 0, end_time = 4 "
                 "WHERE id = 2")
    conn.commit()
    yield path, conn
    conn.close()


def on_screen(conn):
    return conn.execute("SELECT kind, row_id, spoken_ms, sent_ms, shown_ms FROM screen_times ORDER BY id").fetchall()


def test_sent_and_shown_are_kept_once(timed):
    path, conn = timed
    screens = cl.ScreenTimes(write_every=60)
    assert screens.sent(path, "translation", [2], 0, 102.5) == 0
    assert screens.sent(path, "translation", [2, 3], None, 103.0) == 0
    screens.shown(path, "translation", [2, 99, "3", True, None], None, 104.0)
    screens.write()
    screens.shown(path, "translation", [2], 1, 109.0)
    screens.shown(path, "translation", "2", "1", 109.0)
    screens.shown(path, "text", [3], None, 104.0)          # another page's text
    screens.shown(path, ["translation"], [3], None, 104.0)
    screens.shown("other", "translation", [3], None, 104.0)
    screens.shown(path, "translation", [3], None, 103.0 + cl.MAX_SECONDS + 1)   # far too late to be live
    screens.write()
    assert on_screen(conn) == [("translation", 2, None, 102_500, 104_000), ("translation", 3, None, 103_000, None)]


def test_live_text_counts_only_when_it_reaches_further(timed):
    path, conn = timed
    screens = cl.ScreenTimes(write_every=60)
    marks = [screens.sent(path, "text", [], ms, 100.0 + i) for i, ms in enumerate((99_000, 99_000, 98_000, 99_500))]
    assert marks == [1, 0, 0, 2]
    assert screens.sent(path, "translation", [], 99_000, 104.0) == 3   # the translation is behind
    screens.shown(path, "text", None, 2, 103.2)
    screens.shown(path, "text", None, 3, 104.2)
    screens.write()
    assert on_screen(conn) == [("text", None, 99_000, 100_000, None), ("text", None, 99_500, 103_000, 103_200),
                               ("translation", None, 99_000, 104_000, None)]


def test_what_was_never_drawn_is_forgotten(timed):
    path, _conn = timed
    screens = cl.ScreenTimes(write_every=60)
    for i in range(300):
        screens.sent(path, "text", [i], i + 1, float(i))
    assert len(screens._sent) <= 2 * (cl.MAX_SECONDS + 1)


def test_a_new_session_forgets_the_old_ids(timed):
    path, _conn = timed
    screens = cl.ScreenTimes(write_every=60)
    screens.sent("before", "text", [2], 5000, 1.0)
    screens.sent(None, "text", [3], 6000, 1.0)
    assert screens.sent(path, "text", [2], 4000, 102.5) == 1


def test_they_are_written_without_being_asked(timed):
    path, conn = timed
    screens = cl.ScreenTimes(write_every=0.01)
    for row in (2, 3):   # and again after it has rested
        screens.sent(path, "text", [row], 0, 102.5)
        thread = screens._thread
        assert thread is not None
        thread.join(10)
        assert on_screen(conn)[-1][1] == row


def test_a_database_that_is_gone_is_no_trouble(tmp_path):
    screens = cl.ScreenTimes(write_every=60)
    screens.sent(str(tmp_path / "gone.db"), "text", [1], 0, 1.0)
    screens.write()
    assert not (tmp_path / "gone.db").exists() and cl.read(str(tmp_path / "gone.db")) is None


def send(conn, *rows):
    conn.executemany("INSERT INTO screen_times (kind, row_id, spoken_ms, sent_ms) VALUES (?, ?, ?, ?)", rows)
    conn.commit()


def test_reading_a_session(timed):
    path, conn = timed
    assert cl.read(path) is None
    send(conn, ("translation", 2, None, 102_000), ("translation", 3, None, 201_500))
    got = cl.read(path)
    assert (got["captions"], got["points"][0]["translation"], got["translation_model"]) == (2, 3.0, "gemma")
    assert [p["at"] for p in cl.read(path, 1)["points"]] == [200_000]


@pytest.fixture
def server(tmp_path, timed):
    flask = pytest.importorskip("flask")
    path, conn = timed
    send(conn, ("translation", 2, None, 102_000))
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
    assert now["running"] and now["latency"]["translation"]["median"] == 3.0 and now["warn_seconds"] == cl.DEFAULT_WARN_SECONDS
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


def test_music_is_kept_as_pieces_while_it_plays(tmp_path):
    path = str(tmp_path / "m.db")
    conn, music = session(path), cl.Stretches()
    for now in (100.0, 100.5, 101.0, 102.5, 104.5, 107.0, 109.0,  # one piece, with a short break in it
                200.0, 201.0,                                     # a slip of the detector
                300.0, 302.0, 304.0):
        music.heard(conn, path, now)
    assert cl.read_stretches(path, cl.MUSIC_TABLE, 0) == [[100_000, 109_000], [300_000, 304_000]]
    assert cl.read_stretches(path, cl.MUSIC_TABLE, 200_000) == [[300_000, 304_000]]


def test_a_session_from_before_music_was_noted(tmp_path):
    path = str(tmp_path / "old.db")
    session(path).close()
    assert cl.read_stretches(path, cl.MUSIC_TABLE, 0) == [] and cl.read_stretches(str(tmp_path / "gone.db"), cl.QUIET_TABLE, 0) == []


def test_the_graph_gets_every_caption_in_its_width(timed):
    path, conn = timed
    send(conn, ("translation", 2, None, 102_000), ("translation", 3, None, 201_500))
    assert cl.read(path, 1, 0)["captions"] == 2
    assert cl.read(path, 1, 150_000)["captions"] == 1
    assert cl.read(path, 2, 999_000)["captions"] == 2, "the figures stay when nobody has spoken for a while"


def test_the_page_gets_the_music_and_the_servers_clock(server, monkeypatch):
    conn = sqlite3.connect(server.state["db_name"])
    music = cl.Stretches()
    for now in (900.0, 902.0, 904.0):
        music.heard(conn, server.state["db_name"], now)
    monkeypatch.setattr(latency_routes.time, "time", lambda: 1000.0)
    got = server.http.get("/api/latency").json
    assert (got["now"], got["music"], got["quiet"]) == (1_000_000, [[900_000, 904_000]], [])


def test_quiet_is_ten_seconds_without_speech_and_not_a_speakers_pauses(tmp_path):
    path = str(tmp_path / "q.db")
    conn, quiet = session(path), cl.Stretches(cl.QUIET_TABLE, cl.QUIET_GAP)
    pauses = [100.0 + n * 3 + part for n in range(10) for part in (0.0, 0.5)]  # speech in between
    for now in pauses + [200.0 + n / 2 for n in range(16)] + [300.0 + n / 2 for n in range(31)]:
        quiet.heard(conn, path, now)
    assert cl.read_stretches(path, cl.QUIET_TABLE, 0) == [[300_000, 314_000]]
    assert cl.read_stretches(path, cl.MUSIC_TABLE, 0) == []


@pytest.mark.parametrize("audio_type, speech, noted", [
    ("Music", True, "music"), ("Music", False, "music"), ("Quiet", False, "quiet"),
    ("Speaking", False, "quiet"), (None, False, "quiet"), ("Speaking", True, None)])
def test_what_the_recorder_notes(audio_type, speech, noted):
    import contextlib
    import time
    import types
    from conftest import extract_definitions
    got = []
    srv = types.SimpleNamespace(transcription_state={"audio_type": audio_type}, _db_lock=contextlib.nullcontext(), db_name="d")
    note = extract_definitions("stt/server/live_captions.py", ["note_no_speech"], {"srv": srv, "time": time})["note_no_speech"]
    times = {f"{k}_times": types.SimpleNamespace(heard=lambda *a, k=k: got.append(k)) for k in ("music", "quiet")}
    note(types.SimpleNamespace(persistent_db_conn=None), types.SimpleNamespace(speech_detected=speech, **times))
    assert got == ([noted] if noted else [])
