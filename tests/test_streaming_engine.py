import sys
import threading

import pytest

from stt.streaming_engine import StreamingEngine, StreamingSettings, build_command, missing_parts, read_settings, strip_launch_paths

ECHO = """
import json, os, sys
print("library noise", flush=True)
print(json.dumps({"ready": True}), flush=True)
total = 0
while True:
    d = os.read(0, 4096)
    if not d: break
    total += len(d)
    print(json.dumps({"words": [{"text": " " + sys.argv[1], "start": 0, "end": total / 32000}]}), flush=True)
print(json.dumps({"words": [{"text": " end", "start": 0, "end": 1}]}), flush=True)
"""


class Heard:
    def __init__(self):
        self.words, self.changed = [], threading.Condition()

    def __call__(self, words):
        with self.changed:
            self.words += words
            self.changed.notify_all()

    def wait(self, text):
        with self.changed:
            assert self.changed.wait_for(lambda: any(w.text == text for w in self.words), 10), self.words
            return next(w for w in self.words if w.text == text)


def engine(script, heard, **kw):
    kw.setdefault("log", lambda s: None)
    return StreamingEngine(lambda lang: [sys.executable, "-u", "-c", script, lang], heard, kw.pop("clock", lambda: 0.0), **kw)


@pytest.fixture
def heard():
    return Heard()


def test_audio_goes_in_and_words_come_out(heard):
    e = engine(ECHO, heard, language="ru")
    assert e.start(10)
    e.feed(b"\0" * 32000)
    assert heard.wait(" ru").end > 0
    e.stop()
    heard.wait(" end")
    assert not e.alive()


def test_start_reports_a_process_that_dies(heard):
    assert engine("raise SystemExit(3)", heard).start(10) is False


def test_start_can_be_cancelled(heard):
    e = engine("import time; time.sleep(60)", heard)
    assert e.start(30, should_stop=lambda: True) is False
    assert not e.alive()


def test_dead_process_is_restarted_on_the_session_clock_then_given_up(heard):
    e = engine(ECHO, heard, max_restarts=1, clock=lambda: 100.0)
    assert e.start(10)
    e._proc.kill()
    e._proc.wait()
    assert e.ensure_running() and e.restarts == 1
    e.feed(b"\0" * 3200)
    assert heard.wait(" auto").start == 100.0
    e._proc.kill()
    e._proc.wait()
    assert e.ensure_running() is False
    assert not e.alive()


def test_language_change_restarts_without_counting_as_a_failure(heard):
    e = engine(ECHO, heard, language="ru", max_restarts=0)
    assert e.start(10)
    assert e.ensure_running("en") and e.restarts == 0
    e.feed(b"\0" * 3200)
    heard.wait(" en")
    e.stop()


def test_settings_are_off_by_default_and_coerced():
    assert read_settings({}) == StreamingSettings()
    s = read_settings({"transcription": {"streaming": {"enabled": True, "python": "~/x", "chunk_seconds": "bad"}}})
    assert s.enabled and not s.python.startswith("~") and s.chunk_seconds == 1.2
    assert read_settings({"transcription": {"streaming": {"enabled": "yes"}}}).enabled is False


def test_a_settings_update_cannot_choose_the_program():
    u = {"audio": {"python": "kept"}, "transcription": {"streaming": {"enabled": True, "python": "/bin/x", "repo": "r", "model": "m"}}}
    strip_launch_paths(u)
    assert u == {"audio": {"python": "kept"}, "transcription": {"streaming": {"enabled": True}}}
    for odd in ({"transcription": {"streaming": "/bin/x"}}, {"transcription": "x"}, {"transcription": {}}, [], None):
        strip_launch_paths(odd)
        assert "/bin/x" not in str(odd)


def test_missing_parts_and_command(tmp_path):
    assert len(missing_parts(StreamingSettings())) == 3
    for name in ("py", "simulstreaming_whisper.py", "m.pt"):
        (tmp_path / name).write_text("")
    s = StreamingSettings(True, str(tmp_path / "py"), str(tmp_path), str(tmp_path / "m.pt"))
    assert missing_parts(s) == []
    cmd = build_command(s, "")
    assert cmd[0] == s.python and cmd[cmd.index("--language") + 1] == "auto"
