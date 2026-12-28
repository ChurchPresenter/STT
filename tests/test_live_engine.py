"""Choosing, restarting and giving up on a streaming model during a session."""
import contextlib
from datetime import timezone
from types import SimpleNamespace

import pytest

from stt.server import live_engine
from stt.speech_engines import GIGAAM
from stt.streaming_asr import StreamingLiveTranscriber, StreamWord


class Engine:
    def __init__(self, ok=True):
        self.ok, self.restarts, self.stopped, self.language = ok, 3, None, None

    def ensure_running(self, language):
        self.language = language
        return self.ok

    def ready(self):
        return self.ok

    def stop(self, grace=0.0):
        self.stopped = grace


@pytest.fixture
def server(monkeypatch):
    srv = SimpleNamespace(
        MODELS_DIR="/nowhere", stages=[], transcription_state={}, _transcription_state_lock=contextlib.nullcontext(),
        configured_timezone=timezone.utc)
    srv._worker_stage = srv.stages.append
    monkeypatch.setattr(live_engine, "srv", srv)
    return srv


def session(engine=None, language="ru"):
    model = {"engine": "gigaam-v4", "type": "whisper", "backend": "faster-whisper", "whisper": {"model": "large-v3"}}
    config = {"model": model, "audio": {"language": language}}
    worker = SimpleNamespace(is_running=True, engine=engine, model_type="gigaam-v4", audio_model=None, processor=None,
                             persistent_db_conn=None)
    run = SimpleNamespace(process_config=config, audio_config={}, engine_retry_at=0.0, pending_remainder="",
                          pending_remainder_since=None, pending_remainder_meta=None,
                          live_transcriber=StreamingLiveTranscriber(), _asr_baseline_label="streaming/gigaam-v4",
                          _asr_session_label="streaming/gigaam-v4")
    return worker, run


def say(run, text, start=0.0, end=1.0):
    run.live_transcriber.feed([StreamWord(" " + text, start, end)])
    return run.live_transcriber.update_segments()


def test_whisper_keeps_its_second_of_audio():
    assert live_engine.live_chunk_seconds({"model": {"engine": "whisper"}}) == 1.0
    assert live_engine.live_chunk_seconds({}) == 1.0
    assert live_engine.live_chunk_seconds({"model": {"engine": "gigaam-v4"}}) == 0.25


def test_a_model_that_cannot_run_says_why_and_nothing_else_starts(server):
    worker, run = session()
    with pytest.raises(RuntimeError, match="GigaAM v4 cannot run: it is not fully downloaded"):
        live_engine.start_live_engine(worker, run)
    assert worker.engine is None and run.process_config["model"]["engine"] == "gigaam-v4"


def test_a_healthy_model_is_left_alone(server):
    worker, run = session(Engine(), language="uk")
    live_engine.keep_engine_running(worker, run)
    assert worker.engine is not None and worker.engine.language == "auto"


def test_a_model_that_keeps_failing_is_tried_again_and_the_page_says_so(server, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(live_engine.time, "monotonic", lambda: now[0])
    engine = Engine(ok=False)
    worker, run = session(engine)
    live_engine.keep_engine_running(worker, run)
    assert worker.engine is engine and engine.restarts == 0
    assert "GigaAM v4 keeps stopping" in server.transcription_state["error"]
    engine.language = None
    live_engine.keep_engine_running(worker, run)
    assert engine.language is None  # waiting
    now[0] += live_engine.RETRY_SECONDS
    engine.ok = True
    live_engine.keep_engine_running(worker, run)
    assert worker.engine is engine and server.transcription_state["error"] is None


def test_changing_the_setting_does_not_relabel_a_running_session(server):
    worker, run = session()
    worker.model_type = "faster_whisper"
    live_engine.keep_model_choice(worker, run)
    assert run.process_config["model"]["engine"] == "whisper"
    worker, run = session(Engine())
    run.process_config["model"]["engine"] = "whisper"
    live_engine.keep_model_choice(worker, run)
    assert run.process_config["model"]["engine"] == GIGAAM.id


def test_the_last_words_are_kept_when_the_session_ends(server):
    engine = Engine()
    worker, run = session(engine)
    say(run, "first")
    run.live_transcriber.feed([StreamWord(" last", 1.0, 2.0)])
    live_engine.finish_live_engine(worker, run)
    assert run.pending_remainder == "first last" and run.pending_remainder_meta == (0.0, 2.0, None)
    assert engine.stopped > 0 and worker.engine is None
    live_engine.finish_live_engine(worker, run)
    live_engine.stop_live_engine(worker)
