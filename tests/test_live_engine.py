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

    def stop(self, grace=0.0):
        self.stopped = grace


class Whisper(SimpleNamespace):
    pass


@pytest.fixture
def server(monkeypatch):
    srv = SimpleNamespace(
        MODELS_DIR="/nowhere", stages=[], transcription_state={}, _transcription_state_lock=contextlib.nullcontext(),
        configured_timezone=timezone.utc, stamps=[], ready=True,
        ModelFactory=SimpleNamespace(load_model=lambda model, gpu: ("whisper", None, "faster_whisper")),
        WhisperLiveTranscriber=Whisper)
    srv._worker_stage = srv.stages.append
    srv._selected_model_downloaded = lambda config: srv.ready
    srv._set_asr_row_stamp = lambda conn, label: srv.stamps.append(label)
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


def test_a_model_that_is_not_downloaded_leaves_whisper_to_it(server):
    worker, run = session()
    assert live_engine.start_live_engine(worker, run) is None
    assert worker.engine is None and run.process_config["model"]["engine"] == "whisper"
    assert run._asr_baseline_label == "faster-whisper/large-v3"


def test_a_healthy_model_is_left_alone(server):
    worker, run = session(Engine(), language="uk")
    live_engine.keep_engine_running(worker, run)
    assert worker.engine is not None and worker.engine.language == "auto"


def test_whisper_takes_over_on_the_same_clock_and_nothing_said_is_lost(server):
    worker, run = session(Engine(ok=False))
    run.live_transcriber.add_frames(bytes(16000 * 2 * 10))
    say(run, "an unfinished")
    live_engine.keep_engine_running(worker, run)
    assert (worker.engine, worker.audio_model, worker.model_type) == (None, "whisper", "faster_whisper")
    assert run.live_transcriber.timestamp_offset == run.live_transcriber.frames_offset == 10.0
    assert run.pending_remainder == "an unfinished"
    assert server.stamps == ["faster-whisper/large-v3"]
    assert server.transcription_state["loaded_model"] == "large-v3"


def test_without_a_whisper_model_it_keeps_trying_but_not_all_the_time(server):
    server.ready = False
    engine = Engine(ok=False)
    worker, run = session(engine)
    live_engine.keep_engine_running(worker, run)
    assert worker.engine is engine and engine.restarts == 0
    engine.language = None
    live_engine.keep_engine_running(worker, run)
    assert engine.language is None  # waiting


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
