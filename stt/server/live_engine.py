"""A streaming speech model in place of Whisper, for the length of a session.

``worker.engine`` is the running one, or None while Whisper does the work. The chosen model is the
only one that ever runs: if it cannot start, the session ends with the reason, and if it keeps
failing it is tried again, with the reason on Live Settings. The model runs in a process of its own
(stt/streaming_engine.py). See stt/server/__init__.py for ``srv``.
"""
import sys
import time
from datetime import datetime
from typing import Any

from stt import engine_install, speech_engines
from stt.streaming_asr import StreamingLiveTranscriber
from stt.streaming_engine import SIDECAR, StreamingEngine

srv: Any = None

#: The models hold a word for up to 1.6 s, so a pause shorter than this would cut the last one off.
MIN_PAUSE_SECONDS = 2.0
#: Between attempts when a model keeps failing.
RETRY_SECONDS = 30


def live_chunk_seconds(config):
    """How much audio is collected at a time. Whisper counts repeated passes and needs a second."""
    return 0.25 if speech_engines.selected(config) is not None else 1.0


def _language(run, choice):
    """The language to listen for. One the model does not know is left to its own judgement."""
    language = run.process_config.get("audio", {}).get("language") or "auto"
    return "auto" if speech_engines.language_problem(choice, language) else language


def start_live_engine(worker, run):
    """Start the chosen model. Returns it, or None when Whisper is the chosen one.

    Raises RuntimeError with the reason when the model cannot run."""
    worker.engine = None
    run.engine_retry_at = 0.0
    choice = speech_engines.selected(run.process_config)
    if choice is None:
        return None
    srv._worker_stage(f"3/5 loading {choice.label}")
    status = engine_install.status(srv.MODELS_DIR, choice)
    problem = "" if status.complete else "it is not fully downloaded"
    problem = problem or engine_install.code_problem(srv.MODELS_DIR, choice)
    if not problem:
        # Voice detection and the music tagger use torch, which otherwise arrives with Whisper.
        srv._lazy_import_ml_libraries()
        transcriber = StreamingLiveTranscriber()
        engine = StreamingEngine(
            lambda language: engine_install.sidecar_command(srv.MODELS_DIR, choice, language, SIDECAR, sys.executable),
            transcriber.feed, transcriber.audio_end_time, language=_language(run, choice),
            log=lambda line: print(line, flush=True))
        try:
            if engine.start(should_stop=lambda: not worker.is_running):
                worker.engine, run.live_transcriber = engine, transcriber
                worker.audio_model, worker.processor, worker.model_type = None, None, choice.id
                print(f"[ENGINE] {choice.label} is running", flush=True)
                return choice
            problem = "it did not start"
        except OSError as e:
            problem = f"it did not start ({type(e).__name__}: {e})"
    if worker.is_running:
        raise RuntimeError(f"{choice.label} cannot run: {problem}. Check it, or choose another model, "
                           "in the Model Manager.")
    return None  # Stop was pressed while it loaded


def keep_model_choice(worker, run):
    """After a settings change: the model of a running session does not change with the setting."""
    model = run.process_config.get("model")
    if isinstance(model, dict):
        running = worker.model_type if worker.engine is not None else speech_engines.WHISPER
        run.process_config["model"] = {**model, "engine": running}


def keep_engine_running(worker, run):
    """Every pass: restart a model that failed. One that keeps failing is tried again less often."""
    if worker.engine is None or time.monotonic() < run.engine_retry_at:
        return
    choice = speech_engines.ENGINES[worker.model_type]
    if worker.engine.ensure_running(_language(run, choice)):
        if run.engine_retry_at and worker.engine.ready():
            run.engine_retry_at = 0.0
            _show_problem(None)
            print(f"[ENGINE] {choice.label} is running again", flush=True)
        return
    print(f"[ENGINE] {choice.label} keeps failing; trying again in {RETRY_SECONDS}s", flush=True)
    _show_problem(f"{choice.label} keeps stopping, so there are no captions. Trying again every "
                  f"{RETRY_SECONDS} seconds. To use another model, press Stop and choose it in the Model Manager.")
    worker.engine.restarts = 0
    run.engine_retry_at = time.monotonic() + RETRY_SECONDS


def _show_problem(message):
    with srv._transcription_state_lock:
        srv.transcription_state["error"] = message


def _hold_back(run, segments):
    """Add finished text to the held-back sentence, which is saved whatever happens next."""
    segments = [s for s in segments if s]
    if not segments:
        return
    run.pending_remainder = " ".join([run.pending_remainder, *(s["text"] for s in segments)]).strip()
    run.pending_remainder_since = run.pending_remainder_since or datetime.now(srv.configured_timezone)
    start = run.pending_remainder_meta[0] if run.pending_remainder_meta else segments[0]["start"]
    run.pending_remainder_meta = (start, segments[-1]["end"], None)


def finish_live_engine(worker, run):
    """The session is ending: collect the last words, which come back as the model closes."""
    if worker.engine is None:
        return
    try:
        stop_live_engine(worker, grace=4.0)
        last = run.live_transcriber.update_segments()["completed_segments"]
        _hold_back(run, [*last, run.live_transcriber.force_finalize()])
    except Exception as e:
        print(f"[ENGINE] closing words lost: {type(e).__name__}: {e}", flush=True)


def stop_live_engine(worker, grace=0.0):
    engine, worker.engine = worker.engine, None
    if engine is not None:
        engine.stop(grace)
