"""A streaming speech model in place of Whisper, for the length of a session.

``worker.engine`` is the running one, or None while Whisper does the work. Whisper stays the way
out: when the model cannot start, or keeps failing, it takes over in the same session. The model
runs in a process of its own (stt/streaming_engine.py). See stt/server/__init__.py for ``srv``.
"""
import sys
import time
from datetime import datetime
from typing import Any

from stt import engine_install, speech_engines
from stt.coercion import coerce_int
from stt.session_meta import asr_row_label, row_label_if_changed
from stt.streaming_asr import StreamingLiveTranscriber
from stt.streaming_engine import SIDECAR, StreamingEngine

srv: Any = None

#: The models hold a word for up to 1.6 s, so a pause shorter than this would cut the last one off.
MIN_PAUSE_SECONDS = 2.0
#: Between attempts when a model keeps failing and there is no Whisper model to go back to.
RETRY_SECONDS = 30


def live_chunk_seconds(config):
    """How much audio is collected at a time. Whisper counts repeated passes and needs a second."""
    return 0.25 if speech_engines.selected(config) is not None else 1.0


def _whisper_config(config):
    return {**config, "model": {**config.get("model", {}), "engine": speech_engines.WHISPER}}


def _language(run, choice):
    """The language to listen for. One the model does not know is left to its own judgement."""
    language = run.process_config.get("audio", {}).get("language") or "auto"
    return "auto" if speech_engines.language_problem(choice, language) else language


def start_live_engine(worker, run):
    """Start the chosen model. Returns it, or None when Whisper is to do the work."""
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
        print(f"[ENGINE] {choice.label}: {problem}. Using Whisper", flush=True)
        srv._worker_stage("3/5 loading the Whisper model")
        run.process_config.update(_whisper_config(run.process_config))
        run._asr_baseline_label = run._asr_session_label = asr_row_label(run.process_config)
        run._whisper_mt_model = run._asr_baseline_label
    return None


def keep_model_choice(worker, run):
    """After a settings change: the model of a running session does not change with the setting."""
    model = run.process_config.get("model")
    if isinstance(model, dict):
        running = worker.model_type if worker.engine is not None else speech_engines.WHISPER
        run.process_config["model"] = {**model, "engine": running}


def keep_engine_running(worker, run):
    """Every pass: restart a model that failed, and hand over to Whisper when it keeps failing."""
    if worker.engine is None or time.monotonic() < run.engine_retry_at:
        return
    choice = speech_engines.ENGINES[worker.model_type]
    if worker.engine.ensure_running(_language(run, choice)):
        return
    whisper = _whisper_config(run.process_config)
    try:
        if not srv._selected_model_downloaded(whisper):
            raise RuntimeError("no Whisper model is downloaded")
        loaded = srv.ModelFactory.load_model(
            whisper["model"], run.process_config.get("performance", {}).get("use_gpu", True))
    except Exception as e:
        print(f"[ENGINE] {choice.label} keeps failing and Whisper cannot take over ({type(e).__name__}: {e}); "
              f"trying again in {RETRY_SECONDS}s", flush=True)
        worker.engine.restarts = 0
        run.engine_retry_at = time.monotonic() + RETRY_SECONDS
        return
    print(f"[ENGINE] {choice.label} keeps failing. Whisper takes over", flush=True)
    heard = run.live_transcriber.audio_end_time()
    _hold_back(run, [run.live_transcriber.force_finalize()])
    worker.engine = None
    worker.audio_model, worker.processor, worker.model_type = loaded
    run.process_config.update(whisper)
    run.live_transcriber = srv.WhisperLiveTranscriber(
        sample_rate=16000,
        same_output_threshold=run.audio_config.get("same_output_threshold", 7),
        early_release_passes=coerce_int(
            run.process_config.get("audio", {}).get("early_release_passes"), 0, lo=0, hi=25))
    # Same session, same clock.
    run.live_transcriber.frames_offset = run.live_transcriber.timestamp_offset = heard
    label = asr_row_label(run.process_config)
    run._asr_session_label = run._whisper_mt_model = label
    srv._set_asr_row_stamp(worker.persistent_db_conn, row_label_if_changed(label, run._asr_baseline_label))
    with srv._transcription_state_lock:
        srv.transcription_state["loaded_model"] = label.split("/")[-1]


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
