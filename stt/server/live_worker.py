"""The transcription worker: microphone in, captions out.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
import os
import time
from datetime import datetime, timedelta
from queue import Empty
from time import sleep
from typing import Any

from stt import (
    segment_disposition as _segment_disposition,
    start_watch as _start_watch,
    text_utils as _text_utils,
    worker_crash as _worker_crash,
)
from stt.server.live_audio import collect_live_audio, judge_live_audio
from stt.server.live_captions import (
    show_live_preview,
    store_completed_sentences,
    store_finished_phrase,
    transcribe_live_audio,
)
from stt.server.live_commands import apply_live_settings, handle_live_commands
from stt.server.live_engine import MIN_PAUSE_SECONDS, finish_live_engine, keep_engine_running, stop_live_engine
from stt.server.live_finish import close_live_session, finish_live_session, store_held_back_text
from stt.server.live_setup import (
    go_live,
    load_live_models,
    make_live_helpers,
    open_live_audio,
    open_live_session,
    read_live_settings,
)

srv: Any = None


def get_hallucination_phrases():
    """Get hallucination phrases from config, falling back to defaults."""
    return _text_utils.get_hallucination_phrases(srv.config.get("hallucination_filter", {}))


def is_whisper_hallucination(text):
    """Check if text is a known Whisper hallucination (exact phrase match, case/punctuation insensitive)."""
    return _text_utils.is_whisper_hallucination(text, get_hallucination_phrases())


def decide_segment(text, *, cjk_deny=False, music_label=None, transcribe_music=False, music_reason="music", audio_tag=None, count=True):
    """Keep, strip a glued credit from, or deny one sentence (see stt/segment_disposition.py).

    Also counts the outcome for the corrections-page alert (stt/disposition_stats.py): counts only, never text."""
    verdict = _segment_disposition.decide(
        text,
        phrases=get_hallucination_phrases(),
        cjk_deny=cjk_deny,
        music_label=music_label,
        transcribe_music=transcribe_music,
        music_reason=music_reason,
    )
    if not count:
        return verdict
    try:
        now = time.time()
        srv._disposition_stats.record(verdict, audio_tag, now)
        snap = srv._disposition_stats.snapshot(now)
        if snap["status"] != srv._disposition_stats.last_status:
            srv._disposition_stats.last_status = snap["status"]
            print(f"[FILTER] speech-tagged audio denied as music: {snap['suspect_recent']} in the last "
                  f"{snap['window_seconds'] // 60} min ({snap['status']})", flush=True)
        if (now - srv._disposition_pushed_at >= 1.0 or snap["status"] != "healthy") and srv.transcription_state is not None:
            srv._disposition_pushed_at = now
            srv.transcription_state["filter_stats"] = snap
    except Exception:
        pass  # counting must never cost a sentence
    return verdict


def classify_partial_row(text):
    """The (denied, denied_reason) a partial snapshot row should be stored with."""
    return _text_utils.classify_partial_row(text, get_hallucination_phrases())


def apply_profanity_filter(text):
    """Replace broadcast-forbidden words with **** (or configured replacement)."""
    return _text_utils.apply_profanity_filter(text, srv.config.get("profanity_filter", {}))


def _worker_stage(stage):
    """Record which init step the worker is on, for the stalled-start reaper.

    Between ``status="starting"`` (written by the start route) and
    ``status="running"`` (written only once audio, model, VAD and database init
    have all succeeded) there was no signal of any kind. A crash in that window
    is now reported; a *hang* is not, and cannot be — it raises nothing. So the
    worker leaves a breadcrumb at each step and the web process judges the gap.

    The clock the reaper reads is per-stage, not total: a cold load of large-v3
    legitimately takes minutes, and restarting the clock at every step is what
    lets a slow start be slow while a wedged one still resolves.

    Never allowed to raise. This runs on the path to reporting a failure, and a
    dead Manager proxy here must not become the thing that kills the worker.
    """
    try:
        with srv._transcription_state_lock:
            srv.transcription_state[_start_watch.STAGE_KEY] = stage
            srv.transcription_state[_start_watch.STAGE_AT_KEY] = time.time()
    except Exception:
        pass


def _report_worker_crash(exc, role="worker"):
    """Announce a fatal worker exception to the log, to Sentry and to the UI.

    Nothing else will. The worker is a multiprocessing.Process, and CPython's
    BaseProcess._bootstrap catches whatever escapes run() with a bare except and
    prints it to stderr -- it never calls sys.excepthook, which is how sentry_sdk
    reports uncaught exceptions. So worker crashes reached no dashboard, and left
    transcription_state exactly as /api/transcription/start wrote it, meaning the
    page reported STARTING for ever.

    The flush is the point of doing this by hand: the process is about to exit and
    Sentry's background transport would otherwise be torn down with the event
    still sitting in its queue.

    Ordering, guards and the "a stop is not a crash" rule live in
    stt/worker_crash.py, with tests.
    """
    def _set_state(message):
        with srv._transcription_state_lock:
            srv.transcription_state["running"] = False
            srv.transcription_state["status"] = "error"
            srv.transcription_state["error"] = message
            srv.transcription_state["message"] = "Transcription stopped unexpectedly"

    capture = None
    flush = None
    try:
        import sentry_sdk

        capture = sentry_sdk.capture_exception

        def flush():
            # Bounded: a wedged network must not hold the dying worker open.
            sentry_sdk.flush(timeout=5)
    except ImportError:
        pass  # reporting switched off, or the SDK was never installed

    def _log(line):
        print(line, flush=True)

    return _worker_crash.report_worker_crash(
        exc, role=role, capture=capture, flush=flush,
        set_state=_set_state, log=_log)


class LiveValues:
    """The values a session's stages share.

    One that was never set raises NameError, as the plain variable it used to be did: the
    closing stages rely on that to tidy up after a session that failed to start.
    """

    def __getattr__(self, name):
        raise NameError(f"{name} is not set")


def run_live_session(worker):
    """One session, from opening the microphone to closing its database."""
    run = LiveValues()
    run.gate_audio = b""

    read_live_settings(worker, run)
    if not open_live_audio(worker, run):
        return

    if not load_live_models(worker, run):
        return

    if not open_live_session(worker, run):
        return

    make_live_helpers(worker, run)

    if not go_live(worker, run):
        return

    while True:
        try:
            # Check if we should exit the loop
            if not worker.is_running:
                print("[LOOP] is_running is False, exiting main loop")
                break

            handle_live_commands(worker, run)

            # Check again after processing control queue
            if not worker.is_running:
                break

            # Surface a silent-but-open device (mic muted, cable
            # unplugged, source stuck behind an app that grabbed
            # exclusive access) so it's visible outside the log —
            # ffmpeg's own 10s-no-data restart otherwise loops
            # invisibly to anyone watching the UI.
            if worker.source is not None:
                srv.transcription_state["audio_stalled"] = getattr(worker.source, "is_stalled", False)

            # End of a played audio file: finalize the last phrase
            # via the existing phrase-timeout path, then stop just
            # like a user stop. A mic never sets playback_finished,
            # so live capture is unaffected.
            if (run._eof_stop_deadline is None and worker.source is not None
                    and getattr(worker.source, "playback_finished", None) is not None
                    and worker.source.playback_finished.is_set()):
                print("[LOOP] Audio file reached end of stream — finalizing tail, then stopping")
                if hasattr(worker.source, "flush_buffer"):
                    worker.source.flush_buffer()
                run._eof_stop_deadline = time.time() + float(run.phrase_timeout) + 1.0
            if run._eof_stop_deadline is not None:
                # Feed trailing silence so the drain/phrase-timeout
                # path runs (it's gated on a non-empty queue) and
                # finalizes the last phrase.
                if run.data_queue.empty() and time.time() < run._eof_stop_deadline:
                    run.data_queue.put(b"\x00" * (worker.source.chunk_size * worker.source.SAMPLE_WIDTH))
                if time.time() >= run._eof_stop_deadline:
                    print("[LOOP] End-of-file grace elapsed — stopping transcription")
                    worker.is_running = False
                    break

            apply_live_settings(worker, run)

            # Get the current time in configured timezone
            run.now = datetime.now(srv.configured_timezone)

            # Pull raw recorded audio from the queue.
            if not run.data_queue.empty():
                # Whisper counts repeated passes, so after taking over from a streaming model,
                # whose audio comes in smaller pieces, it still gets a second of it each time.
                if (worker.engine is None and run._eof_stop_deadline is None
                        and run.data_queue.qsize() * getattr(worker.source, "chunk_duration", 1.0) < 1.0):
                    sleep(0.05)
                    continue

                collect_live_audio(worker, run)
                keep_engine_running(worker, run)

                judge_live_audio(worker, run)
                if not run.speech_detected:
                    # No speech - check if we had speech recently and it's been quiet for phrase_timeout
                    pause = run.phrase_timeout if worker.engine is None else max(run.phrase_timeout, MIN_PAUSE_SECONDS)
                    if run.phrase_time and run.now - run.phrase_time > timedelta(seconds=pause):
                        run.phrase_complete = True
                        print(f"[PHRASE_TIMEOUT] Silence for {pause}s detected", flush=True)
                        # Flush any partial audio buffer to ensure last words are transcribed immediately
                        if hasattr(worker.source, 'flush_buffer'):
                            worker.source.flush_buffer()
                    # Skip transcription if no speech detected (but still check phrase_complete below)
                    if not run.phrase_complete:
                        if worker.engine is None or not run.live_transcriber.has_pending():
                            sleep(0.25)
                            continue
                        # Streamed words trail the audio, so the last of a sentence arrive in the
                        # silence after it. Restart its clock if it had run out, or nothing
                        # would close them.
                        run.phrase_time = run.phrase_time or run.now
                else:
                    # Speech detected - update phrase_time
                    run.phrase_time = run.now

                # === WHISPER-LIVE TRANSCRIPTION APPROACH ===
                # Get audio chunk from the rolling buffer
                run.audio_chunk, run.chunk_duration = run.live_transcriber.get_audio_chunk_for_processing()

                # Need at least 1 second of audio before transcribing
                if run.chunk_duration < 1.0 and worker.engine is None:
                    sleep(0.1)
                    continue

                # Optional pre-ASR loudness normalization: one gain per pass,
                # boost-only, applied to the transcription copy. The rolling
                # buffer, energy gate, and calibration always see raw levels.
                _norm_cfg = run.process_config.get("audio", {}).get("loudness_normalization", {})
                if _norm_cfg.get("enabled", False) and run.audio_chunk is not None and len(run.audio_chunk) > 0:
                    try:
                        _rms = float(srv.np.sqrt(srv.np.mean(srv.np.square(run.audio_chunk.astype(srv.np.float64)))))
                        if _rms > 1e-6:
                            _target_rms = 10.0 ** (float(_norm_cfg.get("target_rms_dbfs", -20)) / 20.0)
                            _gain = min(float(_norm_cfg.get("max_gain", 10.0)), _target_rms / _rms)
                            if _gain > 1.01:
                                _peak = float(srv.np.max(srv.np.abs(run.audio_chunk)))
                                if _peak > 0:
                                    _gain = min(_gain, 0.99 / _peak)  # never clip
                                if _gain > 1.01:
                                    run.audio_chunk = (run.audio_chunk * srv.np.float32(_gain)).astype(srv.np.float32)
                    except Exception as _norm_err:
                        print(f"[WARNING] Loudness normalization failed: {_norm_err}")

                try:
                    transcribe_live_audio(worker, run)

                    store_completed_sentences(worker, run)

                    store_finished_phrase(worker, run)

                    show_live_preview(worker, run)

                except Exception as transcribe_error:
                    print(f"[ERROR] Transcription failed: {transcribe_error}")
                    import traceback
                    traceback.print_exc()

                # Infinite loops are bad for processors, must sleep.
                sleep(0.25)
        except KeyboardInterrupt:
            break

    # Clean up resources before exiting
    print("\nCleaning up resources...")

    finish_live_engine(worker, run)

    store_held_back_text(worker, run)

    close_live_session(worker, run)


def thread1_function(ts, cq, cfq, cal_state, cal_data, cal_step1, asq, hqq=None):
    """Main transcription process with start/stop support"""
    srv.install_crash_diagnostics("worker")
    # Exit with the server, however it dies: a killed server used to leave this worker
    # running, unfindable by the stop scripts (stt/parent_watch.py).
    from stt.parent_watch import watch_parent as _watch_parent
    _watch_parent()
    try:
        import sentry_sdk
        sentry_sdk.set_tag("process", "worker")  # init ran at module import if a DSN is configured
    except ImportError:
        pass
    # On macOS/Windows (spawn), shared state objects are passed as arguments because the spawned
    # child re-imports this module and cannot recreate them. Assign to module globals so
    # all existing code in this function works unchanged. On Linux (fork), the globals are
    # already set via fork, and these reassignments are a no-op.
    #
    # Done before anything that can fail: the spawned child re-imported this module
    # and so owns a *private* transcription_state until these run. A crash reported
    # before this point would write its error into that private copy, where no web
    # request can ever read it -- which is how a missing dependency used to leave the
    # UI on STARTING for ever.
    srv.transcription_state = ts
    srv.control_queue = cq
    srv.config_queue = cfq
    srv.calibration_state = cal_state
    srv.calibration_data_shared = cal_data
    srv.calibration_step1_data = cal_step1
    srv.audio_stream_queue = asq
    srv.hq_stream_queue = hqq

    # numpy and SpeechRecognition are imported defensively at module scope so the
    # demo build can omit them. Everything below needs both, so say so here rather
    # than failing with a NameError somewhere inside the audio loop. Reported rather
    # than raised: multiprocessing would swallow the raise into stderr, and this is
    # the one failure with a genuinely actionable fix.
    _missing = [name for name, mod in (("numpy", srv.np), ("SpeechRecognition", srv.sr)) if mod is None]
    if _missing:
        _report_worker_crash(RuntimeError(_worker_crash.missing_dependency_message(_missing)))
        return

    # Make every file/dir this subprocess creates readable by all users (a+r files,
    # a+rx dirs): the session DB, its WAL/SHM sidecars, SRT/HTML exports, audio
    # backups, and file-mover output — including everything written during stop
    # cleanup. This is a separate process from the web server, so config writes
    # (which may hold secrets) are unaffected.
    try:
        os.umask(0o022)
    except Exception:
        pass

    # Initialize state variables
    worker = LiveValues()
    worker.is_running = False
    worker.audio_model = None
    worker.engine = None  # a streaming model in Whisper's place: live_engine.py
    worker.processor = None
    worker.model_type = None
    worker.vad_model = None
    worker.source = None
    worker.recorder = None
    worker.persistent_db_conn = None
    worker.stop_listening = None
    worker.session_audio_file = None
    worker.session_audio_written = False
    worker.calibration_mode = False
    worker.calibration_data = None

    try:
        while True:
            # Check for control commands
            try:
                command = None
                try:
                    command = srv.control_queue.get_nowait()
                except Empty:
                    pass  # No pending control command
                if command is not None:
                    if command["command"] == "start" and not worker.is_running:
                        worker.is_running = True
                        _worker_stage("1/5 preparing the worker")
                        print("[WORKER] Starting transcription...", flush=True)
                    elif command["command"] == "start_calibration":
                        # Handle calibration start command - use local state
                        worker.calibration_mode = True
                        worker.calibration_data = {
                            "start_time": time.time(),
                            "duration": command.get("duration", 30),
                            "noise_samples": [],
                            "speech_samples": [],
                            "silence_durations": [],
                            "energy_levels": [],
                            "vad_probabilities": [],
                        }
                        print(f"[CALIBRATION-PROCESS] Calibration mode enabled in transcription process - duration: {worker.calibration_data['duration']}s", flush=True)
                    elif command["command"] == "stop" and worker.is_running:
                        print("[STOP] Stop command received, signaling main loop to exit...")
                        worker.is_running = False  # Signal the main loop to stop
                        srv.transcription_state["live_text"] = ""  # Clear live preview
                        # Abort any in-flight calibration; the worker survives
                        # stop/start, so stale flags would report "calibrating" forever
                        if worker.calibration_mode or srv.calibration_state.get("active"):
                            print("[STOP] Aborting in-flight calibration")
                            worker.calibration_mode = False
                            srv.calibration_state["active"] = False
                        print("[STOP] is_running set to False - main() will exit and cleanup")

                        # Stop audio source to unblock the main loop if it's waiting for audio
                        if worker.source:
                            try:
                                print("[STOP] Stopping audio source to unblock main loop...")
                                # Captured before stop(), which clears the handle —
                                # read afterwards it is always None and the Windows
                                # kill below has nothing to work with.
                                _proc = getattr(worker.source, "process", None)
                                _pid = getattr(_proc, "pid", None) if _proc else None
                                if hasattr(worker.source, "stop") and callable(worker.source.stop):
                                    worker.source.stop()
                                    print("[STOP] OK: Audio source stopped")
                                srv._kill_stray_ffmpeg(worker.source, _pid)
                            except Exception as e:
                                print(f"[STOP] WARNING: Error stopping audio source: {e}")

                        # Let main() handle all the cleanup when it exits
                        print("[STOP] Waiting for main() to exit and cleanup...")
                        continue
                    elif command["command"] == "unload":
                        # Explicit unload command to release GPU memory without killing the process
                        print("[UNLOAD] Unload command received, cleaning up models...")
                        import gc
                        # Unload models to release GPU memory
                        if worker.audio_model is not None:
                            try:
                                del worker.audio_model
                            except (NameError, AttributeError):
                                pass
                            worker.audio_model = None
                        if worker.processor is not None:
                            try:
                                del worker.processor
                            except (NameError, AttributeError):
                                pass
                            worker.processor = None
                        if worker.vad_model is not None:
                            try:
                                del worker.vad_model
                            except (NameError, AttributeError):
                                pass
                            worker.vad_model = None
                        worker.model_type = None
                        # Release the PANNs audio tagger too
                        try:
                            srv.unload_audio_tagger()
                        except Exception:
                            pass
                        # Clean up model cache
                        try:
                            srv.ModelFactory.cleanup_models()
                        except Exception as e:
                            print(f"[UNLOAD] Warning: ModelFactory cleanup error: {e}")
                        gc.collect()
                        srv._empty_device_cache()
                        print("[UNLOAD] Models unloaded, GPU memory released")
            except Exception as e:
                print(f"[WARNING] Error processing control command: {e}", flush=True)
                # Continue processing even if queue operations fail

            # If not running, just wait
            if not worker.is_running:
                sleep(0.3)
                continue

            try:
                run_live_session(worker)
            finally:
                stop_live_engine(worker)  # whichever way it ended

            finish_live_session(worker)
    except KeyboardInterrupt:
        print("Thread 1 received KeyboardInterrupt")
        os._exit(0)
    except Exception as _fatal:
        # Every other way this process can die. Without this the exception went to
        # multiprocessing's bare except, which reports it to nobody: see
        # _report_worker_crash above.
        _report_worker_crash(_fatal)
