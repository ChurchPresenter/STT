"""The transcription worker: microphone in, captions out.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import argparse
import json
import os
import sqlite3
import statistics
import tempfile
import time
from datetime import datetime, timedelta
from queue import Empty, Full, Queue
from sys import platform
from time import sleep

from stt import (
    audio_file as _audio_file,
    digital_silence as _digital_silence,
    display_clear as _display_clear,
    early_release as _early_release,
    hq_audio as _hq_audio,
    metrics as _metrics,
    segment_disposition as _segment_disposition,
    speech_gate as _speech_gate,
    start_watch as _start_watch,
    text_utils as _text_utils,
    worker_crash as _worker_crash,
)
from stt.coercion import coerce_int
from stt.file_mover import execute_file_move_now
from stt.hypothesis_buffer import LocalAgreementBuffer
from stt.segments import attribute_words_to_sentences, words_json_or_none, words_to_session_ms
from stt.session_meta import (
    MT_ENGINE_WHISPER,
    asr_row_label as _session_asr_row_label,
    row_label_if_changed as _session_row_label_if_changed,
)
from stt.text_utils import (
    distribute_whisper_translation,
    filter_hallucinated_text,
    is_fuzzy_duplicate,
    remove_overlapping_prefix,
    scope_whisper_translation,
    split_into_sentences,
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
    is_running = False
    audio_model = None
    processor = None
    model_type = None
    vad_model = None
    source = None
    recorder = None
    persistent_db_conn = None
    stop_listening = None
    session_audio_file = None
    session_audio_written = False
    calibration_mode = False
    calibration_data = None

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
                    if command["command"] == "start" and not is_running:
                        is_running = True
                        _worker_stage("1/5 preparing the worker")
                        print("[WORKER] Starting transcription...", flush=True)
                    elif command["command"] == "start_calibration":
                        # Handle calibration start command - use local state
                        calibration_mode = True
                        calibration_data = {
                            "start_time": time.time(),
                            "duration": command.get("duration", 30),
                            "noise_samples": [],
                            "speech_samples": [],
                            "silence_durations": [],
                            "energy_levels": [],
                            "vad_probabilities": [],
                        }
                        print(f"[CALIBRATION-PROCESS] Calibration mode enabled in transcription process - duration: {calibration_data['duration']}s", flush=True)
                    elif command["command"] == "stop" and is_running:
                        print("[STOP] Stop command received, signaling main loop to exit...")
                        is_running = False  # Signal the main loop to stop
                        srv.transcription_state["live_text"] = ""  # Clear live preview
                        # Abort any in-flight calibration; the worker survives
                        # stop/start, so stale flags would report "calibrating" forever
                        if calibration_mode or srv.calibration_state.get("active"):
                            print("[STOP] Aborting in-flight calibration")
                            calibration_mode = False
                            srv.calibration_state["active"] = False
                        print("[STOP] is_running set to False - main() will exit and cleanup")

                        # Stop audio source to unblock the main loop if it's waiting for audio
                        if source:
                            try:
                                print("[STOP] Stopping audio source to unblock main loop...")
                                # Captured before stop(), which clears the handle —
                                # read afterwards it is always None and the Windows
                                # kill below has nothing to work with.
                                _proc = getattr(source, "process", None)
                                _pid = getattr(_proc, "pid", None) if _proc else None
                                if hasattr(source, "stop") and callable(source.stop):
                                    source.stop()
                                    print("[STOP] OK: Audio source stopped")
                                srv._kill_stray_ffmpeg(source, _pid)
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
                        if audio_model is not None:
                            try:
                                del audio_model
                            except (NameError, AttributeError):
                                pass
                            audio_model = None
                        if processor is not None:
                            try:
                                del processor
                            except (NameError, AttributeError):
                                pass
                            processor = None
                        if vad_model is not None:
                            try:
                                del vad_model
                            except (NameError, AttributeError):
                                pass
                            vad_model = None
                        model_type = None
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
            if not is_running:
                sleep(0.3)
                continue

            # If running but not initialized, initialize now
            if is_running and audio_model is None:
                def main():
                    # Declare nonlocal variables to update outer scope
                    nonlocal \
                        is_running, \
                        audio_model, \
                        processor, \
                        model_type, \
                        vad_model, \
                        source, \
                        recorder, \
                        persistent_db_conn, \
                        stop_listening, \
                        session_audio_file, \
                        session_audio_written, \
                        calibration_mode, \
                        calibration_data

                    # Load fresh config for this process
                    process_config = srv.load_config()
                    # In whisper_translate modes the translation is a second decode by
                    # the ASR model itself, so the model that produced a row's
                    # translated_text is the one that produced its text.
                    #
                    # _asr_baseline_label is what session_meta recorded at session start
                    # and never changes; _asr_session_label tracks the model actually in
                    # use, so a hot reload can be spotted by comparing the two.
                    _asr_baseline_label = _session_asr_row_label(process_config)
                    _asr_session_label = _asr_baseline_label
                    _whisper_mt_model = _asr_baseline_label
                    # Get defaults from config file
                    # Note: model config is at model.whisper, not whisper
                    whisper_config = process_config.get("model", {}).get("whisper", {})
                    audio_config = process_config.get("audio", {})
                    vad_config = process_config.get("vad", {})

                    parser = argparse.ArgumentParser(
                        description="Real-time Speech-to-Text with Whisper",
                        epilog="Note: Command-line arguments override config.json settings",
                    )
                    parser.add_argument(
                        "--model",
                        default=whisper_config.get("model", "tiny"),
                        help=f"Model to use (default from config: {whisper_config.get('model', 'tiny')})",
                        choices=[
                            "tiny",
                            "base",
                            "small",
                            "medium",
                            "large",
                            "large-v1",
                            "large-v2",
                        ],
                    )
                    parser.add_argument(
                        "--energy_threshold",
                        default=audio_config.get("energy_threshold", 3500),
                        help=f"Energy level for mic to detect (default from config: {audio_config.get('energy_threshold', 3500)})",
                        type=int,
                    )
                    parser.add_argument(
                        "--record_timeout",
                        default=audio_config.get("record_timeout", 3),
                        help=f"How real time the recording is in seconds (default from config: {audio_config.get('record_timeout', 3)})",
                        type=float,
                    )
                    parser.add_argument(
                        "--phrase_timeout",
                        default=audio_config.get("phrase_timeout", 2),
                        help=f"Silence duration before new line (default from config: {audio_config.get('phrase_timeout', 2)}s)",
                        type=float,
                    )
                    parser.add_argument(
                        "--use_vad",
                        default=vad_config.get("enabled", True),
                        action="store_true",
                        help=f"Enable Voice Activity Detection (default from config: {vad_config.get('enabled', True)})",
                    )
                    parser.add_argument(
                        "--disable_vad",
                        dest="use_vad",
                        action="store_false",
                        help="Disable Voice Activity Detection (use only energy-based detection)",
                    )
                    parser.add_argument(
                        "--vad_threshold",
                        default=vad_config.get("threshold", 0.5),
                        help=f"VAD confidence threshold 0.0-1.0 (default from config: {vad_config.get('threshold', 0.5)}). "
                        "Examples: 0.3=sensitive, 0.5=balanced, 0.7=strict, 0.9=very strict",
                        type=float,
                    )
                    parser.add_argument(
                        "--config",
                        default=srv.CONFIG_FILE,
                        help=f"Path to config file (default: {srv.CONFIG_FILE})",
                    )
                    parser.add_argument(
                        "--default_microphone",
                        default=audio_config.get("default_microphone", "default"),
                        help=f"Default microphone for ffmpeg (default from config: {audio_config.get('default_microphone', 'default')}). "
                        "Linux: 'default', 'plughw:0,0', etc. macOS: ':0', ':1', or device name. Run with 'list' to view available devices",
                        type=str,
                    )
                    # Use empty args list to prevent inheriting CLI args from parent process
                    args = parser.parse_args([])

                    # The last time a recording was retreived from the queue.
                    phrase_time = None

                    # Initialize WhisperLive-style transcriber (replaces dual-buffer approach)
                    same_output_threshold = audio_config.get("same_output_threshold", 7)
                    live_transcriber = srv.WhisperLiveTranscriber(
                        sample_rate=16000,
                        same_output_threshold=same_output_threshold,
                        early_release_passes=coerce_int(audio_config.get("early_release_passes"), 0, lo=0, hi=25),
                    )
                    print(f"[INIT] WhisperLiveTranscriber initialized (same_output_threshold={same_output_threshold})")

                    # Preserved from old implementation
                    saved_sentences = []        # Sentences already saved to DB (for fuzzy duplicate detection)
                    fuzzy_threshold = audio_config.get("fuzzy_duplicate_threshold", 0.85)  # Similarity threshold for dedup
                    min_words_threshold = audio_config.get("min_words", 0)  # Minimum word count to save segment

                    # Pending-remainder buffer: hold incomplete sentence fragments across captures
                    # so only complete sentences become DB rows (= translation units)
                    pending_buffer_cfg = audio_config.get("pending_buffer", {})
                    pending_buffer_enabled = pending_buffer_cfg.get("enabled", True)
                    pending_max_words = pending_buffer_cfg.get("max_words", 30)
                    pending_max_age = pending_buffer_cfg.get("max_age_seconds", 10)
                    pending_remainder = ""       # Incomplete sentence fragment held back from DB
                    pending_remainder_since = None  # When the current fragment was first buffered
                    pending_remainder_meta = None   # (start_time, end_time, confidence) of fragment

                    # LocalAgreement stabilizer for the live in-progress line: only
                    # reveals a word once two consecutive hypotheses agree, so the
                    # displayed caption stops rewriting itself (jitter). Display-only;
                    # reset whenever the underlying segment finalizes.
                    _hyp_buffer = LocalAgreementBuffer()

                    # Partial-snapshot recording: persist throttled is_final=0 rows of the
                    # live in-progress text so offline replay can reproduce the timing a
                    # live consumer experienced (final rows alone can't).
                    _partials_db_cfg = process_config.get("database", {})
                    record_partials = _partials_db_cfg.get("record_partials", True)
                    partials_min_interval_ms = _partials_db_cfg.get("partials_min_interval_ms", 1000)
                    partials_store_words = _partials_db_cfg.get("partials_store_words", False)
                    last_partial_write_ms = 0
                    last_partial_text = ""        # Last snapshot text (skip unchanged)
                    current_partial_seq = 0       # Increments per snapshot, resets per segment
                    current_partial_row_ids = []  # Partial rows awaiting segment_id linkage

                    # Full session audio file path (append mode)
                    session_audio_file = None
                    session_audio_written = False
                    # Thread safe Queue for passing data from the threaded recording callback.
                    data_queue = Queue()
                    # We use SpeechRecognizer to record our audio because it has a nice feauture where it can detect when speech ends.
                    recorder = srv.sr.Recognizer()

                    # Use energy threshold from config
                    recorder.energy_threshold = args.energy_threshold
                    print(f"[AUDIO] Energy threshold: {args.energy_threshold}")

                    # Definitely do this, dynamic energy compensation lowers the energy threshold dramtically to a point where the SpeechRecognizer never stops recording.
                    recorder.dynamic_energy_threshold = False

                    # Initialize ffmpeg audio backend with multi-level fallback
                    source = None
                    from stt.audio_capture import create_compatible_audio_source

                    # A configured file path wins: when default_microphone points at an
                    # existing file (a "Test Audio File" selection), drive the pipeline from
                    # that file only. No mic fallback, so a bad/missing file errors visibly
                    # instead of silently reverting to hardware capture.
                    if args.default_microphone and os.path.isfile(args.default_microphone):
                        print(f"[AUDIO] File playback mode: {args.default_microphone}")
                        audio_devices_to_try = [args.default_microphone]
                    else:
                        # Resolve saved stable device name (e.g. "UR22mkII") against the CURRENT
                        # ALSA enumeration first, since plughw:N,0 indices are not stable across
                        # reboots (USB vs onboard/GPU HDA cards can enumerate in either order).
                        resolved_device = None
                        saved_mic_name = audio_config.get("default_microphone_name", "")
                        if saved_mic_name:
                            try:
                                from stt.audio_capture import list_audio_devices, FFmpegAudioCapture
                                markers = audio_config.get("deprioritize_device_markers", [])
                                current_devices = list_audio_devices(deprioritize_markers=markers)
                                matched = FFmpegAudioCapture.resolve_device_by_name(saved_mic_name, current_devices)
                                if matched:
                                    resolved_device = matched["name"]
                                    print(f"[AUDIO] Resolved saved device name '{saved_mic_name}' -> '{resolved_device}'")
                                else:
                                    print(f"[AUDIO] WARNING: Saved device name '{saved_mic_name}' not found in current devices; falling back")
                            except Exception as e:
                                print(f"[AUDIO] WARNING: Device name resolution failed: {e}")

                        # Try multiple audio devices in order of preference
                        audio_devices_to_try = [
                            resolved_device,           # Name-resolved device (correct card, current index)
                            args.default_microphone,  # Configured device (e.g., plughw:1,0)
                            "default",                 # System default
                            "plughw:0,0"              # First hardware device
                        ]

                    last_error = None
                    for device in audio_devices_to_try:
                        # Skip invalid entries
                        if not device or device == "list":
                            continue

                        try:
                            _worker_stage(f"2/5 opening audio device {device}")
                            print(f"[INIT] Step 2/5: Trying audio device: {device}")
                            # Get backup settings from config for MPEG-TS backup
                            backup_cfg = process_config.get("audio_backup", {})
                            # Check if .ts backup is enabled (default True for backward compatibility)
                            ts_enabled = backup_cfg.get("ts_enabled", True)
                            ts_filename_format = backup_cfg.get("filename_format", "").strip() or "%Y-%m-%d_%H%M%S"
                            ts_filename_prefix = backup_cfg.get("filename_prefix", "")
                            # Build full backup directory path (same as .wav uses)
                            ts_base_dir = backup_cfg.get("base_directory", "").strip() or srv.BACKUP_DIR
                            ts_path_format = backup_cfg.get("path_format", "").strip() or "%Y/%m"
                            ts_formatted_path = datetime.now().strftime(ts_path_format)
                            ts_backup_dir = os.path.join(ts_base_dir, ts_formatted_path) if ts_enabled else None
                            hq_target = _hq_audio.resolve_target(
                                process_config.get("audio", {}).get("listen_stream"), True, str(device), 1)
                            source = create_compatible_audio_source(
                                device_name=device,
                                sample_rate=16000,
                                backup_dir=ts_backup_dir,
                                filename_format=ts_filename_format,
                                filename_prefix=ts_filename_prefix,
                                ts_enabled=ts_enabled,
                                hq_format=(hq_target.sample_rate, hq_target.channels) if hq_target else None,
                                on_hq_chunk=srv._queue_hq_chunk,
                            )
                            # Start the ffmpeg capture (it will populate the data_queue)
                            source.start()
                            srv.transcription_state["audio_device"] = str(device) if device is not None else None
                            print(f"[OK] Audio initialized successfully with device: {device}")
                            # File-playback mode (a "Test Audio File"): expose the
                            # source + its total length so the UI can show a
                            # duration trackbar. Playback is ffmpeg -re (real time),
                            # so session elapsed ~= playback position. A mic clears
                            # these so a prior file's bar can't linger.
                            if os.path.isfile(device):
                                _dur = _audio_file.wav_duration_seconds(device)
                                if _dur is None:
                                    try:
                                        import librosa
                                        _dur = float(librosa.get_duration(path=device))
                                    except Exception:
                                        _dur = None
                                srv.transcription_state["is_file_playback"] = True
                                srv.transcription_state["playback_source"] = os.path.basename(device)
                                srv.transcription_state["playback_duration"] = _dur
                            else:
                                srv.transcription_state["is_file_playback"] = False
                                srv.transcription_state["playback_source"] = None
                                srv.transcription_state["playback_duration"] = None
                            break  # Success! Exit the loop
                        except Exception as e:
                            print(f"[WARN] Audio device '{device}' failed: {e}")
                            last_error = e
                            # Clean up failed source
                            if source:
                                try:
                                    source.stop()
                                except Exception:
                                    pass
                            source = None
                            # Continue to next device

                    # If all devices failed, check if ANY audio devices exist
                    if not source:
                        error_msg = None
                        try:
                            import subprocess
                            print("[CHECK] Checking for available audio devices...")
                            if platform.startswith('win'):
                                # Windows: use PowerShell to check for audio devices
                                # PowerShell writes a pipe in the OEM codepage, and the
                                # worker runs in UTF-8 mode, so a localized device name
                                # ("Микрофон") killed the reader thread (STT-2C).
                                result = subprocess.run(
                                    ["powershell", "-Command", "Get-WmiObject Win32_SoundDevice | Select-Object Name"],
                                    capture_output=True,
                                    text=True,
                                    encoding="oem",
                                    errors="replace",
                                    timeout=5,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                )
                                if not result.stdout.strip() or "name" not in result.stdout.lower():
                                    error_msg = "No audio devices found on system. Please connect a microphone."
                                else:
                                    error_msg = f"All audio devices failed to initialize. Last error: {last_error}"
                            else:
                                result = subprocess.run(
                                    ["arecord", "-l"],
                                    capture_output=True,
                                    text=True,
                                    timeout=5
                                )
                                if "no soundcards found" in result.stderr.lower() or "no soundcards found" in result.stdout.lower():
                                    error_msg = "No audio devices found on system. Please connect a microphone."
                                else:
                                    error_msg = f"All audio devices failed to initialize. Last error: {last_error}"
                        except FileNotFoundError:
                            error_msg = f"Audio initialization failed: {last_error}. Unable to check for devices."
                        except Exception:
                            error_msg = f"Audio initialization failed: {last_error}"

                        print(f"[ERROR] {error_msg}")
                        import traceback
                        traceback.print_exc()

                        # Update state to notify UI
                        with srv._transcription_state_lock:
                            srv.transcription_state["running"] = False
                            srv.transcription_state["status"] = "error"
                            srv.transcription_state["error"] = error_msg
                            srv.transcription_state["message"] = "Audio initialization failed"
                        # Clear the worker-local run flag too, so the outer loop
                        # parks in its idle branch instead of re-entering main()
                        # in a hot loop (audio_model is still None here).
                        is_running = False
                        return


                    # Check if stop was requested during audio initialization
                    if not is_running:
                        print(
                            "[INFO] Stop requested during audio initialization, cleaning up..."
                        )
                        if source:
                            try:
                                if hasattr(source, "__del__"):
                                    source.__del__()
                                del source
                            except Exception:
                                pass
                        return  # Exit main() function early

                    # Load / Download model using ModelFactory
                    model_config = process_config.get("model", {})
                    use_gpu = process_config.get("performance", {}).get("use_gpu", True)

                    # For backward compatibility with old CLI args
                    if model_config.get("type") == "whisper":
                        # Update whisper config with CLI args if provided
                        model_config["whisper"]["model"] = args.model

                    # The longest step by far, and the one that hangs: a model
                    # directory missing tokenizer.json used to send the loader
                    # into an untimed HTTP fetch, and STARTING never resolved.
                    _worker_stage(f"3/5 loading the {model_config.get('backend', model_config.get('type', 'whisper'))} model")
                    print(
                        f"[INIT] Step 3/5: Loading model ({model_config.get('type', 'whisper')}, backend={model_config.get('backend', 'whisper')})..."
                    )

                    try:
                        _model_load_t0 = time.perf_counter()
                        audio_model, processor, model_type = srv.ModelFactory.load_model(
                            model_config, use_gpu
                        )
                        _model_load_ms = round((time.perf_counter() - _model_load_t0) * 1000, 1)
                        print(f"[OK] Model loaded successfully: {model_config.get('type', 'whisper')}")

                        # Best-effort: which device did the ASR model actually land on?
                        _model_device = None
                        try:
                            _m = getattr(audio_model, "model", audio_model)
                            _dev = getattr(_m, "device", None)
                            if _dev is not None:
                                _model_device = str(_dev).split(":")[0]  # "cuda:0" -> "cuda"
                        except Exception:
                            _model_device = None

                        # Determine the actual loaded model name for display
                        loaded_model_name = ""
                        if model_config.get("type") == "whisper":
                            # Model name now includes .en suffix directly (e.g., "small.en")
                            model_name = model_config.get("whisper", {}).get("model", "base")
                            backend = model_config.get("backend")
                            prefix = "Faster Whisper" if backend == "faster-whisper" else "Whisper"
                            loaded_model_name = f"{prefix} {model_name}"
                        elif model_config.get("type") == "huggingface":
                            # Extract model name from HuggingFace model_id (e.g., "openai/whisper-large-v3" -> "whisper-large-v3")
                            model_id = model_config.get("huggingface", {}).get("model_id", "")
                            loaded_model_name = model_id.split("/")[-1] if model_id else "huggingface"
                        elif model_config.get("type") == "custom":
                            # Extract basename from custom model path
                            model_path = model_config.get("custom", {}).get("model_path", "")
                            loaded_model_name = os.path.basename(model_path) if model_path else "custom"

                        # Update transcription state with loaded model name
                        with srv._transcription_state_lock:
                            srv.transcription_state["loaded_model"] = loaded_model_name
                            srv.transcription_state["loaded_model_device"] = _model_device
                            srv.transcription_state["model_load_ms"] = _model_load_ms

                    except Exception as e:
                        error_msg = f"Model loading failed: {e!s}"
                        print(f"[ERROR] {error_msg}")
                        import traceback
                        traceback.print_exc()

                        # Update state to notify UI
                        with srv._transcription_state_lock:
                            srv.transcription_state["running"] = False
                            srv.transcription_state["status"] = "error"
                            srv.transcription_state["error"] = error_msg
                            srv.transcription_state["message"] = "Model loading failed"

                        # Cleanup audio source if it was initialized. This is the path
                        # a fresh install takes with audio.autostart on and no model
                        # downloaded — capture starts, the load fails, and anything
                        # left holding the microphone would keep writing its capture
                        # file for the rest of the machine's uptime.
                        if source:
                            _proc = getattr(source, "process", None)
                            _pid = getattr(_proc, "pid", None) if _proc else None
                            try:
                                source.stop()
                            except Exception:
                                pass
                            try:
                                srv._kill_stray_ffmpeg(source, _pid)
                            except Exception:
                                pass

                        # Clear orphaned GPU memory from failed model load
                        try:
                            srv._empty_device_cache()
                            print("[CLEANUP] GPU cache cleared after failed model load")
                        except (RuntimeError, AttributeError):
                            pass

                        # Park the worker: without this the outer loop sees
                        # is_running=True + audio_model=None and re-enters main()
                        # immediately, spinning on the failing model load.
                        is_running = False
                        return

                    # Check if stop was requested during model loading
                    if not is_running:
                        print(
                            "[INFO] Stop requested during model loading, cleaning up..."
                        )
                        # Clear references BEFORE cleanup to allow garbage collection
                        audio_model = None
                        processor = None
                        model_type = None
                        srv.ModelFactory.cleanup_models()
                        return  # Exit main() function early

                    # Load Silero VAD model (if enabled)
                    vad_model = None
                    vad_threshold = args.vad_threshold
                    if args.use_vad:
                        print("Loading VAD model...")
                        try:
                            from silero_vad import load_silero_vad
                            from torch import no_grad
                            vad_model = _speech_gate.without_history(load_silero_vad(), no_grad)
                            print(f"VAD enabled (silero-vad) with threshold: {vad_threshold}")
                        except ImportError:
                            print("[VAD] silero-vad package not installed. Install with: pip install silero-vad")
                            print("[VAD] Continuing without VAD (using energy-based detection only)")
                            vad_model = None
                        except Exception as e:
                            print(f"[VAD] Error loading silero-vad: {e}")
                            print("[VAD] Continuing without VAD (using energy-based detection only)")
                            vad_model = None
                    else:
                        print("VAD disabled - using energy-based detection only")

                    # Check if stop was requested during VAD loading
                    if not is_running:
                        print(
                            "[INFO] Stop requested during VAD loading, cleaning up..."
                        )
                        # Clear references BEFORE cleanup to allow garbage collection
                        if vad_model:
                            del vad_model
                        audio_model = None
                        processor = None
                        model_type = None
                        vad_model = None
                        srv.ModelFactory.cleanup_models()
                        return  # Exit main() function early

                    record_timeout = args.record_timeout
                    phrase_timeout = args.phrase_timeout

                    # Initialize database (lazy loading - only when transcription starts)
                    _worker_stage("4/5 opening the session database")
                    print("[INIT] Step 4/5: Initializing database...")

                    try:
                        # process_config was just reloaded from disk for this
                        # session; the worker's module-level config is older.
                        db_path, persistent_db_conn, persistent_db_cursor = \
                            srv._open_session_db(process_config)

                        print(f"[OK] Database initialized: {db_path}")
                    except Exception as e:
                        error_msg = f"Database initialization failed: {e!s}"
                        print(f"[ERROR] {error_msg}")
                        import traceback
                        traceback.print_exc()

                        # Update state to notify UI
                        with srv._transcription_state_lock:
                            srv.transcription_state["running"] = False
                            srv.transcription_state["status"] = "error"
                            srv.transcription_state["error"] = error_msg
                            srv.transcription_state["message"] = "Database initialization failed"

                        # Cleanup resources
                        if source:
                            try:
                                source.stop()
                            except Exception:
                                pass
                        # Clear references BEFORE cleanup to allow garbage collection
                        audio_model = None
                        processor = None
                        model_type = None
                        vad_model = None
                        try:
                            srv.ModelFactory.cleanup_models()
                        except Exception:
                            pass
                        # Park the worker (audio_model is None → outer loop would
                        # otherwise re-enter main() in a hot loop).
                        is_running = False
                        return

                    # Initialize full session audio file (if .wav backup is enabled)
                    session_audio_file = srv._new_session_audio_path(process_config)
                    # Exact-zero input: what a mic macOS refuses to share delivers
                    # (devices still list and open, every sample is 0).
                    digital_silence = _digital_silence.DigitalSilence()
                    srv.transcription_state["audio_silent"] = False

                    def has_speech(audio_bytes, sample_rate=16000):
                        """
                        Check if audio contains speech using hybrid two-stage filtering:
                        1. Energy threshold (always applied) - fast rejection of quiet audio
                        2. VAD (if enabled) - accurate speech detection for loud audio

                        Returns True if speech is detected, False otherwise.
                        """
                        # Stage 1: Energy Threshold Filter (ALWAYS applied)
                        try:
                            # Calculate raw energy using EXACT same method as visualization
                            # Normalize to -1.0 to 1.0 range BEFORE calculating RMS
                            audio_np = (
                                srv.np.frombuffer(audio_bytes, dtype=srv.np.int16).astype(srv.np.float32)
                                / 32768.0
                            )
                            rms = srv.np.sqrt(srv.np.mean(audio_np ** 2))
                            raw_energy = float(rms * 32768.0)  # Convert back to raw energy

                            # Get energy threshold from config (default 3500)
                            energy_threshold = process_config.get("audio", {}).get("energy_threshold", 3500)

                            # Fast rejection: if audio is too quiet, skip transcription
                            if raw_energy < energy_threshold:
                                # print(f"[FILTER] Energy rejected: {raw_energy:.0f} < {energy_threshold}")
                                return False
                            # else:
                            #     print(f"[FILTER] Energy passed: {raw_energy:.0f} >= {energy_threshold}")
                        except Exception as e:
                            # If energy calculation fails, continue to VAD check
                            print(f"[WARNING] Energy threshold check failed: {e}, continuing to VAD")

                        # Stage 2: VAD Filter (only if enabled and audio passed energy check)
                        if vad_model is not None:
                            try:
                                # Convert raw audio bytes to numpy array
                                audio_np = srv.np.frombuffer(audio_bytes, dtype=srv.np.int16).astype(srv.np.float32) / 32768.0

                                # Silero-VAD requires fixed chunk sizes: 512 samples for 16kHz, 256 for 8kHz
                                chunk_size = 512 if sample_rate == 16000 else 256

                                # Process audio in correctly-sized chunks
                                for i in range(0, len(audio_np) - chunk_size + 1, chunk_size):
                                    chunk = audio_np[i:i + chunk_size]
                                    audio_tensor = srv.torch.from_numpy(chunk)
                                    prob = vad_model(audio_tensor, sample_rate).item()
                                    if prob >= vad_threshold:
                                        return True

                                # No chunk exceeded the VAD threshold
                                return False
                            except Exception as e:
                                # If VAD fails, default to processing the audio (passed energy check)
                                print(f"[WARNING] VAD check failed: {e}, defaulting to process audio")
                                return True

                        # VAD is disabled, audio passed energy check, so process it
                        return True

                    def save_audio_backup(wav_data_bytes, backup_config):
                        """
                        Save raw unprocessed audio input to backup directory with configurable format.
                        This saves ALL audio input (speech, music, noise, silence) before VAD filtering.
                        Uses configurable path and filename formats like database.

                        Args:
                            wav_data_bytes: WAV audio data as bytes (raw unprocessed input)
                            backup_config: Configuration dict with 'wav_enabled', 'base_directory', 'path_format', 'filename_format', 'filename_prefix', and 'format' keys

                        Returns:
                            str: Path to saved file if successful, None otherwise
                        """
                        # Support both old "enabled" key and new "wav_enabled" key for backward compatibility
                        if not backup_config.get("wav_enabled", backup_config.get("enabled", False)):
                            return None

                        try:
                            # Get current time in configured timezone
                            now = datetime.now(srv.configured_timezone)

                            # Use configurable base directory or default
                            base_dir = backup_config.get("base_directory", "").strip() or srv.BACKUP_DIR

                            # Use configurable path format or default (using Python strftime format)
                            path_format = backup_config.get("path_format", "").strip() or "%Y/%m"

                            # Use strftime directly with user's format
                            formatted_path = now.strftime(path_format)

                            # Create full directory path
                            full_dir_path = os.path.join(base_dir, formatted_path)
                            os.makedirs(full_dir_path, exist_ok=True)

                            # Use configurable filename format (using Python strftime format)
                            filename_format = backup_config.get(
                                "filename_format", ""
                            ).strip() or "%Y-%m-%d_%H%M%S"
                            audio_format = backup_config.get("format", "wav")
                            filename_prefix = backup_config.get(
                                "filename_prefix", ""
                            ).strip()

                            # Use strftime directly with user's format
                            formatted_filename = now.strftime(filename_format)

                            # Add prefix and extension
                            if filename_prefix:
                                filename = f"{formatted_filename}_{filename_prefix}.{audio_format}"
                            else:
                                filename = f"{formatted_filename}.{audio_format}"

                            filepath = os.path.join(full_dir_path, filename)

                            # Save audio file
                            with open(filepath, "wb") as f:
                                f.write(wav_data_bytes)

                            return filepath
                        except Exception as e:
                            print(f"[WARNING] Failed to save audio backup: {e}")
                            return None

                    # Scratch path for per-chunk audio. Use mkstemp + close so we
                    # don't leak the open file descriptor that NamedTemporaryFile
                    # would keep alive.
                    _temp_fd, temp_file = tempfile.mkstemp(suffix=".wav")
                    os.close(_temp_fd)

                    # ffmpeg backend doesn't need ambient noise adjustment
                    print(
                        "[AUDIO] Skipping ambient noise adjustment (ffmpeg handles this)"
                    )

                    # Check if stop was requested during audio setup
                    if not is_running:
                        print(
                            "[INFO] Stop requested during audio setup, cleaning up..."
                        )
                        if persistent_db_conn:
                            try:
                                persistent_db_conn.close()
                            except (sqlite3.Error, OSError):
                                pass
                        if os.path.exists(temp_file):
                            os.unlink(temp_file)
                        # Clear references BEFORE cleanup to allow garbage collection
                        if vad_model:
                            try:
                                del vad_model
                            except (NameError, AttributeError):
                                pass
                        audio_model = None
                        processor = None
                        model_type = None
                        vad_model = None
                        srv.ModelFactory.cleanup_models()
                        if source:
                            try:
                                if hasattr(source, "__del__"):
                                    source.__del__()
                                del source
                            except Exception:
                                pass
                        return  # Exit main() function early

                    audio_callback_count = [
                        0
                    ]  # Use list to allow modification in nested function

                    def record_callback(_, audio: srv.sr.AudioData) -> None:
                        """
                        Threaded callback function to recieve audio data when recordings finish.
                        audio: An AudioData containing the recorded bytes.
                        """
                        # Grab the raw bytes and push it into the thread safe queue.
                        data = audio.get_raw_data()
                        data_queue.put(data)
                        audio_callback_count[0] += 1
                        if (
                            audio_callback_count[0] <= 5
                            or audio_callback_count[0] % 100 == 0
                        ):
                            print(
                                f"[AUDIO_CALLBACK] Called {audio_callback_count[0]} times, queue_size={data_queue.qsize()}, data_size={len(data)}"
                            )

                        # Calculate and update energy level for every callback
                        try:
                            import audioop

                            # Calculate RMS energy (raw value, not normalized)
                            energy = audioop.rms(data, source.SAMPLE_WIDTH)

                            # Store raw energy and dB in shared state
                            if energy > 0:
                                db = 20 * srv.np.log10(energy / 32768.0)
                            else:
                                db = -60

                            level = max(0, min(100, (db + 60) * (100 / 60)))

                            srv.transcription_state["audio_energy"] = (
                                energy  # Raw energy value
                            )
                            srv.transcription_state["audio_level"] = level
                            srv.transcription_state["audio_db"] = db
                        except Exception:
                            pass  # Don't break callback on error

                    # For ffmpeg, the capture is already running and filling source.data_queue
                    # We need to use that queue as data_queue
                    data_queue = source.data_queue
                    print(f"[AUDIO] OK: ffmpeg backend already capturing audio to queue (queue id={id(data_queue)})", flush=True)

                    # Cue the user that we're ready to go.
                    print("Model loaded.\n")

                    # Update transcription state to running - ALL initialization complete
                    _worker_stage("5/5 starting the transcription loop")
                    print("[INIT] Step 5/5: Starting transcription loop...")
                    with srv._transcription_state_lock:
                        srv.transcription_state["running"] = True
                        srv.transcription_state["status"] = "running"
                        srv.transcription_state["message"] = "Transcription is active and ready"
                        srv.transcription_state["error"] = None
                        srv.transcription_state["start_time"] = time.time()
                        # Init is over: nothing is left for the stalled-start
                        # reaper to time, and a stale stage would only confuse the
                        # next start.
                        srv.transcription_state[_start_watch.STAGE_KEY] = ""
                        srv.transcription_state[_start_watch.STAGE_AT_KEY] = None
                        # Zero the health-perf counters for the new session
                        srv.transcription_state["infer_ms_ema"] = None
                        srv.transcription_state["rtf_ema"] = None
                        srv.transcription_state["segments_total"] = 0
                        srv.transcription_state["segments_per_min"] = None
                        srv.transcription_state["rows_saved"] = 0
                        srv.transcription_state["queue_depth"] = None
                        srv._disposition_stats.reset()
                        srv.transcription_state["filter_stats"] = None
                        _gate_cfg = (srv.config.get("speech_type_detection") or {})
                        srv._music_gate.configure(_gate_cfg.get("music_override_trip_after", 3),
                                              _gate_cfg.get("music_override_cooldown_seconds", 30))
                    print("[READY] Transcription system initialized successfully!")

                    # Health-dashboard performance accounting (worker-local; pushed
                    # to the shared state periodically so /api/health can read it).
                    _perf_state = None       # EMA dict from stt.metrics.update_perf_ema
                    _perf_first_ts = None    # epoch of the first transcribed chunk (throughput window)
                    _perf_last_push = 0.0    # last time we wrote perf fields to shared state
                    _eof_stop_deadline = None  # set when a played file hits EOF; grace to finalize the tail

                    while True:
                        try:
                            # Check if we should exit the loop
                            if not is_running:
                                print("[LOOP] is_running is False, exiting main loop")
                                break

                            # Check for stop commands and calibration commands with non-blocking operations
                            try:
                                while not srv.control_queue.empty():
                                    command = srv.control_queue.get_nowait()
                                    if command["command"] == "stop":
                                        print("[LOOP] Stop command received, exiting main loop")
                                        is_running = False
                                        break
                                    elif command["command"] == "reset_session":
                                        # Roll to a fresh session database without
                                        # disturbing the loaded models. Only reachable
                                        # from here: the connection, db path, recording
                                        # and partial-row trackers are locals of this
                                        # function, so the outer control loop — which
                                        # only runs between sessions — cannot touch them.
                                        try:
                                            outgoing_db = db_path
                                            print(f"[RESET-SESSION] Retiring {outgoing_db}", flush=True)

                                            # Finish the outgoing session exactly as a stop
                                            # would, minus the file mover: delivering a
                                            # service in halves is worse than delivering
                                            # it once at the real stop.
                                            srv._finalize_session_audio(
                                                session_audio_file, session_audio_written, source)
                                            # Same rule as the stop: the summariser may still
                                            # hold the outgoing session open, and closing it
                                            # checkpoints. Normally clear, and bounded either
                                            # way.
                                            srv._sermon_wait_for_finalise("[RESET-SESSION]")
                                            srv._close_session_db(
                                                persistent_db_conn, persistent_db_cursor, outgoing_db)
                                            srv._export_and_retire_session(outgoing_db)

                                            db_path, persistent_db_conn, persistent_db_cursor = \
                                                srv._open_session_db(process_config)
                                            session_audio_file = srv._new_session_audio_path(process_config)
                                            session_audio_written = False

                                            # Everything below is keyed by row id, and ids
                                            # restart low in the new database — carrying any
                                            # of it over would address unrelated rows.
                                            current_partial_row_ids = []
                                            current_partial_seq = 0
                                            last_partial_text = ""
                                            last_partial_write_ms = 0
                                            _hyp_buffer = LocalAgreementBuffer()
                                            pending_remainder = ""
                                            pending_remainder_since = None
                                            pending_remainder_meta = None
                                            _perf_state = None
                                            _perf_first_ts = None
                                            _perf_last_push = 0.0

                                            print(f"[RESET-SESSION] New session: {db_path}", flush=True)
                                        except Exception as reset_error:
                                            # Better to stop than to keep transcribing into
                                            # a connection that was closed underneath us.
                                            print(f"[RESET-SESSION] Failed: {reset_error}", flush=True)
                                            import traceback
                                            traceback.print_exc()
                                            with srv._transcription_state_lock:
                                                srv.transcription_state["status"] = "error"
                                                srv.transcription_state["error"] = f"Session reset failed: {reset_error}"
                                            is_running = False
                                            break
                                    elif command["command"] == "clear_display":
                                        # Clear all screens, keep the recording: a marker row in this
                                        # session database hides everything saved so far, and the audio
                                        # cutoff hides what is still in flight (buffer, live hypothesis,
                                        # held-back fragment) when it finalises — see stt/display_clear.py.
                                        # Written here, on the caption connection under its lock, so no
                                        # caption can land between the MAX(id) read and the marker.
                                        try:
                                            _clear_now = datetime.now(srv.configured_timezone)
                                            with srv._db_lock:
                                                _marker = _display_clear.record_clear(
                                                    persistent_db_conn,
                                                    _clear_now.strftime("%Y-%m-%d %H:%M:%S"),
                                                    int(_clear_now.timestamp() * 1000),
                                                    live_transcriber.audio_end_time(),
                                                )
                                            # Take the half-finished line off the screens now rather than
                                            # when it finalises (it is hidden then too).
                                            _hyp_buffer.reset()
                                            with srv._transcription_state_lock:
                                                srv.transcription_state["live_text"] = ""
                                                srv.transcription_state["display_clear"] = {
                                                    "id": _marker.id,
                                                    "after_row_id": _marker.after_row_id,
                                                    "audio_cutoff": _marker.audio_cutoff,
                                                    "db_name": db_path,
                                                }
                                            print(f"[CLEAR-DISPLAY] marker #{_marker.id} after row {_marker.after_row_id}, "
                                                  f"audio cutoff {_marker.audio_cutoff:.1f}s", flush=True)
                                        except Exception as clear_error:
                                            # Never stop the captions over a failed clear; the route
                                            # times out and says so.
                                            print(f"[CLEAR-DISPLAY] Failed: {clear_error}", flush=True)
                                            with srv._transcription_state_lock:
                                                srv.transcription_state["display_clear_error"] = str(clear_error)
                                    elif command["command"] == "start_calibration":
                                        # Handle calibration start command in inner loop - use local state
                                        calibration_mode = True
                                        calibration_data = {
                                            "start_time": time.time(),
                                            "duration": command.get("duration", 30),
                                            "noise_samples": [],
                                            "speech_samples": [],
                                            "silence_durations": [],
                                            "energy_levels": [],
                                            "vad_probabilities": [],
                                        }
                                        print(f"[CALIBRATION-PROCESS] Calibration mode enabled in transcription process - duration: {calibration_data['duration']}s", flush=True)
                            except Exception as e:
                                print(f"[WARNING] Error checking control queue: {e}")

                            # Check again after processing control queue
                            if not is_running:
                                break

                            # Surface a silent-but-open device (mic muted, cable
                            # unplugged, source stuck behind an app that grabbed
                            # exclusive access) so it's visible outside the log —
                            # ffmpeg's own 10s-no-data restart otherwise loops
                            # invisibly to anyone watching the UI.
                            if source is not None:
                                srv.transcription_state["audio_stalled"] = getattr(source, "is_stalled", False)

                            # End of a played audio file: finalize the last phrase
                            # via the existing phrase-timeout path, then stop just
                            # like a user stop. A mic never sets playback_finished,
                            # so live capture is unaffected.
                            if (_eof_stop_deadline is None and source is not None
                                    and getattr(source, "playback_finished", None) is not None
                                    and source.playback_finished.is_set()):
                                print("[LOOP] Audio file reached end of stream — finalizing tail, then stopping")
                                if hasattr(source, "flush_buffer"):
                                    source.flush_buffer()
                                _eof_stop_deadline = time.time() + float(phrase_timeout) + 1.0
                            if _eof_stop_deadline is not None:
                                # Feed trailing silence so the drain/phrase-timeout
                                # path runs (it's gated on a non-empty queue) and
                                # finalizes the last phrase.
                                if data_queue.empty() and time.time() < _eof_stop_deadline:
                                    data_queue.put(b"\x00" * (source.chunk_size * source.SAMPLE_WIDTH))
                                if time.time() >= _eof_stop_deadline:
                                    print("[LOOP] End-of-file grace elapsed — stopping transcription")
                                    is_running = False
                                    break

                            # Check for config updates (hot-reload) with non-blocking operations
                            try:
                                while not srv.config_queue.empty():
                                    config_update = srv.config_queue.get_nowait()
                                    if config_update["type"] == "config_update":
                                        new_config = config_update["config"]

                                        # Update process_config to use new values throughout
                                        process_config.update(new_config)

                                        # Update hot-reloadable settings
                                        if "audio" in new_config:
                                            recorder.energy_threshold = new_config[
                                                "audio"
                                            ].get(
                                                "energy_threshold",
                                                recorder.energy_threshold,
                                            )
                                            record_timeout = new_config["audio"].get(
                                                "record_timeout", record_timeout
                                            )
                                            phrase_timeout = new_config["audio"].get(
                                                "phrase_timeout", phrase_timeout
                                            )
                                            live_transcriber.early_release_passes = coerce_int(
                                                new_config["audio"].get("early_release_passes"),
                                                live_transcriber.early_release_passes, lo=0, hi=25)
                                            if "pending_buffer" in new_config["audio"]:
                                                _pb_cfg = new_config["audio"]["pending_buffer"]
                                                pending_buffer_enabled = _pb_cfg.get("enabled", pending_buffer_enabled)
                                                pending_max_words = _pb_cfg.get("max_words", pending_max_words)
                                                pending_max_age = _pb_cfg.get("max_age_seconds", pending_max_age)

                                        if "vad" in new_config:
                                            vad_threshold = new_config["vad"].get(
                                                "threshold", vad_threshold
                                            )

                                        # A hot reload can change the transcribing model
                                        # itself. Rows are NULL while it matches what the
                                        # session recorded at start, so from here on they
                                        # must carry the new one — otherwise every row
                                        # after the change silently claims the old model.
                                        _asr_now = _session_asr_row_label(process_config)
                                        if _asr_now != _asr_session_label:
                                            print(f"[DB] ASR model changed mid-session: "
                                                  f"{_asr_session_label!r} -> {_asr_now!r}; "
                                                  f"stamping it on new rows")
                                            _asr_session_label = _asr_now
                                            _whisper_mt_model = _asr_now
                                            try:
                                                srv._set_asr_row_stamp(
                                                    persistent_db_conn,
                                                    _session_row_label_if_changed(
                                                        _asr_now, _asr_baseline_label))
                                            except Exception as _stamp_err:
                                                print(f"[DB] WARNING: could not update the "
                                                      f"ASR row stamp ({_stamp_err})")

                                        print(
                                            f"[OK] Config hot-reloaded: energy={recorder.energy_threshold}, vad_threshold={vad_threshold}, process_config updated"
                                        )
                            except Exception as e:
                                print(f"[WARNING] Error processing config update: {e}")
                                # Continue processing even if queue operations fail

                            # Get the current time in configured timezone
                            now = datetime.now(srv.configured_timezone)

                            # Pull raw recorded audio from the queue.
                            if not data_queue.empty():
                                # Track accumulated new data for session file
                                accumulated_new_data = bytes()
                                # Use timeout to prevent deadlock
                                if srv._audio_queue_lock.acquire(timeout=5.0):
                                    try:
                                        while not data_queue.empty():
                                            data = data_queue.get()
                                            skip_transcription = False

                                            # Calibration mode: collect environmental data (two-step process)
                                            if calibration_mode and calibration_data:
                                                skip_transcription = True
                                                current_step = srv.calibration_state.get("step", 1)

                                                # Check if we need to reset the local timer for Step 2
                                                if srv.calibration_state.get("reset_timer", False):
                                                    calibration_data["start_time"] = time.time()
                                                    srv.calibration_state["reset_timer"] = False
                                                    print(f"[CALIBRATION] Timer reset for Step 2 - new start_time: {calibration_data['start_time']}", flush=True)

                                                # CRITICAL FIX: If starting at Step 2 from the beginning (skip_step1),
                                                # reset the timer on the FIRST audio frame to avoid premature completion
                                                if current_step == 2 and not calibration_data.get("step2_timer_initialized", False):
                                                    calibration_data["start_time"] = time.time()
                                                    calibration_data["step2_timer_initialized"] = True
                                                    print(f"[CALIBRATION] Step 2 timer initialized on first frame - start_time: {calibration_data['start_time']}", flush=True)

                                                # print(f"[CALIBRATION-DEBUG] Processing audio data - Step {current_step}")
                                                try:
                                                    # Calculate energy level
                                                    audio_np = srv.np.frombuffer(data, dtype=srv.np.int16).astype(srv.np.float32) / 32768.0
                                                    raw_energy = srv.np.sqrt(srv.np.mean(audio_np**2)) * 32768
                                                    calibration_data["energy_levels"].append(raw_energy)
                                                    srv.calibration_data_shared["energy_levels"].append(raw_energy)

                                                    if current_step == 1:
                                                        # STEP 1: Collect noise floor (NO speech detection)

                                                        # Check if step 1 is already complete (waiting for user to click "Start Step 2")
                                                        if not srv.calibration_state.get("step1_complete", False):
                                                            sample_dict = {
                                                                "energy": raw_energy,
                                                                "timestamp": time.time(),
                                                            }

                                                            # Store in step 1 data and shared data
                                                            srv.calibration_step1_data["noise_energies"].append(raw_energy)
                                                            srv.calibration_data_shared["noise_samples"].append(sample_dict)
                                                            calibration_data["noise_samples"].append(sample_dict)
                                                            srv.calibration_state["noise_samples"] = len(calibration_data["noise_samples"])

                                                            # Check if step 1 is complete
                                                            elapsed = time.time() - calibration_data["start_time"]
                                                            if elapsed >= calibration_data["duration"]:
                                                                # Calculate noise statistics for step 2
                                                                noise_list = list(srv.calibration_step1_data["noise_energies"])
                                                                print(f"[CALIBRATION] Step 1 time elapsed: {elapsed:.1f}s >= {calibration_data['duration']}s, noise samples collected: {len(noise_list)}", flush=True)

                                                                if noise_list:
                                                                    srv.calibration_step1_data["avg_noise"] = statistics.mean(noise_list)
                                                                    srv.calibration_step1_data["max_noise"] = max(noise_list)
                                                                    print(f"[CALIBRATION] Step 1 complete - avg_noise: {srv.calibration_step1_data['avg_noise']:.1f}, max_noise: {srv.calibration_step1_data['max_noise']:.1f}", flush=True)
                                                                else:
                                                                    # No noise samples collected - use conservative defaults
                                                                    srv.calibration_step1_data["avg_noise"] = 300.0
                                                                    srv.calibration_step1_data["max_noise"] = 500.0
                                                                    print("[CALIBRATION] Step 1 complete - WARNING: No noise samples collected, using defaults", flush=True)

                                                                # Mark step 1 as complete but DON'T auto-transition
                                                                # Wait for user to click "Start Step 2" button
                                                                srv.calibration_state["step1_complete"] = True
                                                                print("[CALIBRATION] Set step1_complete = True", flush=True)
                                                                # DON'T set step = 2 yet - user must manually continue

                                                    elif current_step == 2:
                                                        # STEP 2: Collect speech with temporary low threshold
                                                        # Use noise floor + 100 as temporary threshold
                                                        temp_threshold = int(srv.calibration_step1_data.get("avg_noise", 300) + 100)

                                                        # Temporarily override energy threshold for this check
                                                        old_threshold = process_config["audio"]["energy_threshold"]
                                                        process_config["audio"]["energy_threshold"] = temp_threshold

                                                        is_speech = has_speech(data, source.SAMPLE_RATE)

                                                        # Restore original threshold
                                                        process_config["audio"]["energy_threshold"] = old_threshold

                                                        sample_dict = {
                                                            "energy": raw_energy,
                                                            "timestamp": time.time(),
                                                        }

                                                        if is_speech:
                                                            calibration_data["speech_samples"].append(sample_dict)
                                                            srv.calibration_data_shared["speech_samples"].append(sample_dict)
                                                            srv.calibration_state["speech_samples"] = len(calibration_data["speech_samples"])

                                                            # Track when speech ends for pause detection
                                                            calibration_data["last_speech_time"] = time.time()

                                                            # Measure VAD probability if VAD enabled
                                                            if vad_model is not None:
                                                                try:
                                                                    # silero-vad pip package - simple call
                                                                    audio_tensor = srv.torch.from_numpy(audio_np).float()
                                                                    speech_prob = vad_model(audio_tensor, source.SAMPLE_RATE).item()
                                                                    calibration_data["vad_probabilities"].append(speech_prob)
                                                                    srv.calibration_data_shared["vad_probabilities"].append(speech_prob)
                                                                except (RuntimeError, TypeError, ValueError):
                                                                    pass
                                                        else:
                                                            # Still collecting some noise during speech phase
                                                            calibration_data["noise_samples"].append(sample_dict)
                                                            srv.calibration_data_shared["noise_samples"].append(sample_dict)
                                                            srv.calibration_state["noise_samples"] = len(calibration_data["noise_samples"])

                                                            # Track silence durations between speech segments
                                                            # Only record if we've had speech before and this is a new silence period
                                                            if "last_speech_time" in calibration_data and "silence_start_time" not in calibration_data:
                                                                # Just transitioned from speech to silence
                                                                calibration_data["silence_start_time"] = time.time()
                                                            elif "last_speech_time" in calibration_data and "silence_start_time" in calibration_data:
                                                                # Already in silence, check if enough time passed to record it
                                                                current_silence = time.time() - calibration_data["silence_start_time"]
                                                                if current_silence > 0.3:  # Only record meaningful silences
                                                                    # Mark that we've recorded this silence period
                                                                    calibration_data["silence_start_time"] = time.time()

                                                        # If we just detected speech after silence, record the pause duration
                                                        if is_speech and "silence_start_time" in calibration_data:
                                                            silence_duration = time.time() - calibration_data["silence_start_time"]
                                                            if silence_duration > 0.3:  # Only record pauses > 0.3s
                                                                calibration_data["silence_durations"].append(silence_duration)
                                                                srv.calibration_data_shared["silence_durations"].append(silence_duration)
                                                                srv.calibration_state["silence_samples"] = len(calibration_data["silence_durations"])
                                                                print(f"[CALIBRATION] Detected pause: {silence_duration:.2f}s", flush=True)
                                                            # Clear silence tracking
                                                            del calibration_data["silence_start_time"]

                                                        # Check if step 2 is complete
                                                        elapsed = time.time() - calibration_data["start_time"]

                                                        # Debug logging every 5 seconds
                                                        if not hasattr(calibration_data, '_last_log_time'):
                                                            calibration_data['_last_log_time'] = 0
                                                        if elapsed - calibration_data.get('_last_log_time', 0) >= 5:
                                                            print(f"[CALIBRATION-TIMER] Step 2 - elapsed: {elapsed:.1f}s / {calibration_data['duration']}s", flush=True)
                                                            calibration_data['_last_log_time'] = elapsed

                                                        # Force completion if elapsed significantly exceeds duration (safety mechanism)
                                                        if elapsed >= calibration_data["duration"] or elapsed > (calibration_data["duration"] * 2):
                                                            if elapsed > (calibration_data["duration"] * 2):
                                                                print(f"[CALIBRATION] WARNING: Forced completion - elapsed {elapsed:.1f}s exceeds 2x duration {calibration_data['duration']}s", flush=True)
                                                            # Both steps complete - end calibration
                                                            calibration_mode = False
                                                            srv.calibration_state["active"] = False
                                                            print(f"[CALIBRATION] Complete - {len(calibration_data['speech_samples'])} speech samples, {len(calibration_data['noise_samples'])} noise samples, elapsed: {elapsed:.1f}s", flush=True)

                                                except Exception as calib_error:
                                                    print(f"[CALIBRATION] Error: {calib_error}")

                                            # Always stream audio to web clients regardless of VAD/transcription state
                                            if srv.transcription_state.get("audio_stream_enabled", False):
                                                try:
                                                    srv.audio_stream_queue.put_nowait(data)
                                                except Full:
                                                    pass  # Queue full, drop chunk to prevent lag

                                            # Add audio to WhisperLive transcriber buffer (replaces old dual-buffer approach)
                                            if not skip_transcription:
                                                live_transcriber.add_frames(data)
                                                accumulated_new_data += data
                                    finally:
                                        srv._audio_queue_lock.release()
                                else:
                                    print("[WARN] Failed to acquire audio queue lock, skipping this iteration")

                                # Write accumulated audio data to session file IMMEDIATELY (before phrase logic)
                                if session_audio_file and accumulated_new_data:
                                    try:
                                        # For continuous append, we need to handle WAV format properly
                                        # First write: write full WAV header + data
                                        # Subsequent writes: append only PCM data, update header
                                        if not session_audio_written:
                                            # First write - create WAV file with header
                                            temp_audio = srv.sr.AudioData(
                                                accumulated_new_data,
                                                source.SAMPLE_RATE,
                                                source.SAMPLE_WIDTH,
                                            )
                                            temp_wav = temp_audio.get_wav_data()
                                            with open(session_audio_file, "wb") as f:
                                                f.write(temp_wav)
                                            session_audio_written = True
                                            print(
                                                "[BACKUP] Started session audio file"
                                            )
                                        else:
                                            # Append PCM data only (skip WAV header)
                                            with open(session_audio_file, "ab") as f:
                                                f.write(accumulated_new_data)
                                    except Exception as e:
                                        print(
                                            f"[WARNING] Failed to append to session file: {e}"
                                        )

                                # Calculate and store audio level for volume meter
                                try:
                                    # Convert audio bytes to numpy array for level calculation
                                    audio_np = (
                                        srv.np.frombuffer(
                                            accumulated_new_data, dtype=srv.np.int16
                                        ).astype(srv.np.float32)
                                        / 32768.0
                                    )

                                    # Calculate RMS (Root Mean Square) for audio level
                                    if len(audio_np) > 0:
                                        rms = srv.np.sqrt(srv.np.mean(audio_np**2))
                                    else:
                                        rms = 0

                                    # Convert to dB
                                    if rms > 0:
                                        db = 20 * srv.np.log10(rms)
                                    else:
                                        db = -60  # Silence

                                    # Normalize to 0-100% for display (assuming -60dB to 0dB range)
                                    level = max(0, min(100, (db + 60) * (100 / 60)))

                                    # Convert RMS back to raw energy value
                                    raw_energy = float(rms * 32768.0)

                                    # Store in shared state (parent process will emit via Socket.IO)
                                    srv.transcription_state["audio_level"] = level
                                    srv.transcription_state["audio_db"] = db
                                    srv.transcription_state["audio_energy"] = raw_energy
                                    srv.transcription_state["audio_silent"] = digital_silence.feed(accumulated_new_data, time.monotonic())

                                    # Hand the raw pre-VAD buffer to the background
                                    # PANNs detector (non-blocking; never stalls draining).
                                    srv.submit_music_detection(process_config, srv.transcription_state, audio_np, source.SAMPLE_RATE)
                                except Exception as e:
                                    print(f"[WARNING] Audio level calculation failed: {e}")

                                # Check if audio contains speech using VAD
                                speech_detected = has_speech(accumulated_new_data, source.SAMPLE_RATE)

                                # Let confidently-detected music through to transcription even
                                # when VAD would drop it. Music is always transcribed; the
                                # transcribe_detected_music toggle only controls whether its
                                # rows are visible or auto-denied ('music') at insert time.
                                _std_cfg = process_config.get("speech_type_detection", {})
                                # The override backs off when only subtitle credits come back from it
                                # (an instrumental prelude): stt/music_gate.py.
                                if (not speech_detected
                                        and (srv.transcription_state.get("music_prob") or 0.0)
                                            > _std_cfg.get("music_prob_threshold", 0.5)
                                        and (not _std_cfg.get("music_override_backoff", True)
                                             or srv._music_gate.allow(time.time()))):
                                    speech_detected = True

                                # Check if phrase is complete (silence after speech)
                                phrase_complete = False
                                if not speech_detected:
                                    # No speech - check if we had speech recently and it's been quiet for phrase_timeout
                                    if phrase_time and now - phrase_time > timedelta(seconds=phrase_timeout):
                                        phrase_complete = True
                                        print(f"[PHRASE_TIMEOUT] Silence for {phrase_timeout}s detected", flush=True)
                                        # Flush any partial audio buffer to ensure last words are transcribed immediately
                                        if hasattr(source, 'flush_buffer'):
                                            source.flush_buffer()
                                    # Skip transcription if no speech detected (but still check phrase_complete below)
                                    if not phrase_complete:
                                        sleep(0.25)
                                        continue
                                else:
                                    # Speech detected - update phrase_time
                                    phrase_time = now

                                # === WHISPER-LIVE TRANSCRIPTION APPROACH ===
                                # Get audio chunk from the rolling buffer
                                audio_chunk, chunk_duration = live_transcriber.get_audio_chunk_for_processing()

                                # Need at least 1 second of audio before transcribing
                                if chunk_duration < 1.0:
                                    sleep(0.1)
                                    continue

                                # Optional pre-ASR loudness normalization: one gain per pass,
                                # boost-only, applied to the transcription copy. The rolling
                                # buffer, energy gate, and calibration always see raw levels.
                                _norm_cfg = process_config.get("audio", {}).get("loudness_normalization", {})
                                if _norm_cfg.get("enabled", False) and audio_chunk is not None and len(audio_chunk) > 0:
                                    try:
                                        _rms = float(srv.np.sqrt(srv.np.mean(srv.np.square(audio_chunk.astype(srv.np.float64)))))
                                        if _rms > 1e-6:
                                            _target_rms = 10.0 ** (float(_norm_cfg.get("target_rms_dbfs", -20)) / 20.0)
                                            _gain = min(float(_norm_cfg.get("max_gain", 10.0)), _target_rms / _rms)
                                            if _gain > 1.01:
                                                _peak = float(srv.np.max(srv.np.abs(audio_chunk)))
                                                if _peak > 0:
                                                    _gain = min(_gain, 0.99 / _peak)  # never clip
                                                if _gain > 1.01:
                                                    audio_chunk = (audio_chunk * srv.np.float32(_gain)).astype(srv.np.float32)
                                    except Exception as _norm_err:
                                        print(f"[WARNING] Loudness normalization failed: {_norm_err}")

                                try:
                                    # Get language from config
                                    live_language = process_config.get("audio", {}).get("language", "auto")
                                    # Get whisper params from config or use defaults
                                    whisper_params = process_config.get("whisper_decoding", {}).get(
                                        "live_transcription", srv.LIVE_TRANSCRIPTION_PARAMS
                                    )

                                    # Live requires temperature 0: nonzero output varies between
                                    # passes, same_output_threshold never triggers, and no rows
                                    # save. Covers hand-edited configs the save endpoint missed.
                                    _temp_val = whisper_params.get("temperature", 0)
                                    if isinstance(_temp_val, (list, tuple)) or (_temp_val or 0) != 0:
                                        whisper_params = dict(whisper_params)
                                        whisper_params["temperature"] = 0.0
                                        if not vars(srv).get("_live_temp_clamp_warned"):
                                            vars(srv)["_live_temp_clamp_warned"] = True
                                            print(f"[LIVE] temperature {_temp_val!r} forced to 0.0 — nonzero temperature prevents segment finalization (no rows would save)")

                                    # Enable word_timestamps for confidence highlighting if configured
                                    corrections_config = process_config.get("corrections", {})
                                    if corrections_config.get("confidence_highlighting", True) and corrections_config.get("enabled", True):
                                        whisper_params = dict(whisper_params)  # Copy to avoid mutating config
                                        whisper_params["word_timestamps"] = True

                                    # No cross-capture prompt: feeding the previous captions back as
                                    # initial_prompt was measured against real services (2026-10-18)
                                    # and lost words, re-emitted captions already shown, and looped
                                    # on the prompt where speech gave way to music.

                                    # Transcribe the audio chunk and get segments with timestamps
                                    # This is key to avoiding overlaps - Whisper knows segment boundaries
                                    _infer_t0 = time.perf_counter()
                                    segments = srv.ModelFactory.transcribe(
                                        audio_model,
                                        processor,
                                        model_type,
                                        audio_chunk,
                                        language=live_language,
                                        whisper_params=whisper_params,
                                        return_segments=True
                                    )
                                    # Health metrics: fold this chunk's transcribe time into the
                                    # running EMA / real-time-factor and push to shared state at
                                    # most ~1/s. Never let instrumentation break transcription.
                                    try:
                                        _infer_ms = (time.perf_counter() - _infer_t0) * 1000.0
                                        _now = time.time()
                                        if _perf_first_ts is None:
                                            _perf_first_ts = _now
                                        _perf_state = _metrics.update_perf_ema(
                                            _perf_state, _infer_ms, chunk_duration
                                        )
                                        if _now - _perf_last_push >= 1.0:
                                            _perf_last_push = _now
                                            try:
                                                _qd = srv.audio_stream_queue.qsize()
                                            except (NotImplementedError, OSError):
                                                _qd = None
                                            srv.transcription_state.update({
                                                "infer_ms_ema": _perf_state["infer_ms_ema"],
                                                "rtf_ema": _perf_state["rtf_ema"],
                                                "segments_total": _perf_state["segments_total"],
                                                "segments_per_min": _metrics.segments_per_minute(
                                                    _perf_state["segments_total"], _perf_first_ts, _now
                                                ),
                                                "rows_saved": len(saved_sentences),
                                                "queue_depth": _qd,
                                            })
                                    except Exception:
                                        pass

                                    # === Whisper Translation Pass (dual-pass) ===
                                    # If Whisper-based translation is active, run a second pass on the same audio
                                    _whisper_translated_text = None
                                    _pass2_timed = []  # (session_start, session_end, text) per pass-2 segment
                                    _trans_cfg = process_config.get("live_translation", {})
                                    _trans_method = _trans_cfg.get("translation_method", "nllb")
                                    _trans_enabled = _trans_cfg.get("enabled", False)
                                    if _trans_enabled and _trans_method in ("whisper_translate", "whisper_forced_lang") and segments:
                                        try:
                                            _target_lang = _trans_cfg.get("target_language", "en")
                                            _pass2_params = dict(whisper_params)  # Copy pass 1 params
                                            _pass2_language = live_language

                                            if _trans_method == "whisper_translate" and _target_lang == "en":
                                                _pass2_params["task"] = "translate"
                                            elif _trans_method == "whisper_forced_lang":
                                                _pass2_language = _target_lang

                                            _pass2_segments = srv.ModelFactory.transcribe(
                                                audio_model, processor, model_type,
                                                audio_chunk,
                                                language=_pass2_language,
                                                whisper_params=_pass2_params,
                                                return_segments=True
                                            )
                                            if _pass2_segments:
                                                _whisper_translated_text = " ".join(
                                                    s.get("text", "").strip() for s in _pass2_segments if s.get("text", "").strip()
                                                )
                                                # Session-time pass-2 segments (timestamp_offset hasn't
                                                # advanced yet — update_segments runs after this) so the
                                                # translation can later be scoped to the batch's time span
                                                _pass2_offset = live_transcriber.timestamp_offset
                                                _pass2_timed = [
                                                    (
                                                        _pass2_offset + (s.get("start") or 0),
                                                        _pass2_offset + (s.get("end") or 0),
                                                        s.get("text", "").strip(),
                                                    )
                                                    for s in _pass2_segments if s.get("text", "").strip()
                                                ]
                                                if _whisper_translated_text:
                                                    print(f"[WHISPER-TRANSLATE] Pass 2: '{_whisper_translated_text[:80]}'", flush=True)
                                        except Exception as _wt_err:
                                            print(f"[WHISPER-TRANSLATE] Pass 2 error: {_wt_err}", flush=True)

                                    # Update segments using Whisper-Live's approach
                                    # This finalizes all segments except the last one immediately
                                    result = live_transcriber.update_segments(segments, chunk_duration)

                                    _cjk_filter_enabled = srv.config.get("hallucination_filter", {}).get("cjk_filter_enabled", True)
                                    # Music rows are transcribed but auto-denied when the user
                                    # hasn't opted in to seeing lyrics (restorable in /corrections).
                                    # The threshold in effect is recorded in the deny reason
                                    # ('music:<thr>') so Music Sensitivity can be tuned against
                                    # each denied row's stored music_prob.
                                    _transcribe_music_enabled = process_config.get("speech_type_detection", {}).get("transcribe_detected_music", False)
                                    _music_deny_reason = f"music:{process_config.get('speech_type_detection', {}).get('music_prob_threshold', 0.5):g}"

                                    # Handle completed segments (save to DB)
                                    if result['completed_segments']:
                                        # A segment boundary finalized -> the live hypothesis
                                        # restarts on a fresh incomplete segment.
                                        _hyp_buffer.reset()
                                        confidence_threshold = process_config.get("corrections", {}).get("confidence_threshold", 0.7)
                                        # Collect the batch of completed segments into one text so
                                        # sentences spanning Whisper's segment boundaries stay intact
                                        batch_parts = []
                                        batch_start = None
                                        batch_end = 0
                                        batch_confidences = []
                                        for segment in result['completed_segments']:
                                            segment_text = segment.get('text', '').strip()
                                            # Compute average word confidence for this segment
                                            word_confidences = segment.get('words', [])
                                            if word_confidences:
                                                probs = [w.get('probability') for w in word_confidences if w.get('probability') is not None]
                                                if probs:
                                                    batch_confidences.append(sum(probs) / len(probs))
                                            if not segment_text:
                                                continue
                                            # Remove overlapping prefix from previous saved text
                                            if saved_sentences:
                                                segment_text = remove_overlapping_prefix(segment_text, saved_sentences[-1])
                                            # The rolling buffer can re-transcribe words already held in
                                            # the pending fragment - strip those too
                                            if segment_text and pending_remainder:
                                                segment_text = remove_overlapping_prefix(segment_text, pending_remainder)
                                            if not segment_text:
                                                continue  # Entire segment was overlap
                                            batch_parts.append(segment_text)
                                            if batch_start is None:
                                                batch_start = segment.get('start', 0)
                                            batch_end = segment.get('end', 0)

                                        if batch_parts:
                                            batch_text = " ".join(batch_parts)
                                            segment_start = batch_start if batch_start is not None else 0
                                            segment_end = batch_end
                                            segment_confidence = sum(batch_confidences) / len(batch_confidences) if batch_confidences else None
                                            segment_speech_type = srv.finalized_audio_type(process_config, srv.transcription_state)
                                            srv.transcription_state['audio_type'] = segment_speech_type
                                            segment_audio_tag = srv.transcription_state.get("audio_tag")
                                            segment_music_prob = srv.transcription_state.get("music_prob")
                                            # Source language ISO code: configured value, or Whisper's
                                            # detected language when audio.language is 'auto'.
                                            _detected_lang = next((s.get('language') for s in result['completed_segments'] if s.get('language')), None)
                                            # Never NULL on a non-blank row: configured -> detected -> 'und' (ISO 639 undetermined)
                                            src_lang = (live_language if (live_language and live_language != "auto") else _detected_lang) or "und"
                                            # Prepend the fragment held from the previous capture so it
                                            # can complete its sentence
                                            if pending_remainder:
                                                batch_text = pending_remainder + " " + batch_text
                                                if pending_remainder_meta:
                                                    segment_start = pending_remainder_meta[0]
                                                    if segment_confidence is None:
                                                        segment_confidence = pending_remainder_meta[2]

                                            # Split into sentences
                                            sentences, remainder = split_into_sentences(batch_text)

                                            if pending_buffer_enabled:
                                                # Hold the incomplete remainder for the next capture
                                                # instead of saving a fragment row
                                                if remainder:
                                                    if sentences or pending_remainder_since is None:
                                                        # Fresh fragment (old one consumed or none existed)
                                                        pending_remainder_since = now
                                                        pending_remainder_meta = (batch_end if sentences else segment_start, batch_end, segment_confidence)
                                                    elif pending_remainder_meta:
                                                        # Fragment still growing - keep its start, extend its end
                                                        pending_remainder_meta = (pending_remainder_meta[0], batch_end, pending_remainder_meta[2])
                                                else:
                                                    pending_remainder_since = None
                                                    pending_remainder_meta = None
                                                pending_remainder = remainder
                                                remainder = ""  # Insert block below must not save the held fragment

                                            # Per-word timing+confidence for words_json, attributed to
                                            # each re-split sentence by max temporal overlap. Built from
                                            # this batch's words (already in hand); a sentence stitched
                                            # across chunks keeps only its in-chunk words, never wrong ones.
                                            _word_stream = words_to_session_ms(result['completed_segments'])
                                            _sentence_word_groups = attribute_words_to_sentences(_word_stream, len(sentences))
                                            _words_source = model_type

                                            # Save substantial sentences to DB
                                            MIN_WORDS = min_words_threshold
                                            _newly_inserted_ids = []  # Track IDs for Whisper translation caching
                                            _accepted_rows = []  # (row_id, text) of non-denied rows — whisper translation targets
                                            with srv._db_lock:
                                                try:
                                                    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
                                                    ts_ms = int(now.timestamp() * 1000)
                                                    for _sidx, sentence in enumerate(sentences):
                                                        # CJK filter: applied here so we have both versions for shadow row
                                                        _cjk_deny = False
                                                        _cjk_shadow = None
                                                        if _cjk_filter_enabled:
                                                            _cjk_stripped = filter_hallucinated_text(sentence, live_language)
                                                            if not _cjk_stripped.strip():
                                                                _cjk_deny = True
                                                                print(f"[CJK→DENIED] '{sentence[:40]}'", flush=True)
                                                            elif _cjk_stripped != sentence:
                                                                _cjk_shadow = sentence  # original with CJK → shadow row
                                                                sentence = _cjk_stripped

                                                        _disp = decide_segment(sentence, cjk_deny=_cjk_deny, music_label=segment_speech_type, audio_tag=segment_audio_tag, transcribe_music=_transcribe_music_enabled, music_reason=_music_deny_reason)
                                                        if _disp.stripped:
                                                            print(f"[HALLUCINATION→STRIPPED] kept '{_disp.text[:40]}'", flush=True)
                                                        sentence = _disp.text
                                                        if _disp.denied and _disp.hallucination:
                                                            print(f"[HALLUCINATION→DENIED] '{sentence[:40]}'", flush=True)
                                                        elif _disp.music:
                                                            print(f"[MUSIC→DENIED] '{sentence[:40]}'", flush=True)
                                                        _denied = 1 if _disp.denied else 0
                                                        _denied_reason = _disp.reason

                                                        # original_text = verbatim ASR before profanity normalization
                                                        # (words_json `w` tokens are the fullest-raw form, never filtered)
                                                        _verbatim = sentence
                                                        sentence = apply_profanity_filter(sentence)
                                                        word_count = len(sentence.split())
                                                        is_dup = is_fuzzy_duplicate(sentence, saved_sentences, fuzzy_threshold)
                                                        needs_review = 1 if (segment_confidence is not None and segment_confidence < confidence_threshold) else 0
                                                        _words_json = words_json_or_none(_sentence_word_groups[_sidx] if _sidx < len(_sentence_word_groups) else None)
                                                        if _denied or (word_count >= MIN_WORDS and not is_dup):
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id, _denied, _denied_reason),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            if not _denied:
                                                                _accepted_rows.append((_newly_inserted_ids[-1], sentence))
                                                                saved_sentences.append(sentence)
                                                                conf_str = f", conf={segment_confidence:.2f}" if segment_confidence is not None else ""
                                                                print(f"[DB INSERT] '{sentence[:50]}...'{conf_str}" if len(sentence) > 50 else f"[DB INSERT] '{sentence}'{conf_str}", flush=True)
                                                            # Shadow row: full original sentence with CJK preserved, denied
                                                            if _cjk_shadow:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                                                    (timestamp, _cjk_shadow, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _cjk_shadow, _words_json, _words_source, srv.live_session_id),
                                                                )
                                                                _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[CJK SHADOW→DENIED] '{_cjk_shadow[:40]}'", flush=True)
                                                        elif word_count < MIN_WORDS:
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            print(f"[SHORT→DENIED] '{sentence}' ({word_count} words)", flush=True)
                                                        elif is_dup:
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            print(f"[DUP→DENIED] '{sentence[:40]}'", flush=True)
                                                    # Run-on safety valve: flush a held fragment that never
                                                    # completes a sentence (word cap or age cap exceeded)
                                                    if pending_buffer_enabled and pending_remainder and (
                                                        len(pending_remainder.split()) > pending_max_words
                                                        or (pending_remainder_since is not None and (now - pending_remainder_since).total_seconds() > pending_max_age)
                                                    ):
                                                        remainder = pending_remainder
                                                        if pending_remainder_meta:
                                                            segment_start = pending_remainder_meta[0]
                                                            segment_end = pending_remainder_meta[1]
                                                        pending_remainder = ""
                                                        pending_remainder_since = None
                                                        pending_remainder_meta = None
                                                        print(f"[PENDING FLUSH] Run-on fragment hit cap: '{remainder[:50]}'", flush=True)
                                                    # Save substantial remainder (run-on flush, or pending buffer disabled)
                                                    if remainder:
                                                        # CJK filter on remainder
                                                        _rem_cjk_deny = False
                                                        _rem_cjk_shadow = None
                                                        if _cjk_filter_enabled:
                                                            _rem_stripped = filter_hallucinated_text(remainder, live_language)
                                                            if not _rem_stripped.strip():
                                                                _rem_cjk_deny = True
                                                                print(f"[CJK REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                            elif _rem_stripped != remainder:
                                                                _rem_cjk_shadow = remainder
                                                                remainder = _rem_stripped
                                                        _rem_disp = decide_segment(remainder, cjk_deny=_rem_cjk_deny, music_label=segment_speech_type, audio_tag=segment_audio_tag, transcribe_music=_transcribe_music_enabled, music_reason=_music_deny_reason)
                                                        if _rem_disp.stripped:
                                                            print(f"[HALLUCINATION→STRIPPED] kept '{_rem_disp.text[:40]}'", flush=True)
                                                        remainder = _rem_disp.text
                                                        if _rem_disp.denied and _rem_disp.hallucination:
                                                            print(f"[HALLUCINATION REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                        elif _rem_disp.music:
                                                            print(f"[MUSIC REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                        _rem_denied = 1 if _rem_disp.denied else 0
                                                        _rem_denied_reason = _rem_disp.reason
                                                        _verbatim_rem = remainder
                                                        remainder = apply_profanity_filter(remainder)
                                                        rem_word_count = len(remainder.split())
                                                        rem_is_dup = is_fuzzy_duplicate(remainder, saved_sentences, fuzzy_threshold)
                                                        rem_needs_review = 1 if (segment_confidence is not None and segment_confidence < confidence_threshold) else 0
                                                        if _rem_denied or (rem_word_count >= MIN_WORDS and not rem_is_dup):
                                                            # words_json NULL: the remainder is the trailing fragment, not one of
                                                            # the attributed `sentences` (and may be carried text with no words).
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id, _rem_denied, _rem_denied_reason),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            if not _rem_denied:
                                                                _accepted_rows.append((_newly_inserted_ids[-1], remainder))
                                                                saved_sentences.append(remainder)
                                                                print(f"[DB INSERT REMAINDER] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DB INSERT REMAINDER] '{remainder}'", flush=True)
                                                            if _rem_cjk_shadow:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                                                    (timestamp, _rem_cjk_shadow, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _rem_cjk_shadow, _words_source, srv.live_session_id),
                                                                )
                                                                _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[CJK SHADOW REMAINDER→DENIED] '{_rem_cjk_shadow[:40]}'", flush=True)
                                                        elif rem_word_count < MIN_WORDS:
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            print(f"[SHORT REMAINDER→DENIED] '{remainder}' ({rem_word_count} words)", flush=True)
                                                        elif rem_is_dup:
                                                            persistent_db_cursor.execute(
                                                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id),
                                                            )
                                                            _newly_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            print(f"[DUP REMAINDER→DENIED] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DUP REMAINDER→DENIED] '{remainder}'", flush=True)
                                                    # segment_id links a transcript row to its translation
                                                    # (same row here); populate it equal to the row id.
                                                    if _newly_inserted_ids:
                                                        persistent_db_cursor.executemany(
                                                            "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                                            [(str(_rid), _rid) for _rid in _newly_inserted_ids],
                                                        )
                                                        # Link this segment's partial snapshots to the first
                                                        # final row so replay can pair partials with their final
                                                        if current_partial_row_ids:
                                                            persistent_db_cursor.executemany(
                                                                "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                                                [(str(_newly_inserted_ids[0]), _pid) for _pid in current_partial_row_ids],
                                                            )
                                                    persistent_db_conn.commit()
                                                    # Start a fresh partial run for the next segment
                                                    current_partial_row_ids = []
                                                    current_partial_seq = 0
                                                    last_partial_text = ""
                                                    # Cache Whisper translation for accepted rows only, distributing
                                                    # the whole-chunk pass-2 translation across them instead of
                                                    # duplicating it on every row. Denied rows are never emitted
                                                    # as translations, so they get none.
                                                    if _whisper_translated_text and _accepted_rows:
                                                        _target_lang = process_config.get("live_translation", {}).get("target_language", "en")
                                                        _tcache = srv.get_translation_cache()
                                                        # Scope pass-2 text to this batch's time span (drops the
                                                        # in-progress tail's translation); fall back to full text
                                                        _wt_text = scope_whisper_translation(_pass2_timed, batch_end) or _whisper_translated_text
                                                        _parts = distribute_whisper_translation(
                                                            _wt_text, [t for _, t in _accepted_rows]
                                                        )
                                                        for (_row_id, _), _part in zip(_accepted_rows, _parts):
                                                            if not _part:
                                                                continue
                                                            _tcache.set(_row_id, "", _part, _target_lang)
                                                            # Also save to DB translated_text column
                                                            persistent_db_cursor.execute(
                                                                "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                                                                " translation_ts_ms = ?, mt_engine = ?, mt_model = ? WHERE id = ?",
                                                                (_part, _target_lang, int(time.time() * 1000),
                                                                 MT_ENGINE_WHISPER, _whisper_mt_model, _row_id),
                                                            )
                                                        persistent_db_conn.commit()
                                                    # Track saved_sentences and database row count
                                                    # Periodically verify database row count matches
                                                    if len(saved_sentences) % 10 == 0:
                                                        db_count = persistent_db_cursor.execute("SELECT COUNT(*) FROM transcriptions WHERE COALESCE(is_final, 1) = 1").fetchone()[0]
                                                        if db_count != len(saved_sentences) + 1:  # +1 for default first entry
                                                            pass  # Row count mismatch — non-critical
                                                    # print(f"[LOOP-DEBUG] {time.strftime('%H:%M:%S')} - DB commit done", flush=True)
                                                except Exception as db_error:
                                                    print(f"[ERROR] DB save failed: {db_error}")

                                            # print(f"[FINALIZED] '{batch_text[:60]}...'" if len(batch_text) > 60 else f"[FINALIZED] '{batch_text}'")

                                    # Handle phrase completion (silence timeout)
                                    if phrase_complete:
                                        # FIX: Check if update_segments already finalized via same_output
                                        # If so, don't double-process (it's already in completed_segments)
                                        just_finalized = result.get('just_finalized_text', '')
                                        if just_finalized:
                                            finalized_segment = None  # Already handled
                                        else:
                                            # FIX: Capture pending text BEFORE force_finalize (which clears current_out)
                                            # This handles the case where same_output finalization already cleared current_out
                                            pending_text = result.get('current_text', '').strip()

                                            # Force finalize any remaining text
                                            finalized_segment = live_transcriber.force_finalize()

                                            # FIX: If force_finalize returned nothing but we had pending text, create segment from it
                                            if finalized_segment is None and pending_text:
                                                finalized_segment = {
                                                    'text': pending_text,
                                                    'start': live_transcriber.timestamp_offset,
                                                    'end': live_transcriber.timestamp_offset + chunk_duration,
                                                    'completed': True
                                                }

                                        if finalized_segment or pending_remainder:
                                            segment_text = (finalized_segment or {}).get('text', '').strip()
                                            segment_start = (finalized_segment or {}).get('start', 0)
                                            segment_end = (finalized_segment or {}).get('end', 0)
                                            _phrase_words = (finalized_segment or {}).get('words') or []
                                            # Remove overlapping prefix from previous saved text
                                            if segment_text and saved_sentences:
                                                segment_text = remove_overlapping_prefix(segment_text, saved_sentences[-1])
                                            if segment_text and pending_remainder:
                                                segment_text = remove_overlapping_prefix(segment_text, pending_remainder)
                                            # Silence boundary: no more words are coming, so flush the
                                            # held fragment together with (or instead of) the new text
                                            if pending_remainder:
                                                segment_text = (pending_remainder + " " + segment_text).strip() if segment_text else pending_remainder
                                                if pending_remainder_meta:
                                                    segment_start = pending_remainder_meta[0]
                                                    if not segment_end:
                                                        segment_end = pending_remainder_meta[1]
                                                pending_remainder = ""
                                                pending_remainder_since = None
                                                pending_remainder_meta = None

                                            if segment_text:  # Check again after overlap removal
                                                sentences, remainder = split_into_sentences(segment_text)
                                                MIN_WORDS = min_words_threshold
                                                _phrase_speech_type = srv.finalized_audio_type(process_config, srv.transcription_state)
                                                srv.transcription_state['audio_type'] = _phrase_speech_type
                                                _phrase_audio_tag = srv.transcription_state.get("audio_tag")
                                                _phrase_music_prob = srv.transcription_state.get("music_prob")
                                                # Segment-level confidence from per-word probabilities
                                                _phrase_threshold = process_config.get("corrections", {}).get("confidence_threshold", 0.7)
                                                _phrase_probs = [w.get('probability') for w in _phrase_words if w.get('probability') is not None]
                                                _phrase_conf = (sum(_phrase_probs) / len(_phrase_probs)) if _phrase_probs else None
                                                _phrase_needs_review = 1 if (_phrase_conf is not None and _phrase_conf < _phrase_threshold) else 0
                                                # Source language (configured, or Whisper-detected when 'auto')
                                                _phrase_src = (live_language if (live_language and live_language != "auto") else (finalized_segment or {}).get('language')) or "und"
                                                # Per-word words_json attributed to each sentence by max
                                                # temporal overlap (same approach as the batch path).
                                                _phrase_stream = words_to_session_ms([finalized_segment] if finalized_segment else [])
                                                _phrase_word_groups = attribute_words_to_sentences(_phrase_stream, len(sentences))
                                                _phrase_words_source = model_type
                                                _phrase_inserted_ids = []
                                                _phrase_accepted_rows = []  # (row_id, text) of non-denied rows — whisper translation targets
                                                with srv._db_lock:
                                                    try:
                                                        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
                                                        ts_ms = int(now.timestamp() * 1000)
                                                        for _sidx, sentence in enumerate(sentences):
                                                            # CJK filter: applied here so we have both versions for shadow row
                                                            _cjk_deny = False
                                                            _cjk_shadow = None
                                                            if _cjk_filter_enabled:
                                                                _cjk_stripped = filter_hallucinated_text(sentence, live_language)
                                                                if not _cjk_stripped.strip():
                                                                    _cjk_deny = True
                                                                    print(f"[CJK→DENIED] '{sentence[:40]}'", flush=True)
                                                                elif _cjk_stripped != sentence:
                                                                    _cjk_shadow = sentence
                                                                    sentence = _cjk_stripped

                                                            _disp = decide_segment(sentence, cjk_deny=_cjk_deny, music_label=_phrase_speech_type, audio_tag=_phrase_audio_tag, transcribe_music=_transcribe_music_enabled, music_reason=_music_deny_reason)
                                                            if _disp.stripped:
                                                                print(f"[HALLUCINATION→STRIPPED] kept '{_disp.text[:40]}'", flush=True)
                                                            sentence = _disp.text
                                                            if _disp.denied and _disp.hallucination:
                                                                print(f"[HALLUCINATION→DENIED] '{sentence[:40]}'", flush=True)
                                                            elif _disp.music:
                                                                print(f"[MUSIC→DENIED] '{sentence[:40]}'", flush=True)
                                                            _denied = 1 if _disp.denied else 0
                                                            _denied_reason = _disp.reason

                                                            _verbatim = sentence
                                                            sentence = apply_profanity_filter(sentence)
                                                            word_count = len(sentence.split())
                                                            is_dup = is_fuzzy_duplicate(sentence, saved_sentences, fuzzy_threshold)
                                                            _phrase_words_json = words_json_or_none(_phrase_word_groups[_sidx] if _sidx < len(_phrase_word_groups) else None)
                                                            if _denied or (word_count >= MIN_WORDS and not is_dup):
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id, _denied, _denied_reason),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                if not _denied:
                                                                    _phrase_accepted_rows.append((_phrase_inserted_ids[-1], sentence))
                                                                    saved_sentences.append(sentence)
                                                                    print(f"[DB INSERT PHRASE] '{sentence[:50]}...'" if len(sentence) > 50 else f"[DB INSERT PHRASE] '{sentence}'", flush=True)
                                                                if _cjk_shadow:
                                                                    persistent_db_cursor.execute(
                                                                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                                                        (timestamp, _cjk_shadow, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _cjk_shadow, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                                                    )
                                                                    _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                    print(f"[CJK SHADOW→DENIED] '{_cjk_shadow[:40]}'", flush=True)
                                                            elif word_count < MIN_WORDS:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[SHORT→DENIED] '{sentence}' ({word_count} words)", flush=True)
                                                            elif is_dup:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[DUP→DENIED] '{sentence[:40]}'", flush=True)
                                                        # Also save substantial remainder from phrase_complete
                                                        if remainder:
                                                            _rem_cjk_deny = False
                                                            _rem_cjk_shadow = None
                                                            if _cjk_filter_enabled:
                                                                _rem_stripped = filter_hallucinated_text(remainder, live_language)
                                                                if not _rem_stripped.strip():
                                                                    _rem_cjk_deny = True
                                                                    print(f"[CJK REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                                elif _rem_stripped != remainder:
                                                                    _rem_cjk_shadow = remainder
                                                                    remainder = _rem_stripped
                                                            _rem_disp = decide_segment(remainder, cjk_deny=_rem_cjk_deny, music_label=_phrase_speech_type, audio_tag=_phrase_audio_tag, transcribe_music=_transcribe_music_enabled, music_reason=_music_deny_reason)
                                                            if _rem_disp.stripped:
                                                                print(f"[HALLUCINATION→STRIPPED] kept '{_rem_disp.text[:40]}'", flush=True)
                                                            remainder = _rem_disp.text
                                                            if _rem_disp.denied and _rem_disp.hallucination:
                                                                print(f"[HALLUCINATION REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                            elif _rem_disp.music:
                                                                print(f"[MUSIC REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                                            _rem_denied = 1 if _rem_disp.denied else 0
                                                            _rem_denied_reason = _rem_disp.reason
                                                            _verbatim_rem = remainder
                                                            remainder = apply_profanity_filter(remainder)
                                                            rem_word_count = len(remainder.split())
                                                            rem_is_dup = is_fuzzy_duplicate(remainder, saved_sentences, fuzzy_threshold)
                                                            if _rem_denied or (rem_word_count >= MIN_WORDS and not rem_is_dup):
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id, _rem_denied, _rem_denied_reason),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                if not _rem_denied:
                                                                    _phrase_accepted_rows.append((_phrase_inserted_ids[-1], remainder))
                                                                    saved_sentences.append(remainder)
                                                                if _rem_cjk_shadow:
                                                                    persistent_db_cursor.execute(
                                                                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                                                        (timestamp, _rem_cjk_shadow, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _rem_cjk_shadow, _phrase_words_source, srv.live_session_id),
                                                                    )
                                                                    _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                            elif rem_word_count < MIN_WORDS:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[SHORT REMAINDER→DENIED] '{remainder}' ({rem_word_count} words)", flush=True)
                                                            elif rem_is_dup:
                                                                persistent_db_cursor.execute(
                                                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id),
                                                                )
                                                                _phrase_inserted_ids.append(persistent_db_cursor.lastrowid)
                                                                print(f"[DUP REMAINDER→DENIED] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DUP REMAINDER→DENIED] '{remainder}'", flush=True)
                                                        if _phrase_inserted_ids:
                                                            persistent_db_cursor.executemany(
                                                                "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                                                [(str(_rid), _rid) for _rid in _phrase_inserted_ids],
                                                            )
                                                            # Link this segment's partial snapshots to the first
                                                            # final row so replay can pair partials with their final
                                                            if current_partial_row_ids:
                                                                persistent_db_cursor.executemany(
                                                                    "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                                                    [(str(_phrase_inserted_ids[0]), _pid) for _pid in current_partial_row_ids],
                                                                )
                                                        persistent_db_conn.commit()
                                                        # Start a fresh partial run for the next segment
                                                        current_partial_row_ids = []
                                                        current_partial_seq = 0
                                                        last_partial_text = ""
                                                        # Cache Whisper translation for accepted phrase rows only,
                                                        # distributing the whole-chunk pass-2 translation across
                                                        # them instead of duplicating it on every row.
                                                        if _whisper_translated_text and _phrase_accepted_rows:
                                                            _target_lang = process_config.get("live_translation", {}).get("target_language", "en")
                                                            _tcache = srv.get_translation_cache()
                                                            # Scope pass-2 text to the finalized span; fall back to full text
                                                            _wt_text = scope_whisper_translation(_pass2_timed, segment_end) or _whisper_translated_text
                                                            _parts = distribute_whisper_translation(
                                                                _wt_text, [t for _, t in _phrase_accepted_rows]
                                                            )
                                                            for (_row_id, _), _part in zip(_phrase_accepted_rows, _parts):
                                                                if not _part:
                                                                    continue
                                                                _tcache.set(_row_id, "", _part, _target_lang)
                                                                persistent_db_cursor.execute(
                                                                    "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                                                                    " translation_ts_ms = ?, mt_engine = ?, mt_model = ? WHERE id = ?",
                                                                    (_part, _target_lang, int(time.time() * 1000),
                                                                     MT_ENGINE_WHISPER, _whisper_mt_model, _row_id),
                                                                )
                                                            persistent_db_conn.commit()
                                                    except Exception as db_error:
                                                        print(f"[ERROR] phrase_complete DB save failed: {db_error}")

                                                # print(f"[PHRASE_COMPLETE] Finalized: '{segment_text[:40]}...'")

                                        # Clear live preview (single update: readers in the
                                        # Flask process never see a half-written generation)
                                        srv.transcription_state.update({
                                            "live_text": "",
                                            "live_start": 0,
                                            "live_end": 0,
                                        })
                                        # Phrase finalized -> the live hypothesis restarts.
                                        _hyp_buffer.reset()
                                        # Reset phrase_time so next silence doesn't immediately re-trigger
                                        phrase_time = None

                                    # Update live preview with current incomplete text only
                                    # (finalized segments are already shown separately from the database)
                                    # Prepend any held fragment so it stays visible until its sentence completes
                                    _raw_current = result.get('current_text', '')
                                    # LocalAgreement: reveal only the stabilized prefix of the current
                                    # segment so the live line stops rewriting itself. Held-back tail
                                    # words appear when the phrase finalizes (via the DB path). The word
                                    # confidences are truncated to match the shown prefix.
                                    _stabilize = process_config.get("audio", {}).get("stabilize_live_text", True)
                                    _stable_current = _hyp_buffer.stabilize(_raw_current) if _stabilize else _raw_current
                                    _stable_word_count = len(_stable_current.split())
                                    # The rolling buffer can hear saved words again; without this
                                    # they show a second time in front of the new ones.
                                    current_text = (remove_overlapping_prefix(_stable_current, saved_sentences[-1], log=False)
                                                    if saved_sentences else _stable_current)
                                    _repeated_words = _stable_word_count - len(current_text.split())
                                    if pending_remainder:
                                        current_text = (pending_remainder + " " + current_text).strip()
                                    if current_text:
                                        # Every decode that produced text tells the music override whether
                                        # it is finding speech or only credits (stt/music_gate.py).
                                        _credit_only = decide_segment(current_text, count=False)
                                        if srv._music_gate.record(_credit_only.denied and _credit_only.reason == "hallucination", time.time()):
                                            print(f"[MUSIC-GATE] only credits came back from music; not forcing decodes for "
                                                  f"{int(srv._music_gate.cooldown)}s (shut {srv._music_gate.trips}x this session)", flush=True)
                                        # Single update so text/timing/confidence stay consistent
                                        # for readers in the Flask process
                                        _live_update = {
                                            "live_text": current_text,
                                            "live_start": live_transcriber.timestamp_offset,
                                            "live_end": live_transcriber.timestamp_offset + chunk_duration,
                                        }
                                        if hasattr(live_transcriber, '_last_seg_confidence'):
                                            _conf_words = live_transcriber._last_seg_confidence.get('words', [])
                                            # Keep confidences aligned to the (possibly truncated) shown words
                                            _live_update["live_word_confidences"] = (
                                                _conf_words[_repeated_words:_stable_word_count] if _stabilize
                                                else _conf_words[_repeated_words:])
                                        srv.transcription_state.update(_live_update)

                                        # Throttled partial snapshot (is_final=0): the row's own
                                        # ts_ms is the arrival time — what makes replay faithful
                                        if record_partials and current_text != last_partial_text:
                                            _p_now_ms = int(time.time() * 1000)
                                            if _p_now_ms - last_partial_write_ms >= partials_min_interval_ms:
                                                try:
                                                    # Per-word timings are deliberately not stored on a
                                                    # partial: nothing reads words_json off an is_final=0
                                                    # row — not this server (every reference is an INSERT,
                                                    # there is no SELECT) and not the ChurchPresenter BLE
                                                    # replay, which reads id/ts_ms/text/translated_text/
                                                    # speech_type/segment_id/session_id/start_time/
                                                    # is_final/denied and nothing else. Each snapshot
                                                    # re-serialised the whole growing word list and the
                                                    # final row supersedes all of them: measured on a real
                                                    # 167-minute service that was 4.18 MB of a 9.1 MB
                                                    # database, 46% of the file, for data no reader has.
                                                    # Set database.partials_store_words to bring it back.
                                                    _p_words = (_live_update.get("live_word_confidences")
                                                                if partials_store_words else None)
                                                    # Whisper invents stock subtitle credits over silence
                                                    # ("Продолжение следует…", the DimaTorzok family). The
                                                    # live preview already hides them (_live_preview_suppressed)
                                                    # and finals deny them, but the partial row used to store
                                                    # them as clean text — so the artifacts survived in the
                                                    # session DB and in anything replaying it. Flag rather
                                                    # than drop, so the row still records what the ASR emitted.
                                                    _p_denied, _p_denied_reason = classify_partial_row(current_text)
                                                    with srv._db_lock:
                                                        persistent_db_cursor.execute(
                                                            "INSERT INTO transcriptions (timestamp, text, start_time, end_time, ts_ms, original_text, words_json, words_source, session_id, is_final, partial_seq, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                                                            (
                                                                datetime.now(srv.configured_timezone).strftime("%Y-%m-%d %H:%M:%S"),
                                                                current_text,
                                                                _live_update["live_start"],
                                                                _live_update["live_end"],
                                                                _p_now_ms,
                                                                current_text,
                                                                json.dumps(_p_words) if _p_words else None,
                                                                model_type,
                                                                srv.live_session_id,
                                                                current_partial_seq,
                                                                _p_denied,
                                                                _p_denied_reason,
                                                            ),
                                                        )
                                                        current_partial_row_ids.append(persistent_db_cursor.lastrowid)
                                                        persistent_db_conn.commit()
                                                    current_partial_seq += 1
                                                    last_partial_write_ms = _p_now_ms
                                                    last_partial_text = current_text
                                                except Exception as _p_err:
                                                    print(f"[PARTIAL] Snapshot write failed: {_p_err}", flush=True)
                                    elif _early_release.live_line_is_stale(
                                            current_text, bool(result.get('completed_segments')) or _repeated_words > 0):
                                        srv.transcription_state.update({"live_text": "", "live_start": 0, "live_end": 0})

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

                    # Flush any held sentence fragment so it isn't lost on stop
                    if pending_remainder:
                        try:
                            # CJK filter on flush remainder
                            _flush_cjk_deny = False
                            _flush_cjk_shadow = None
                            try:
                                _flush_cjk_enabled = srv.config.get("hallucination_filter", {}).get("cjk_filter_enabled", True)
                                _flush_ll = live_language
                            except NameError:
                                _flush_cjk_enabled = True
                                _flush_ll = None
                            if _flush_cjk_enabled:
                                _flush_stripped = filter_hallucinated_text(pending_remainder, _flush_ll)
                                if not _flush_stripped.strip():
                                    _flush_cjk_deny = True
                                    print(f"[CJK STOP-FLUSH→DENIED] '{pending_remainder[:40]}'", flush=True)
                                elif _flush_stripped != pending_remainder:
                                    _flush_cjk_shadow = pending_remainder
                                    pending_remainder = _flush_stripped
                            _flush_disp = decide_segment(pending_remainder, cjk_deny=_flush_cjk_deny)
                            if _flush_disp.stripped:
                                print(f"[HALLUCINATION→STRIPPED] kept '{_flush_disp.text[:40]}'", flush=True)
                            pending_remainder = _flush_disp.text
                            if _flush_disp.denied and _flush_disp.hallucination:
                                print(f"[HALLUCINATION STOP-FLUSH→DENIED] '{pending_remainder[:40]}'", flush=True)
                            _flush_denied = 1 if _flush_disp.denied else 0
                            _flush_denied_reason = _flush_disp.reason
                            _verbatim_flush = pending_remainder
                            _flush_text = apply_profanity_filter(pending_remainder)
                            _flush_word_count = len(_flush_text.split())
                            _flush_is_dup = is_fuzzy_duplicate(_flush_text, saved_sentences, fuzzy_threshold)
                            _flush_word_ok = _flush_word_count >= min_words_threshold and not _flush_is_dup
                            _flush_start, _flush_end, _flush_conf = pending_remainder_meta if pending_remainder_meta else (0, 0, None)
                            _flush_now = datetime.now(srv.configured_timezone)
                            _flush_ts_ms = int(_flush_now.timestamp() * 1000)
                            _flush_speech_type = srv.finalized_audio_type(process_config, srv.transcription_state)
                            _flush_audio_tag = srv.transcription_state.get("audio_tag")
                            _flush_music_prob = srv.transcription_state.get("music_prob")
                            _flush_threshold = process_config.get("corrections", {}).get("confidence_threshold", 0.7)
                            _flush_needs_review = 1 if (_flush_conf is not None and _flush_conf < _flush_threshold) else 0
                            try:
                                _flush_ll = live_language
                            except NameError:
                                _flush_ll = None
                            _flush_src = _flush_ll if (_flush_ll and _flush_ll != "auto") else "und"
                            try:
                                _flush_words_source = model_type
                            except NameError:
                                _flush_words_source = None
                            _flush_std_cfg = process_config.get("speech_type_detection", {})
                            if not _flush_denied and _flush_speech_type == "Music" and not _flush_std_cfg.get("transcribe_detected_music", False):
                                _flush_denied = 1
                                _flush_denied_reason = f"music:{_flush_std_cfg.get('music_prob_threshold', 0.5):g}"
                                print(f"[MUSIC STOP-FLUSH→DENIED] '{_flush_text[:40]}'", flush=True)
                            if not _flush_denied and not _flush_word_ok:
                                _flush_denied = 1
                                _flush_denied_reason = 'short' if _flush_word_count < min_words_threshold else 'dup'
                            with srv._db_lock:
                                # words_json NULL: carried fragment, no per-word data retained.
                                persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, speech_type, audio_tag, music_prob, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                    (_flush_now.strftime("%Y-%m-%d %H:%M:%S"), _flush_text, _flush_start, _flush_end, _flush_conf, _flush_speech_type, _flush_audio_tag, _flush_music_prob, _flush_needs_review, _flush_ts_ms, _flush_src, _verbatim_flush, _flush_words_source, srv.live_session_id, _flush_denied, _flush_denied_reason),
                                )
                                _flush_row_id = persistent_db_cursor.lastrowid
                                persistent_db_cursor.execute(
                                    "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                    (str(_flush_row_id), _flush_row_id),
                                )
                                # Link any remaining partial snapshots to the flushed row
                                if current_partial_row_ids:
                                    persistent_db_cursor.executemany(
                                        "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                        [(str(_flush_row_id), _pid) for _pid in current_partial_row_ids],
                                    )
                                    current_partial_row_ids = []
                                if _flush_cjk_shadow:
                                    persistent_db_cursor.execute(
                                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, speech_type, audio_tag, music_prob, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                        (_flush_now.strftime("%Y-%m-%d %H:%M:%S"), _flush_cjk_shadow, _flush_start, _flush_end, _flush_conf, _flush_speech_type, _flush_audio_tag, _flush_music_prob, _flush_needs_review, _flush_ts_ms, _flush_src, _flush_cjk_shadow, _flush_words_source, srv.live_session_id),
                                    )
                                    _shadow_id = persistent_db_cursor.lastrowid
                                    persistent_db_cursor.execute(
                                        "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                        (str(_shadow_id), _shadow_id),
                                    )
                                    print(f"[CJK SHADOW STOP-FLUSH→DENIED] '{_flush_cjk_shadow[:40]}'", flush=True)
                                persistent_db_conn.commit()
                            if not _flush_denied:
                                saved_sentences.append(_flush_text)
                                print(f"[DB INSERT STOP-FLUSH] '{_flush_text[:50]}'", flush=True)
                            else:
                                print(f"[STOP-FLUSH {_flush_denied_reason.upper()}→DENIED] '{_flush_text[:50]}'", flush=True)
                        except Exception as _flush_err:
                            print(f"[WARNING] Failed to flush pending fragment on stop: {_flush_err}")
                        pending_remainder = ""
                        pending_remainder_since = None
                        pending_remainder_meta = None

                    # Stop audio source FIRST to release audio device
                    if source:
                        try:
                            print("[CLEANUP] Stopping audio source...")
                            source.stop()
                            print("[CLEANUP] OK: Audio source stopped and ffmpeg terminated")
                        except Exception as e:
                            print(f"[CLEANUP] WARNING: Error stopping audio source: {e}")

                    srv._finalize_session_audio(session_audio_file, session_audio_written, source)

                    try:
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                            print("[OK] Temp file removed")
                    except Exception as e:
                        print(f"[WARNING] Error removing temp file: {e}")

                    # The models are released before the wait below, not after: they have
                    # nothing to do with the session database, and on a single machine the
                    # summariser's LLM wants exactly the memory they are holding.
                    try:
                        # Clear model references BEFORE cleanup to allow garbage collection
                        audio_model = None
                        processor = None
                        model_type = None
                        vad_model = None

                        # Clean up models
                        srv.ModelFactory.cleanup_models()
                    except Exception as e:
                        # Guarded so a failure here can never skip the database close below,
                        # which used to run first and was therefore guaranteed.
                        print(f"[CLEANUP] WARNING: Error cleaning up models: {e}")

                    # Only now close the database. The end-of-session summariser is still
                    # writing to this session in the web process, and closing checkpoints it:
                    # emptying the WAL underneath a live holder is what leaves that process
                    # unable to open the file again until it restarts.
                    srv._sermon_wait_for_finalise("[DB-CLEANUP]")

                    print("[DB-CLEANUP] Starting database cleanup...", flush=True)
                    srv._close_session_db(persistent_db_conn, persistent_db_cursor, db_path)

            main()

            # Ensure audio source is cleaned up after main() exits
            if source:
                try:
                    print("[CLEANUP] Ensuring audio source cleanup after main() exit...")
                    source.stop()
                    print("[CLEANUP] OK: Audio source cleanup complete")
                except Exception as e:
                    print(f"[CLEANUP] Error in post-main cleanup: {e}")
                finally:
                    source = None

            # Reset model references so next Start can reinitialize
            audio_model = None
            processor = None
            model_type = None
            vad_model = None

            # After main() returns, check if we're not running anymore and update status
            if not is_running:
                # Reset database initialization flag for next session
                srv.db_initialized = False

                # Use global db_name for SRT conversion (transcription_state["db_name"] was cleared earlier)
                session_db_name = srv.db_name

                with srv._transcription_state_lock:
                    srv.transcription_state["running"] = False
                    srv.transcription_state["status"] = "stopped"
                    srv.transcription_state["message"] = "Transcription stopped"
                    srv.transcription_state["error"] = None
                    # A stopped session has no microphone left to be quiet, and
                    # the flag would otherwise stay true until the next run's
                    # first loop iteration — long enough for the live page to
                    # keep warning about a mic nobody is using.
                    srv.transcription_state["audio_stalled"] = False
                    srv.transcription_state["audio_silent"] = False
                    # Drop file-playback markers so the live-settings trackbar
                    # doesn't linger after an end-of-file (or any) stop.
                    srv.transcription_state["is_file_playback"] = False
                    srv.transcription_state["playback_source"] = None
                    srv.transcription_state["playback_duration"] = None
                    # db_name already cleared in cleanup code above
                print("[INFO] Transcription stopped successfully")

                srv._export_and_retire_session(session_db_name)

                # File mover is THE VERY LAST operation after everything is fully stopped
                # Wait 10 seconds to ensure all file handles are released
                try:
                    # Reload config to get latest settings (supports hot-reload)
                    current_config = srv.load_config()
                    mover_config = current_config.get("file_manager", {}).get("file_mover", {})
                    if mover_config.get("move_on_transcription_stop", True):
                        print("[FILE MOVER] Waiting 10 seconds for all file handles to close...")
                        srv.set_file_mover_running("auto")
                        sleep(10)
                        # The session is about to be copied to the NAS and deleted here, so
                        # a summary still being written would be lost rather than merely
                        # late. Normally already done — the database close above waits on the
                        # same flag — but the wait is kept here too: this is the step where
                        # being early loses the summary rather than merely mistiming it.
                        srv._sermon_wait_for_finalise("[FILE MOVER]")
                        print("[FILE MOVER] Executing file move after final cleanup...")
                        result = execute_file_move_now(lambda cfg=current_config: cfg, srv.APP_DIR)
                        srv.set_file_mover_result("auto", result)
                        if result['success']:
                            print(f"[FILE MOVER] OK: Moved {result['moved']} files")
                            if result['failed'] > 0:
                                print(f"[FILE MOVER] ! {result['failed']} files failed")
                        else:
                            print(f"[FILE MOVER] FAIL: Error: {result.get('message', 'Unknown error')}")
                except Exception as e:
                    print(f"[FILE MOVER] Error executing file mover: {e}")

                # Final safety net: make the whole DB/backup folder readable by all
                # users — covering every file produced during stop cleanup (SRT/HTML
                # exports, the checkpointed DB, audio) and any pre-existing files.
                try:
                    srv.make_tree_world_readable(srv.BACKUP_DIR)
                    _custom_db_base = (srv.load_config().get("database", {}).get("path", "") or "").strip()
                    if _custom_db_base and os.path.abspath(_custom_db_base) != os.path.abspath(srv.BACKUP_DIR):
                        srv.make_tree_world_readable(_custom_db_base)
                    print("[PERMS] DB/backup folder made world-readable", flush=True)
                except Exception as _perm_err:
                    print(f"[PERMS] Failed to update DB folder permissions: {_perm_err}", flush=True)
    except KeyboardInterrupt:
        print("Thread 1 received KeyboardInterrupt")
        os._exit(0)
    except Exception as _fatal:
        # Every other way this process can die. Without this the exception went to
        # multiprocessing's bare except, which reports it to nobody: see
        # _report_worker_crash above.
        _report_worker_crash(_fatal)
