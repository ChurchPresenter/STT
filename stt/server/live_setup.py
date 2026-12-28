"""Getting a live session ready: settings, microphone, models and database.

The stages of run_live_session in live_worker.py. ``worker`` lasts as long as the process and
``run`` as long as the session. See stt/server/__init__.py for ``srv``.
"""
import argparse
import os
import sqlite3
import tempfile
import time
from datetime import datetime
from sys import platform
from typing import Any

from stt import (
    audio_file as _audio_file,
    digital_silence as _digital_silence,
    hq_audio as _hq_audio,
    speech_gate as _speech_gate,
    start_watch as _start_watch,
)
from stt.caption_latency import SpokenTimes, TimedQueue
from stt.coercion import coerce_int
from stt.hypothesis_buffer import LocalAgreementBuffer
from stt.mic_watch import MicWatch
from stt.session_meta import asr_row_label as _session_asr_row_label

srv: Any = None


def read_live_settings(worker, run):
    """Read the settings for one session and start its counters."""
    # Load fresh config for this process
    run.process_config = srv.load_config()
    # In whisper_translate modes the translation is a second decode by
    # the ASR model itself, so the model that produced a row's
    # translated_text is the one that produced its text.
    #
    # _asr_baseline_label is what session_meta recorded at session start
    # and never changes; _asr_session_label tracks the model actually in
    # use, so a hot reload can be spotted by comparing the two.
    run._asr_baseline_label = _session_asr_row_label(run.process_config)
    run._asr_session_label = run._asr_baseline_label
    run._whisper_mt_model = run._asr_baseline_label
    # Get defaults from config file
    # Note: model config is at model.whisper, not whisper
    whisper_config = run.process_config.get("model", {}).get("whisper", {})
    run.audio_config = run.process_config.get("audio", {})
    vad_config = run.process_config.get("vad", {})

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
        default=run.audio_config.get("energy_threshold", 3500),
        help=f"Energy level for mic to detect (default from config: {run.audio_config.get('energy_threshold', 3500)})",
        type=int,
    )
    parser.add_argument(
        "--record_timeout",
        default=run.audio_config.get("record_timeout", 3),
        help=f"How real time the recording is in seconds (default from config: {run.audio_config.get('record_timeout', 3)})",
        type=float,
    )
    parser.add_argument(
        "--phrase_timeout",
        default=run.audio_config.get("phrase_timeout", 2),
        help=f"Silence duration before new line (default from config: {run.audio_config.get('phrase_timeout', 2)}s)",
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
        default=run.audio_config.get("default_microphone", "default"),
        help=f"Default microphone for ffmpeg (default from config: {run.audio_config.get('default_microphone', 'default')}). "
        "Linux: 'default', 'plughw:0,0', etc. macOS: ':0', ':1', or device name. Run with 'list' to view available devices",
        type=str,
    )
    # Use empty args list to prevent inheriting CLI args from parent process
    run.args = parser.parse_args([])

    # The last time a recording was retreived from the queue.
    run.phrase_time = None

    # Initialize WhisperLive-style transcriber (replaces dual-buffer approach)
    same_output_threshold = run.audio_config.get("same_output_threshold", 7)
    run.live_transcriber = srv.WhisperLiveTranscriber(
        sample_rate=16000,
        same_output_threshold=same_output_threshold,
        early_release_passes=coerce_int(run.audio_config.get("early_release_passes"), 0, lo=0, hi=25),
    )
    print(f"[INIT] WhisperLiveTranscriber initialized (same_output_threshold={same_output_threshold})")

    # Preserved from old implementation
    run.saved_sentences = []        # Sentences already saved to DB (for fuzzy duplicate detection)
    run.fuzzy_threshold = run.audio_config.get("fuzzy_duplicate_threshold", 0.85)  # Similarity threshold for dedup
    run.min_words_threshold = run.audio_config.get("min_words", 0)  # Minimum word count to save segment

    # Pending-remainder buffer: hold incomplete sentence fragments across captures
    # so only complete sentences become DB rows (= translation units)
    pending_buffer_cfg = run.audio_config.get("pending_buffer", {})
    run.pending_buffer_enabled = pending_buffer_cfg.get("enabled", True)
    run.pending_max_words = pending_buffer_cfg.get("max_words", 30)
    run.pending_max_age = pending_buffer_cfg.get("max_age_seconds", 10)
    run.pending_remainder = ""       # Incomplete sentence fragment held back from DB
    run.pending_remainder_since = None  # When the current fragment was first buffered
    run.pending_remainder_meta = None   # (start_time, end_time, confidence) of fragment

    # LocalAgreement stabilizer for the live in-progress line: only
    # reveals a word once two consecutive hypotheses agree, so the
    # displayed caption stops rewriting itself (jitter). Display-only;
    # reset whenever the underlying segment finalizes.
    run._hyp_buffer = LocalAgreementBuffer()

    # Partial-snapshot recording: persist throttled is_final=0 rows of the
    # live in-progress text so offline replay can reproduce the timing a
    # live consumer experienced (final rows alone can't).
    _partials_db_cfg = run.process_config.get("database", {})
    run.record_partials = _partials_db_cfg.get("record_partials", True)
    run.partials_min_interval_ms = _partials_db_cfg.get("partials_min_interval_ms", 1000)
    run.partials_store_words = _partials_db_cfg.get("partials_store_words", False)
    run.last_partial_write_ms = 0
    run.last_partial_text = ""        # Last snapshot text (skip unchanged)
    run.current_partial_seq = 0       # Increments per snapshot, resets per segment
    run.current_partial_row_ids = []  # Partial rows awaiting segment_id linkage

    # Full session audio file path (append mode)
    worker.session_audio_file = None
    worker.session_audio_written = False
    # Thread safe Queue for passing data from the threaded recording callback.
    run.data_queue = TimedQueue()
    run.spoken_times = SpokenTimes()
    # We use SpeechRecognizer to record our audio because it has a nice feauture where it can detect when speech ends.
    worker.recorder = srv.sr.Recognizer()

    # Use energy threshold from config
    worker.recorder.energy_threshold = run.args.energy_threshold
    print(f"[AUDIO] Energy threshold: {run.args.energy_threshold}")

    # Definitely do this, dynamic energy compensation lowers the energy threshold dramtically to a point where the SpeechRecognizer never stops recording.
    worker.recorder.dynamic_energy_threshold = False

    # Initialize ffmpeg audio backend with multi-level fallback
    worker.source = None


def open_live_audio(worker, run):
    """Open the chosen microphone or test file. Returns False when the session must not go on."""
    from stt.audio_capture import create_compatible_audio_source, list_audio_devices

    # A configured file path wins: when default_microphone points at an
    # existing file (a "Test Audio File" selection), drive the pipeline from
    # that file only. No mic fallback, so a bad/missing file errors visibly
    # instead of silently reverting to hardware capture.
    if run.args.default_microphone and os.path.isfile(run.args.default_microphone):
        print(f"[AUDIO] File playback mode: {run.args.default_microphone}")
        audio_devices_to_try = [run.args.default_microphone]
    else:
        # Resolve saved stable device name (e.g. "UR22mkII") against the CURRENT
        # ALSA enumeration first, since plughw:N,0 indices are not stable across
        # reboots (USB vs onboard/GPU HDA cards can enumerate in either order).
        resolved_device = None
        run.known_devices = []
        saved_mic_name = run.audio_config.get("default_microphone_name", "")
        if saved_mic_name:
            try:
                from stt.audio_capture import FFmpegAudioCapture
                markers = run.audio_config.get("deprioritize_device_markers", [])
                current_devices = list_audio_devices(deprioritize_markers=markers)
                run.known_devices = current_devices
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
            run.args.default_microphone,  # Configured device (e.g., plughw:1,0)
            "default",                 # System default
            "plughw:0,0"              # First hardware device
        ]

    last_error = None
    for device in audio_devices_to_try:
        # Skip invalid entries
        if not device or device == "list":
            continue

        try:
            srv._worker_stage(f"2/5 opening audio device {device}")
            print(f"[INIT] Step 2/5: Trying audio device: {device}")
            # Get backup settings from config for MPEG-TS backup
            backup_cfg = run.process_config.get("audio_backup", {})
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
                run.process_config.get("audio", {}).get("listen_stream"), True, str(device), 1)
            worker.source = create_compatible_audio_source(
                device_name=device,
                sample_rate=16000,
                backup_dir=ts_backup_dir,
                filename_format=ts_filename_format,
                filename_prefix=ts_filename_prefix,
                ts_enabled=ts_enabled,
                hq_format=(hq_target.sample_rate, hq_target.channels) if hq_target else None,
                on_hq_chunk=srv._queue_hq_chunk,
                chunk_duration=srv.live_chunk_seconds(run.process_config),
            )
            # Start the ffmpeg capture (it will populate the data_queue)
            worker.source.start()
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
            if not os.path.isfile(device):
                known = next((d for d in run.known_devices if d.get("name") == device), None)
                run.mic_watch = MicWatch(worker.source, known, list_audio_devices)
            break  # Success! Exit the loop
        except Exception as e:
            print(f"[WARN] Audio device '{device}' failed: {e}")
            last_error = e
            # Clean up failed source
            if worker.source:
                try:
                    worker.source.stop()
                except Exception:
                    pass
            worker.source = None
            # Continue to next device

    # If all devices failed, check if ANY audio devices exist
    if not worker.source:
        error_msg = None
        try:
            import subprocess
            print("[CHECK] Checking for available audio devices...")
            if platform.startswith('win'):
                # Windows: use PowerShell to check for audio devices
                # PowerShell writes a pipe in the OEM codepage, and the
                # worker runs in UTF-8 mode, so a localized device name
                # ("Микрофон") killed the reader thread (STT-2C).
                run.result = subprocess.run(
                    ["powershell", "-Command", "Get-WmiObject Win32_SoundDevice | Select-Object Name"],
                    capture_output=True,
                    text=True,
                    encoding="oem",
                    errors="replace",
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if not run.result.stdout.strip() or "name" not in run.result.stdout.lower():
                    error_msg = "No audio devices found on system. Please connect a microphone."
                else:
                    error_msg = f"All audio devices failed to initialize. Last error: {last_error}"
            else:
                run.result = subprocess.run(
                    ["arecord", "-l"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if "no soundcards found" in run.result.stderr.lower() or "no soundcards found" in run.result.stdout.lower():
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
            worker.end_reason = error_msg  # or closing the session would clear it
            srv.transcription_state["message"] = "Audio initialization failed"
        # Clear the worker-local run flag too, so the outer loop
        # parks in its idle branch instead of re-entering main()
        # in a hot loop (audio_model is still None here).
        worker.is_running = False
        return False


    # Check if stop was requested during audio initialization
    if not worker.is_running:
        print(
            "[INFO] Stop requested during audio initialization, cleaning up..."
        )
        if worker.source:
            try:
                if hasattr(worker.source, "__del__"):
                    worker.source.__del__()
                del worker.source
            except Exception:
                pass
        return False  # Exit main() function early
    return True


def load_live_models(worker, run):
    """Load the speech and voice-detection models. Returns False when the session must not go on."""
    # Load / Download model using ModelFactory
    model_config = run.process_config.get("model", {})
    use_gpu = run.process_config.get("performance", {}).get("use_gpu", True)

    # For backward compatibility with old CLI args
    if model_config.get("type") == "whisper":
        # Update whisper config with CLI args if provided
        model_config["whisper"]["model"] = run.args.model

    # The longest step by far, and the one that hangs: a model
    # directory missing tokenizer.json used to send the loader
    # into an untimed HTTP fetch, and STARTING never resolved.
    srv._worker_stage(f"3/5 loading the {model_config.get('backend', model_config.get('type', 'whisper'))} model")
    print(
        f"[INIT] Step 3/5: Loading model ({model_config.get('type', 'whisper')}, backend={model_config.get('backend', 'whisper')})..."
    )

    try:
        _model_load_t0 = time.perf_counter()
        _engine = srv.start_live_engine(worker, run)
        if _engine is None and worker.is_running:
            worker.audio_model, worker.processor, worker.model_type = srv.ModelFactory.load_model(
                model_config, use_gpu
            )
        _model_load_ms = round((time.perf_counter() - _model_load_t0) * 1000, 1)
        print(f"[OK] Model loaded successfully: {model_config.get('type', 'whisper')}")

        # Best-effort: which device did the ASR model actually land on?
        _model_device = None
        try:
            _m = getattr(worker.audio_model, "model", worker.audio_model)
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

        if _engine is not None:
            loaded_model_name, _model_device = _engine.label, "cuda"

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
            worker.end_reason = error_msg  # or closing the session would clear it
            srv.transcription_state["message"] = "Model loading failed"

        # Cleanup audio source if it was initialized. This is the path
        # a fresh install takes with audio.autostart on and no model
        # downloaded — capture starts, the load fails, and anything
        # left holding the microphone would keep writing its capture
        # file for the rest of the machine's uptime.
        if worker.source:
            _proc = getattr(worker.source, "process", None)
            _pid = getattr(_proc, "pid", None) if _proc else None
            try:
                worker.source.stop()
            except Exception:
                pass
            try:
                srv._kill_stray_ffmpeg(worker.source, _pid)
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
        worker.is_running = False
        return False

    # Check if stop was requested during model loading
    if not worker.is_running:
        print(
            "[INFO] Stop requested during model loading, cleaning up..."
        )
        # Clear references BEFORE cleanup to allow garbage collection
        worker.audio_model = None
        worker.processor = None
        worker.model_type = None
        srv.ModelFactory.cleanup_models()
        return False  # Exit main() function early

    # Load Silero VAD model (if enabled)
    worker.vad_model = None
    run.vad_threshold = run.args.vad_threshold
    if run.args.use_vad:
        print("Loading VAD model...")
        try:
            from silero_vad import load_silero_vad
            from torch import no_grad
            worker.vad_model = _speech_gate.without_history(load_silero_vad(), no_grad)
            print(f"VAD enabled (silero-vad) with threshold: {run.vad_threshold}")
        except ImportError:
            print("[VAD] silero-vad package not installed. Install with: pip install silero-vad")
            print("[VAD] Continuing without VAD (using energy-based detection only)")
            worker.vad_model = None
        except Exception as e:
            print(f"[VAD] Error loading silero-vad: {e}")
            print("[VAD] Continuing without VAD (using energy-based detection only)")
            worker.vad_model = None
    else:
        print("VAD disabled - using energy-based detection only")

    # Check if stop was requested during VAD loading
    if not worker.is_running:
        print(
            "[INFO] Stop requested during VAD loading, cleaning up..."
        )
        # Clear references BEFORE cleanup to allow garbage collection
        if worker.vad_model:
            del worker.vad_model
        worker.audio_model = None
        worker.processor = None
        worker.model_type = None
        worker.vad_model = None
        srv.ModelFactory.cleanup_models()
        return False  # Exit main() function early
    return True


def open_live_session(worker, run):
    """Open the session's database and recording. Returns False when the session must not go on."""
    run.record_timeout = run.args.record_timeout
    run.phrase_timeout = run.args.phrase_timeout

    # Initialize database (lazy loading - only when transcription starts)
    srv._worker_stage("4/5 opening the session database")
    print("[INIT] Step 4/5: Initializing database...")

    try:
        # process_config was just reloaded from disk for this
        # session; the worker's module-level config is older.
        run.db_path, worker.persistent_db_conn, run.persistent_db_cursor = \
            srv._open_session_db(run.process_config)

        print(f"[OK] Database initialized: {run.db_path}")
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
            worker.end_reason = error_msg  # or closing the session would clear it
            srv.transcription_state["message"] = "Database initialization failed"

        # Cleanup resources
        if worker.source:
            try:
                worker.source.stop()
            except Exception:
                pass
        # Clear references BEFORE cleanup to allow garbage collection
        worker.audio_model = None
        worker.processor = None
        worker.model_type = None
        worker.vad_model = None
        try:
            srv.ModelFactory.cleanup_models()
        except Exception:
            pass
        # Park the worker (audio_model is None → outer loop would
        # otherwise re-enter main() in a hot loop).
        worker.is_running = False
        return False

    # Initialize full session audio file (if .wav backup is enabled)
    worker.session_audio_file = srv._new_session_audio_path(run.process_config)
    # Exact-zero input: what a mic macOS refuses to share delivers
    # (devices still list and open, every sample is 0).
    run.digital_silence = _digital_silence.DigitalSilence()
    srv.transcription_state["audio_silent"] = False
    srv.transcription_state["audio_lost"] = False
    return True


def make_live_helpers(worker, run):
    """The speech check and the audio backup, which use this session's models and settings."""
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
            energy_threshold = run.process_config.get("audio", {}).get("energy_threshold", 3500)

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
        if worker.vad_model is not None:
            try:
                # Convert raw audio bytes to numpy array
                audio_np = srv.np.frombuffer(audio_bytes, dtype=srv.np.int16).astype(srv.np.float32) / 32768.0

                # Silero-VAD requires fixed chunk sizes: 512 samples for 16kHz, 256 for 8kHz
                chunk_size = 512 if sample_rate == 16000 else 256

                # Process audio in correctly-sized chunks
                for i in range(0, len(audio_np) - chunk_size + 1, chunk_size):
                    chunk = audio_np[i:i + chunk_size]
                    audio_tensor = srv.torch.from_numpy(chunk)
                    prob = worker.vad_model(audio_tensor, sample_rate).item()
                    if prob >= run.vad_threshold:
                        return True

                # No chunk exceeded the VAD threshold
                return False
            except Exception as e:
                # If VAD fails, default to processing the audio (passed energy check)
                print(f"[WARNING] VAD check failed: {e}, defaulting to process audio")
                return True

        # VAD is disabled, audio passed energy check, so process it
        return True
    run.has_speech = has_speech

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


def go_live(worker, run):
    """Tell everyone the session is running. Returns False when it was stopped meanwhile."""
    # Scratch path for per-chunk audio. Use mkstemp + close so we
    # don't leak the open file descriptor that NamedTemporaryFile
    # would keep alive.
    _temp_fd, run.temp_file = tempfile.mkstemp(suffix=".wav")
    os.close(_temp_fd)

    # ffmpeg backend doesn't need ambient noise adjustment
    print(
        "[AUDIO] Skipping ambient noise adjustment (ffmpeg handles this)"
    )

    # Check if stop was requested during audio setup
    if not worker.is_running:
        print(
            "[INFO] Stop requested during audio setup, cleaning up..."
        )
        if worker.persistent_db_conn:
            try:
                worker.persistent_db_conn.close()
            except (sqlite3.Error, OSError):
                pass
        if os.path.exists(run.temp_file):
            os.unlink(run.temp_file)
        # Clear references BEFORE cleanup to allow garbage collection
        if worker.vad_model:
            try:
                del worker.vad_model
            except (NameError, AttributeError):
                pass
        worker.audio_model = None
        worker.processor = None
        worker.model_type = None
        worker.vad_model = None
        srv.ModelFactory.cleanup_models()
        if worker.source:
            try:
                if hasattr(worker.source, "__del__"):
                    worker.source.__del__()
                del worker.source
            except Exception:
                pass
        return False  # Exit main() function early

    run.audio_callback_count = [
        0
    ]  # Use list to allow modification in nested function

    def record_callback(_, audio: srv.sr.AudioData) -> None:
        """
                        Threaded callback function to recieve audio data when recordings finish.
                        audio: An AudioData containing the recorded bytes.
                        """
        # Grab the raw bytes and push it into the thread safe queue.
        data = audio.get_raw_data()
        run.data_queue.put(data)
        run.audio_callback_count[0] += 1
        if (
            run.audio_callback_count[0] <= 5
            or run.audio_callback_count[0] % 100 == 0
        ):
            print(
                f"[AUDIO_CALLBACK] Called {run.audio_callback_count[0]} times, queue_size={run.data_queue.qsize()}, data_size={len(data)}"
            )

        # Calculate and update energy level for every callback
        try:
            import audioop

            # Calculate RMS energy (raw value, not normalized)
            energy = audioop.rms(data, worker.source.SAMPLE_WIDTH)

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
    run.data_queue = worker.source.data_queue
    print(f"[AUDIO] OK: ffmpeg backend already capturing audio to queue (queue id={id(run.data_queue)})", flush=True)

    # Cue the user that we're ready to go.
    print("Model loaded.\n")

    # Update transcription state to running - ALL initialization complete
    srv._worker_stage("5/5 starting the transcription loop")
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
    run._perf_state = None       # EMA dict from stt.metrics.update_perf_ema
    run._perf_first_ts = None    # epoch of the first transcribed chunk (throughput window)
    run._perf_last_push = 0.0    # last time we wrote perf fields to shared state
    run._eof_stop_deadline = None  # set when a played file hits EOF; grace to finalize the tail
    return True
