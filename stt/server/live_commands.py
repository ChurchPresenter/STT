"""What an operator can change while a live session runs.

The stages of run_live_session in live_worker.py. ``worker`` lasts as long as the process and
``run`` as long as the session. See stt/server/__init__.py for ``srv``.
"""
import time
from datetime import datetime
from typing import Any

from stt import display_clear as _display_clear
from stt.coercion import coerce_int
from stt.hypothesis_buffer import LocalAgreementBuffer
from stt.session_meta import (
    asr_row_label as _session_asr_row_label,
    row_label_if_changed as _session_row_label_if_changed,
)

srv: Any = None


def handle_live_commands(worker, run):
    """Stop, split the session or clear the screens, when asked to."""
    # Check for stop commands and calibration commands with non-blocking operations
    try:
        while not srv.control_queue.empty():
            command = srv.control_queue.get_nowait()
            if command["command"] == "stop":
                print("[LOOP] Stop command received, exiting main loop")
                worker.is_running = False
                break
            elif command["command"] == "reset_session":
                # Roll to a fresh session database without
                # disturbing the loaded models. Only reachable
                # from here: the connection, db path, recording
                # and partial-row trackers are locals of this
                # function, so the outer control loop — which
                # only runs between sessions — cannot touch them.
                try:
                    outgoing_db = run.db_path
                    print(f"[RESET-SESSION] Retiring {outgoing_db}", flush=True)

                    # Finish the outgoing session exactly as a stop
                    # would, minus the file mover: delivering a
                    # service in halves is worse than delivering
                    # it once at the real stop.
                    srv._finalize_session_audio(
                        worker.session_audio_file, worker.session_audio_written, worker.source)
                    # Same rule as the stop: the summariser may still
                    # hold the outgoing session open, and closing it
                    # checkpoints. Normally clear, and bounded either
                    # way.
                    srv._sermon_wait_for_finalise("[RESET-SESSION]")
                    srv._close_session_db(
                        worker.persistent_db_conn, run.persistent_db_cursor, outgoing_db)
                    srv._export_and_retire_session(outgoing_db)

                    run.db_path, worker.persistent_db_conn, run.persistent_db_cursor = \
                        srv._open_session_db(run.process_config)
                    worker.session_audio_file = srv._new_session_audio_path(run.process_config)
                    worker.session_audio_written = False

                    # Everything below is keyed by row id, and ids
                    # restart low in the new database — carrying any
                    # of it over would address unrelated rows.
                    run.current_partial_row_ids = []
                    run.current_partial_seq = 0
                    run.last_partial_text = ""
                    run.last_partial_write_ms = 0
                    run._hyp_buffer = LocalAgreementBuffer()
                    run.pending_remainder = ""
                    run.pending_remainder_since = None
                    run.pending_remainder_meta = None
                    run._perf_state = None
                    run._perf_first_ts = None
                    run._perf_last_push = 0.0

                    print(f"[RESET-SESSION] New session: {run.db_path}", flush=True)
                except Exception as reset_error:
                    # Better to stop than to keep transcribing into
                    # a connection that was closed underneath us.
                    print(f"[RESET-SESSION] Failed: {reset_error}", flush=True)
                    import traceback
                    traceback.print_exc()
                    with srv._transcription_state_lock:
                        srv.transcription_state["status"] = "error"
                        srv.transcription_state["error"] = f"Session reset failed: {reset_error}"
                    worker.is_running = False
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
                            worker.persistent_db_conn,
                            _clear_now.strftime("%Y-%m-%d %H:%M:%S"),
                            int(_clear_now.timestamp() * 1000),
                            run.live_transcriber.audio_end_time(),
                        )
                    # Take the half-finished line off the screens now rather than
                    # when it finalises (it is hidden then too).
                    run._hyp_buffer.reset()
                    with srv._transcription_state_lock:
                        srv.transcription_state["live_text"] = ""
                        srv.transcription_state["display_clear"] = {
                            "id": _marker.id,
                            "after_row_id": _marker.after_row_id,
                            "audio_cutoff": _marker.audio_cutoff,
                            "db_name": run.db_path,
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
    except Exception as e:
        print(f"[WARNING] Error checking control queue: {e}")


def apply_live_settings(worker, run):
    """Take over settings changed while the session runs."""
    # Check for config updates (hot-reload) with non-blocking operations
    try:
        while not srv.config_queue.empty():
            config_update = srv.config_queue.get_nowait()
            if config_update["type"] == "config_update":
                new_config = config_update["config"]

                # Update process_config to use new values throughout
                run.process_config.update(new_config)
                srv.keep_model_choice(worker, run)

                # Update hot-reloadable settings
                if "audio" in new_config:
                    worker.recorder.energy_threshold = new_config[
                        "audio"
                    ].get(
                        "energy_threshold",
                        worker.recorder.energy_threshold,
                    )
                    run.record_timeout = new_config["audio"].get(
                        "record_timeout", run.record_timeout
                    )
                    run.phrase_timeout = new_config["audio"].get(
                        "phrase_timeout", run.phrase_timeout
                    )
                    run.live_transcriber.early_release_passes = coerce_int(
                        new_config["audio"].get("early_release_passes"),
                        run.live_transcriber.early_release_passes, lo=0, hi=25)
                    if "pending_buffer" in new_config["audio"]:
                        _pb_cfg = new_config["audio"]["pending_buffer"]
                        run.pending_buffer_enabled = _pb_cfg.get("enabled", run.pending_buffer_enabled)
                        run.pending_max_words = _pb_cfg.get("max_words", run.pending_max_words)
                        run.pending_max_age = _pb_cfg.get("max_age_seconds", run.pending_max_age)

                if "vad" in new_config:
                    run.vad_threshold = new_config["vad"].get(
                        "threshold", run.vad_threshold
                    )

                # A hot reload can change the transcribing model
                # itself. Rows are NULL while it matches what the
                # session recorded at start, so from here on they
                # must carry the new one — otherwise every row
                # after the change silently claims the old model.
                _asr_now = _session_asr_row_label(run.process_config)
                if _asr_now != run._asr_session_label:
                    print(f"[DB] ASR model changed mid-session: "
                          f"{run._asr_session_label!r} -> {_asr_now!r}; "
                          f"stamping it on new rows")
                    run._asr_session_label = _asr_now
                    run._whisper_mt_model = _asr_now
                    try:
                        srv._set_asr_row_stamp(
                            worker.persistent_db_conn,
                            _session_row_label_if_changed(
                                _asr_now, run._asr_baseline_label))
                    except Exception as _stamp_err:
                        print(f"[DB] WARNING: could not update the "
                              f"ASR row stamp ({_stamp_err})")

                print(
                    f"[OK] Config hot-reloaded: energy={worker.recorder.energy_threshold}, vad_threshold={run.vad_threshold}, process_config updated"
                )
    except Exception as e:
        print(f"[WARNING] Error processing config update: {e}")
