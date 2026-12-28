"""Ending a live session without losing anything.

The stages of run_live_session in live_worker.py. ``worker`` lasts as long as the process and
``run`` as long as the session. See stt/server/__init__.py for ``srv``.
"""
import os
from datetime import datetime
from time import sleep
from typing import Any

from stt.file_mover import execute_file_move_now
from stt.text_utils import filter_hallucinated_text, is_fuzzy_duplicate

srv: Any = None


def store_held_back_text(worker, run):
    """Save a sentence that was still held back when the session stopped."""
    # Flush any held sentence fragment so it isn't lost on stop
    if run.pending_remainder:
        try:
            # CJK filter on flush remainder
            _flush_cjk_deny = False
            _flush_cjk_shadow = None
            try:
                _flush_cjk_enabled = srv.config.get("hallucination_filter", {}).get("cjk_filter_enabled", True)
                _flush_ll = run.live_language
            except NameError:
                _flush_cjk_enabled = True
                _flush_ll = None
            if _flush_cjk_enabled:
                _flush_stripped = filter_hallucinated_text(run.pending_remainder, _flush_ll)
                if not _flush_stripped.strip():
                    _flush_cjk_deny = True
                    print(f"[CJK STOP-FLUSH→DENIED] '{run.pending_remainder[:40]}'", flush=True)
                elif _flush_stripped != run.pending_remainder:
                    _flush_cjk_shadow = run.pending_remainder
                    run.pending_remainder = _flush_stripped
            _flush_disp = srv.decide_segment(run.pending_remainder, cjk_deny=_flush_cjk_deny)
            if _flush_disp.stripped:
                print(f"[HALLUCINATION→STRIPPED] kept '{_flush_disp.text[:40]}'", flush=True)
            run.pending_remainder = _flush_disp.text
            if _flush_disp.denied and _flush_disp.hallucination:
                print(f"[HALLUCINATION STOP-FLUSH→DENIED] '{run.pending_remainder[:40]}'", flush=True)
            _flush_denied = 1 if _flush_disp.denied else 0
            _flush_denied_reason = _flush_disp.reason
            _verbatim_flush = run.pending_remainder
            _flush_text = srv.apply_profanity_filter(run.pending_remainder)
            _flush_word_count = len(_flush_text.split())
            _flush_is_dup = is_fuzzy_duplicate(_flush_text, run.saved_sentences, run.fuzzy_threshold)
            _flush_word_ok = _flush_word_count >= run.min_words_threshold and not _flush_is_dup
            _flush_start, _flush_end, _flush_conf = run.pending_remainder_meta if run.pending_remainder_meta else (0, 0, None)
            _flush_now = datetime.now(srv.configured_timezone)
            _flush_ts_ms = int(_flush_now.timestamp() * 1000)
            _flush_speech_type = srv.finalized_audio_type(run.process_config, srv.transcription_state)
            _flush_audio_tag = srv.transcription_state.get("audio_tag")
            _flush_music_prob = srv.transcription_state.get("music_prob")
            _flush_threshold = run.process_config.get("corrections", {}).get("confidence_threshold", 0.7)
            _flush_needs_review = 1 if (_flush_conf is not None and _flush_conf < _flush_threshold) else 0
            try:
                _flush_ll = run.live_language
            except NameError:
                _flush_ll = None
            _flush_src = _flush_ll if (_flush_ll and _flush_ll != "auto") else "und"
            try:
                _flush_words_source = worker.model_type
            except NameError:
                _flush_words_source = None
            _flush_std_cfg = run.process_config.get("speech_type_detection", {})
            if not _flush_denied and _flush_speech_type == "Music" and not _flush_std_cfg.get("transcribe_detected_music", False):
                _flush_denied = 1
                _flush_denied_reason = f"music:{_flush_std_cfg.get('music_prob_threshold', 0.5):g}"
                print(f"[MUSIC STOP-FLUSH→DENIED] '{_flush_text[:40]}'", flush=True)
            if not _flush_denied and not _flush_word_ok:
                _flush_denied = 1
                _flush_denied_reason = 'short' if _flush_word_count < run.min_words_threshold else 'dup'
            with srv._db_lock:
                # words_json NULL: carried fragment, no per-word data retained.
                run.persistent_db_cursor.execute(
                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, speech_type, audio_tag, music_prob, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                    (_flush_now.strftime("%Y-%m-%d %H:%M:%S"), _flush_text, _flush_start, _flush_end, _flush_conf, _flush_speech_type, _flush_audio_tag, _flush_music_prob, _flush_needs_review, _flush_ts_ms, _flush_src, _verbatim_flush, _flush_words_source, srv.live_session_id, _flush_denied, _flush_denied_reason),
                )
                _flush_row_id = run.persistent_db_cursor.lastrowid
                run.persistent_db_cursor.execute(
                    "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                    (str(_flush_row_id), _flush_row_id),
                )
                # Link any remaining partial snapshots to the flushed row
                if run.current_partial_row_ids:
                    run.persistent_db_cursor.executemany(
                        "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                        [(str(_flush_row_id), _pid) for _pid in run.current_partial_row_ids],
                    )
                    run.current_partial_row_ids = []
                if _flush_cjk_shadow:
                    run.persistent_db_cursor.execute(
                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, speech_type, audio_tag, music_prob, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                        (_flush_now.strftime("%Y-%m-%d %H:%M:%S"), _flush_cjk_shadow, _flush_start, _flush_end, _flush_conf, _flush_speech_type, _flush_audio_tag, _flush_music_prob, _flush_needs_review, _flush_ts_ms, _flush_src, _flush_cjk_shadow, _flush_words_source, srv.live_session_id),
                    )
                    _shadow_id = run.persistent_db_cursor.lastrowid
                    run.persistent_db_cursor.execute(
                        "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                        (str(_shadow_id), _shadow_id),
                    )
                    print(f"[CJK SHADOW STOP-FLUSH→DENIED] '{_flush_cjk_shadow[:40]}'", flush=True)
                worker.persistent_db_conn.commit()
            if not _flush_denied:
                run.saved_sentences.append(_flush_text)
                print(f"[DB INSERT STOP-FLUSH] '{_flush_text[:50]}'", flush=True)
            else:
                print(f"[STOP-FLUSH {_flush_denied_reason.upper()}→DENIED] '{_flush_text[:50]}'", flush=True)
        except Exception as _flush_err:
            print(f"[WARNING] Failed to flush pending fragment on stop: {_flush_err}")
        run.pending_remainder = ""
        run.pending_remainder_since = None
        run.pending_remainder_meta = None


def close_live_session(worker, run):
    """Close the audio, the recording and the database."""
    # Stop audio source FIRST to release audio device
    if worker.source:
        try:
            print("[CLEANUP] Stopping audio source...")
            worker.source.stop()
            print("[CLEANUP] OK: Audio source stopped and ffmpeg terminated")
        except Exception as e:
            print(f"[CLEANUP] WARNING: Error stopping audio source: {e}")

    srv._finalize_session_audio(worker.session_audio_file, worker.session_audio_written, worker.source)

    try:
        if os.path.exists(run.temp_file):
            os.remove(run.temp_file)
            print("[OK] Temp file removed")
    except Exception as e:
        print(f"[WARNING] Error removing temp file: {e}")

    # The models are released before the wait below, not after: they have
    # nothing to do with the session database, and on a single machine the
    # summariser's LLM wants exactly the memory they are holding.
    try:
        # Clear model references BEFORE cleanup to allow garbage collection
        worker.audio_model = None
        worker.processor = None
        worker.model_type = None
        worker.vad_model = None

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
    srv._close_session_db(worker.persistent_db_conn, run.persistent_db_cursor, run.db_path)


def finish_live_session(worker):
    """After a session: reset the state, export it and move the files."""
    # Ensure audio source is cleaned up after main() exits
    if worker.source:
        try:
            print("[CLEANUP] Ensuring audio source cleanup after main() exit...")
            worker.source.stop()
            print("[CLEANUP] OK: Audio source cleanup complete")
        except Exception as e:
            print(f"[CLEANUP] Error in post-main cleanup: {e}")
        finally:
            worker.source = None

    # Reset model references so next Start can reinitialize
    worker.audio_model = None
    worker.processor = None
    worker.model_type = None
    worker.vad_model = None

    # After main() returns, check if we're not running anymore and update status
    if not worker.is_running:
        # Reset database initialization flag for next session
        srv.db_initialized = False

        # Use global db_name for SRT conversion (transcription_state["db_name"] was cleared earlier)
        session_db_name = srv.db_name

        with srv._transcription_state_lock:
            srv.transcription_state["running"] = False
            srv.transcription_state["status"] = "stopped"
            srv.transcription_state["message"] = "Transcription stopped"
            srv.transcription_state["error"] = None
            if worker.end_reason:  # it ended by itself, and the page says why
                srv.transcription_state["status"] = "error"
                srv.transcription_state["error"] = worker.end_reason
            # A stopped session has no microphone left to be quiet, and
            # the flag would otherwise stay true until the next run's
            # first loop iteration — long enough for the live page to
            # keep warning about a mic nobody is using.
            srv.transcription_state["audio_stalled"] = False
            srv.transcription_state["audio_silent"] = False
            srv.transcription_state["audio_lost"] = False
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
