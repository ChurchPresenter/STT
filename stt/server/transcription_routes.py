"""Starting, stopping and correcting a live session.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sqlite3
import time
from time import sleep

from stt import engine_install, model_files as _model_files, speech_engines, start_watch as _start_watch
from stt.paths import safe_model_path

srv: Any = None


def _model_refusal_reason(cfg):
    """Why a start would fail on the selected model, or None if it can proceed.

    The loader already refuses an incomplete faster-whisper directory, but it
    does so inside the worker — after a process spawn that re-imports this whole
    module. Asking here costs a stat and answers instantly, in the loader's own
    words (see stt/start_watch.py). Other backends keep their existing behaviour:
    this is not the place to invent preconditions for them.
    """
    engine = speech_engines.selected(cfg)
    if engine is not None:
        status = engine_install.status(srv.MODELS_DIR, engine)
        if not status.complete:
            return f"{engine.label} is not fully downloaded. Download it on the Model Manager page, or choose Whisper."
        language = cfg.get("audio", {}).get("language") or "auto"
        return speech_engines.language_problem(engine, language) or speech_engines.translation_problem(engine, cfg) or None
    model_cfg = cfg.get("model", {})
    if model_cfg.get("type", "whisper") != "whisper":
        return None
    if model_cfg.get("backend", "whisper") != "faster-whisper":
        return None
    name = (model_cfg.get("whisper", {}).get("model") or "").strip()
    if not name:
        return None
    path = safe_model_path(srv.MODELS_DIR, f"faster-whisper-{name}")
    if path is None:
        return None  # a name we cannot resolve is not ours to diagnose here
    status = _model_files.faster_whisper_status(path)
    return _start_watch.refusal_reason(
        name, status.state, _model_files.describe_missing(status.missing))


def start_transcription():
    """Start the transcription process
    Example: POST /api/transcription/start"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        with srv._transcription_start_lock:
            worker_dead = srv.transcription_process is None or not srv.transcription_process.is_alive()

            if srv.transcription_state["running"]:
                if worker_dead:
                    # Worker crashed mid-run and never reset the state — recover
                    # instead of telling the user "already running" forever
                    print("[START] State says running but worker is dead — resetting state")
                    srv.transcription_state["running"] = False
                    srv.transcription_state["status"] = "stopped"
                else:
                    return srv.jsonify(
                        {"success": False, "error": "Transcription is already running"}
                    ), 400

            # Don't start while the previous session is still being summarised. Starting
            # opens a new session database and /api/restart terminates the worker outright,
            # either of which lands in the middle of a run that has minutes left. The flag
            # carries its own deadline, so this cannot wedge the machine.
            if srv.sermon_finalising():
                return srv.jsonify({
                    "success": False,
                    "error": ("Finishing the sermon summaries for the last service. "
                              "This takes a few minutes; the recording is already saved."),
                }), 409

            # Don't start if still stopping (unless the worker is gone)
            if srv.transcription_state["status"] == "stopping" and not worker_dead:
                return srv.jsonify(
                    {"success": False, "error": "Transcription is still stopping, please wait"}
                ), 400

            # Refuse a model that cannot load, before spawning anything. Without
            # this the worker starts, re-imports this module, reaches the loader
            # and only then raises — minutes of nothing on a Windows box, to
            # discover something a stat answers. Skipped in the demo, which has
            # no models and never loads one.
            if not srv.DEMO:
                refusal = _model_refusal_reason(srv.config)
                if refusal:
                    srv._note_access_detail("rejected: selected model not loadable")
                    return srv.jsonify({"success": False, "error": refusal}), 400

            # Ensure we have a valid worker process
            # Worker stays alive between Start/Stop cycles, so we usually just reuse it
            if worker_dead:
                # Worker doesn't exist or crashed - create a new one
                # This should only happen on first start or if worker unexpectedly died
                print("[START] Worker process not running, creating new worker...")
                srv.transcription_process = srv._spawn_worker()
                vars(srv)["thread1"] = srv.transcription_process
            else:
                # Worker is alive, just reuse it (it's waiting in idle loop)
                print(f"[START] Reusing existing worker process PID={srv.transcription_process.pid}")

        # State first, queue second. Written the other way round, a worker that
        # failed fast enough could have its status="error" overwritten by this
        # route's "starting" and its error cleared — the window is narrow, but it
        # turns the one case that reported itself correctly into another spinner.
        # The stage stamp starts the stalled-start clock here rather than in the
        # worker, so the gap before the worker picks the command up is covered
        # too, and because the worker survives Stop/Start it has to be re-stamped
        # on every start, not only when a process is spawned.
        with srv._transcription_state_lock:
            srv.transcription_state["status"] = "starting"
            srv.transcription_state["message"] = (
                "Initializing audio interface and loading model..."
            )
            srv.transcription_state["error"] = None  # Clear any previous errors
            srv.transcription_state[_start_watch.STAGE_KEY] = _start_watch.STAGE_REQUESTED
            srv.transcription_state[_start_watch.STAGE_AT_KEY] = time.time()

        # Send start command through queue
        srv.control_queue.put({"command": "start"})

        # Which kind of service this is, decided once from when it started. Everything
        # downstream reads it: the detector's thresholds, the cap on how many sermons a
        # service of this kind has, and — recorded in the session — what the learner may
        # take as evidence about this kind of service rather than any other.
        srv._service_phase_choose_profile()

        # (running=True is deliberately not set here: the worker writes it once
        # initialization has actually finished.)

        # Anonymous live-map ping so ChurchPresenter can see where STT is used.
        # Location is derived (and fuzzed) server-side from the connection; we send
        # only version + os + the languages in play + a stable per-install id used to
        # dedupe the map. The app-start ping (thread2_function) reports that this
        # install is running; this one reports that it is captioning a service.
        #
        # On a daemon thread including the install-id lookup: that call persists a
        # freshly generated id, and a config write does not belong on the request
        # thread of a Start the operator is waiting on.
        srv._ping_transcription_started()

        # Warm up the translation model so the first translated segment doesn't
        # pay the load cost. Remote setups preload on Machine B; otherwise, for a
        # local seq2seq model (not Whisper-based translation), preload here.
        trans_cfg = srv.config.get("live_translation", {})
        remote_cfg = trans_cfg.get("remote", {})
        remote_active = bool(remote_cfg.get("enabled") and remote_cfg.get("endpoint"))
        # New session, new baseline: the first caption below establishes it, and
        # without this reset the previous session's model would still be standing
        # in this process and the first rows of a changed setup would look
        # unchanged. Reset here because this is the process that writes the rows.
        srv._set_mt_baseline_label("")
        if remote_active:
            def _notify_remote_preload():
                try:
                    ep = srv._get_remote_endpoint()
                    if not ep:
                        return
                    r = srv._peer_request("POST", ep, "/api/translate/preload", timeout=10)
                    print(f"[START] Remote translation preload: {r.json()}")
                    r2 = srv._peer_request("POST", ep, "/api/translate/sync-dictionary",
                                       json=srv._dictionary_sync_payload(), timeout=10)
                    print(f"[START] Remote dictionary sync: {r2.json()}")
                    # Ask the remote what it translates with, in THIS process. The
                    # session-start probe runs in the transcription worker and
                    # populates its copy of the cache, not this one — so without
                    # this the row label named the endpoint and not the model
                    # running on it.
                    srv._fetch_remote_provenance()
                except Exception as e:
                    print(f"[START] Remote translation preload/sync failed: {e}")
            import threading
            threading.Thread(target=_notify_remote_preload, daemon=True).start()
        elif trans_cfg.get("enabled") and trans_cfg.get("translation_method", "nllb") == "llm":
            # Warm the LLM, and deliberately NOT the NMT model behind it.
            #
            # Preloading the fallback costs ~3.5 GB of VRAM for a model we hope never to
            # use, and measured on a 10 GB card that starves the thing we do use: with
            # Whisper (4202 MiB) and the NMT model (3558 MiB) resident, 1976 MiB was
            # left, the LLM server could not fit a 5 GB model, and every caption timed
            # out into the fallback — the LLM never ran at all. The NMT model still
            # loads lazily the first time the LLM declines, so the fallback survives;
            # it just stops pre-paying for itself.
            import threading
            threading.Thread(target=srv._warm_local_llm, daemon=True).start()
        elif trans_cfg.get("enabled") and trans_cfg.get("translation_method", "nllb") not in (
            "whisper_translate", "whisper_forced_lang"
        ):
            def _preload_local_translation():
                try:
                    use_gpu = trans_cfg.get("use_gpu", True)
                    model_id = trans_cfg.get("translation_model")
                    srv.get_live_translation_model(use_gpu, model_id=model_id)
                    print("[START] Local translation model preloaded")
                except Exception as e:
                    print(f"[START] Local translation preload failed: {e}")
            import threading
            threading.Thread(target=_preload_local_translation, daemon=True).start()

        return srv.jsonify(
            {
                "success": True,
                "message": "Transcription starting...",
                "state": srv._ts_snapshot(),
            }
        )
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def stop_transcription():
    """Stop the transcription process
    Example: POST /api/transcription/stop"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        # Serialize the guard + state transition with start_transcription so two
        # concurrent stops (or a stop racing a start) can't both pass the check.
        # The first stop flips status to "stopping", which makes any second stop
        # fail the guard below.
        with srv._transcription_start_lock:
            if not srv.transcription_state["running"] and srv.transcription_state["status"] != "starting":
                return srv.jsonify(
                    {"success": False, "error": "Transcription is not running"}
                ), 400

            # Send stop command through queue
            # Read before the stop propagates: the worker clears db_name from the
            # shared state as it tears the session down, and by then there is
            # nothing left to summarise *from*.
            _stopping_db_path = srv._service_phase_session_db()
            srv.control_queue.put({"command": "stop"})

            # Update state
            srv.transcription_state["running"] = False
            srv.transcription_state["status"] = "stopping"
            srv.transcription_state["message"] = (
                "Stopping transcription, unloading model, closing connections..."
            )
            srv.transcription_state["loaded_model"] = ""  # Clear loaded model name
            srv.transcription_state["live_text"] = ""  # Clear in-progress text
            srv.transcription_state["live_start"] = 0
            srv.transcription_state["live_end"] = 0

        # Clear database cache immediately so clients get empty data
        with srv._cache_lock:
            srv._db_cache["last_entries"] = []
            srv._db_cache["last_fetch_time"] = 0

        # Releasing the models is deferred while a sermon still needs summarising: the
        # summariser's whole reason for running here is that the model is loaded, and this is
        # the line where it stops being. See _sermon_finalise_session.
        if not srv._sermon_begin_finalising(_stopping_db_path):
            srv._sermon_release_models()

        if srv.is_tts_model_loaded():
            print("[STOP] Unloading TTS model...")
            srv.unload_tts_model()
            print("[STOP] TTS model unloaded")

        # Background cleanup to send unload command and update status
        # NOTE: We keep the worker process alive! This avoids CUDA fork issues on subsequent starts.
        # The worker will unload its models (Whisper, VAD) when it receives the unload command,
        # which releases GPU memory. The worker stays in its idle loop, ready for the next Start.
        def cleanup_process():
            """Background cleanup to send unload command and update status"""
            import time
            _log_path = os.path.join(srv.APP_DIR, "server.log")
            def log(msg):
                with open(_log_path, "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
                    f.flush()

            log("[STOP-CLEANUP] Thread started")

            time.sleep(2)  # Wait for graceful shutdown of transcription loop

            # Send unload command to worker to release GPU memory
            # Worker stays alive to avoid CUDA fork issues on subsequent starts
            log("[STOP-CLEANUP] Sending unload command to worker...")
            try:
                srv.control_queue.put({"command": "unload"})
                log("[STOP-CLEANUP] Unload command sent to worker")
            except Exception as e:
                log(f"[STOP-CLEANUP] Error sending unload command: {e}")

            # The worker has had its unload command and released the session by now, so this
            # is the first safe moment to write the settled timeline: one last pass with the
            # service treated as over, which is what lets a phase limit judge the final
            # block. Off the stop route's thread, so a lock or a slow re-derive cannot delay
            # the stop the operator is waiting on.
            try:
                srv._service_phase_settle(_stopping_db_path)
            except Exception as e:
                log(f"[STOP-CLEANUP] Could not settle the service phases: {e}")

            with srv._transcription_state_lock:
                if srv.transcription_state["status"] == "stopping":
                    srv.transcription_state["status"] = "stopped"
                    srv.transcription_state["message"] = "Transcription stopped"
                    # Drop any file-playback markers so a stale duration bar
                    # can't reappear on the next (possibly mic) session.
                    srv.transcription_state["is_file_playback"] = False
                    srv.transcription_state["playback_source"] = None
                    srv.transcription_state["playback_duration"] = None

        # Run cleanup in background thread
        import threading
        _server_log = os.path.join(srv.APP_DIR, "server.log")
        # Write directly to log file since stdout might be buffered
        with open(_server_log, "a", encoding="utf-8") as logf:
            logf.write(f"[STOP] Creating cleanup thread, transcription_process={srv.transcription_process}\n")
            logf.flush()
        cleanup_thread = threading.Thread(target=cleanup_process, daemon=True)
        cleanup_thread.start()
        with open(_server_log, "a", encoding="utf-8") as logf:
            logf.write("[STOP] Cleanup thread started\n")
            logf.flush()

        return srv.jsonify(
            {
                "success": True,
                "message": "Transcription stopping...",
                "state": srv._ts_snapshot(),
            }
        )
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def _start_stall_seconds():
    """How long a single init step may make no progress before it is called dead.

    Per-step, not per-start: a cold load of large-v3 on a slow disk legitimately
    takes minutes, so a total budget either kills that or never fires. Ten
    minutes of a *step* not advancing is well past any real load and well short
    of the "for ever" this replaces. Zero switches the check off.
    """
    try:
        return float(srv.config.get("transcription", {}).get("start_stall_seconds", 600))
    except (TypeError, ValueError):
        return 600.0


def _reap_stuck_start(state):
    """Turn a start that will never finish into one that failed.

    Called from the status poll because that is the one thing that runs on a
    timer while a start is in progress — nothing else ever looked at
    ``transcription_process.is_alive()`` except the next explicit Start, Stop or
    Force Reset, which is why a dead or wedged worker could report STARTING
    indefinitely.

    The correction is *written*, not merely returned: a reaper that only decorated
    the response would let Stop and Start keep seeing the phantom "starting" and
    refuse on it. Returns the state to report.
    """
    verdict = _start_watch.evaluate_start(
        state,
        worker_alive=bool(srv.transcription_process is not None and srv.transcription_process.is_alive()),
        now=time.time(),
        stall_seconds=_start_stall_seconds(),
    )
    if verdict is None:
        return state
    print(f"[START] {verdict.error} {verdict.message}", flush=True)
    try:
        with srv._transcription_state_lock:
            srv.transcription_state["running"] = False
            srv.transcription_state["status"] = "error"
            srv.transcription_state["error"] = verdict.error
            srv.transcription_state["message"] = verdict.message
            srv.transcription_state[_start_watch.STAGE_KEY] = ""
            srv.transcription_state[_start_watch.STAGE_AT_KEY] = None
    except srv._TS_PROXY_ERRORS as e:
        # Manager already torn down (shutdown/restart) — _ts_snapshot handles it.
        srv._ts_proxy_failed(e)
    return srv._ts_snapshot()


def get_transcription_status():
    """API endpoint to get transcription status"""
    return srv.jsonify(
        {
            "success": True,
            "state": _reap_stuck_start(srv._ts_snapshot()),
            "setup": srv._setup_status(),
            "disk_percent": srv._disk_usage_percent(),
        }
    )


def reset_session():
    """Start a new session database without unloading or reloading any model.

    The models are the expensive part of Stop/Start — minutes of dead air. An
    operator splitting a service into parts, or starting clean after a false
    start, only needs a new database, so this rolls one over while everything
    stays loaded. The outgoing session is finalised exactly as a stop would
    (checkpoint, SRT/HTML export) except for the file mover, which stays at the
    real stop so a service is never delivered in halves.

    Example: curl -X POST http://localhost:8080/api/transcription/reset-session
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    # Serialised against start/stop: a rollover racing either of those would
    # retire a database the other is in the middle of creating or closing.
    with srv._transcription_start_lock:
        if not srv._ts_get("running", False):
            srv._note_access_detail("rejected: transcription not running")
            return srv.jsonify({
                "success": False,
                "error": "Transcription is not running — nothing to reset.",
            }), 409

        previous = srv._ts_get("session_id")
        try:
            srv.control_queue.put({"command": "reset_session"})
        except Exception as e:
            srv._note_access_detail(f"reset-session failed to queue: {e}")
            return srv.jsonify({"success": False, "error": f"Could not reach the worker: {e}"}), 500

    # The worker retires the old session (including a deliberate ~1s drain for
    # in-flight readers) before publishing the new id, so wait rather than
    # returning a session id the caller would have to poll for.
    deadline = time.time() + 30
    while time.time() < deadline:
        current = srv._ts_get("session_id")
        if current and current != previous:
            srv._note_access_detail(f"session reset: {previous} -> {current}")
            print(f"[RESET-SESSION] {previous} -> {current}")
            return srv.jsonify({
                "success": True,
                "message": "New session started.",
                "previous_session_id": previous,
                "session_id": current,
                "db_name": srv._ts_get("db_name"),
            })
        if srv._ts_get("status") == "error":
            break
        sleep(0.25)

    srv._note_access_detail("reset-session did not complete in time")
    return srv.jsonify({
        "success": False,
        "error": "The worker did not report a new session. Check the server log.",
        "previous_session_id": previous,
    }), 504


def clear_display():
    """Clear every caption screen and keep the recording in one session file.

    Every display — the web viewers, the translation view, ChurchPresenter —
    starts fresh, including a sentence or translation still in progress when
    this is called. Unlike reset-session nothing rolls over: the worker writes a
    marker row into the session database's ``display_clears`` table, and the
    live screens show only captions after it (stt/display_clear.py). No caption
    row is edited, deleted or denied, so exports and the File Manager keep the
    whole service.

    Example: curl -X POST http://localhost:8080/api/transcription/clear-display
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    with srv._transcription_start_lock:
        if not srv._ts_get("running", False):
            srv._note_access_detail("rejected: transcription not running")
            return srv.jsonify({
                "success": False,
                "error": "Transcription is not running — the screens are already clear.",
            }), 409

        previous = (srv._ts_get("display_clear") or {}).get("id")
        with srv._transcription_state_lock:
            srv.transcription_state["display_clear_error"] = None
        try:
            srv.control_queue.put({"command": "clear_display"})
        except Exception as e:
            srv._note_access_detail(f"clear-display failed to queue: {e}")
            return srv.jsonify({"success": False, "error": f"Could not reach the worker: {e}"}), 500

    # The worker answers between audio chunks, so this is normally well under a second.
    deadline = time.time() + 10
    while time.time() < deadline:
        marker = srv._ts_get("display_clear") or {}
        if marker.get("id") is not None and marker.get("id") != previous:
            srv._invalidate_entries_cache()
            session_id = srv._ts_get("session_id")
            srv.socketio.emit("display_cleared", {"session_id": session_id, "display_epoch": marker["id"]})
            srv._note_access_detail(f"display cleared: marker #{marker['id']} after row {marker.get('after_row_id')}")
            return srv.jsonify({
                "success": True,
                "message": "All screens cleared.",
                "session_id": session_id,
                "display_epoch": marker["id"],
                "after_row_id": marker.get("after_row_id"),
                "audio_cutoff": marker.get("audio_cutoff"),
            })
        failure = srv._ts_get("display_clear_error")
        if failure:
            srv._note_access_detail(f"clear-display failed: {failure}")
            return srv.jsonify({"success": False, "error": f"Clear failed: {failure}"}), 500
        if not srv._ts_get("running", False):
            break
        sleep(0.1)

    srv._note_access_detail("clear-display did not complete in time")
    return srv.jsonify({
        "success": False,
        "error": "The worker did not confirm the clear. Check the server log.",
    }), 504


def force_reset_transcription():
    """API endpoint to force reset transcription state (emergency use)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    try:
        print("[FORCE RESET] Forcing transcription state reset...")

        # Force kill the transcription process if it exists
        if srv.transcription_process is not None and srv.transcription_process.is_alive():
            print("[FORCE RESET] Terminating transcription process...")
            try:
                srv.transcription_process.terminate()
                srv.transcription_process.join(timeout=3)
            except (OSError, ProcessLookupError):
                pass

            # If still alive, force kill
            if srv.transcription_process.is_alive():
                print("[FORCE RESET] Force killing transcription process...")
                try:
                    srv.transcription_process.kill()
                    srv.transcription_process.join(timeout=2)
                except (OSError, ProcessLookupError):
                    pass

        # Clear the control queue
        import queue as _queue_mod
        while not srv.control_queue.empty():
            try:
                srv.control_queue.get_nowait()
            except _queue_mod.Empty:
                break

        # Reset transcription state
        srv.transcription_state["running"] = False
        srv.transcription_state["status"] = "stopped"
        srv.transcription_state["message"] = "Transcription forcefully reset"
        srv.transcription_state["loaded_model"] = ""
        srv.transcription_state["audio_stalled"] = False
        srv.transcription_state["audio_silent"] = False
        srv.transcription_state["is_file_playback"] = False
        srv.transcription_state["playback_source"] = None
        srv.transcription_state["playback_duration"] = None
        srv.transcription_state["live_text"] = ""
        srv.transcription_state["live_start"] = 0
        srv.transcription_state["live_end"] = 0
        srv.transcription_state["db_name"] = None
        srv.transcription_state["session_id"] = None

        # Clear database cache immediately so clients get empty data
        with srv._cache_lock:
            srv._db_cache["last_entries"] = []
            srv._db_cache["last_fetch_time"] = 0

        # Restart the transcription process
        srv.transcription_process = srv._spawn_worker()

        # Update global reference for signal handler
        vars(srv)["thread1"] = srv.transcription_process

        print("[FORCE RESET] Transcription process reset complete")

        return srv.jsonify(
            {
                "success": True,
                "message": "Transcription state forcefully reset. You can now start transcription again.",
                "state": srv._ts_snapshot(),
            }
        )
    except Exception as e:
        print(f"[FORCE RESET ERROR] {e}")
        return srv.jsonify({"success": False, "error": str(e)}), 500


def correct_transcription():
    """Correct a transcription segment's text"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    segment_id = data.get("segment_id")
    new_text = data.get("new_text", "").strip()
    correction_type = data.get("correction_type", "manual")

    if segment_id is None or not new_text:
        return srv.jsonify({"success": False, "error": "segment_id and new_text are required"}), 400

    current_db_name = srv.transcription_state.get("db_name")
    if not current_db_name or not os.path.exists(current_db_name):
        return srv.jsonify({"success": False, "error": "No active database"}), 400

    try:
        # 30s timeout + busy_timeout so a correction submitted during a heavy
        # transcription write burst waits for the worker's lock instead of
        # failing fast with "database is locked" (default timeout is 5s).
        with sqlite3.connect(current_db_name, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            cursor = conn.cursor()
            # Store original text before correction (only on first correction)
            cursor.execute(
                """UPDATE transcriptions
                   SET original_text = COALESCE(original_text, text),
                       text = ?,
                       corrected_by = ?,
                       -- Same reason as the socket handler: emit_translated_entries
                       -- re-seeds its cache from this column on a miss, so leaving
                       -- the old translation here means the edited caption keeps
                       -- the translation of the text it replaced.
                       translated_text = NULL,
                       translation_language = NULL,
                       translation_ts_ms = NULL,
                       mt_engine = NULL,
                       mt_model = NULL
                   WHERE id = ?""",
                (new_text, correction_type, segment_id),
            )
            conn.commit()

            if cursor.rowcount == 0:
                return srv.jsonify({"success": False, "error": "Segment not found"}), 404

        # Invalidate DB cache so next emit picks up the change
        with srv._cache_lock:
            srv._db_cache["last_entries"] = []
            srv._db_cache["last_fetch_time"] = 0

        # Invalidate translation cache for this segment
        cache = srv.get_translation_cache()
        cache.invalidate(segment_id)

        # Re-translate if translation is active
        translated_text = None
        trans_config = srv.config.get("live_translation", {})
        if trans_config.get("enabled", False):
            target_lang = trans_config.get("target_language", "en")
            source_lang = trans_config.get("source_language", "auto")
            if source_lang == "auto":
                source_lang = srv.config.get("audio", {}).get("language", "en")
                if source_lang == "auto":
                    source_lang = "en"
            translated_text = srv.translate_live_text(new_text, source_lang, target_lang)
            if translated_text:
                cache.set(segment_id, new_text, translated_text, target_lang)

        # Emit correction event to all clients
        srv.socketio.emit("correction_applied", {
            "segment_id": segment_id,
            "new_text": new_text,
            "corrected_by": correction_type,
            "translated_text": translated_text,
        })

        return srv.jsonify({"success": True, "segment_id": segment_id, "new_text": new_text, "translated_text": translated_text})

    except Exception as e:
        print(f"[CORRECTION ERROR] {e}")
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_review_queue():
    """Get segments that need review (low confidence)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    current_db_name = srv.transcription_state.get("db_name")
    if not current_db_name or not os.path.exists(current_db_name):
        return srv.jsonify({"success": True, "segments": []})

    try:
        with sqlite3.connect(current_db_name) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """SELECT id, timestamp, text, COALESCE(start_time, 0), COALESCE(end_time, 0), confidence
                   FROM transcriptions
                   WHERE needs_review = 1 AND COALESCE(denied, 0) = 0
                   AND COALESCE(is_final, 1) = 1
                   ORDER BY id DESC
                   LIMIT 50"""
            )
            rows = cursor.fetchall()

        segments = [
            {"id": r[0], "timestamp": r[1], "text": r[2], "start": r[3], "end": r[4], "confidence": r[5]}
            for r in rows
        ]
        return srv.jsonify({"success": True, "segments": segments})

    except Exception as e:
        print(f"[REVIEW QUEUE ERROR] {e}")
        return srv.jsonify({"success": False, "error": str(e)}), 500


def mark_reviewed():
    """Mark segments as reviewed (remove from review queue)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    segment_ids = data.get("segment_ids", [])
    if not segment_ids:
        return srv.jsonify({"success": False, "error": "segment_ids required"}), 400

    current_db_name = srv.transcription_state.get("db_name")
    if not current_db_name or not os.path.exists(current_db_name):
        return srv.jsonify({"success": False, "error": "No active database"}), 400

    try:
        with sqlite3.connect(current_db_name, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            cursor = conn.cursor()
            placeholders = ",".join("?" for _ in segment_ids)
            cursor.execute(
                f"UPDATE transcriptions SET needs_review = 0 WHERE id IN ({placeholders})",
                segment_ids,
            )
            conn.commit()

        # Invalidate DB cache
        with srv._cache_lock:
            srv._db_cache["last_entries"] = []
            srv._db_cache["last_fetch_time"] = 0

        return srv.jsonify({"success": True, "updated": len(segment_ids)})

    except Exception as e:
        print(f"[MARK REVIEWED ERROR] {e}")
        return srv.jsonify({"success": False, "error": str(e)}), 500


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/transcription/start", methods=["POST"])(start_transcription)
    app.route("/api/transcription/stop", methods=["POST"])(stop_transcription)
    app.route("/api/transcription/status", methods=["GET"])(get_transcription_status)
    app.route("/api/transcription/reset-session", methods=["POST"])(reset_session)
    app.route("/api/transcription/clear-display", methods=["POST"])(clear_display)
    app.route("/api/transcription/force-reset", methods=["POST"])(force_reset_transcription)
    app.route("/api/transcription/correct", methods=["POST"])(correct_transcription)
    app.route("/api/transcription/review-queue", methods=["GET"])(get_review_queue)
    app.route("/api/transcription/mark-reviewed", methods=["POST"])(mark_reviewed)
