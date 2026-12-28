"""What connected screens ask for, and the entries they are shown.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sqlite3
import time
from datetime import datetime, timedelta

from stt import display_clear as _display_clear, hq_audio as _hq_audio
from stt.nllb_catalog import TRANSLATION_LANGUAGES

srv: Any = None


def _socket_auth_ok():
    """Auth gate for mutating Socket.IO handlers. HTTP routes call
    check_ip_whitelist() inline; handlers historically skipped it, so an
    unauthenticated client could rewrite/delete transcription rows or persist
    config changes over the socket. Returns True when the client is allowed.
    request context (cookies/headers/remote_addr) is available in handlers
    under async_mode='threading'."""
    try:
        return srv.check_ip_whitelist()
    except Exception:
        # Fail closed: if the gate can't be evaluated, deny the mutation.
        return False


def handle_connect():
    # print('Client connected')
    srv.emit("connected", {"data": "Connected to Alexs server"})


def handle_caption_shown(data):
    """A viewer page has drawn this. Viewers need no login, so nothing here is believed beyond
    that: see ScreenTimes.shown."""
    if isinstance(data, dict):
        srv._screen_times.shown(srv._ts_get("db_name"), "translation" if data.get("translated") else "text",
                                data.get("ids"), data.get("mark"), time.time())


def handle_disconnect():
    with srv._hq_listeners_lock:
        srv._hq_listeners.discard(srv.request.sid)
    _sync_hq_enabled()
    srv.emit("connected", {"data": "Disconnected from Alexs server"})


def handle_request_all_entries():
    """Send all historical transcription entries to the requesting client only"""
    entries = get_new_entries(limit_override=0)  # 0 = no limit
    segments = [
        {
            "id": e[0], "timestamp": e[1], "text": e[2], "start": e[3], "end": e[4],
            "completed": True,
            "needs_review": bool(e[6]) if len(e) > 6 and e[6] is not None else False,
            "speech_type": e[9] if len(e) > 9 else None,
            "denied": bool(e[10]) if len(e) > 10 and e[10] is not None else False,
            "denied_reason": e[11] if len(e) > 11 else None,
            "marked": bool(e[13]) if len(e) > 13 and e[13] is not None else False,
        }
        for e in entries
    ]
    _attach_segment_ids(segments)
    srv.emit("transcription_update", {
        "segments": segments,
        "in_progress_segment": None,
        "entries": [(e[1], e[2]) for e in entries],
        "in_progress": "",
        "is_running": srv.transcription_state.get("running", False),
        "session_id": srv.transcription_state.get("session_id"),
        "display_epoch": _current_display_epoch(),  # bumps on Clear all screens
    })


def handle_request_all_translation_entries():
    """Send all historical translation entries to the requesting client only"""
    trans_config = srv.config.get("live_translation", {})
    if not trans_config.get("enabled", False):
        # Translation is off — tell the client so the translate view can say so
        srv.emit("translation_update", {
            "segments": [],
            "in_progress": None,
            "target_language": trans_config.get("target_language", "en"),
            "source_language": trans_config.get("source_language", "auto"),
            "enabled": False,
            "is_running": srv.transcription_state.get("running", False),
            "session_id": srv.transcription_state.get("session_id"),
            "display_epoch": _current_display_epoch(),  # bumps on Clear all screens
        })
        return

    target_lang = trans_config.get("target_language", "en")
    source_lang = trans_config.get("source_language", "auto")
    if source_lang == "auto":
        source_lang = srv.config.get("audio", {}).get("language", "en")
        if source_lang == "auto":
            source_lang = "en"

    entries = get_new_entries(limit_override=0)  # 0 = no limit
    cache = srv.get_translation_cache()
    translated_segments = []

    for entry in entries:
        seg_id = entry[0]
        original_text = entry[2]
        cached = cache.get(seg_id, original_text, target_lang)
        if cached:
            translated_text = cached
        elif len(entry) > 7 and entry[7]:
            # Cache cold (e.g. server restart): serve the persisted translation
            # and seed the cache, same as the emit loop's db_seed branch.
            translated_text = entry[7]
            db_lang = entry[8] if len(entry) > 8 and entry[8] else target_lang
            cache.set(seg_id, original_text, translated_text, db_lang)
        else:
            # No cached or persisted translation — never translate live here.
            # This handler runs synchronously on every client connect and has
            # no warmup gate: an unready model echoes the source text, which
            # would get cached and later mutate into the real translation (the
            # post-restart repeating-display bug). The emit loop picks up the
            # miss within a few cycles with its warmup gate, per-cycle budget,
            # and DB write-back.
            continue

        if srv.is_whisper_hallucination(translated_text):
            continue

        translated_segments.append({
            "id": seg_id,
            "timestamp": entry[1],
            "original_text": original_text,
            "translated_text": translated_text,
            "start": entry[3],
            "end": entry[4],
            "completed": True,
            "denied": bool(entry[10]) if len(entry) > 10 and entry[10] is not None else False,
        })

    _attach_segment_ids(translated_segments)
    srv.emit("translation_update", {
        "segments": translated_segments,
        "in_progress": None,
        "target_language": target_lang,
        "target_language_name": TRANSLATION_LANGUAGES.get(target_lang, target_lang),
        "source_language": source_lang,
        "enabled": True,
        "is_running": srv.transcription_state.get("running", False),
        "session_id": srv.transcription_state.get("session_id"),
        "display_epoch": _current_display_epoch(),  # bumps on Clear all screens
    })


def handle_submit_correction(data):
    """Handle correction submitted via Socket.IO"""
    if not _socket_auth_ok():
        srv.emit("correction_error", {"error": "Access denied"})
        return
    if not data:
        return

    segment_id = data.get("segment_id")
    new_text = data.get("new_text", "").strip()
    correction_type = data.get("correction_type", "manual")

    if segment_id is None or not new_text:
        srv.emit("correction_error", {"error": "segment_id and new_text are required"})
        return

    current_db_name = srv.transcription_state.get("db_name")
    if not current_db_name or not os.path.exists(current_db_name):
        srv.emit("correction_error", {"error": "No active database"})
        return

    try:
        # Through _db_lock/_open_db_writer like every other handler on this page
        # (deny, mark, mark_reviewed). This one opened its own connection with
        # sqlite's default 5s timeout and no busy_timeout, so during a live session
        # — when the transcription worker holds the database and writes constantly —
        # an edit raced it, raised "database is locked", and was lost behind an
        # error toast. Editing the translation appeared to work only because that
        # path never touches the database at all.
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                srv.emit("correction_error", {"error": "No active database"})
                return
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """UPDATE transcriptions
                       SET original_text = COALESCE(original_text, text),
                           text = ?,
                           corrected_by = ?,
                           -- Drop the translation of the text that was just replaced.
                           -- emit_translated_entries re-seeds its cache from this
                           -- column when the cache misses, so leaving it would
                           -- resurrect the old translation and the edited caption
                           -- would never be re-translated.
                           translated_text = NULL,
                           translation_language = NULL,
                           translation_ts_ms = NULL,
                           mt_engine = NULL,
                           mt_model = NULL
                       WHERE id = ?""",
                    (new_text, correction_type, segment_id),
                )
                if cursor.rowcount == 0:
                    srv.emit("correction_error", {"error": f"Segment {segment_id} not found"})
                    return
                conn.commit()
            finally:
                conn.close()

        # Invalidate caches
        with srv._cache_lock:
            srv._db_cache["last_entries"] = []
            srv._db_cache["last_fetch_time"] = 0

        cache = srv.get_translation_cache()
        cache.invalidate(segment_id)

        # Re-translate if needed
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

        # Broadcast to all clients
        srv.socketio.emit("correction_applied", {
            "segment_id": segment_id,
            "new_text": new_text,
            "corrected_by": correction_type,
            "translated_text": translated_text,
        })

    except Exception as e:
        print(f"[CORRECTION SOCKET ERROR] {e}")
        srv.emit("correction_error", {"error": str(e)})


def handle_mark_reviewed(data):
    """Mark segments as reviewed via Socket.IO"""
    if not _socket_auth_ok():
        return
    if not data:
        return

    segment_ids = data.get("segment_ids", [])
    if not segment_ids:
        return

    try:
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                return
            try:
                placeholders = ",".join("?" for _ in segment_ids)
                conn.execute(
                    f"UPDATE transcriptions SET needs_review = 0 WHERE id IN ({placeholders})",
                    segment_ids,
                )
                conn.commit()
            finally:
                conn.close()

        _invalidate_entries_cache()

    except Exception as e:
        print(f"[MARK REVIEWED SOCKET ERROR] {e}")


def handle_translation_correction(data):
    """Handle correction of translated text — updates TranslationCache only"""
    if not _socket_auth_ok():
        srv.emit("correction_error", {"error": "Access denied"})
        return
    if not data:
        return

    segment_id = data.get("segment_id")
    new_translated_text = data.get("new_translated_text", "").strip()

    if segment_id is None or not new_translated_text:
        srv.emit("correction_error", {"error": "segment_id and new_translated_text are required"})
        return

    try:
        cache = srv.get_translation_cache()
        # Get the current cache entry to preserve original text and target lang
        with cache._lock:
            entry = cache._cache.get(segment_id)
            if entry:
                entry['translated'] = new_translated_text
            else:
                # No cache entry — create one with the corrected text
                trans_config = srv.config.get("live_translation", {})
                target_lang = trans_config.get("target_language", "en")
                cache._cache[segment_id] = {
                    'original': '',
                    'translated': new_translated_text,
                    'target_lang': target_lang,
                }

        # Broadcast to all clients
        srv.socketio.emit("translation_correction_applied", {
            "segment_id": segment_id,
            "new_translated_text": new_translated_text,
        })

    except Exception as e:
        print(f"[TRANSLATION CORRECTION ERROR] {e}")
        srv.emit("correction_error", {"error": str(e)})


def handle_select_translation_alternative(data):
    """Handle selection of a translation alternative"""
    if not _socket_auth_ok():
        return
    if not data:
        return

    segment_id = data.get("segment_id")
    alternative_text = data.get("alternative_text", "").strip()

    if segment_id is None or not alternative_text:
        return

    try:
        cache = srv.get_translation_cache()
        with cache._lock:
            entry = cache._cache.get(segment_id)
            if entry:
                entry['translated'] = alternative_text

        srv.socketio.emit("translation_correction_applied", {
            "segment_id": segment_id,
            "new_translated_text": alternative_text,
        })

    except Exception as e:
        print(f"[TRANSLATION ALT SELECT ERROR] {e}")


def handle_join_audio_stream():
    """Client wants to receive live microphone audio"""
    from flask_socketio import join_room
    join_room("audio_stream")
    srv.transcription_state["audio_stream_enabled"] = True
    srv.emit("audio_stream_info", {
        "sample_rate": 16000,
        "channels": 1,
        "bit_depth": 16
    })


def handle_leave_audio_stream():
    """Client no longer wants live microphone audio"""
    from flask_socketio import leave_room
    leave_room("audio_stream")


def _hq_target():
    with srv._hq_listeners_lock:
        listeners = len(srv._hq_listeners)
    return _hq_audio.resolve_target(
        srv.config.get("audio", {}).get("listen_stream"),
        bool(srv.transcription_state.get("running")),
        srv.transcription_state.get("audio_device"),
        listeners,
    )


def _sync_hq_enabled():
    """Tell the worker whether anyone wants full-quality chunks."""
    with srv._hq_listeners_lock:
        wanted = bool(srv._hq_listeners)
    try:
        srv.transcription_state["audio_hq_enabled"] = wanted
    except Exception:
        pass  # Manager gone during shutdown


def _emit_hq_chunk(chunk):
    srv.socketio.emit("audio_chunk_hq", chunk, room="audio_stream_hq")


def handle_join_audio_stream_hq():
    """Client wants the full-quality stream (meters, listening)"""
    from flask_socketio import join_room
    settings = srv.config.get("audio", {}).get("listen_stream")
    target = _hq_audio.resolve_target(settings, True, "-", 1)
    if srv.DEMO or target is None:
        srv.emit("audio_stream_hq_info", {"available": False})
        return
    join_room("audio_stream_hq")
    with srv._hq_listeners_lock:
        srv._hq_listeners.add(srv.request.sid)
    _sync_hq_enabled()
    srv.emit("audio_stream_hq_info", {"available": True, **_hq_audio.stream_info(target)})


def handle_leave_audio_stream_hq():
    from flask_socketio import leave_room
    leave_room("audio_stream_hq")
    with srv._hq_listeners_lock:
        srv._hq_listeners.discard(srv.request.sid)
    _sync_hq_enabled()


def handle_join_tts_audio():
    """Client wants to receive TTS audio for translated text"""
    from flask_socketio import join_room
    join_room("tts_audio")


def handle_leave_tts_audio():
    """Client no longer wants TTS audio"""
    from flask_socketio import leave_room
    leave_room("tts_audio")


def _note_display_epoch(db_name, epoch):
    srv._display_epoch_state["db"] = db_name
    srv._display_epoch_state["epoch"] = epoch


def _current_display_epoch():
    """What every caption payload carries so a client notices a Clear: the marker id, 0 if none."""
    # A lost or busy Manager keeps the last epoch: reporting 0 reads as a Clear to clients (STT-3A).
    if srv._display_epoch_state["db"] != srv._ts_get("db_name", srv._display_epoch_state["db"]):
        return 0
    return srv._display_epoch_state["epoch"]


def _invalidate_entries_cache():
    """Force the next emit cycle to re-read the DB."""
    with srv._cache_lock:
        srv._db_cache["last_entries"] = []
        srv._db_cache["last_fetch_time"] = 0


def handle_toggle_delay(data):
    """Toggle the output delay on/off"""
    if not _socket_auth_ok():
        return
    if not data:
        return
    enabled = data.get("enabled", False)
    srv.config.setdefault("corrections", {}).setdefault("output_delay", {})["enabled"] = enabled
    srv.save_config(srv.config)

    # Disabling needs no flush: rows are already in the DB, and the next
    # emit cycle publishes everything once the gate is off
    srv.socketio.emit("delay_status", {"enabled": enabled})


def handle_set_delay_seconds(data):
    """Update the output delay duration"""
    if not _socket_auth_ok():
        return
    if not data:
        return
    seconds = max(2, min(30, int(data.get("delay_seconds", 7))))
    srv.config.setdefault("corrections", {}).setdefault("output_delay", {})["delay_seconds"] = seconds
    srv.save_config(srv.config)


def _backdate_staged_rows(seg_id=None):
    """Publish staged row(s) immediately by backdating their timestamp past
    the delay window. seg_id None = all rows still inside the window."""
    delay_seconds = srv.config.get("corrections", {}).get("output_delay", {}).get("delay_seconds", 7)
    # Match the emit-time age check, which is taken in configured_timezone — the same
    # zone the rows were stamped in.
    backdated = (datetime.now(srv.configured_timezone)
                 - timedelta(seconds=delay_seconds + 1)).strftime("%Y-%m-%d %H:%M:%S")
    try:
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                return
            try:
                if seg_id is not None:
                    conn.execute("UPDATE transcriptions SET timestamp = ? WHERE id = ?", (backdated, int(seg_id)))
                else:
                    cutoff = (datetime.now(srv.configured_timezone)
                              - timedelta(seconds=delay_seconds)).strftime("%Y-%m-%d %H:%M:%S")
                    conn.execute("UPDATE transcriptions SET timestamp = ? WHERE timestamp > ?", (backdated, cutoff))
                conn.commit()
            finally:
                conn.close()
        _invalidate_entries_cache()
    except Exception as e:
        print(f"[STAGING] Approve failed: {e}")


def handle_approve_staged(data):
    """Approve one or all staged segments for immediate publishing"""
    if not _socket_auth_ok():
        return
    if not data:
        return
    if data.get("all", False):
        _backdate_staged_rows()
    else:
        staging_id = data.get("staging_id")
        if staging_id is not None:
            _backdate_staged_rows(staging_id)


def handle_discard_staged(data):
    """Discard a staged segment (delete the row before it publishes)"""
    if not _socket_auth_ok():
        return
    if not data:
        return
    staging_id = data.get("staging_id")
    if staging_id is None:
        return
    try:
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                return
            try:
                conn.execute("DELETE FROM transcriptions WHERE id = ?", (int(staging_id),))
                conn.commit()
            finally:
                conn.close()
        _invalidate_entries_cache()
    except Exception as e:
        print(f"[STAGING] Discard failed: {e}")


def handle_set_segment_denied(data):
    """Toggle the 'denied' flag on one or more segments.

    Denied segments are hidden from the output display (index.html filters them
    client-side) but kept in the DB and still shown — struck-through — on the
    corrections page so they can be restored. Broadcasts the new state to every
    connected client so open displays update live without a reload.
    """
    if not _socket_auth_ok():
        return
    if not data:
        return

    segment_ids = data.get("segment_ids", [])
    if not segment_ids:
        return
    denied_val = 1 if data.get("denied", True) else 0

    try:
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                return
            try:
                placeholders = ",".join("?" for _ in segment_ids)
                conn.execute(
                    f"UPDATE transcriptions SET denied = ? WHERE id IN ({placeholders})",
                    [denied_val, *segment_ids],
                )
                conn.commit()
            finally:
                conn.close()

        _invalidate_entries_cache()

        # Broadcast to all clients (no room) so open index/corrections pages react live
        srv.socketio.emit("segment_denied", {"segment_ids": segment_ids, "denied": bool(denied_val)})
    except Exception as e:
        print(f"[DENY] set_segment_denied failed: {e}")


def handle_set_segment_marked(data):
    """Toggle the 'marked' bookmark flag on one or more segments.

    Marked segments are a manual operator bookmark set from the corrections
    page so a spot can be found again later (in the DB or the HTML export).
    Independent of needs_review. Broadcasts the new state so every open
    corrections page updates live.
    """
    if not _socket_auth_ok():
        return
    if not data:
        return

    segment_ids = data.get("segment_ids", [])
    if not segment_ids:
        return
    marked_val = 1 if data.get("marked", True) else 0

    try:
        with srv._db_lock:
            conn = srv._open_db_writer()
            if conn is None:
                return
            try:
                placeholders = ",".join("?" for _ in segment_ids)
                conn.execute(
                    f"UPDATE transcriptions SET marked = ? WHERE id IN ({placeholders})",
                    [marked_val, *segment_ids],
                )
                conn.commit()
            finally:
                conn.close()

        _invalidate_entries_cache()

        srv.socketio.emit("segment_marked", {"segment_ids": segment_ids, "marked": bool(marked_val)})
    except Exception as e:
        print(f"[MARK] set_segment_marked failed: {e}")


def get_new_entries(limit_override=None):
    """Get recent transcriptions with caching and efficient querying

    Args:
        limit_override: Optional limit to override database.max_entries_to_send config

    The window holds the latest N *visible* rows — denied rows are excluded so they
    can't consume slots and push real lines off the display. Manual deny/restore is
    delivered live via the separate "segment_denied" broadcast, so callers no longer
    need to filter denied entries out of this result (entry[10] is always 0 here).
    """

    # Get database name from shared transcription state
    current_db_name = srv._ts_get("db_name")

    # Debug logging (uncomment to trace issues)
    # import sys; print(f"[GET_ENTRIES] db_name={current_db_name}, exists={os.path.exists(current_db_name) if current_db_name else 'N/A'}", file=sys.stderr, flush=True)

    # If database not initialized yet, return empty list
    if current_db_name is None:
        return []

    # Check if database file exists
    if not os.path.exists(current_db_name):
        return []

    current_time = time.time()

    # Check cache first (only use cache if no limit_override, since cache is shared)
    if limit_override is None:
        with srv._cache_lock:
            if (
                current_time - srv._db_cache["last_fetch_time"] < srv._db_cache["cache_duration"]
                and srv._db_cache["last_entries"]
            ):
                return srv._db_cache["last_entries"]

    try:
        limit = limit_override if limit_override is not None else srv.config.get("database", {}).get("max_entries_to_send", 100)

        # Use context manager for database connection
        with sqlite3.connect(current_db_name) as conn:
            cursor = conn.cursor()
            # Screens show only what came after the latest Clear-all-screens marker
            # (stt/display_clear.py); the rows themselves are never touched.
            _clear_marker = _display_clear.latest_clear(conn)
            _note_display_epoch(current_db_name, _display_clear.display_epoch(_clear_marker))
            _clear_sql, _clear_params = _display_clear.sql_filter(_clear_marker)
            if limit <= 0:
                # 0 or negative means no limit — return all visible entries.
                cursor.execute(
                    """
                    SELECT id, timestamp, text, COALESCE(start_time, 0) as start_time, COALESCE(end_time, 0) as end_time,
                           confidence, needs_review, translated_text, translation_language, speech_type,
                           COALESCE(denied, 0), denied_reason, music_prob, COALESCE(marked, 0)
                    FROM transcriptions
                    WHERE timestamp != '' AND TRIM(text) != ''
                    AND COALESCE(is_final, 1) = 1
                    AND COALESCE(denied, 0) = 0
                    """ + _clear_sql + """
                    ORDER BY id ASC
                """,
                    _clear_params,
                )
            else:
                # Window the LATEST N *visible* (non-denied) rows. Denied rows —
                # auto-filters (hallucination/cjk/short/dup/music) that are never
                # shown, plus manual toggles — must not consume window slots, or
                # they push older visible lines out and the display looks like it
                # "advanced to a new screen". They're excluded here; a manual
                # deny/restore is delivered live via the separate "segment_denied"
                # broadcast (handle_set_segment_denied), so hiding still works.
                cursor.execute(
                    """
                    SELECT id, timestamp, text, start_time, end_time, confidence, needs_review, translated_text, translation_language, speech_type, denied, denied_reason, music_prob, marked FROM (
                        SELECT id, timestamp, text, COALESCE(start_time, 0) as start_time, COALESCE(end_time, 0) as end_time,
                               confidence, needs_review, translated_text, translation_language, speech_type,
                               COALESCE(denied, 0) as denied, denied_reason, music_prob, COALESCE(marked, 0) as marked
                        FROM transcriptions
                        WHERE timestamp != '' AND TRIM(text) != ''
                        AND COALESCE(is_final, 1) = 1
                        AND COALESCE(denied, 0) = 0
                        """ + _clear_sql + """
                        ORDER BY id DESC
                        LIMIT ?
                    ) ORDER BY id ASC
                """,
                    (*_clear_params, limit),
                )
            transcriptions = cursor.fetchall()

        # Update cache only if using default limit (not override)
        if limit_override is None:
            with srv._cache_lock:
                srv._db_cache["last_entries"] = transcriptions
                srv._db_cache["last_fetch_time"] = current_time

        return transcriptions
    except Exception as e:
        print(f"[ERROR] Failed to fetch transcriptions: {e}")
        return []


def _attach_segment_ids(segments):
    """Add segment_id (string form of the db id) to each emitted segment so the
    socket key matches the db.segment_id TEXT column exactly. None when there is no
    id (e.g. a not-yet-persisted in_progress segment)."""
    for s in segments:
        if isinstance(s, dict):
            sid = s.get("id")
            s["segment_id"] = str(sid) if sid is not None else None
    return segments


def _live_preview_suppressed(text):
    """Whether the in-progress (live) preview text should be hidden from the
    display. Applies the same criteria that deny finalized rows so the live
    line doesn't loop content the finalized view already filters out:
      - empty/whitespace,
      - a known Whisper hallucination (the "Продолжение следует…"-type stock
        phrases Whisper invents on music/silence), or
      - audio currently detected as Music while music transcription is disabled.
    """
    if not text or not text.strip():
        return True
    if srv.is_whisper_hallucination(text):
        return True
    try:
        if (srv._ts_get("audio_type") == "Music"
                and not srv.config.get("speech_type_detection", {}).get("transcribe_detected_music", False)):
            return True
    except Exception:
        pass
    return False


def _reset_caches_on_session_change():
    """Drop per-session, id-keyed caches when the session database rolls over."""
    if not srv._session_caches.changed(srv._ts_get("session_id")):
        return
    print("[SESSION] New session detected — clearing per-session caches", flush=True)
    try:
        srv.get_translation_cache().clear()
    except Exception as e:
        print(f"[SESSION] Could not clear translation cache: {e}", flush=True)
    _invalidate_entries_cache()
    srv._set_mt_baseline_label("")
    # Ids restart low in a new session database, so a carried-over retry count would be
    # spent on an unrelated caption.
    srv._live_translate_attempts.reset()


def emit_new_entries():
    """Emit combined transcription updates and audio levels to web clients"""
    update_interval = srv.config.get("web_server", {}).get("update_interval", 0.5)
    while True:
        if srv._server_shutting_down.is_set():
            return
        # Check if transcription is running - if not, send empty data to clear display
        is_running = srv._ts_get("running", False)
        _reset_caches_on_session_change()

        if not is_running:
            # Send empty data when stopped so frontend clears the display
            entries = []
            live_spoken = 0
            in_progress = ""
            in_progress_start = 0
            in_progress_end = 0
        else:
            # Get finalized entries from database (now includes id, timestamp, text, start_time, end_time)
            entries = get_new_entries()
            # Get in-progress text (not yet saved to DB)
            live_spoken = srv._ts_get("live_spoken_ms", 0)  # before the text, which may have grown since
            in_progress = srv._ts_get("live_text", "")
            in_progress_start = srv._ts_get("live_start", 0)
            in_progress_end = srv._ts_get("live_end", 0)


        # Convert entries to segment format with temporal data
        # entries format: (id, timestamp, text, start_time, end_time, confidence, needs_review, translated_text, translation_language, speech_type, denied, denied_reason, music_prob, marked)
        segments = []
        for entry in entries:
            seg = {
                "id": entry[0],
                "timestamp": entry[1],
                "text": entry[2],
                "start": entry[3],
                "end": entry[4],
                "completed": True,
            }
            # Include confidence data if available (new columns may be None for old DBs)
            if len(entry) > 5:
                seg["confidence"] = entry[5]
                seg["needs_review"] = bool(entry[6]) if entry[6] is not None else False
            if len(entry) > 9:
                seg["speech_type"] = entry[9]
            if len(entry) > 10:
                seg["denied"] = bool(entry[10]) if entry[10] is not None else False
            if len(entry) > 11:
                seg["denied_reason"] = entry[11]
            if len(entry) > 12:
                seg["music_prob"] = entry[12]
            if len(entry) > 13:
                seg["marked"] = bool(entry[13])
            segments.append(seg)

        # Stable key matching db.segment_id (TEXT). Done before the output-delay split
        # below so live + staged segments (same dict refs) both carry it.
        _attach_segment_ids(segments)

        # Build in-progress segment if there's text (suppressing hallucinated /
        # music live text so the root display doesn't loop it during songs)
        in_progress_segment = None
        if not _live_preview_suppressed(in_progress):
            in_progress_segment = {
                "text": in_progress,
                "start": in_progress_start,
                "end": in_progress_end,
                "completed": False,
                "segment_id": None,  # not yet persisted — no db row/segment_id
            }
            # Include word-level confidence for in-progress text
            live_words = srv._ts_get("live_word_confidences")
            if live_words:
                in_progress_segment["word_confidences"] = list(live_words) if hasattr(live_words, '__iter__') else []

        # Split segments into live and staged based on output delay setting
        delay_config = srv.config.get("corrections", {}).get("output_delay", {})
        delay_enabled = delay_config.get("enabled", False)
        delay_seconds = delay_config.get("delay_seconds", 7)
        staged_segments = []

        if delay_enabled and segments:
            # Rows are stamped with datetime.now(configured_timezone), so the age check
            # has to be taken in that same zone. Comparing a configured-zone string
            # against system-local now() puts every row either instantly live or
            # permanently staged, by exactly the offset between the two.
            now_ts = datetime.now(srv.configured_timezone).replace(tzinfo=None)
            live_segments = []
            for seg in segments:
                # Parse segment timestamp to check age
                try:
                    seg_ts = datetime.strptime(seg["timestamp"], "%Y-%m-%d %H:%M:%S")
                    age = (now_ts - seg_ts).total_seconds()
                    if age < delay_seconds:
                        # Still in delay window — staged
                        seg["staged"] = True
                        seg["delay_remaining"] = max(0, delay_seconds - age)
                        staged_segments.append(seg)
                    else:
                        live_segments.append(seg)
                except (ValueError, KeyError):
                    live_segments.append(seg)
            segments = live_segments

        # Emit single unified transcription update with new format
        emit_data = {
            "segments": segments,  # [{id, timestamp, text, start, end, completed}, ...]
            "in_progress_segment": in_progress_segment,  # {text, start, end, completed} or null
            # Keep backward compatibility with old format
            "entries": [(e[1], e[2]) for e in entries],  # [(timestamp, text), ...]
            "in_progress": in_progress,  # Current incomplete text or ""
            "is_running": is_running,
            "audio_type": srv._ts_get("audio_type"),  # "Speaking", "Music", or "Quiet"
            "detection_mode": srv._ts_get("detection_mode"),  # "panns" or "energy"
            "session_id": srv._ts_get("session_id"),  # stable per-session anchor
            "display_epoch": _current_display_epoch(),  # bumps on Clear all screens
        }
        if staged_segments:
            emit_data["staged_segments"] = staged_segments
        emit_data["delay_seconds"] = delay_seconds
        if delay_enabled:
            emit_data["delay_enabled"] = True
        emit_data["latency_mark"] = srv._screen_times.sent(
            srv._ts_get("db_name"), "text", [s["id"] for s in segments if not s.get("denied")],
            live_spoken if in_progress_segment and in_progress.strip() else 0, time.time())
        srv.socketio.emit("transcription_update", emit_data)

        # Emit audio level only if transcription is running
        is_running = srv._ts_get("running", False)
        if is_running:
            audio_level = srv._ts_get("audio_level")
            audio_db = srv._ts_get("audio_db")
            audio_energy = srv._ts_get("audio_energy")

            if audio_level is not None and audio_db is not None:
                try:
                    srv.socketio.emit(
                        "audio_level",
                        {
                            "level": audio_level,
                            "db": audio_db,
                            "energy": audio_energy if audio_energy is not None else 0,
                            "audio_type": srv._ts_get("audio_type"),
                            "detection_mode": srv._ts_get("detection_mode"),
                            "audio_tag": srv._ts_get("audio_tag"),
                            "music_prob": srv._ts_get("music_prob"),
                        },
                    )
                except Exception as emit_error:
                    print(f"[AUDIO-DEBUG] {time.strftime('%H:%M:%S')} - EMIT FAILED: {emit_error}", flush=True)

        srv._service_phase_tick(is_running)

        try:
            srv.socketio.sleep(update_interval)  # Emit updates based on config
        except Exception as sleep_error:
            print(f"[AUDIO-DEBUG] {time.strftime('%H:%M:%S')} - SLEEP FAILED: {sleep_error}", flush=True)


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    socketio.on("connect")(handle_connect)
    socketio.on("disconnect")(handle_disconnect)
    socketio.on("caption_shown")(handle_caption_shown)
    socketio.on("request_all_entries")(handle_request_all_entries)
    socketio.on("request_all_translation_entries")(handle_request_all_translation_entries)
    socketio.on("submit_correction")(handle_submit_correction)
    socketio.on("mark_reviewed")(handle_mark_reviewed)
    socketio.on("submit_translation_correction")(handle_translation_correction)
    socketio.on("select_translation_alternative")(handle_select_translation_alternative)
    socketio.on("join_audio_stream")(handle_join_audio_stream)
    socketio.on("leave_audio_stream")(handle_leave_audio_stream)
    socketio.on("join_audio_stream_hq")(handle_join_audio_stream_hq)
    socketio.on("leave_audio_stream_hq")(handle_leave_audio_stream_hq)
    socketio.on("join_tts_audio")(handle_join_tts_audio)
    socketio.on("leave_tts_audio")(handle_leave_tts_audio)
    socketio.on("toggle_delay")(handle_toggle_delay)
    socketio.on("set_delay_seconds")(handle_set_delay_seconds)
    socketio.on("approve_staged")(handle_approve_staged)
    socketio.on("discard_staged")(handle_discard_staged)
    socketio.on("set_segment_denied")(handle_set_segment_denied)
    socketio.on("set_segment_marked")(handle_set_segment_marked)
