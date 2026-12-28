"""A session's database and audio files: opening, closing, exporting and tidying up.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import re
import sqlite3
import tempfile
import time
from datetime import datetime
from sys import platform
from time import sleep

from stt import formatting as _formatting
from stt.config_utils import SUPPORTED_AUDIO_FORMATS, SUPPORTED_VIDEO_FORMATS
from stt.db_maintenance import (
    checkpoint_and_release as _db_checkpoint_and_release,
    sweep_orphaned_sidecars as _db_sweep_sidecars,
)
from stt.formatting import convert_db_to_translation_srt
from stt.service_phase import ensure_tables as _service_phase_ensure_tables
from stt.session_meta import (
    is_offloaded as _translation_is_offloaded,
    write_session_meta as _write_session_meta,
)
from stt.translation_attempts import missing_attempt_columns as _missing_attempt_columns

srv: Any = None


def _set_asr_row_stamp(db_connection, label):
    """Make new rows carry ``label`` as asr_model, or nothing when it is None.

    A trigger rather than an addition to the INSERT statements: there are nineteen
    of those with nineteen different column lists — the segment batch, the phrase
    timeout, the stop flush, and a denied variant of each — and an approach that has
    to touch all nineteen is one that silently misses the twentieth when it is
    added. A trigger cannot be bypassed by a writer that does not know about it.

    Called with None at session start, so rows stay NULL while the session's own
    model is transcribing and the value lives once in session_meta. Called with a
    label after a hot reload, so every row from that point says what changed. The
    boundary between the two is then visible in the rows themselves.
    """
    cursor = db_connection.cursor()
    cursor.execute("DROP TRIGGER IF EXISTS stamp_asr_model")
    if label:
        cursor.execute(
            "CREATE TRIGGER stamp_asr_model AFTER INSERT ON transcriptions"
            " WHEN NEW.asr_model IS NULL"
            " BEGIN UPDATE transcriptions SET asr_model = '%s' WHERE id = NEW.id; END"
            % label.replace("'", "''")
        )
    db_connection.commit()


def initialize_database(session_config=None):
    """Initialize database only when transcription starts (lazy loading)

    ``session_config`` is the config this session actually runs on. The worker
    process is reused across Start/Stop cycles and reloads config from disk at
    each session start, so its module-level `config` is whatever was on disk when
    the process spawned — every setting read here must come from the session's
    own config or the database is created (and described) from a stale one.
    """

    if srv.db_initialized:
        return srv.db_name

    cfg = session_config or srv.config

    # Get custom database path from config or use default
    custom_db_path = cfg.get("database", {}).get("path", "").strip()
    path_format = cfg.get("database", {}).get("path_format", "").strip() or "%Y/%m"
    now = datetime.now()
    formatted_path = now.strftime(path_format)

    if custom_db_path:
        # Use custom base path + path_format subdirectory
        folder_name = os.path.join(custom_db_path, formatted_path)
        print(f"[OK] Using custom database path: {folder_name}")
    else:
        # Use default base path (under APP_DIR) + path_format subdirectory so compiled
        # builds keep the DB in ~/.stt instead of the launch directory.
        folder_name = os.path.join(srv.BACKUP_DIR, formatted_path)
        print(f"[OK] Using default database path: {folder_name}")

    # Create the folder if it doesn't exist
    os.makedirs(folder_name, exist_ok=True)
    # Make the DB directory tree readable/traversable by all users (consumers read these)
    srv.make_dirs_world_readable(folder_name, custom_db_path or srv.BACKUP_DIR)

    # Create database file path with configurable format (using Python strftime format)
    filename_format = cfg.get("database", {}).get(
        "filename_format", ""
    ).strip() or "%Y-%m-%d_%H%M%S"

    # Validate that format includes time component for unique per-session databases
    if not any(time_fmt in filename_format for time_fmt in ["%H", "%M", "%S"]):
        print(f"[WARNING] Database filename_format '{filename_format}' does not include time component.")
        print("[WARNING] This may cause sessions on the same day to share a database.")
        print("[WARNING] Using default format: %Y-%m-%d_%H%M%S for unique per-session databases.")
        filename_format = "%Y-%m-%d_%H%M%S"

    now = datetime.now()

    # Use strftime directly with user's format
    formatted_filename = now.strftime(filename_format)

    # Get custom filename prefix or use default
    filename_prefix = cfg.get("database", {}).get("filename_prefix", "").strip()
    if filename_prefix:
        srv.db_name = os.path.join(
            folder_name, f"{formatted_filename}_{filename_prefix}.db"
        )
        print(
            f"[OK] Using custom database filename: {formatted_filename}_{filename_prefix}.db"
        )
    else:
        srv.db_name = os.path.join(folder_name, f"{formatted_filename}.db")
        print(
            f"[OK] Using default database filename: {formatted_filename}.db"
        )

    print(f"[OK] Initializing database: {srv.db_name}")

    try:
        # Use context manager for database connection
        with sqlite3.connect(srv.db_name) as db_connection:
            db_cursor = db_connection.cursor()

            # Enable WAL mode for better concurrent read/write performance
            # WAL (Write-Ahead Logging) allows simultaneous reads while writing
            db_cursor.execute("PRAGMA journal_mode=WAL")
            db_cursor.execute("PRAGMA synchronous=NORMAL")  # Faster writes, still safe

            # Create the table if it doesn't exist (with start_time, end_time for temporal ordering)
            db_cursor.execute(
                """CREATE TABLE IF NOT EXISTS transcriptions (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, text TEXT, start_time REAL DEFAULT 0, end_time REAL DEFAULT 0)"""
            )

            # Create index on timestamp for faster ORDER BY queries
            db_cursor.execute(
                """CREATE INDEX IF NOT EXISTS idx_timestamp ON transcriptions(timestamp DESC)"""
            )

            # Migration: Check if id column exists, add it if missing
            db_cursor.execute("PRAGMA table_info(transcriptions)")
            columns = [row[1] for row in db_cursor.fetchall()]
            if "id" not in columns:
                print("[DB] Migrating database: adding id column...")
                # SQLite doesn't support ALTER TABLE ADD COLUMN with PRIMARY KEY
                # So we need to recreate the table (wrapped in transaction for safety)
                try:
                    db_cursor.execute("BEGIN")
                    db_cursor.execute(
                        """CREATE TABLE transcriptions_new (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, text TEXT)"""
                    )
                    db_cursor.execute(
                        """INSERT INTO transcriptions_new (timestamp, text) SELECT timestamp, text FROM transcriptions"""
                    )
                    db_cursor.execute("""DROP TABLE transcriptions""")
                    db_cursor.execute(
                        """ALTER TABLE transcriptions_new RENAME TO transcriptions"""
                    )
                    # Recreate index
                    db_cursor.execute(
                        """CREATE INDEX IF NOT EXISTS idx_timestamp ON transcriptions(timestamp DESC)"""
                    )
                    db_connection.commit()
                    print("[DB] OK: Migration complete")
                except Exception:
                    db_connection.rollback()
                    raise

            # Migration: Check if start_time/end_time columns exist, add them if missing
            db_cursor.execute("PRAGMA table_info(transcriptions)")
            columns = [row[1] for row in db_cursor.fetchall()]
            if "start_time" not in columns:
                print("[DB] Migrating database: adding start_time and end_time columns...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN start_time REAL DEFAULT 0")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN end_time REAL DEFAULT 0")
                db_connection.commit()
                print("[DB] OK: Migration complete (added temporal columns)")

            # Migration: Add corrections-related columns
            db_cursor.execute("PRAGMA table_info(transcriptions)")
            columns = [row[1] for row in db_cursor.fetchall()]
            if "confidence" not in columns:
                print("[DB] Migrating database: adding corrections columns (confidence, original_text, corrected_by, needs_review)...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN confidence REAL DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN original_text TEXT DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN corrected_by TEXT DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN needs_review INTEGER DEFAULT 0")
                db_cursor.execute("CREATE INDEX IF NOT EXISTS idx_needs_review ON transcriptions(needs_review) WHERE needs_review = 1")
                db_connection.commit()
                print("[DB] OK: Migration complete (added corrections columns)")

            if "translated_text" not in columns:
                print("[DB] Migrating database: adding translation columns (translated_text, translation_language)...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN translated_text TEXT DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN translation_language TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added translation columns)")

            if "speech_type" not in columns:
                print("[DB] Migrating database: adding speech_type column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN speech_type TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added speech_type column)")

            if "audio_tag" not in columns:
                print("[DB] Migrating database: adding audio_tag column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN audio_tag TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added audio_tag column)")

            if "music_prob" not in columns:
                print("[DB] Migrating database: adding music_prob column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN music_prob REAL DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added music_prob column)")

            if "denied" not in columns:
                # `denied` is a UI visibility/hide flag (0 = visible, 1 = hidden from
                # the transcript view); toggled by handle_set_segment_denied.
                print("[DB] Migrating database: adding denied column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN denied INTEGER DEFAULT 0")
                db_connection.commit()
                print("[DB] OK: Migration complete (added denied column)")

            # Schema v2: additive columns for the downstream consumer (epoch-ms ordering,
            # per-word timing/confidence, partial/final flag, source language, segment pairing).
            # All nullable / defaulted so old .db files and readers keep working unchanged.
            db_cursor.execute("PRAGMA table_info(transcriptions)")
            columns = [row[1] for row in db_cursor.fetchall()]
            if "ts_ms" not in columns:
                print("[DB] Migrating database: adding ts_ms column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN ts_ms INTEGER DEFAULT NULL")
                db_cursor.execute("CREATE INDEX IF NOT EXISTS idx_ts_ms ON transcriptions(ts_ms)")
                db_connection.commit()
                print("[DB] OK: Migration complete (added ts_ms column)")
            if "words_json" not in columns:
                print("[DB] Migrating database: adding words_json column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN words_json TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added words_json column)")
            if "is_final" not in columns:
                print("[DB] Migrating database: adding is_final column...")
                # 1 = finalized (all existing rows are finals); 0 = partial hypothesis
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN is_final INTEGER DEFAULT 1")
                db_connection.commit()
                print("[DB] OK: Migration complete (added is_final column)")
            if "partial_seq" not in columns:
                print("[DB] Migrating database: adding partial_seq column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN partial_seq INTEGER DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added partial_seq column)")
            if "source_language" not in columns:
                print("[DB] Migrating database: adding source_language column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN source_language TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added source_language column)")
            if "segment_id" not in columns:
                print("[DB] Migrating database: adding segment_id column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN segment_id TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added segment_id column)")
            if "words_source" not in columns:
                # ASR backend that produced the row (faster_whisper/whisper/...). Makes a
                # NULL words_json interpretable: 'whisper' emits no per-word data, so NULL
                # is expected there, vs 'faster_whisper' where NULL would be unexpected.
                print("[DB] Migrating database: adding words_source column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN words_source TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added words_source column)")
            if "session_id" not in columns:
                # Stable per-session id (the .db filename stem) on every row, so the
                # consumer can anchor socket<->db and group rows by session.
                print("[DB] Migrating database: adding session_id column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN session_id TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added session_id column)")
            if "denied_reason" not in columns:
                # Why the row was denied: 'hallucination', 'cjk', 'cjk_shadow', 'short', 'dup'.
                # NULL means the row is a normal visible segment.
                print("[DB] Migrating database: adding denied_reason column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN denied_reason TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added denied_reason column)")
            if "marked" not in columns:
                # Manual operator bookmark (0 = normal, 1 = marked). Set from the
                # corrections page so a segment can be found again later; unrelated
                # to needs_review (the low-confidence review queue).
                print("[DB] Migrating database: adding marked column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN marked INTEGER DEFAULT 0")
                db_cursor.execute("CREATE INDEX IF NOT EXISTS idx_marked ON transcriptions(marked) WHERE marked = 1")
                db_connection.commit()
                print("[DB] OK: Migration complete (added marked column)")
            if "translation_ts_ms" not in columns:
                # Epoch-ms when translated_text was written. Translation arrives via a
                # later async UPDATE, so the row's ts_ms alone can't reproduce the
                # source-vs-translation timing a live consumer experienced.
                print("[DB] Migrating database: adding translation_ts_ms column...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN translation_ts_ms INTEGER DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added translation_ts_ms column)")
            if "asr_model" not in columns:
                # What produced this row, per row rather than per session. The session
                # records what was *configured*; a caption records what actually ran,
                # and the two part company exactly where it matters. A session set to
                # translate with the LLM still contains NMT rows wherever the LLM
                # declined a caption, and nothing distinguished them — so measuring an
                # LLM change against a past service compared it against the other
                # model's output on precisely the rows the two disagree about.
                print("[DB] Migrating database: adding model provenance columns...")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN asr_model TEXT DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN mt_engine TEXT DEFAULT NULL")
                db_cursor.execute("ALTER TABLE transcriptions ADD COLUMN mt_model TEXT DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added asr_model, mt_engine, mt_model columns)")
            _attempt_cols = _missing_attempt_columns(set(columns))
            if _attempt_cols:
                # How a caption got its translation: how many tries, and whether the
                # live loop or the backfill finally managed it. See
                # stt.translation_attempts.
                print("[DB] Migrating database: adding translation attempt columns...")
                for _col, _kind in _attempt_cols:
                    db_cursor.execute(f"ALTER TABLE transcriptions ADD COLUMN {_col} {_kind} DEFAULT NULL")
                db_connection.commit()
                print("[DB] OK: Migration complete (added mt_attempts, mt_via columns)")

            # A row's asr_model is left NULL while the session's own model is the one
            # transcribing, because session_meta already records that and repeating it
            # per row is the same string written a thousand times (160 KB on a 3,500-row
            # service). It is stamped only after a hot reload changes the model, so a
            # value means "not what the session started with" — see
            # _set_asr_row_stamp(), which installs the trigger at that point.
            try:
                _set_asr_row_stamp(db_connection, None)
            except Exception as _asr_err:
                print(f"[DB] WARNING: could not prepare the ASR row stamp ({_asr_err})")

            # Service-phase tables. Created here, inside the init transaction, so the
            # detector's tick (which runs in the web process, on its own connection)
            # never races a CREATE against the writer. Empty tables are harmless on a
            # session where the feature is disabled.
            try:
                _service_phase_ensure_tables(db_connection)
            except Exception as _sp_err:
                print(f"[DB] WARNING: service phase tables unavailable ({_sp_err})")

            # Insert a blank first entry with default values
            default_timestamp = " "
            default_text = " "
            db_cursor.execute(
                "INSERT INTO transcriptions (timestamp, text) VALUES (?, ?)",
                (default_timestamp, default_text),
            )
            db_connection.commit()

        srv.db_initialized = True
        # Make the DB file (and any WAL/SHM sidecars) readable by all users
        srv.make_db_world_readable(srv.db_name)

        # Record which models and decode settings produced this session, so a
        # transcript reviewed weeks later can be attributed to the transcription
        # or the translation stage instead of being unattributable once the server
        # is restarted or retuned. Written after the init transaction closes so
        # there is only ever one writer, and non-fatal by contract: a session must
        # start even when provenance can't be recorded.
        if srv._session_meta_enabled(cfg):
            _session_provenance = srv._current_session_meta(cfg)
            if _write_session_meta(srv.db_name, _session_provenance):
                print(f"[DB] OK: Recorded session provenance ({len(_session_provenance)} settings)")
            # When translation is offloaded, the remote's model is the one that
            # translates — fetch it over the network off-thread so a slow or
            # unreachable remote can't delay the start of transcription.
            if _translation_is_offloaded(cfg.get("live_translation", {})):
                srv._record_remote_provenance_async(srv.db_name)
        # Stable per-session id = the .db filename stem (e.g. 2026-06-22_183007).
        # Stored on every row and emitted top-level on every socket payload so the
        # consumer can anchor socket<->db by exact match; re-derived each session.
        srv.live_session_id = os.path.splitext(os.path.basename(srv.db_name))[0]
        # Store database name + session id in shared state for web server access
        srv.transcription_state["db_name"] = srv.db_name
        srv.transcription_state["session_id"] = srv.live_session_id
        print("[OK] Database initialized successfully")

        return srv.db_name
    except Exception as e:
        print(f"[ERROR] Failed to initialize database: {e}")
        # Clean up database file if initialization failed
        if srv.db_name and os.path.exists(srv.db_name):
            try:
                os.unlink(srv.db_name)
            except OSError:
                pass
        raise


def extract_audio_from_file(file_path):
    """
    Extract audio from video/audio file using pydub.
    Converts to WAV 16kHz mono for transcription.

    Args:
        file_path: Path to audio/video file

    Returns:
        Path to converted WAV file
    """
    temp_wav = None
    try:
        # Get file extension
        ext = os.path.splitext(file_path)[1].lower().replace(".", "")

        # Load file
        srv._lazy_import_audio()
        if ext in SUPPORTED_VIDEO_FORMATS + SUPPORTED_AUDIO_FORMATS:
            audio = srv.AudioSegment.from_file(file_path, format=ext)
        else:
            audio = srv.AudioSegment.from_file(file_path)

        # Convert to WAV 16kHz mono
        audio = audio.set_frame_rate(16000)
        audio = audio.set_channels(1)

        # Save as WAV with proper cleanup
        temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav.close()  # Close the file handle before pydub writes to it
        audio.export(temp_wav.name, format="wav")

        return temp_wav.name

    except Exception as e:
        # Clean up temp file if it exists
        if temp_wav and os.path.exists(temp_wav.name):
            try:
                os.unlink(temp_wav.name)
            except OSError:
                pass
        raise Exception(f"Failed to extract audio: {e!s}") from e


def _word_highlighting_config_path():
    return os.path.join(srv.CONFIG_DIR, "word_highlighting.json")


def convert_db_to_srt(db_path):
    """Convert a Transcriptions.db to SRT (plus HTML export if enabled in settings)."""
    # Reload config to get fresh settings (global config may be stale)
    html_enabled = srv.load_config().get("database", {}).get("html_enabled", True)
    return _formatting.convert_db_to_srt(db_path, html_enabled=html_enabled, highlight_config_path=_word_highlighting_config_path())


def convert_db_to_html(db_path):
    """Convert a Transcriptions.db to HTML with word highlighting."""
    return _formatting.convert_db_to_html(db_path, highlight_config_path=_word_highlighting_config_path())


def _open_db_writer():
    """Open a short-lived writer connection to the active session database.

    The caller MUST hold ``_db_lock`` so these UI-triggered writes serialize
    against the transcription thread's persistent-connection writes instead of
    racing them. A long ``busy_timeout`` is also set as defense-in-depth so a
    concurrent writer waits rather than failing immediately with
    "database is locked". Returns ``None`` if there is no active DB.
    """
    current_db_name = srv.transcription_state.get("db_name")
    if not current_db_name or not os.path.exists(current_db_name):
        return None
    conn = sqlite3.connect(current_db_name, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _new_session_audio_path(process_config):
    """Path for this session's .wav recording, or None if backup is off.

    Shared by session start and the mid-run reset: a reset ends one recording
    and begins another, because stt/session_cleanup.py pairs recordings to
    databases by timestamp proximity and a recording spanning two databases
    would attach to only one of them.
    """
    backup_config = process_config.get("audio_backup", {})
    # Support both the old "enabled" key and the newer "wav_enabled".
    if not backup_config.get("wav_enabled", backup_config.get("enabled", False)):
        return None
    try:
        now = datetime.now(srv.configured_timezone)
        base_dir = backup_config.get("base_directory", "").strip() or srv.BACKUP_DIR
        path_format = backup_config.get("path_format", "").strip() or "%Y/%m"
        full_dir_path = os.path.join(base_dir, now.strftime(path_format))
        os.makedirs(full_dir_path, exist_ok=True)

        filename_format = backup_config.get("filename_format", "").strip() or "%Y-%m-%d_%H%M%S"
        filename_prefix = backup_config.get("filename_prefix", "")
        stamp = now.strftime(filename_format)
        session_filename = f"{stamp}_{filename_prefix}.wav" if filename_prefix else f"{stamp}.wav"
        path = os.path.join(full_dir_path, session_filename)
        print(f"[BACKUP] Full session file initialized: {path}")
        return path
    except Exception as e:
        print(f"[WARNING] Failed to initialize session audio file: {e}")
        return None


def _open_session_db(process_config):
    """Create the next session database and a worker connection to it.

    Returns (db_path, connection, cursor). ``db_initialized`` is cleared first
    because initialize_database early-returns on it and would otherwise hand
    back the previous session's path — and it is the WORKER's copy of that
    global that decides, not the web process's.
    """

    srv.db_initialized = False
    db_path = initialize_database(process_config)

    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=30000")
    # This connection (re)creates the WAL/SHM sidecars — keep them readable
    # alongside the .db, as the rest of the archive is.
    srv.make_db_world_readable(db_path)
    return db_path, conn, cursor


def _finalize_session_audio(session_audio_file, session_audio_written, source):
    """Rewrite the session recording's WAV header with its real length.

    Audio is appended raw as it arrives, so the header written at the start
    still claims the length the file had then. Without this pass the file is
    complete but declares the wrong size and many players refuse it.

    Shared by the stop path and the mid-run session reset: a reset ends one
    recording and begins another, and the first is no less finished than the
    last one just because the microphone kept running.
    """
    if not (session_audio_file and session_audio_written):
        return
    try:
        with open(session_audio_file, "rb") as f:
            data = f.read()

        # Skip the stale 44-byte header and let AudioData write a correct one.
        audio_data = srv.sr.AudioData(data[44:], source.SAMPLE_RATE, source.SAMPLE_WIDTH)
        with open(session_audio_file, "wb") as f:
            f.write(audio_data.get_wav_data())

        print(f"[BACKUP] Full session audio finalized: {session_audio_file}")
    except Exception as e:
        print(f"[WARNING] Failed to finalize session audio header: {e}")


def _close_session_db(persistent_db_conn, persistent_db_cursor, db_path):
    """Hand the current session database off and close the worker's connection.

    Order matters and is load-bearing. The path is cleared from shared state
    FIRST so the web process opens no new connections against it, then we wait
    out any iteration already in flight: emit_translated_entries reads row ids
    from one database and writes translations back seconds later, so closing
    underneath it would land a translation for the old row N on the new row N.

    Then the WAL is folded into the main file (TRUNCATE) and the connection
    closed. WAL/SHM removal is deliberately left to _export_and_retire_session,
    because export reopens the database and recreates them.
    """
    if not persistent_db_conn:
        print("[DB-CLEANUP] persistent_db_conn is None, skipping cleanup", flush=True)
        return
    try:
        print(f"[DB-CLEANUP] saved_db_path = {db_path}", flush=True)

        with srv._transcription_state_lock:
            srv.transcription_state["db_name"] = None
            srv.transcription_state["session_id"] = None
        print("[DB-CLEANUP] Cleared db_name from state (prevents new connections)", flush=True)

        # emit_new_entries runs every 0.5s; a second covers an iteration in flight.
        sleep(1)
        print("[DB-CLEANUP] Waited for web server thread to release connections", flush=True)

        try:
            result = persistent_db_cursor.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            print(f"[DB-CLEANUP] WAL checkpoint completed: {result.fetchone()}", flush=True)
        except Exception as checkpoint_error:
            print(f"[DB-CLEANUP] WAL checkpoint failed: {checkpoint_error}", flush=True)

        persistent_db_conn.close()
        print("[DB-CLEANUP] Database connection closed", flush=True)
    except Exception as e:
        print(f"[DB-CLEANUP] Error closing DB connection: {e}", flush=True)
        import traceback
        traceback.print_exc()


def _export_and_retire_session(session_db_name):
    """Write a finished session's exports, then retire its WAL/SHM sidecars.

    Everything a session needs after its rows stop arriving and before its
    files are handed anywhere else. Shared by the stop path and the mid-run
    session reset so the two cannot drift — the reset deliberately does NOT
    call the file mover afterwards, so a service is never delivered in halves.

    Config is re-read here rather than passed in: a session can run for hours
    and the export toggles may have been changed since it started.
    """
    if not session_db_name:
        return

    # Check if SRT generation is enabled (reload config for fresh settings)
    fresh_config = srv.load_config()
    srt_enabled = fresh_config.get("database", {}).get("srt_enabled", True)
    html_enabled = fresh_config.get("database", {}).get("html_enabled", True)
    if srt_enabled:
        try:
            print(f"[SRT] Converting session database to SRT: {session_db_name}")
            srt_result = convert_db_to_srt(session_db_name)
            if srt_result:
                print("[SRT] Successfully created SRT file")
            else:
                print("[SRT] No SRT file created (no valid entries or error)")
        except Exception as e:
            print(f"[SRT] Error during SRT conversion: {e}")
    else:
        print("[SRT] SRT generation disabled in settings")
        # Generate HTML separately if SRT is disabled but HTML is enabled
        if html_enabled:
            try:
                print(f"[HTML] Generating HTML file: {session_db_name}")
                convert_db_to_html(session_db_name)
            except Exception as e:
                print(f"[HTML] Error during HTML generation: {e}")

    # Generate translation SRT if enabled
    trans_srt_enabled = fresh_config.get("live_translation", {}).get("srt_enabled", True)
    if trans_srt_enabled and fresh_config.get("live_translation", {}).get("enabled", False):
        try:
            print(f"[SRT-TRANSLATION] Converting translations to SRT: {session_db_name}")
            trans_srt_result = convert_db_to_translation_srt(session_db_name)
            if trans_srt_result:
                print("[SRT-TRANSLATION] Successfully created translation SRT file")
            else:
                print("[SRT-TRANSLATION] No translation SRT created (no translated entries)")
        except Exception as e:
            print(f"[SRT-TRANSLATION] Error: {e}")

    # NOW retire the WAL/SHM sidecars, after SRT conversion:
    # that opens its own connection, which recreates them.
    #
    # This used to unlink both files directly. It was safe here
    # because a TRUNCATE checkpoint had already run, but it is
    # the wrong pattern to have lying around — deleting a WAL
    # that has not been checkpointed discards committed rows.
    # The shared helper folds the WAL in first and lets SQLite
    # remove it, so no caller can copy the unsafe shape.
    print("[WAL-CLEANUP] Retiring WAL/SHM files after SRT conversion...", flush=True)
    # The reason is printed with the failure. Without it this line read the same whether the
    # database was busy for a moment or this process had stopped being able to open it at
    # all — and the second is what happened, once a night, for as long as anyone looked.
    _wal_cleanup_errors = []
    if _db_checkpoint_and_release(session_db_name,
                                  on_error=lambda _p, e: _wal_cleanup_errors.append(
                                      f"{type(e).__name__}: {e}")):
        print("[WAL-CLEANUP] Sidecars retired", flush=True)
    else:
        why = f" ({_wal_cleanup_errors[0]})" if _wal_cleanup_errors else ""
        print(f"[WAL-CLEANUP] Sidecars still present{why}; the startup "
              "sweep will retry", flush=True)


def _kill_stray_ffmpeg(source, pid=None):
    """Kill an ffmpeg this audio source may have left behind. Best effort.

    Scoped to our own process — never a system-wide "taskkill /IM ffmpeg.exe", which
    would also kill an unrelated job such as a concurrent file transcription.

    ``pid`` must be captured *before* ``source.stop()``: stop() clears the handle, so
    reading it afterwards finds None and the Windows branch has nothing to kill. The
    stray this exists for is rare but permanent — a capture stream that stalls is
    respawned, and a respawn racing teardown could leave an ffmpeg nobody holds,
    appending to its .ts file until the machine is rebooted.
    """
    import subprocess as sp
    if pid is None:
        proc = getattr(source, "process", None)
        pid = getattr(proc, "pid", None) if proc else None
    try:
        if platform.startswith("win"):
            if pid:
                sp.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True, timeout=2)
                print(f"[STOP] OK: Killed ffmpeg PID {pid}")
            else:
                print("[STOP] No ffmpeg PID tracked; skipping kill to avoid taking down "
                      "unrelated ffmpeg")
        elif getattr(source, "device_name", None):
            sp.run(["pkill", "-9", "-f", f"ffmpeg.*{re.escape(source.device_name)}"],
                   capture_output=True, timeout=2)
            print(f"[STOP] OK: Sent kill for ffmpeg using {source.device_name}")
    except Exception as e:
        print(f"[STOP] kill fallback failed: {e}")


def _sidecar_sweep_dirs():
    """Directories a session database can live in: the backup tree and any
    configured custom database path."""
    dirs = [srv.BACKUP_DIR]
    custom = (srv.config.get("database", {}).get("path") or "").strip()
    if custom:
        dirs.append(custom)
    return [d for d in dirs if d and os.path.isdir(d)]


def sweep_db_sidecars():
    """Retire -wal/-shm files left beside finished session databases.

    They survive when the *process* is stopped mid-session: the shutdown handler
    terminates the worker before it reaches its own end-of-session checkpoint,
    so the sidecars are never retired and nothing sweeps them afterwards. A
    service restart (an auto-update, say) landing mid-session is the usual cause,
    which is why it happens only sometimes.

    Never touches the live session, and never deletes a WAL — see
    stt/db_maintenance.py for why that distinction matters.
    """
    try:
        active = None
        try:
            active = srv.transcription_state.get("db_name") if srv.transcription_state else None
        except Exception:
            pass  # a torn-down state proxy is not a reason to skip housekeeping

        result = _db_sweep_sidecars(
            _sidecar_sweep_dirs(),
            skip_paths=[p for p in (active,) if p],
            # A session that stopped moments ago may still be having its SRT
            # written by another thread; leave it for the next sweep.
            min_age_s=srv.SIDECAR_SWEEP_MIN_AGE_S,
        )
        if result["scanned"]:
            print(f"[WAL-SWEEP] {result['cleaned']} cleaned, "
                  f"{result['skipped_active']} active, {result['skipped_recent']} recent, "
                  f"{result['failed']} failed", flush=True)
        return result
    except Exception as e:
        print(f"[WAL-SWEEP] Sweep failed: {e}", flush=True)
        return {"scanned": 0, "cleaned": 0, "skipped_active": 0,
                "skipped_recent": 0, "failed": 0, "errors": [str(e)]}


def _sweep_db_sidecars_startup():
    """Sweep at startup, then once more after the age guard can have expired.

    A restart that interrupts a session leaves that session's sidecars behind,
    and the immediate sweep deliberately skips it as "too recent" — it may still
    be having its SRT written. Without a second pass those files would wait for
    the *next* restart, which on a machine that runs for days is no cure at all.
    One delayed retry closes that without a scheduler.
    """
    sweep_db_sidecars()
    sleep(srv.SIDECAR_SWEEP_RETRY_S)
    sweep_db_sidecars()


def cleanup_old_partials():
    """Retention valve for partial snapshots: delete is_final=0 rows from session
    databases older than database.partials_retention_days (0 = keep forever).
    Final rows are never touched, so long-term archives shrink while recent
    sessions stay replay-complete."""
    try:
        db_cfg = srv.load_config().get("database", {})
        retention_days = db_cfg.get("partials_retention_days", 0)
        if not retention_days or retention_days <= 0:
            return
        base_dirs = [srv.BACKUP_DIR]
        custom_base = (db_cfg.get("path", "") or "").strip()
        if custom_base and os.path.abspath(custom_base) != os.path.abspath(srv.BACKUP_DIR):
            base_dirs.append(custom_base)
        cutoff = time.time() - retention_days * 86400
        cleaned = 0
        for base in base_dirs:
            if not os.path.isdir(base):
                continue
            for root, _dirs, files in os.walk(base):
                for fname in files:
                    if not fname.endswith(".db"):
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        if os.path.getmtime(fpath) >= cutoff:
                            continue
                        with sqlite3.connect(fpath) as _conn:
                            _cur = _conn.execute(
                                "DELETE FROM transcriptions WHERE COALESCE(is_final, 1) = 0"
                            )
                            if _cur.rowcount > 0:
                                _conn.commit()
                                cleaned += _cur.rowcount
                    except Exception:
                        continue  # Locked/foreign .db files are not ours to touch
        if cleaned:
            print(f"[PARTIALS] Retention cleanup removed {cleaned} partial rows from sessions older than {retention_days} days", flush=True)
    except Exception as _cleanup_err:
        print(f"[PARTIALS] Retention cleanup failed: {_cleanup_err}", flush=True)


def _reclaim_data_dir():
    """Give a user's data dir back to them when this server runs as root.

    A User=root service with the user's HOME writes config, sessions and models as root,
    and a later start as the user cannot save its config or repair a model. Only what
    earlier runs left is fixed; this run's own files are handed back next start. A no-op
    for a non-root server and for a data dir root owns. See stt/owner_exec.py.
    """
    if srv.DEMO:
        return
    try:
        from stt import owner_exec as _owner_exec
        owner = _owner_exec.foreign_owner(srv.APP_DIR, via_parent=True)
        if owner is not None:
            _owner_exec.reclaim(srv.APP_DIR, owner)
    except Exception as e:  # never let housekeeping take the server down
        print(f"[OWNER] Could not reclaim the data dir: {e}", flush=True)
