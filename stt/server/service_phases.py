"""Working out which part of the service is on, live.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sqlite3
import time
from datetime import datetime

from stt.coercion import coerce_float
from stt.phase_profiles import (
    DEFAULT_PROFILE as _phase_default_profile,
    load_profile as _phase_load_profile,
    merge_config as _phase_merge_config,
    profile_path as _phase_profile_path,
    select_profile as _phase_select_profile,
)
from stt.phase_rules import load_rules as _phase_rules_load
from stt.service_phase import (
    analyze as _service_phase_analyze,
    load_corrections as _service_phase_corrections,
    read_rows as _service_phase_rows,
    save_analysis as _service_phase_save,
)
from stt.session_meta import write_missing as _session_meta_write_missing

srv: Any = None


def _service_phase_session_db():
    """Path of the session database the detector should read, or None."""
    try:
        return srv._ts_get("db_name")
    except Exception:
        return None


def _service_phase_first_sunday(db_path):
    """Whether this session's date is a first Sunday — communion's usual slot.

    Derived from the session filename (``%Y-%m-%d_%H%M%S.db``) rather than today's date,
    so reviewing an old session doesn't get scored against the calendar it is read on.
    Only ever raises the confidence of a communion label; it never creates one, because
    the exceptions the operator named — Passover, Good Friday — are real and frequent.
    """
    try:
        stamp = os.path.basename(db_path or "")[:10]
        d = datetime.strptime(stamp, "%Y-%m-%d").date()
        return d.weekday() == 6 and d.day <= 7
    except Exception:
        return False


def _service_phase_config():
    # The machine's own settings with this service type's on top: bin width and dominance
    # describe this machine's audio, how long a sermon runs describes this service.
    return _phase_merge_config(srv.config.get("service_phase", {}) or {},
                               _service_phase_profile())


def _service_phase_profile_name():
    """The profile this session is being judged by, decided once at Start."""
    return srv._service_phase_profile_state.get("name") or _phase_default_profile


def _service_phase_choose_profile(started_at=None):
    """Pick the profile for a service starting now, and remember it for the session.

    By day and time, so nobody has to remember to choose one; an operator's override in the
    config wins, for the week the calendar is wrong about.
    """
    cfg = srv.config.get("service_phase", {}) or {}
    when = datetime.fromtimestamp(started_at or time.time())
    name = _phase_select_profile(cfg.get("profiles") or [], when,
                                 override=str(cfg.get("profile") or ""))
    srv._service_phase_profile_state["name"] = name
    return name


def _service_phase_profile():
    """The rules and numbers for this kind of service, re-read when its file changes.

    Reading a small JSON file every 20 seconds is nothing next to re-deriving the session,
    and the alternative — caching by name — means an operator who fixes a rule mid-service
    has to restart the server to see it, on the one machine that must not be restarted
    mid-service. So the cache key is the file's mtime, which costs a stat.
    """
    name = _service_phase_profile_name()
    path = _phase_profile_path(srv.CONFIG_DIR, name)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    state = srv._service_phase_profile_state
    if state.get("profile") is not None and state.get("path") == path \
            and state.get("mtime") == mtime:
        return state["profile"]
    try:
        profile = _phase_load_profile(srv.CONFIG_DIR, name, srv.PHASE_RULES_TEMPLATE_FILE)
    except Exception:
        profile = None
    state["path"], state["mtime"], state["profile"] = path, mtime, profile
    return profile


def _service_phase_rules():
    """The phase-naming rules for this session's profile."""
    profile = _service_phase_profile()
    if profile is not None and profile.rules:
        return profile.rules
    try:
        return _phase_rules_load(srv.PHASE_RULES_FILE, srv.PHASE_RULES_TEMPLATE_FILE)
    except Exception:
        return []


def _service_phase_tick(is_running):
    """Re-run phase detection at most once per interval, then broadcast the result.

    Runs in the web process on its own short-lived connection, the same way
    /api/transcription/correct reaches a session database — the long-lived writer belongs
    to the transcription worker. The whole thing is best-effort: a caption must never be
    delayed or lost because a diagnostic could not classify the service.
    """
    cfg = _service_phase_config()
    if not cfg.get("enabled", True) or not is_running:
        return
    interval = coerce_float(cfg.get("interval_seconds"), 20, lo=2, hi=600)
    now = time.time()
    if now - srv._service_phase_last_run < interval:
        return
    srv._service_phase_last_run = now

    db_path = _service_phase_session_db()
    if not db_path or not os.path.exists(db_path):
        return
    # Recorded against the session rather than only held in memory, so the learner can tell
    # a Sunday morning's evidence from a Wednesday's, and so a replay months later knows
    # which profile produced these labels. write_missing, because it is a fact about how the
    # session started rather than something that changed.
    try:
        _session_meta_write_missing(
            db_path, {"service_phase.profile": _service_phase_profile_name()})
    except Exception:
        pass  # provenance must never cost a caption
    try:
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            result = _service_phase_analyze(
                _service_phase_rows(conn), cfg,
                first_sunday=_service_phase_first_sunday(db_path),
                rules=_service_phase_rules(), live=True)
            _service_phase_save(conn, result)
            # Read on the same connection: what the operator has corrected decides which
            # stretches are sermons and where they begin, so the summariser must see it.
            phase_corrections = _service_phase_corrections(conn)
        finally:
            conn.close()
    except Exception as e:
        print(f"[SERVICE-PHASE] tick failed ({type(e).__name__}: {e})")
        return

    srv._service_phase_state["current"] = result.get("current")
    srv._service_phase_state["blocks"] = result.get("blocks", [])
    srv._service_phase_state["session_id"] = os.path.basename(db_path)
    try:
        srv.socketio.emit("service_phase_update", {
            "current": result.get("current"),
            "blocks": result.get("blocks", []),
            "spans": result.get("spans", []),
            "session_id": os.path.basename(db_path),
        })
    except Exception:
        pass  # a diagnostic broadcast must never break the emit loop

    srv._sermon_summary_scan(result.get("blocks", []), db_path, corrections=phase_corrections)
