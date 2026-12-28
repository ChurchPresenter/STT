"""The Sermon Summary page.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sqlite3

from stt.coercion import coerce_int
from stt.nllb_catalog import TRANSLATION_LANGUAGES
from stt.sermon_summary import (
    STATUS_PENDING as _SERMON_PENDING,
    explain_no_sermons as _sermon_explain,
    load_summaries as _sermon_load_all,
    load_summary as _sermon_load,
    save_summary as _sermon_save,
)
from stt.service_phase import (
    load_analysis as _service_phase_load,
    load_corrections as _service_phase_corrections,
)

srv: Any = None


def sermon_summary_page():
    """Render the sermon summary review page (live session and the archive)."""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403

    return srv.render_template("sermon-summary.html")


def get_sermon_summary():
    """Stored sermon summaries — the running session, or ``?session=`` from the archive."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    db_path, is_live, err = srv._archive_resolve_db(srv.request.args.get("session"))
    if err:
        return err

    cfg = srv._sermon_summary_config()
    target = ((srv.config.get("live_translation", {}) or {}).get("target_language") or "").strip()
    try:
        with srv._archive_open_ro(db_path, is_live) as conn:
            summaries = _sermon_load_all(conn)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    return srv.jsonify({
        "success": True,
        "session_id": os.path.basename(db_path),
        "live": is_live,
        "enabled": bool(cfg.get("enabled", False)),
        # Named so the page can label the second column and its copy button with the
        # language rather than "translated", which tells a media team nothing.
        "target_language": target,
        "target_language_name": TRANSLATION_LANGUAGES.get(target, target),
        "summaries": summaries,
    })


def save_sermon_summary_settings():
    """Turn the automatic summariser on or off.

    Only the automatic trigger. The buttons stay live either way, because asking for a
    summary is asking for one and an operator who has just pressed Summarise is not asking
    to be told the feature is disabled.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)
    if "sermon_summary" not in srv.config:
        srv.config["sermon_summary"] = {}

    raw = data.get("enabled")
    enabled = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
    srv.config["sermon_summary"]["enabled"] = enabled
    srv.save_config(srv.config)
    return srv.jsonify({"success": True, "enabled": enabled})


def generate_sermon_summary():
    """Summarise a sermon now, or regenerate one — live session or an archived one.

    With no ``fingerprint`` it scans the session's blocks ignoring the settle window and
    including a still-ongoing one, which is the operator saying the sermon is over
    regardless of what the detector still thinks. On a finished service every block is
    closed already, so the same call simply summarises whatever sermons it holds.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    db_path, is_live, err = srv._archive_resolve_db(data.get("session"))
    if err:
        return err

    # Before either branch: regenerating is as impossible as generating when there is no
    # model, and queueing it only moves the failure somewhere the operator will not look.
    blocked = srv._sermon_llm_unavailable((srv.config.get("live_translation", {}) or {}).get("llm") or {})
    if blocked:
        return srv.jsonify({"success": False, "error": blocked}), 400

    fingerprint_value = (data.get("fingerprint") or "").strip()
    if fingerprint_value:
        try:
            with sqlite3.connect(db_path, timeout=5) as conn:
                entry = _sermon_load(conn, fingerprint_value)
                if not entry:
                    return srv.jsonify({"success": False, "error": "Unknown summary"}), 404
                _sermon_save(conn, fingerprint=fingerprint_value, label=entry["label"],
                             start_ms=entry["start_ms"], end_ms=entry["end_ms"],
                             status=_SERMON_PENDING, transcript=entry.get("transcript") or "")
        except Exception as e:
            return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500
        srv._sermon_queue.put((db_path, fingerprint_value, is_live))
        return srv.jsonify({"success": True, "queued": 1, "live": is_live})

    # No fingerprint: queue whatever is summarisable right now.
    try:
        with srv._archive_open_ro(db_path, is_live) as conn:
            blocks = _service_phase_load(conn).get("blocks", [])
            corrections = _service_phase_corrections(conn)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    # manual=True: the operator is asking, so a sermon that already has a summary may be
    # summarised again. This is the only caller that passes it — the end-of-session catch-up
    # also sets ignore_settle, and it must stay bound by the one-summary rule.
    queued = srv._sermon_summary_scan(blocks, db_path, ignore_settle=True, is_live=is_live,
                                  corrections=corrections, manual=True)
    cfg = srv._sermon_summary_config()
    return srv.jsonify({
        "success": True, "live": is_live, "queued": queued,
        "reason": None if queued else _sermon_explain(
            blocks, min_minutes=coerce_int(cfg.get("min_minutes"), 8, lo=1, hi=240)),
    })


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/sermon-summary")(sermon_summary_page)
    app.route("/api/sermon-summary")(get_sermon_summary)
    app.route("/api/sermon-summary/settings", methods=["POST"])(save_sermon_summary_settings)
    app.route("/api/sermon-summary/generate", methods=["POST"])(generate_sermon_summary)
