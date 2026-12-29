"""The Health page's latency figures: the running session's, earlier ones, and the limit.

``Host`` names what these routes use of the server. Flask is imported only when used, so
``stt`` still imports with the standard library alone.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from stt import caption_latency
from stt.coercion import coerce_float
from stt.session_meta import read_session_meta

#: Earlier sessions listed.
SESSIONS = 8


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    config: Callable[[], Dict[str, Any]]
    save_config: Callable[[Dict[str, Any]], Any]
    state_get: Callable[..., Any]
    check_ip_whitelist: Callable[[], bool]
    #: The folder session databases are kept under when the settings name none.
    sessions_dir: str


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    def limit() -> float:
        return coerce_float((host.config().get("latency") or {}).get("warn_seconds"),
                            caption_latency.DEFAULT_WARN_SECONDS, lo=0.5, hi=120.0)

    @app.route("/api/latency", methods=["GET"])
    def latency_now() -> Any:
        """The last captions of the session now running, or of the last one."""
        if not host.check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        database = host.state_get("db_name")
        now = int(time.time() * 1000)  # the page's own clock may be wrong, and the times are this one's
        since = now - int(caption_latency.GRAPH_SECONDS * 1000)

        def stretches(table: str) -> List[List[int]]:
            return caption_latency.read_stretches(database, table, since) if database else []

        return jsonify({"success": True, "running": bool(host.state_get("running", False)),
                        "warn_seconds": limit(), "now": now, "graph_seconds": caption_latency.GRAPH_SECONDS,
                        "music": stretches(caption_latency.MUSIC_TABLE), "quiet": stretches(caption_latency.QUIET_TABLE),
                        "latency": caption_latency.read(database, caption_latency.RECENT, since) if database else None})

    @app.route("/api/latency/sessions", methods=["GET"])
    def latency_sessions() -> Any:
        """Whole sessions, newest first, with the models they ran."""
        if not host.check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        folder = str((host.config().get("database") or {}).get("path") or "").strip() or host.sessions_dir
        found: List[Dict[str, Any]] = []
        for path in caption_latency.recent_sessions(folder):
            figures = caption_latency.read(path)
            if figures is None:
                continue
            del figures["points"]
            figures["session"] = os.path.splitext(os.path.basename(path))[0]
            meta = read_session_meta(path)
            figures["speech_model"] = meta.get("asr.model", "")
            if figures["translation"]:
                figures["translation_model"] = figures["translation_model"] or meta.get("mt.model", "")
            found.append(figures)
            if len(found) == SESSIONS:
                break
        return jsonify({"success": True, "sessions": found})

    @app.route("/api/latency/limit", methods=["POST"])
    def latency_limit() -> Any:
        if not host.check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        wanted = coerce_float((request.get_json(silent=True) or {}).get("warn_seconds"), 0.0)
        if not 0.5 <= wanted <= 120:
            return jsonify({"success": False, "error": "Choose between 0.5 and 120 seconds."}), 400
        config = host.config()
        config.setdefault("latency", {})["warn_seconds"] = wanted
        host.save_config(config)
        return jsonify({"success": True, "warn_seconds": wanted})
