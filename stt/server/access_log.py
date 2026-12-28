"""Recording requests and socket events in the access log.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import functools
import inspect
import logging

from stt import request_log as _request_log, request_origin
from stt.log_gate import is_benign_wsgi_message, is_stale_session_message

srv: Any = None


def _access_log_enabled():
    """Whether request logging is currently on (default True). Read fresh so a
    config change via /api/config takes effect without a restart."""
    try:
        return bool((srv.config.get("access_log", {}) or {}).get("enabled", True))
    except Exception:
        return False


def _access_log_skip_polling():
    """Whether to drop dashboard-polling requests before they are written.

    The log already knows these paths are noise — /api/logs filters them out via
    POLLING_LOG_PATHS whenever hide_polling is set, which the logs page sends by default.
    Writing and fsyncing a row only to hide it again is pure cost: an operator with the
    health and live-settings pages open generates around 150 rows a minute, and they
    displace the real requests inside the 50,000-row cap. Set false to log them anyway
    when diagnosing the polling itself. Read fresh so a config change takes effect
    without a restart."""
    try:
        return bool((srv.config.get("access_log", {}) or {}).get("skip_polling_paths", True))
    except Exception:
        return True


def _record_socket_event(event_name, kind, refused=False):
    """Log a SocketIO connect/disconnect or action. Best-effort, never raises."""
    if srv.request_logger is None or not _access_log_enabled():
        return
    try:
        sid = getattr(srv.request, "sid", None)
        origin = request_origin.classify(
            getattr(srv.request, "remote_addr", None),
            getattr(srv.request, "headers", None),
        )
        bits = [f"sid={sid}"] if sid else []
        if origin.ray_id:
            bits.append(f"ray={origin.ray_id}")
        if refused:
            bits.append("refused: tunnel connection not authenticated")
        srv.request_logger.log(
            source=_request_log.SOURCE_SOCKET,
            kind=kind,
            path=event_name,
            # The real visitor, not our loopback: every tunnelled socket would
            # otherwise log as 127.0.0.1 and be indistinguishable.
            ip=origin.client_ip or None,
            origin=origin.kind,
            status=403 if refused else None,
            user_agent=srv.request.headers.get("User-Agent") if srv.request else None,
            detail=("; ".join(bits) if bits else None),
        )
    except Exception:
        pass


def _remember_socket_origin():
    """Classify a connecting socket and note whether it authenticated."""
    sid = getattr(srv.request, "sid", None)
    if sid is None:
        return
    origin = request_origin.classify(srv.request.remote_addr, srv.request.headers)
    # check_ip_whitelist reads the same cookie/Bearer session the HTTP side uses,
    # so a visitor who logged in over the tunnel keeps their socket privileges.
    authed = srv.check_ip_whitelist()
    with srv._socket_origins_lock:
        srv._socket_origins[sid] = (origin, authed)
    if origin.is_tunnelled:
        print(f"[SOCKET] Tunnelled connection {sid} from {origin.client_ip} (authenticated={authed})")


def _forget_socket_origin():
    sid = getattr(srv.request, "sid", None)
    if sid is not None:
        with srv._socket_origins_lock:
            srv._socket_origins.pop(sid, None)


def _socket_event_allowed(event):
    """Whether the current socket connection may run this event.

    Unknown sids fail closed only for gated events — a reconnect that raced the
    connect handler still gets the display feed.
    """
    sid = getattr(srv.request, "sid", None)
    with srv._socket_origins_lock:
        entry = srv._socket_origins.get(sid)
    if entry is None:
        return True
    origin, authed = entry
    if authed:
        return True
    return not request_origin.socket_event_requires_auth(event, origin.kind)


def _handler_accepts_args(handler):
    """Whether ``handler`` can take a positional argument.

    A SocketIO event carries whatever payload the client chose to attach, and
    most of our handlers declare no parameters because the display emits those
    events bare. Nothing stops another client attaching data, and the library
    passes it straight through — which raised TypeError out of a socket thread
    for an event that is otherwise perfectly valid. Asking the signature once is
    cheaper and safer than catching TypeError around the call, which would also
    swallow a genuine TypeError raised inside the handler itself.
    """
    try:
        params = inspect.signature(handler).parameters.values()
    except (TypeError, ValueError):  # pragma: no cover - builtins/C callables
        return True  # unknown shape: pass the payload through unchanged
    return any(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        for p in params
    )


def _logging_socketio_on(message, namespace=None):
    decorator = srv._socketio_on_orig(message, namespace=namespace)
    _kind = _request_log.KIND_CONNECTION if message in ("connect", "disconnect") else _request_log.KIND_ACTION

    def register(handler):
        # Whether this handler can accept the payload a client may attach to the
        # event. Most take none — the display emits request_all_entries with no
        # data — but nothing stops any client sending some, and passing it to a
        # zero-arg handler raised an unhandled TypeError out of a socket thread.
        # Computed once at registration, so there is no per-event cost.
        _accepts_payload = _handler_accepts_args(handler)

        @functools.wraps(handler)
        def instrumented(*args, **kwargs):
            if not _accepts_payload:
                # Drop what the handler cannot take rather than crashing on it.
                args = ()
            if message == "connect":
                _remember_socket_origin()

            if not _socket_event_allowed(message):
                _record_socket_event(message, _kind, refused=True)
                # Tell the caller rather than dropping it silently: a display
                # that quietly stopped saving corrections would look like a bug.
                srv.emit("auth_required", {
                    "event": message,
                    "error": "Log in with the server password to make changes over the tunnel.",
                })
                return None

            _record_socket_event(message, _kind)
            try:
                return handler(*args, **kwargs)
            finally:
                if message == "disconnect":
                    _forget_socket_origin()
        return decorator(instrumented)
    return register


class _SuppressBenignWSGINoise(logging.Filter):
    """Drop werkzeug records that report no fault of ours.

    Which messages, and why a logger filter is the right place, are documented
    in stt/log_gate.py — the short version is that this runs before the hook
    sentry-sdk uses to turn ERROR records into issues, so it stops the crash
    report too. All other werkzeug errors pass through unchanged."""

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        return not is_benign_wsgi_message(message)


class _StaleSessionAtInfo(logging.Filter):
    """Log a browser reusing a closed Socket.IO session at INFO, not ERROR.

    engine.io already does that for every occurrence after the first; the first
    carries the sid in its message, so each server start filed a fresh Sentry
    issue for a client doing the right thing. See stt/log_gate.py."""

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        if record.levelno > logging.INFO and is_stale_session_message(message):
            record.levelno, record.levelname = logging.INFO, "INFO"
        return True
