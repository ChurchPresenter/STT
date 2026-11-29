"""What leaves the machine in a crash report, and what never should.

Six jobs, all running inside Sentry's ``before_send`` hook:

**Scrubbing.** The UI promises that no transcription content is sent. Request
bodies carry transcript text (``/api/translate``), glossary and dictionary
entries and file paths; the query string carries the ``?key=`` access token;
``sys.argv`` carries the install path, which usually contains the operator's
username; subprocess span descriptions carry the full command line, which for
ffmpeg names the input device and for media jobs the file being processed.
All of that is stripped here. Stack traces, versions and OS context stay.

**Redacting home directories.** A path under ``/Users/<name>``,
``/home/<name>`` or ``C:\\Users\\<name>`` names the operator, and those paths
are all over provisioning failures: the venv interpreter, the requirements
file, the uv binary. They reach Sentry inside the *message*, which becomes the
issue title, so the username ends up on a dashboard even though every other
scrub passed. ``redact_home_paths`` is also applied where such a message is
built (see ``Provisioner._run``), because Sentry Logs are shipped by a separate
pipeline that never runs ``before_send``.

**Dropping websocket-upgrade signals.** ``engineio`` completes a websocket
handshake by *raising* out of the WSGI app — ``ConnectionError`` under
werkzeug, ``StopIteration`` under gunicorn — because neither server has a way
to say "this request is no longer HTTP" through a return value. The exception
is caught by the server one frame up and is the success path, but Flask's
Sentry integration sees an exception escaping the WSGI app and reports it as
an unhandled error. Every browser that opens the live-transcription page
produces one. They are indistinguishable, by type alone, from a real
``ConnectionError`` in our own network code, so the match is anchored to the
engineio frame that does the raising rather than to the exception type.

**Dropping a close frame nobody was there to receive.** When a websocket ends,
``engineio``'s writer thread sends a goodbye through ``simple_websocket``, which
tolerates ``BrokenPipeError`` only. Windows words the same thing -- the browser
has already gone -- as ``ConnectionAbortedError`` (WinError 10053) or
``ConnectionResetError``, which escapes the thread and is reported as unhandled
(STT-34). The connection was closing anyway. Anchored to the library's own
``close`` frames, so the same errors from our network code are still reported.

**Dropping a child that outlived its parent's start.** A Windows
multiprocessing child rebuilds its parent's pipe handles while it unpickles
itself, by ``DuplicateHandle`` out of the parent process. If the server exited
in that window (a restart, a stop) the call fails with ``[WinError 5] Access is
denied`` and the child dies before any of our code runs. There is no parent
left to serve and nothing to fix, but the child has already imported the
server module, so Sentry is up and reports it as an unhandled crash. Anchored
to spawn's bootstrap frame *and* the handle duplication, like the handover.

**Dropping traffic that was never HTTP.** werkzeug answers a request line it
cannot parse with a 400 (or 414/431/501) and logs it on the ``werkzeug`` logger
at *error*, so Sentry files it as an issue. On a LAN that is a camera or media
player probing for RTSP, or a port scanner (STT-2M: ``Bad request version
('RTSP/1.0')``). The server rejected it correctly, and the sender is not ours to
fix. Anchored to that logger and werkzeug's ``code N, message`` format, so an
error our own code logs is still reported.

Stdlib-only: events come in as the plain dicts Sentry hands to the hook.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

#: The engineio frame that raises to hand the socket over to the WSGI server,
#: as a path (forward slashes; Windows paths are normalised before comparing)
#: and as the dotted module name, since Sentry fills both.
_HANDOVER_PATH = "engineio/async_drivers/_websocket_wsgi.py"
_HANDOVER_MODULE = "engineio.async_drivers._websocket_wsgi"

#: What that frame raises, per server: werkzeug wants ``ConnectionError``,
#: gunicorn wants ``StopIteration``. Neither means anything went wrong.
_HANDOVER_EXCEPTIONS = frozenset({"ConnectionError", "StopIteration"})

#: The ``close`` that sends the websocket goodbye, and what a vanished peer
#: makes it raise.
_WS_CLOSE_PATH = "simple_websocket/ws.py"
_WS_CLOSE_MODULE = "simple_websocket.ws"
_PEER_GONE_EXCEPTIONS = frozenset({"BrokenPipeError", "ConnectionAbortedError", "ConnectionResetError"})

#: werkzeug's ``send_error`` log line for a request it could not parse. These
#: are the codes ``http.server`` emits while still reading the request line and
#: headers, before any application code has run.
_UNPARSEABLE_REQUEST = re.compile(r"\bcode (?:400|414|431|501), message ")

#: Request fields that can hold user content or the access token.
_REQUEST_FIELDS_TO_DROP = ("data", "query_string", "cookies", "headers", "env")

#: A home directory, POSIX and Windows. The user segment is matched greedily up
#: to the next separator so a name containing a space ("C:\\Users\\Ada Lovelace\\")
#: is redacted whole; over-redacting a stray token is harmless, leaking half a
#: surname is not.
_HOME_PATTERNS = (
    re.compile(r"/(?:Users|home)/[^/\\\n]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Users\\[^/\\\n]+", re.IGNORECASE),
)

#: What replaces it. Keeps the shape of the path ("<home>/.stt/app/...") so the
#: report still says which file, just not whose.
_HOME_PLACEHOLDER = "<home>"


# Sentry's own default when ``environment`` is left unset. Named here so the demo's
# separation from it is a decision in one place rather than an omission.
PRODUCTION_ENVIRONMENT = "production"
DEMO_ENVIRONMENT = "demo"


def sentry_environment(demo: bool) -> str:
    """Which Sentry environment this process reports into.

    A demo is somebody trying the application on a machine we will never see. Its
    crashes are worth having — that is a packaging bug nobody else will report — but
    they are not production incidents, and left unset the SDK filed them under
    ``production`` alongside real services. The ``demo`` tag already separated them
    for search; this separates them for alerts, dashboards and release health, which
    read the environment and not the tags.
    """
    return DEMO_ENVIRONMENT if demo else PRODUCTION_ENVIRONMENT


def redact_home_paths(text: str) -> str:
    """Replace home directories in ``text`` with ``<home>``.

    Returns non-strings unchanged so it can be applied to fields that Sentry
    may fill with ``None`` or a nested structure.
    """
    if not isinstance(text, str):
        return text
    for pattern in _HOME_PATTERNS:
        text = pattern.sub(_HOME_PLACEHOLDER, text)
    return text


def _redact_in_place(container: Optional[Dict[str, Any]], *keys: str) -> None:
    """Apply :func:`redact_home_paths` to ``keys`` of ``container``, if present."""
    if not container:
        return
    for key in keys:
        if key in container:
            container[key] = redact_home_paths(container[key])


def _frame_is_websocket_handover(frame: Dict[str, Any]) -> bool:
    """True if this frame is engineio's socket hand-over to the WSGI server."""
    for key in ("filename", "abs_path"):
        if (frame.get(key) or "").replace("\\", "/").endswith(_HANDOVER_PATH):
            return True
    return (frame.get("module") or "") == _HANDOVER_MODULE


def is_websocket_handover(event: Dict[str, Any]) -> bool:
    """True if ``event`` is engineio signalling a completed websocket upgrade.

    Requires both halves of the signature — the handover exception type *and*
    the engineio frame raising it — so a genuine ``ConnectionError`` from, say,
    a peer request or a model download is still reported.
    """
    values = ((event.get("exception") or {}).get("values")) or ()
    if not values:
        return False
    # Sentry orders chained exceptions oldest-first; the one that escaped is last.
    raised = values[-1]
    if raised.get("type") not in _HANDOVER_EXCEPTIONS:
        return False
    frames = ((raised.get("stacktrace") or {}).get("frames")) or ()
    return any(_frame_is_websocket_handover(f) for f in frames)


def _frame_is(frame: Dict[str, Any], path: str, module: str, function: str) -> bool:
    """True if ``frame`` is ``function`` in the stdlib file ``path``/``module``."""
    if frame.get("function") != function:
        return False
    if (frame.get("module") or "") == module:
        return True
    return any((frame.get(k) or "").replace("\\", "/").endswith(path) for k in ("filename", "abs_path"))


def is_orphaned_spawn(event: Dict[str, Any]) -> bool:
    """True if ``event`` is a spawned child failing to reach a parent that has exited.

    Needs a ``PermissionError`` raised from multiprocessing's handle duplication
    (``reduction.detach``) while spawn is still bootstrapping the child
    (``spawn._main``). The same error anywhere else is reported.
    """
    values = ((event.get("exception") or {}).get("values")) or ()
    if not values:
        return False
    raised = values[-1]
    if raised.get("type") != "PermissionError":
        return False
    frames = ((raised.get("stacktrace") or {}).get("frames")) or ()
    in_spawn = any(_frame_is(f, "multiprocessing/spawn.py", "multiprocessing.spawn", "_main") for f in frames)
    in_detach = any(_frame_is(f, "multiprocessing/reduction.py", "multiprocessing.reduction", "detach") for f in frames)
    return in_spawn and in_detach


def is_websocket_close_race(event: Dict[str, Any]) -> bool:
    """True if ``event`` is a websocket close sent to a peer that had already gone.

    Needs a peer-gone exception raised under both engineio's websocket ``close``
    and ``simple_websocket``'s. A failure while sending data is still reported.
    """
    values = ((event.get("exception") or {}).get("values")) or ()
    if not values:
        return False
    raised = values[-1]
    if raised.get("type") not in _PEER_GONE_EXCEPTIONS:
        return False
    frames = ((raised.get("stacktrace") or {}).get("frames")) or ()
    in_library = any(_frame_is(f, _WS_CLOSE_PATH, _WS_CLOSE_MODULE, "close") for f in frames)
    in_engineio = any(_frame_is(f, _HANDOVER_PATH, _HANDOVER_MODULE, "close") for f in frames)
    return in_library and in_engineio


def is_unparseable_request(event: Dict[str, Any]) -> bool:
    """True if ``event`` is werkzeug logging a request that was never valid HTTP."""
    if event.get("logger") != "werkzeug":
        return False
    logentry = event.get("logentry") or {}
    texts = (event.get("message"), logentry.get("formatted"), logentry.get("message"))
    return any(isinstance(t, str) and _UNPARSEABLE_REQUEST.search(t) for t in texts)


def scrub_event(event: Dict[str, Any], hint: Any = None) -> Optional[Dict[str, Any]]:
    """Sentry ``before_send``/``before_send_transaction`` hook.

    Returns the event with user content removed, or ``None`` to drop it.
    """
    dropped = (is_websocket_handover, is_websocket_close_race, is_orphaned_spawn, is_unparseable_request)
    if any(matches(event) for matches in dropped):
        return None

    request = event.get("request")
    if request:
        for key in _REQUEST_FIELDS_TO_DROP:
            request.pop(key, None)
    # ArgvIntegration attaches the command line, which carries the install path
    # (frequently including the operator's username).
    extra = event.get("extra")
    if extra:
        extra.pop("sys.argv", None)
    # The message becomes the issue title. A provisioning failure quotes the
    # whole uv command line, so the operator's home directory is in it.
    _redact_in_place(event, "message")
    _redact_in_place(event.get("logentry"), "message", "formatted")
    params = (event.get("logentry") or {}).get("params")
    if isinstance(params, list):
        event["logentry"]["params"] = [redact_home_paths(p) for p in params]
    for value in ((event.get("exception") or {}).get("values")) or ():
        _redact_in_place(value, "value")
    # Subprocess spans are named after the full command line, which for ffmpeg
    # carries the input device name and for media jobs the file path.
    for span in event.get("spans") or ():
        if span.get("op", "").startswith("subprocess"):
            span["description"] = (span.get("description", "").split() or ["subprocess"])[0]
            span.pop("data", None)
    return event
