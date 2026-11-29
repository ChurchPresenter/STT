"""What crash reports carry off the machine, and which ones never leave."""

import pytest

from stt.crash_reports import (
    is_orphaned_spawn,
    is_unparseable_request,
    is_websocket_handover,
    redact_home_paths,
    scrub_event,
    sentry_environment,
)


def _handover_event(exc_type="ConnectionError", filename="engineio/async_drivers/_websocket_wsgi.py"):
    """An event shaped like the ones a browser opening the live page produces:
    engineio raises out of the WSGI app to hand the socket to werkzeug, and the
    Flask integration reports the escape as an unhandled error."""
    return {
        "exception": {
            "values": [{
                "type": exc_type,
                "value": "",
                "stacktrace": {"frames": [
                    {"function": "__call__", "module": "flask.app", "filename": "flask/app.py"},
                    {"function": "handle_request", "module": "engineio.server", "filename": "engineio/server.py"},
                    {"function": "__call__", "filename": filename},
                ]},
            }],
        },
        "request": {"url": "http://127.0.0.1:8080/socket.io/", "method": "GET"},
    }


def _spawn_event(exc_type="PermissionError", detach=True, sep="\\"):
    """The event a Windows child sends when its server exited while it was starting:
    spawn unpickles the child, which duplicates the parent's pipe handle out of a
    process that is no longer there. Frame names as Sentry reported them."""
    mp = f"multiprocessing{sep}"
    frames = [
        {"function": "<module>", "filename": "<string>"},
        {"function": "spawn_main", "module": "multiprocessing.spawn", "filename": f"{mp}spawn.py"},
        {"function": "_main", "module": "multiprocessing.spawn", "filename": f"{mp}spawn.py"},
        {"function": "rebuild_pipe_connection", "module": "multiprocessing.connection",
         "filename": f"{mp}connection.py"},
    ]
    if detach:
        frames.append({"function": "detach", "filename": f"{mp}reduction.py"})
    return {"exception": {"values": [{
        "type": exc_type, "value": "[WinError 5] Access is denied",
        "stacktrace": {"frames": frames},
    }]}}


def test_a_child_whose_server_already_exited_is_dropped():
    assert is_orphaned_spawn(_spawn_event())
    assert scrub_event(_spawn_event(), None) is None


def test_the_orphaned_spawn_match_accepts_posix_separators():
    assert is_orphaned_spawn(_spawn_event(sep="/"))


def test_a_permission_error_outside_handle_duplication_is_kept():
    assert not is_orphaned_spawn(_spawn_event(detach=False))
    assert scrub_event(_spawn_event(detach=False), None) is not None


def test_another_error_during_spawn_is_kept():
    assert not is_orphaned_spawn(_spawn_event(exc_type="EOFError"))


def test_a_permission_error_in_our_own_code_is_kept():
    event = {"exception": {"values": [{
        "type": "PermissionError", "value": "[WinError 5] Access is denied",
        "stacktrace": {"frames": [{"function": "detach", "module": "stt.file_mover",
                                   "filename": "stt/file_mover.py"}]},
    }]}}
    assert not is_orphaned_spawn(event)
    assert not is_orphaned_spawn({})


def test_websocket_upgrade_signal_is_dropped():
    assert scrub_event(_handover_event(), None) is None


def test_gunicorn_upgrade_signal_is_dropped():
    assert scrub_event(_handover_event(exc_type="StopIteration"), None) is None


def test_windows_paths_are_matched():
    win = r"C:\stt\.venv\Lib\site-packages\engineio\async_drivers\_websocket_wsgi.py"
    assert is_websocket_handover(_handover_event(filename=win))


def test_dotted_module_name_is_matched():
    event = _handover_event(filename="")
    event["exception"]["values"][-1]["stacktrace"]["frames"][-1] = {
        "function": "__call__", "module": "engineio.async_drivers._websocket_wsgi",
    }
    assert is_websocket_handover(event)


def test_real_connection_error_elsewhere_is_kept():
    """The exception type alone must not be enough — a peer request or a model
    download failing with ConnectionError is a report we want."""
    event = _handover_event()
    event["exception"]["values"][-1]["stacktrace"]["frames"][-1] = {
        "function": "peer_request", "module": "urllib.request", "filename": "urllib/request.py",
    }
    assert not is_websocket_handover(event)
    assert scrub_event(event, None) is not None


def test_engineio_frame_with_other_exception_is_kept():
    assert not is_websocket_handover(_handover_event(exc_type="ValueError"))


def test_event_without_exception_is_kept():
    assert scrub_event({"request": {"url": "http://x/"}}, None) is not None
    assert not is_websocket_handover({"exception": {"values": []}})


def test_request_body_query_and_headers_are_stripped():
    event = {"request": {
        "url": "http://x/api/translate",
        "method": "POST",
        "data": {"text": "verbatim congregation speech"},
        "query_string": "key=secret-access-token",
        "headers": {"Cookie": "session=abc"},
        "cookies": {"session": "abc"},
        "env": {"REMOTE_ADDR": "192.168.2.62"},
    }}
    scrubbed = scrub_event(event, None)
    assert set(scrubbed["request"]) == {"url", "method"}


def test_argv_is_stripped():
    event = {"extra": {"sys.argv": ["/Users/someone/.stt/app/speech_to_text.py"], "keep": 1}}
    assert scrub_event(event, None)["extra"] == {"keep": 1}


def test_subprocess_span_descriptions_lose_their_arguments():
    event = {"spans": [
        {"op": "subprocess", "description": "ffmpeg -f avfoundation -i :Scarlett -y /Users/someone/service.wav",
         "data": {"cwd": "/Users/someone"}},
        {"op": "db.query", "description": "SELECT 1"},
    ]}
    spans = scrub_event(event, None)["spans"]
    assert spans[0]["description"] == "ffmpeg"
    assert "data" not in spans[0]
    assert spans[1]["description"] == "SELECT 1"  # untouched


# ─── home-directory redaction ────────────────────────────────────────

def test_a_posix_home_becomes_a_placeholder():
    assert redact_home_paths("/Users/xmedia/.stt/app/.venv/bin/python3") == \
        "<home>/.stt/app/.venv/bin/python3"
    assert redact_home_paths("/home/ai/.stt/logs/x.log") == "<home>/.stt/logs/x.log"


def test_a_windows_home_becomes_a_placeholder():
    assert redact_home_paths(r"C:\Users\cp\.stt\app\requirements.txt") == \
        r"<home>\.stt\app\requirements.txt"


def test_a_username_containing_a_space_is_redacted_whole():
    """The half-redaction that would leak a surname. The user segment runs to
    the next separator, not to the next space."""
    out = redact_home_paths(r"C:\Users\Ada Lovelace\.local\bin\uv.EXE pip install")
    assert "Ada" not in out and "Lovelace" not in out
    assert out == r"<home>\.local\bin\uv.EXE pip install"


def test_a_path_that_is_not_a_home_is_left_alone():
    """An SMB share starts with a double slash and names no operator."""
    unchanged = "//192.168.2.7/BCOS_ARCHIVE/_AUTOMATIC_BACKUP/2026/07/x.ts"
    assert redact_home_paths(unchanged) == unchanged


def test_non_strings_pass_through():
    assert redact_home_paths(None) is None
    assert redact_home_paths(3) == 3


def test_a_log_message_is_redacted():
    """Provisioning failures reach Sentry as log records, and the message
    becomes the issue title — which is where the username was showing up."""
    event = {"logentry": {
        "message": "[SETUP] Provisioning failed: /Users/xmedia/.stt/app",
        "formatted": "[SETUP] Provisioning failed: /Users/xmedia/.stt/app",
        "params": ["/Users/xmedia/.stt", 7],
    }}
    out = scrub_event(event)
    assert "xmedia" not in str(out)
    assert out["logentry"]["params"] == ["<home>/.stt", 7]


def test_an_exception_message_is_redacted():
    event = {"exception": {"values": [
        {"type": "ProvisionError",
         "value": "command failed (1): /Users/xmedia/.local/bin/uv pip install"},
    ]}}
    out = scrub_event(event)
    assert out["exception"]["values"][0]["value"] == \
        "command failed (1): <home>/.local/bin/uv pip install"


def test_a_top_level_message_is_redacted():
    assert scrub_event({"message": "failed at /home/ai/.stt"})["message"] == \
        "failed at <home>/.stt"


# --- which environment a process reports into -------------------------------


def test_a_real_install_reports_into_production():
    assert sentry_environment(False) == "production"


def test_a_demo_reports_into_its_own_environment():
    """Left unset the SDK files everything under production, so a visitor's demo
    crash arrived in the same environment as a running service. The demo tag already
    separated them for search; alerts and release health read the environment."""
    assert sentry_environment(True) == "demo"


def test_the_two_environments_are_not_the_same():
    assert sentry_environment(True) != sentry_environment(False)


def _werkzeug_log_event(formatted, logger="werkzeug"):
    """A werkzeug log record as Sentry's logging integration turns it into an event."""
    return {
        "logger": logger,
        "level": "error",
        "logentry": {
            "message": "192.0.2.7 - - [24/Oct/2026 12:12:33] code %d, message %s",
            "params": [],
            "formatted": formatted,
        },
    }


def test_a_non_http_probe_is_dropped():
    # The STT-2M shape: something on the LAN speaking RTSP to the HTTP port.
    event = _werkzeug_log_event("192.0.2.7 - - [24/Oct/2026 12:12:33] code 400, message Bad request version ('RTSP/1.0')")
    assert is_unparseable_request(event)
    assert scrub_event(event) is None


def test_an_unsupported_method_probe_is_dropped():
    event = _werkzeug_log_event("192.0.2.7 - - [24/Oct/2026 12:12:33] code 501, message Unsupported method ('PRI')")
    assert scrub_event(event) is None


def test_werkzeug_error_on_request_is_kept():
    # A real exception werkzeug caught (EMFILE, say) is a fault worth seeing.
    event = _werkzeug_log_event("Error on request:\nTraceback ...\nOSError: [Errno 24] Too many open files")
    assert not is_unparseable_request(event)
    assert scrub_event(event) is not None


def test_the_same_text_from_our_own_logger_is_kept():
    event = _werkzeug_log_event("code 400, message Bad request version", logger="stt.server")
    assert scrub_event(event) is not None


def _ws_close_event(exc_type: str, inner_function: str = "close") -> dict:
    """The STT-34 shape: engineio's writer thread closing a socket on Windows."""
    site = "C:\\Users\\someone\\app\\.venv\\Lib\\site-packages\\"
    frames = [
        {"abs_path": site + "engineio\\socket.py", "module": "engineio.socket", "function": "writer"},
        {"abs_path": site + "engineio\\async_drivers\\_websocket_wsgi.py", "function": inner_function},
        {"abs_path": site + "simple_websocket\\ws.py", "function": inner_function},
    ]
    return {"exception": {"values": [{"type": exc_type, "stacktrace": {"frames": frames}}]}}


@pytest.mark.parametrize("exc_type", ["ConnectionAbortedError", "ConnectionResetError"])
def test_websocket_close_to_a_departed_peer_is_dropped(exc_type):
    assert scrub_event(_ws_close_event(exc_type)) is None


def test_a_failed_websocket_data_send_is_still_reported():
    assert scrub_event(_ws_close_event("ConnectionAbortedError", inner_function="send")) is not None


def test_another_error_while_closing_is_still_reported():
    assert scrub_event(_ws_close_event("RuntimeError")) is not None


def test_a_connection_abort_of_our_own_is_still_reported():
    frames = [{"abs_path": "/app/stt/file_mover.py", "function": "close"}]
    event = {"exception": {"values": [{"type": "ConnectionAbortedError", "stacktrace": {"frames": frames}}]}}
    assert scrub_event(event) is not None
