"""The server's own processes: the worker, its shared state, signals and shutdown.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import multiprocessing
import os
import sys
import threading
import time
from time import sleep

from stt import manager_proxy as _manager_proxy, worker_crash as _worker_crash
from stt.downloads import cleanup_stale_downloads
from stt.server_port import DEFAULT_PORT as _DEFAULT_PORT

srv: Any = None


def _spawn_worker():
    """Build and start a transcription worker, returning it only once started.

    Callers assign the result to ``transcription_process``, which the main loop
    joins once a second. Assigning the bare Process and calling ``start()`` on
    the next line left a window — seconds long under Windows' spawn — in which
    the loop joined an unstarted process, hit "can only join a started process"
    and lost the main thread (STT-2J).
    """
    proc = multiprocessing.Process(
        target=srv.thread1_function,
        args=(srv.transcription_state, srv.control_queue, srv.config_queue,
              srv.calibration_state, srv.calibration_data_shared, srv.calibration_step1_data,
              srv.audio_stream_queue, srv.hq_stream_queue)
    )
    proc.start()
    return proc


def _ts_proxy_failed(exc):
    """Flag shutdown on a lost Manager. A merely busy one is not lost, and the
    flag would end the caption emit threads for good."""
    if not _manager_proxy.is_busy(exc):
        srv._server_shutting_down.set()


def _ts_get(key, default=None):
    """Read from the transcription_state Manager proxy, tolerating a torn-down
    Manager during shutdown. On a proxy disconnect, flag shutdown and return the
    default instead of raising an unhandled BrokenPipeError."""
    try:
        return srv.transcription_state.get(key, default)
    except srv._TS_PROXY_ERRORS as e:
        _ts_proxy_failed(e)
        return default


def _ts_snapshot():
    """dict(transcription_state), tolerating a torn-down Manager during a
    shutdown/restart (e.g. the auto-update window). Returns a benign
    'restarting' state on proxy disconnect instead of raising an unhandled 500
    from the status routes."""
    try:
        return dict(srv.transcription_state)
    except srv._TS_PROXY_ERRORS as e:
        _ts_proxy_failed(e)
        return {"running": False, "status": "restarting", "message": "Server is restarting"}


# Start periodic cleanup thread
def periodic_cleanup():
    """Run cleanup every hour"""
    import time
    while True:
        time.sleep(3600)  # Every hour
        cleanup_stale_downloads()


class _TimestampedStream:
    """Wraps a text stream so each output line is prefixed with a local time.
    Turns the app's bare '[TAG] msg' prints into greppable-by-time log lines
    without touching the ~500 print() call sites. Buffers across writes so a
    prefix only lands at a true line start."""

    def __init__(self, wrapped):
        self._w = wrapped
        self._at_line_start = True
        self.stt_timestamped = True  # marker so we never double-wrap

    def write(self, s):
        if not s:
            return 0
        n = len(s)
        # Some writers (Flask/click banner) push bytes at stdout; decode so the
        # str-based prefixing works, then let the underlying stream handle it.
        if isinstance(s, (bytes, bytearray)):
            enc = getattr(self._w, "encoding", None) or "utf-8"
            s = bytes(s).decode(enc, "replace")
        ts = time.strftime("[%H:%M:%S] ")
        prefix = ts if self._at_line_start else ""
        self._at_line_start = s.endswith("\n")
        body = s.replace("\n", "\n" + ts)
        if self._at_line_start and body.endswith(ts):
            body = body[: -len(ts)]  # don't prefix the not-yet-written next line
        try:
            self._w.write(prefix + body)
        except Exception:
            pass
        return n

    def flush(self):
        try:
            self._w.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._w, name)


def install_crash_diagnostics(role="main"):
    """Per-process observability: native-crash capture, uncaught-exception
    logging, and timestamped stdout/stderr. Idempotent and best-effort; safe to
    call in every process (fork children inherit an already-installed setup)."""
    if srv._diag_installed:
        return
    srv._diag_installed = True

    logs_dir = os.path.join(srv.APP_DIR, "logs")
    try:
        os.makedirs(logs_dir, exist_ok=True)
    except OSError:
        pass

    # Native crashes (CUDA/torch/native segfaults, aborts) -> C stack trace.
    # A dedicated kept-open handle guarantees capture even if stdout/stderr are
    # redirected or None (GUI builds).
    try:
        import faulthandler
        srv._faulthandler_fh = open(os.path.join(logs_dir, "faulthandler.log"),
                                "a", buffering=1, encoding="utf-8", errors="replace")
        faulthandler.enable(file=srv._faulthandler_fh, all_threads=True)
    except Exception:
        try:
            import faulthandler
            faulthandler.enable()  # fall back to stderr
        except Exception:
            pass

    # Timestamp stdout/stderr (covers every [TAG] print).
    for _name in ("stdout", "stderr"):
        _s = getattr(sys, _name, None)
        if _s is not None and not getattr(_s, "stt_timestamped", False):
            try:
                setattr(sys, _name, _TimestampedStream(_s))
            except Exception:
                pass

    # Uncaught exceptions (main + worker threads) -> full traceback before exit.
    import traceback as _tb

    def _excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        try:
            print(f"[FATAL] Uncaught exception in {role} process:", flush=True)
            _tb.print_exception(exc_type, exc, tb)
            sys.stderr.flush()
        except Exception:
            pass

    # Chained, not replaced: sentry_sdk.init reports uncaught exceptions through
    # sys.excepthook, so assigning over it here used to switch Sentry reporting
    # off in every process that called this. See stt/worker_crash.py.
    sys.excepthook = _worker_crash.chain_excepthook(_excepthook, sys.excepthook)

    try:
        def _thread_hook(args):
            if issubclass(args.exc_type, KeyboardInterrupt):
                return
            try:
                print(f"[FATAL] Uncaught exception in thread {args.thread.name}:", flush=True)
                _tb.print_exception(args.exc_type, args.exc_value, args.exc_traceback)
                sys.stderr.flush()
            except Exception:
                pass
        threading.excepthook = _worker_crash.chain_excepthook(
            _thread_hook, threading.excepthook)
    except Exception:
        pass


def thread2_function():
    try:
        # Get web server config
        web_config = srv.config.get("web_server", {})
        host = web_config.get("host", "0.0.0.0")
        # _DEFAULT_PORT, not 80: config.default.json ships 8080 and load_config patches it
        # in, so 80 here only ever disagreed with what the launch scripts reported.
        port = web_config.get("port", _DEFAULT_PORT)

        print(f"Starting web server on {host}:{port}")

        # Housekeeping off the boot path: strip expired partial rows from old sessions
        threading.Thread(target=srv.cleanup_old_partials, daemon=True).start()

        # Hand back what an earlier root run left root-owned in a user's data dir.
        threading.Thread(target=srv._reclaim_data_dir, daemon=True).start()

        # Retire sidecars the previous run could not: a process stopped
        # mid-session never reaches the worker's end-of-session checkpoint.
        threading.Thread(target=srv._sweep_db_sidecars_startup, daemon=True).start()

        # Start the background task for emitting transcriptions
        srv.socketio.start_background_task(srv.emit_new_entries)

        # Start the background task for emitting translations
        srv.socketio.start_background_task(srv.emit_translated_entries)

        # Start audio streaming background tasks
        srv.socketio.start_background_task(srv.emit_audio_stream)
        srv.socketio.start_background_task(srv.emit_hq_stream)
        srv.socketio.start_background_task(srv.emit_tts_audio)
        # Elsewhere the full-quality stream is a branch of the transcription capture
        # (FFmpegAudioCapture.hq_format); Windows cannot hand ffmpeg the extra pipe, so
        # there it still opens the device a second time.
        if not srv.DEMO and sys.platform.startswith("win"):
            threading.Thread(target=srv._hq_capture.run, args=(threading.Event(),),
                             daemon=True, name="audio-hq").start()
        # Drains the sermon-summary queue the phase tick fills. Started unconditionally:
        # the worker blocks on an empty queue, and nothing is queued while the feature is
        # off, so an installation without an LLM pays one idle thread.
        srv.socketio.start_background_task(srv._sermon_summary_worker)

        # Close a public tunnel once the service it was opened for has ended
        threading.Thread(target=srv._tunnel_auto_stop_watcher, daemon=True, name="tunnel-auto-stop").start()

        # Tell the live map this install is running, as distinct from the ping at
        # transcription start that says it is captioning a service. Safe here and
        # nowhere earlier: thread2_function runs only from __main__, which takes the
        # single-instance lock first, so a duplicate launch exits without pinging —
        # and the transcription worker re-imports this module but never reaches here.
        threading.Thread(target=srv._livemap_app_start_worker, daemon=True,
                         name="livemap-app-start").start()

        # Use socketio.run() instead of app.run() for proper Socket.IO support.
        # Retry transient bind failures: a just-restarted process can race a
        # dying predecessor (or a child that inherited the bound socket) still
        # holding the port. Werkzeug turns EADDRINUSE into SystemExit, which
        # would otherwise kill only this thread and leave a zombie server that
        # systemd considers alive but that serves no web UI.
        attempts = 5
        for attempt in range(1, attempts + 1):
            try:
                srv.socketio.run(srv.app, host=host, port=port, debug=False, allow_unsafe_werkzeug=True)
                return  # clean server shutdown
            except (SystemExit, OSError) as e:
                if attempt == attempts:
                    print(f"[FATAL] Web server could not start after {attempts} attempts: {e!r}")
                    print("[FATAL] Exiting so the supervisor can restart the process...")
                    sys.stdout.flush()  # os._exit skips stdio flushing
                    sys.stderr.flush()
                    os._exit(1)
                print(f"[WEB] Server failed to start ({e!r}); retrying in 3s ({attempt}/{attempts})...")
                sleep(3)
    except KeyboardInterrupt:
        print("Thread 2 received KeyboardInterrupt")
        os._exit(0)


def signal_handler(signum, frame):
    print("\n[SHUTDOWN] Interrupt signal received, stopping threads...")

    # Stop emit threads from touching the Manager proxy before we tear it down.
    srv._server_shutting_down.set()

    # Close any public tunnel before we go — an orphaned cloudflared would keep
    # advertising a URL for a server that no longer answers.
    try:
        if srv._cloudflare_tunnel is not None:
            print("[SHUTDOWN] Stopping Cloudflare tunnel...")
            srv._cloudflare_tunnel.stop(reason="server shutting down")
    except Exception as e:
        print(f"[SHUTDOWN] Could not stop tunnel: {e}")

    # Terminate the transcription process (multiprocessing.Process)
    try:
        if "thread1" in vars(srv) and vars(srv)["thread1"].is_alive():
            print("[SHUTDOWN] Terminating transcription process...")
            vars(srv)["thread1"].terminate()
            vars(srv)["thread1"].join(timeout=3)
            if vars(srv)["thread1"].is_alive():
                print("[SHUTDOWN] Force killing transcription process...")
                vars(srv)["thread1"].kill()
                vars(srv)["thread1"].join(timeout=1)
            print("[SHUTDOWN] Transcription process terminated")
        else:
            print("[SHUTDOWN] Transcription process already stopped")
    except Exception as e:
        print(f"[SHUTDOWN] Error terminating transcription process: {e}")

    # Stop the web server thread
    try:
        if "thread2" in vars(srv) and vars(srv)["thread2"].is_alive():
            print("[SHUTDOWN] Stopping web server thread...")
            # Thread will stop when main exits
        else:
            print("[SHUTDOWN] Web server thread already stopped")
    except Exception as e:
        print(f"[SHUTDOWN] Error checking web server thread: {e}")

    print("[SHUTDOWN] Cleanup complete, exiting...")
    os._exit(0)


def acquire_server_lock():
    """Single-instance guard for the server: bind a loopback socket.

    The bind is the lock — the OS releases it on any exit (including kill -9),
    so there is no stale-lock file to clean up. If the port is already bound
    another STT server owns this machine, so exit cleanly with status 0: the
    watchdog treats a 0 exit as an intentional stop and won't relaunch (see
    CrashRecoveryThread in stt/watchdog.py), so a redundant launch disappears
    quietly instead of thrashing against the live server's port 8080 bind.
    """
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    try:
        sock.bind(("127.0.0.1", srv._SERVER_LOCK_PORT))
    except OSError:
        print(f"[FATAL] Another STT server is already running (lock {srv._SERVER_LOCK_PORT}); exiting.")
        sys.stdout.flush()
        sys.exit(0)
    srv._server_lock_socket = sock  # keep reference alive; OS releases on process exit
