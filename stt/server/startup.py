"""Starting the server: the route groups, the worker, the web server and the demo.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import multiprocessing
import os
import signal
import sys
import threading

from stt import (
    access_routes as _access_routes,
    asr_library_routes as _asr_library_routes,
    asr_model_routes as _asr_model_routes,
    demo_mode as _demo_mode,
    engine_install as _engine_install,
    engine_routes as _engine_routes,
    fd_limit as _fd_limit,
    latency_routes as _latency_routes,
    file_manager_routes as _file_manager_routes,
    file_mover_routes as _file_mover_routes,
    shutdown_channel as _shutdown_channel,
    translation_model_routes as _translation_model_routes,
    voice_model_routes as _voice_model_routes,
)
from stt.downloads import download_url_to_file
from stt.optional_deps import has_nvidia_gpu
from stt.self_update import find_uv

srv: Any = None

_gpu = (False, 0)


def _probed_gpu():
    """Asked again until it works once: the answer takes seconds, and a card can turn up late."""
    global _gpu
    if not _gpu[0]:
        _gpu = _engine_install.probe_gpu() if has_nvidia_gpu() else (False, 0)
    return _gpu


def attach_route_groups():
    """Hand each separate group of routes what it uses of the server."""
    _access_routes.register(srv.app, _access_routes.Host(
        config=lambda: srv.config,
        save_config=srv.save_config,
        state_get=srv._ts_get,
        check_ip_whitelist=lambda: srv.check_ip_whitelist(),
        control_params=srv._control_params,
        request_origin=srv._request_origin,
        note_access_detail=srv._note_access_detail,
        auth_sessions=srv.auth_sessions,
        auth_sessions_lock=srv.auth_sessions_lock,
        generate_session_token=srv.generate_session_token,
        support_sessions=srv._support_sessions,
        get_tunnel=srv._get_tunnel,
        tunnel_config=srv._tunnel_config,
        tunnel_bin_dir=srv._tunnel_bin_dir,
        resolve_cloudflared=srv._resolve_cloudflared,
        download=lambda *a, **k: download_url_to_file(*a, **k),  # defined further down
        idle_since=lambda: srv._transcription_idle_since,
    ))
    host = _file_manager_routes.Host(
        app_dir=srv.APP_DIR,
        config_file=srv.CONFIG_FILE,
        config=lambda: srv.config,
        save_config=srv.save_config,
        state=lambda: srv.transcription_state,
        state_get=srv._ts_get,
        check_ip_whitelist=lambda: srv.check_ip_whitelist(),
        control_params=srv._control_params,
        safe_managed_path=srv.safe_managed_path,
        make_db_world_readable=srv.make_db_world_readable,
        sweep_db_sidecars=lambda: srv.sweep_db_sidecars(),
        mover_running=srv.set_file_mover_running,
        mover_result=srv.set_file_mover_result,
        mover_runtime=srv.get_file_mover_runtime,
    )
    _file_manager_routes.register(srv.app, host)
    _file_mover_routes.register(srv.app, host)
    host = _asr_model_routes.Host(
        models_dir=srv.MODELS_DIR,
        config=lambda: srv.config,
        save_config=srv.save_config,
        state_get=lambda *a, **k: srv._ts_get(*a, **k),
        check_ip_whitelist=lambda *a, **k: srv.check_ip_whitelist(*a, **k),
        models_not_writable_response=lambda *a, **k: srv._models_not_writable_response(*a, **k),
        lazy_import_ml_libraries=lambda *a, **k: srv._lazy_import_ml_libraries(*a, **k),
        remove_tts_model=lambda: srv.app.view_functions["remove_tts_model"](),
        piper_model_dir=lambda *a, **k: srv._get_piper_model_dir(*a, **k),
        supertonic_dir=lambda *a, **k: srv._get_supertonic_dir(*a, **k),
        is_piper_model_downloaded=lambda *a, **k: srv._is_piper_model_downloaded(*a, **k),
        is_supertonic_downloaded=lambda *a, **k: srv._is_supertonic_downloaded(*a, **k),
    )
    _asr_model_routes.register(srv.app, host)
    _asr_library_routes.register(srv.app, host)
    _engine_routes.register(srv.app, _engine_routes.Host(
        models_dir=srv.MODELS_DIR,
        config=lambda: srv.config,
        save_config=srv.save_config,
        state_get=lambda *a, **k: srv._ts_get(*a, **k),
        check_ip_whitelist=lambda *a, **k: srv.check_ip_whitelist(*a, **k),
        models_not_writable_response=lambda *a, **k: srv._models_not_writable_response(*a, **k),
        find_uv=lambda: find_uv(srv.BUNDLE_DIR),
        gpu=_probed_gpu,
    ))
    _latency_routes.register(srv.app, _latency_routes.Host(
        config=lambda: srv.config,
        save_config=srv.save_config,
        state_get=lambda *a, **k: srv._ts_get(*a, **k),
        check_ip_whitelist=lambda *a, **k: srv.check_ip_whitelist(*a, **k),
        sessions_dir=srv.BACKUP_DIR,
    ))
    _translation_model_routes.register(srv.app, _translation_model_routes.Host(
        app_dir=srv.APP_DIR,
        models_dir=srv.MODELS_DIR,
        check_ip_whitelist=lambda *a, **k: srv.check_ip_whitelist(*a, **k),
        models_not_writable_response=lambda *a, **k: srv._models_not_writable_response(*a, **k),
        ensure_panns_labels_csv=lambda *a, **k: srv.ensure_panns_labels_csv(*a, **k),
        panns_checkpoint_ok=lambda *a, **k: srv.panns_checkpoint_ok(*a, **k),
        panns_checkpoint_path=lambda *a, **k: srv.panns_checkpoint_path(*a, **k),
        panns_labels_home_path=lambda *a, **k: srv.panns_labels_home_path(*a, **k),
        panns_checkpoint_url=srv.PANNS_CHECKPOINT_URL,
        panns_labels_min_bytes=srv._PANNS_LABELS_MIN_BYTES,
    ))
    _voice_model_routes.register(srv.app, _voice_model_routes.Host(
        bundle_dir=srv.BUNDLE_DIR,
        models_dir=srv.MODELS_DIR,
        config=lambda: srv.config,
        state=lambda: srv.transcription_state,
        check_ip_whitelist=lambda *a, **k: srv.check_ip_whitelist(*a, **k),
        piper_model_dir=lambda *a, **k: srv._get_piper_model_dir(*a, **k),
        supertonic_dir=lambda *a, **k: srv._get_supertonic_dir(*a, **k),
        is_piper_model_downloaded=lambda *a, **k: srv._is_piper_model_downloaded(*a, **k),
        is_supertonic_downloaded=lambda *a, **k: srv._is_supertonic_downloaded(*a, **k),
        supertonic_styles=srv._supertonic_styles,
        is_tts_model_loaded=lambda *a, **k: srv.is_tts_model_loaded(*a, **k),
        unload_tts_model=lambda *a, **k: srv.unload_tts_model(*a, **k),
        local_llm_available=lambda *a, **k: srv.local_llm_available(*a, **k),
    ))


def run_demo():
    """Replay a recorded service: no worker process, and none of the usual start-up work."""
    from stt import demo_playback as _demo_playback
    from stt import demo_window as _demo_window

    # Asked before anything else starts a thread: the probe forks, and forking a
    # process that already holds a lock in another thread is how a child hangs
    # instead of answering. See demo_window.display_available.
    srv._demo_show_window = _demo_window.display_available()

    # print() has nowhere to go on the windowed Windows/macOS builds — no
    # console, and PyInstaller's windowed bootloader discards writes to a
    # None stdout rather than raising. Without this, "no window opened" was
    # unfalsifiable: nothing the demo saw ever reached whoever ran it.
    srv._demo_log_path = os.path.join(srv.APP_DIR, "logs", "demo_window.log")

    def _demo_log(line):
        try:
            os.makedirs(os.path.dirname(srv._demo_log_path), exist_ok=True)
            with open(srv._demo_log_path, "a", encoding="utf-8") as _f:
                _f.write(line + "\n")
        except Exception:
            pass

    if not srv._demo_show_window:
        _demo_log(f"[DEMO] No control window: {_demo_window.last_probe_error()}")

    srv._demo_explicit = _demo_mode.requested_session()
    # Only the frozen build carries a recording, so a run from the checkout used
    # to find nothing and exit. Generating a written service is safe where
    # guessing is not — see stt/demo_synth.py.
    srv._demo_source, srv._demo_generated = _demo_mode.ensure_session(
        srv.BUNDLE_DIR, _demo_mode.executable_dir(), srv.APP_DIR, explicit=srv._demo_explicit)
    if not srv._demo_source:
        print(f"[DEMO] The recording asked for does not exist: {srv._demo_explicit}")
        sys.exit(1)
    if srv._demo_generated:
        print("[DEMO] No recording found — generated a synthetic service at "
              f"{srv._demo_source}")
    print(f"[DEMO] Replaying {srv._demo_source}")

    # The player stands in for the transcription worker: it consumes the same
    # control queue and publishes the same shared state, so Start and Stop in
    # the UI drive it through the unmodified routes. Handing it to
    # transcription_process is what stops start_transcription from deciding the
    # worker is dead and spawning a real one.
    srv._demo_player = _demo_playback.Player(
        _demo_playback.PlaybackConfig(source_db=srv._demo_source, session_dir=srv.BACKUP_DIR),
        state=srv.transcription_state, control_queue=srv.control_queue)
    srv._demo_player.start()
    srv.transcription_process = srv._demo_player
    vars(srv)["thread1"] = srv._demo_player
    # The recording holds real output from the real translation engine, so
    # /api/translate can answer with it instead of inventing anything.
    srv._demo_api_state.translations = _demo_playback.translation_pairs(srv._demo_source)

    srv.thread2 = threading.Thread(target=srv.thread2_function, name="web")
    srv.thread2.start()
    vars(srv)["thread2"] = srv.thread2
    print(_demo_mode.startup_banner(srv.DEMO_PORT, _demo_mode.lan_address()), flush=True)
    _demo_mode.open_browser_later(srv.DEMO_PORT)

    def _demo_relaunch(new_port):
        """Re-exec this demo on ``new_port``.

        The port is written into the demo's config before the server reads it,
        so a new process is the only thing that rebinds. The launch wipe means
        the replay starts again, which the window says before doing it.
        """
        command, env = _demo_window.relaunch_command(
            new_port, sys.argv, sys.executable, bool(getattr(sys, "frozen", False)))
        try:
            srv._demo_player.shutdown()
        except Exception:
            pass
        sys.stdout.flush()
        os.execve(command[0], command, env)

    def _demo_relaunch_session(new_session):
        """Re-exec this demo playing ``new_session`` instead."""
        command, env = _demo_window.relaunch_command_for_session(
            new_session, sys.argv, sys.executable, bool(getattr(sys, "frozen", False)))
        try:
            srv._demo_player.shutdown()
        except Exception:
            pass
        sys.stdout.flush()
        os.execve(command[0], command, env)

    def _demo_quit():
        srv.signal_handler(signal.SIGTERM, None)  # exits the process

    srv._demo_sessions_path = _demo_window.sessions_dir(
        _demo_mode.executable_dir(), srv.APP_DIR)
    os.makedirs(srv._demo_sessions_path, exist_ok=True)
    srv._demo_sessions = _demo_mode.available_sessions(
        srv.BUNDLE_DIR, _demo_mode.executable_dir(), srv.APP_DIR, current=srv._demo_source)

    # Tk must own the main thread on macOS, so the window replaces the join loop.
    # A machine with no display (a demo run over ssh) keeps the loop, and so does
    # one where Tk gets further than the probe and then fails: the demo losing
    # its window is a nuisance, the demo not running at all is a broken download.
    if srv._demo_show_window:
        try:
            _demo_window.run(
                srv.DEMO_PORT, srv._demo_source, srv.SERVER_DISPLAY_VERSION,
                on_quit=_demo_quit, on_set_port=_demo_relaunch,
                status_probe=srv.thread2.is_alive,
                lan=_demo_mode.lan_address(),
                sessions_path=srv._demo_sessions_path,
                sessions=srv._demo_sessions,
                on_select_session=_demo_relaunch_session,
                on_start=lambda: srv.control_queue.put({"command": "start"}),
                on_stop=lambda: srv.control_queue.put({"command": "stop"}),
                transcription_status_probe=lambda: srv._demo_player.running)
            _demo_quit()
        except Exception as _demo_win_err:
            _demo_log(f"[DEMO] Control window crashed: {_demo_win_err}")
            print(f"[DEMO] Control window unavailable ({_demo_win_err}); "
                  "press Ctrl-C to stop the demo.")
    try:
        while srv.thread2.is_alive():
            srv.thread2.join(timeout=1.0)
    except KeyboardInterrupt:
        print("\nDemo interrupted, shutting down...")
    sys.exit(0)


def run_server():
    """Start the worker and the web server, and stay until both have stopped."""
    srv.install_crash_diagnostics("main")
    # Covers launches that skip the watchdog; a no-op when it already raised it.
    srv._fds = _fd_limit.raise_nofile_limit()
    if srv._fds and srv._fds[0] != srv._fds[1]:
        print(f"[FDLIMIT] soft open-file limit {srv._fds[0]} -> {srv._fds[1]}")
    # Single-instance guard: bail out immediately if another server owns this
    # machine, before spawning the worker/threads or doing any startup work.
    # This makes "only one server at a time" hold regardless of launcher
    # (watchdog child, bare service, dev run, or a post-install race).
    # Not for a demo: a second copy should take the next free port rather than
    # refuse to start, and it shares no state with the first.
    if not srv.DEMO:
        srv.acquire_server_lock()
    # Bound server.log at startup (small breadcrumb log; rotated across launches)
    try:
        srv._srv_log = os.path.join(srv.APP_DIR, "server.log")
        if os.path.exists(srv._srv_log) and os.path.getsize(srv._srv_log) > 5_000_000:
            os.replace(srv._srv_log, srv._srv_log + ".1")
    except OSError:
        pass
    signal.signal(signal.SIGINT, srv.signal_handler)
    if sys.platform != "win32":
        signal.signal(signal.SIGTERM, srv.signal_handler)

    # Windows cannot deliver SIGTERM across processes, so a watchdog-managed
    # worker used to be stopped with TerminateProcess — no cleanup, risking
    # mid-write cuts to the transcription DB and backup files. The watchdog
    # holds our stdin pipe and writes 'shutdown' to request the same graceful
    # teardown the signals trigger. EOF alone is deliberately ignored (a dead
    # watchdog must not stop the service; its replacement re-attaches).
    if srv._is_watchdog_managed():
        # Read the pipe from a private duplicate and give fd 0 the null device, so
        # the transcription worker does not inherit the watchdog's shutdown
        # channel — see stt/shutdown_channel.py and issue #13, where a Windows
        # worker wedges at interpreter startup with this handle in play. The
        # channel itself is unchanged; only what children inherit differs.
        srv._shutdown_detach = _shutdown_channel.detach_stdin()
        if not srv._shutdown_detach.detached:
            print(f"[SHUTDOWN] Could not detach the watchdog pipe from stdin "
                  f"({srv._shutdown_detach.error}); reading it in place")

        def _stdin_shutdown_watcher():
            try:
                for line in srv._shutdown_detach.stream:
                    if _shutdown_channel.is_shutdown_request(line):
                        print("[SHUTDOWN] Graceful shutdown requested by watchdog")
                        srv.signal_handler(signal.SIGTERM, None)  # exits the process
            except Exception:
                pass  # stdin closed/unreadable: channel unavailable, signals still apply
        threading.Thread(target=_stdin_shutdown_watcher, daemon=True,
                         name="watchdog-shutdown").start()

    # A demo stops here: no worker process, and none of the startup work below is
    # wanted (git self-update, uv dependency provisioning, a live-map beacon). The
    # web server runs in this process with the playback engine beside it.
    if srv.DEMO:
        run_demo()

    # Direct-run auto-update: fast-forward the checkout before anything spins up.
    # No-op (and no restart) under the watchdog, when disabled, or when there's
    # nothing to pull / the tree isn't safely fast-forwardable.
    srv._run_startup_self_update()

    # Before anything loads a model: the config may be asking for a runtime this venv no
    # longer has. See _run_optional_dep_preflight.
    srv._run_optional_dep_preflight()

    srv.transcription_process = multiprocessing.Process(
        target=srv.thread1_function,
        args=(srv.transcription_state, srv.control_queue, srv.config_queue,
              srv.calibration_state, srv.calibration_data_shared, srv.calibration_step1_data,
              srv.audio_stream_queue, srv.hq_stream_queue)
    )
    # thread2 = multiprocessing.Process(target=thread2_function)
    # thread1 = threading.Thread(target=thread1_function)
    srv.thread2 = threading.Thread(target=srv.thread2_function)

    srv.transcription_process.start()
    srv.thread2.start()

    # Store references in module for restart endpoint and signal handler
    vars(srv)["thread1"] = srv.transcription_process
    vars(srv)["thread2"] = srv.thread2

    # Opt-in auto-start: begin live transcription immediately on launch.
    # The worker (already started above) picks this up from its idle loop,
    # lazily loads the model, and self-selects the default device — no UI,
    # client, or device index required. Mirrors the calibration start path.
    try:
        if srv.load_config().get("audio", {}).get("autostart", False):
            print("[AUTOSTART] audio.autostart enabled; starting transcription")
            srv.control_queue.put({"command": "start"})
            srv.transcription_state["status"] = "starting"
            # An unattended install captions every service it is used for; without
            # this it only ever reported that it was running.
            srv._ping_transcription_started()
    except Exception as e:
        print(f"[AUTOSTART] Failed to auto-start transcription: {e}")

    # Periodic direct-run auto-update (idle-gated). Started here in the main
    # process only, so the multiprocessing worker (which re-imports this module)
    # never spawns a duplicate updater.
    if not srv._is_watchdog_managed() and srv._self_update_enabled():
        threading.Thread(target=srv._self_update_loop, daemon=True, name="SelfUpdate").start()

    # Heartbeat to a paired offload server while transcription runs (main process
    # only — the worker re-imports this module but doesn't run __main__).
    threading.Thread(target=srv._remote_heartbeat_loop, daemon=True, name="RemoteHeartbeat").start()

    # Use a loop with timeout instead of blocking join
    # This makes the main process responsive to signals
    try:
        while srv.transcription_process.is_alive() or srv.thread2.is_alive():
            # A respawn on a request thread can publish a worker before it has
            # started; joining one raises. Wait on the web thread instead.
            if srv.transcription_process.pid is not None:
                srv.transcription_process.join(timeout=1.0)
            srv.thread2.join(timeout=1.0)
    except KeyboardInterrupt:
        print("\nMain process received KeyboardInterrupt, cleaning up...")
        srv.signal_handler(signal.SIGINT, None)
