"""Restarting, updating and stopping the server.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import multiprocessing
import os
import secrets
import sys
import threading
import time
from time import sleep

from stt import server_restart as _server_restart

srv: Any = None


def restart_transcription():
    """API endpoint to restart the transcription process only (not the whole server).

    Use this for:
    - Restarting transcription after model changes
    - Resetting audio capture without losing web server connection

    For full server restart (config changes, port changes), use /api/server/restart instead.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        if srv.transcription_process is not None and srv.transcription_process.is_alive():
            # Send stop command
            srv.control_queue.put({"command": "stop"})
            sleep(2)  # Wait for graceful shutdown

            # Terminate if still alive
            if srv.transcription_process.is_alive():
                srv.transcription_process.terminate()
                srv.transcription_process.join(timeout=5)

                # Force kill if still alive
                if srv.transcription_process.is_alive():
                    srv.transcription_process.kill()
                    srv.transcription_process.join(timeout=2)

            # Start new process
            srv.transcription_process = srv._spawn_worker()

            # CRITICAL: Update global reference for signal handler
            vars(srv)["thread1"] = srv.transcription_process

            srv.control_queue.put({"command": "start"})
            # A restart begins a session like any other start, so the map hears
            # about it — a model change mid-event must not make the service vanish.
            srv._ping_transcription_started()

            return srv.jsonify(
                {
                    "success": True,
                    "message": "Transcription process restarted successfully!",
                }
            )
        else:
            return srv.jsonify(
                {"success": False, "error": "Transcription process is not running"}
            ), 500
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def _terminate_child_processes():
    """Best-effort teardown of every multiprocessing child before an execv.

    Children forked after the web server bound its socket inherit the bound
    fd; any that survive an in-place execv keep the port held and the fresh
    process dies with EADDRINUSE.
    """
    srv._server_shutting_down.set()  # requests still in flight must not report the loss
    try:
        srv.mp_manager.shutdown()
    except Exception:
        pass
    for child in multiprocessing.active_children():
        try:
            child.terminate()
            child.join(timeout=3)
            if child.is_alive():
                child.kill()
                child.join(timeout=1)
        except Exception as e:
            print(f"[RESTART] Error terminating child PID={child.pid}: {e}")


def perform_server_restart():
    """Restart the whole server process.

    Prefers supervisor-managed restarts: under systemd, `systemctl restart`
    is atomic and the unit's stop script cleans up straggler processes that
    may still hold the bound server socket. Falls back to the restart
    scripts, then to an in-place execv as a last resort.
    """
    import subprocess

    # Signal emit threads to stop touching the Manager proxy before we tear it down.
    srv._server_shutting_down.set()

    # Close any public tunnel: cloudflared is our child, and a restart would
    # otherwise orphan it still advertising a URL that reaches the old port.
    try:
        if srv._cloudflare_tunnel is not None:
            srv._cloudflare_tunnel.stop(reason="server restarting")
    except Exception as e:
        print(f"[TUNNEL] Could not stop tunnel before restart: {e}")

    # Under the watchdog, restarting is the watchdog's job: a restart script here would
    # start a second, unmanaged server beside the one it respawns. Exit with the code
    # that asks it to start us again at once (stt/server_restart.py).
    if _is_watchdog_managed():
        print(f"[RESTART] Managed by the watchdog; exiting {_server_restart.RESTART_EXIT_CODE} for it to restart us")
        _terminate_child_processes()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_server_restart.RESTART_EXIT_CODE)

    # The scripts live in the checkout (BUNDLE_DIR), never the data dir: looking in
    # APP_DIR is what made the Restart button stop the server and never start it.
    script_dir = srv.BUNDLE_DIR
    if sys.platform.startswith('win'):
        restart_bat = _server_restart.restart_script(srv.BUNDLE_DIR, windows=True)
        if restart_bat:
            print("[RESTART] Calling restart_server.bat...")
            # Outside our process tree: the script stops the server with taskkill /T,
            # which would otherwise take the script down with it (stt/server_restart.py).
            subprocess.Popen(
                _server_restart.detached_script_command(restart_bat),
                cwd=script_dir,
                # NEW_PROCESS_GROUP: survive this process's exit. NO_WINDOW: the
                # server runs windowless — cmd would flash a console otherwise.
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
            )
        else:
            # No script (a frozen build): start this same server again directly, by
            # absolute path — argv[0] is relative to wherever it was first started.
            print("[RESTART] restart_server.bat not found, spawning directly...")
            subprocess.Popen(
                _server_restart.relaunch_argv(sys.executable, os.path.abspath(srv.__file__),
                                              sys.argv, frozen=srv._is_frozen),
                cwd=script_dir,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        sleep(1)
        # End the worker and the Manager ourselves rather than leave it to their parent
        # watch: os._exit runs no cleanup, and these outlived the server here before.
        _terminate_child_processes()
        os._exit(0)
        return

    # Use systemctl restart if running as a systemd service
    # This is atomic - systemd handles stop+start without race conditions
    under_systemd = False
    for service_name in ["stt-watchdog", "stt-server", "stt"]:
        try:
            result = subprocess.run(
                ["systemctl", "is-active", "--quiet", service_name],
                capture_output=True,
            )
        except OSError:
            break  # no systemctl on this system (e.g. macOS)
        if result.returncode == 0:
            under_systemd = True
            print(f"[RESTART] Restarting via systemctl ({service_name})...")
            # Run synchronously so a failure (e.g. "Interactive authentication
            # required" when the unit runs as an unprivileged user) is detected
            # and we can fall back. On success systemd SIGTERMs this process
            # while we wait, so a zero exit is never actually observed here.
            for cmd in (["systemctl", "restart", service_name],
                        ["sudo", "-n", "systemctl", "restart", service_name]):
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                except Exception as e:
                    print(f"[RESTART] {' '.join(cmd[:2])} error: {e}")
                    continue
                if r.returncode == 0:
                    sleep(30)  # systemd is stopping us; don't race it with a fallback
                    return
                print(f"[RESTART] {' '.join(cmd[:2])} failed: {(r.stderr or r.stdout).strip()}")
            print("[RESTART] systemctl needs privileges this unit doesn't have; using in-place restart")
            break

    # Not under systemd: prefer restart_server.sh, which fully replaces the
    # process tree. Under systemd we must NOT use it — it would spawn a server
    # systemd doesn't manage — so an in-place execv keeps the unit's PID lineage.
    restart_script = _server_restart.restart_script(srv.BUNDLE_DIR, windows=False)

    if not under_systemd and restart_script:
        print("[RESTART] Calling restart_server.sh...")
        subprocess.Popen(
            ["bash", restart_script],
            cwd=script_dir,
            start_new_session=True,
        )
        sleep(2)
        os._exit(0)
    else:
        print("[RESTART] Restarting in place via execv...")
        # Children hold the bound server socket across an execv; reap them
        # first or the re-exec'd server can't rebind its port.
        _terminate_child_processes()
        sys.stdout.flush()
        sys.stderr.flush()
        # werkzeug marks its listen socket inheritable (run_simple calls
        # set_inheritable(True) for reloader fd-passing even with the reloader
        # off), so it would survive the execv and the fresh process could never
        # rebind. Close every fd above stderr; nothing may outlive the exec.
        os.environ.pop("WERKZEUG_SERVER_FD", None)
        try:
            import resource
            maxfd = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            if maxfd == resource.RLIM_INFINITY or maxfd > (1 << 20):
                maxfd = 1 << 20
        except Exception:
            maxfd = 65536
        os.closerange(3, maxfd)
        os.execv(sys.executable, _server_restart.relaunch_argv(
            sys.executable, os.path.abspath(srv.__file__), sys.argv, frozen=srv._is_frozen))


def restart_server():
    """API endpoint to restart the entire server (full application restart).

    Use this for:
    - Applying config changes that require full restart (port, host, etc.)
    - Loading new dependencies or major updates

    For just restarting transcription (model changes), use /api/restart instead.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        # Return success response before restarting
        response = srv.jsonify(
            {
                "success": True,
                "message": "Server is restarting... Please wait 10-15 seconds and refresh the page.",
            }
        )

        # Schedule restart after response is sent
        def do_restart():
            sleep(1)  # Wait for response to be sent
            print("[RESTART] Server restart requested via API")
            perform_server_restart()

        restart_thread = threading.Thread(target=do_restart, daemon=True)
        restart_thread.start()

        return response

    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def update_server():
    """Pull the latest code (git fast-forward) and, if it advanced, restart to
    apply it — the web-UI equivalent of update_server.sh. Reuses the same
    non-destructive self-update the nightly auto-update uses."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    # Frozen/watchdog installs update via releases, not a git pull.
    if _is_watchdog_managed():
        return srv.jsonify({"success": False,
                        "message": "This install is managed by the watchdog; it updates via releases, not a git pull."})

    # Don't yank code + restart out from under a live session.
    if srv._ts_get("running"):
        return srv.jsonify({"success": False,
                        "message": "Transcription is running — stop it before updating."})

    try:
        from stt.self_update import git_self_update
        updated, reason = git_self_update(srv.BUNDLE_DIR)

        if not updated:
            messages = {
                "up-to-date": "Already up to date — no new code to apply.",
                "dirty-worktree": "Local uncommitted changes are present; not updating (nothing was changed).",
                "not-fast-forwardable": "The checkout has diverged or unpushed commits; not updating (nothing was changed).",
                "not-a-git-checkout": "This is not a git checkout, so it can't self-update.",
                "error": "Update check failed — see the server log.",
            }
            return srv.jsonify({"success": True, "updated": False,
                            "message": messages.get(reason, f"No update applied ({reason}).")})

        # Advanced to new code — restart to load it (same pattern as /restart).
        def do_update_restart():
            sleep(1)  # let the response flush first
            print("[UPDATE] Update pulled via API; restarting to apply")
            perform_server_restart()

        threading.Thread(target=do_update_restart, daemon=True).start()
        return srv.jsonify({"success": True, "updated": True,
                        "message": "Updated to the latest code. Restarting… wait 10-15 seconds and refresh."})

    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def generate_access_token():
    """Return a fresh random URL access token for the settings UI to save into
    web_server.access_token. Does not persist it — the normal settings save does."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    return srv.jsonify({"success": True, "token": secrets.token_urlsafe(24)})


def _is_watchdog_managed():
    """True when launched under the watchdog, which owns its own updater.

    The watchdog sets STT_MANAGED=1 (and STT_DATA_DIR); either signals managed
    mode, so a direct-run git-pull doesn't double up with the watchdog's updates.
    """
    return _server_restart.is_watchdog_managed(os.environ)


def _self_update_enabled():
    return bool(srv.config.get("auto_update", {}).get("enabled", True))


def _self_update_allow_reset():
    """Recover a diverged checkout (force-pushed upstream) by resetting onto it."""
    return bool(srv.config.get("auto_update", {}).get("reset_on_diverged_upstream", True))


def _restart_for_update():
    """Restart the server process to load the pulled update.

    Delegates to perform_server_restart(): under systemd that's an atomic
    `systemctl restart` whose stop script reaps every child; the execv
    fallback tears down multiprocessing children first, since any child
    forked after the web server bound its port keeps that socket alive
    across an in-place execv and the re-exec'd server dies with EADDRINUSE.
    """
    perform_server_restart()


def _run_startup_self_update():
    """One-shot git self-update before any worker/threads start (direct runs only)."""
    if _is_watchdog_managed() or not _self_update_enabled():
        return
    try:
        from stt.self_update import git_self_update, restart_via_execv
        updated, reason = git_self_update(srv.BUNDLE_DIR, allow_reset=_self_update_allow_reset())
        if updated:
            print("[AUTO-UPDATE] Update pulled at startup; restarting...")
            restart_via_execv()  # no worker yet -> clean re-exec
        else:
            print(f"[AUTO-UPDATE] Startup update check: {reason}")
    except Exception as e:
        print(f"[AUTO-UPDATE] Startup self-update error: {e}")


def _run_optional_dep_preflight():
    """Install optional packages the live config asks for and the venv lacks.

    The same check start_server.sh runs, asked from inside the app because that is where
    production actually starts: the launchd plist and the systemd unit both exec this
    script directly, so a crash restart, a reboot or the watchdog never touched the
    wrapper's copy of it. A venv rebuild drops llama-cpp-python (requirements.txt omits it
    on purpose), get_local_llm() then returns None, and llm.fallback="skip" hands every
    caption back untranslated with HTTP 200 — which is how a live service ran 45 minutes on
    passthrough captions with nothing but one log line per caption to show for it.

    Best-effort by construction: stt.optional_deps reports and returns on every failure
    path, so the worst case is starting exactly as we would have started anyway.
    """
    try:
        from stt.optional_deps import ensure as _ensure_optional_deps
        started = time.perf_counter()
        installed = _ensure_optional_deps(srv.BUNDLE_DIR, srv.APP_DIR)
        if installed:
            print(f"[DEPS] Installed {installed} optional package(s) in "
                  f"{time.perf_counter() - started:.0f}s")
    except Exception as e:
        print(f"[DEPS] Optional dependency check failed: {type(e).__name__}: {e}")


def _self_update_loop():
    """Git self-update, applied once the server has been idle for a while.

    Checks hourly, but only once nothing has been transcribing for
    auto_update.idle_minutes (default 10): the idle gate replaced a fixed 1am hour
    that a box switched on only for services never reached. The one-shot startup
    check still catches a box up at boot."""
    import time
    from stt.self_update import IdleGate, git_self_update
    try:
        idle_minutes = float(srv.config.get("auto_update", {}).get("idle_minutes", 10))
    except (TypeError, ValueError):
        idle_minutes = 10.0
    gate = IdleGate(max(0.0, idle_minutes) * 60)
    check_interval = 3600
    poll = 60
    next_check = time.monotonic() + check_interval
    print(f"[AUTO-UPDATE] Checking hourly; applies after {idle_minutes:g} min idle")
    while True:
        time.sleep(poll)
        if srv._server_shutting_down.is_set():
            return
        now = time.monotonic()
        if not gate.due(bool(srv._ts_get("running")), now) or now < next_check:
            continue
        next_check = now + check_interval
        try:
            updated, reason = git_self_update(srv.BUNDLE_DIR, allow_reset=_self_update_allow_reset())
            if not updated and reason == "not-fast-forwardable":
                # Otherwise the only trace is one startup line, and a box can sit
                # frozen on old code for weeks with nothing in the log saying why.
                print("[AUTO-UPDATE] Checkout diverged from upstream; not updating. Set "
                      "auto_update.reset_on_diverged_upstream, or reset the checkout by hand.")
            if updated:
                # git_self_update does a network pull that can take many
                # seconds; re-check the idle-gate afterwards so a session that
                # started during the pull isn't force-restarted mid-service.
                # The pulled code stays on disk and applies on the next idle tick.
                if srv._ts_get("running"):
                    print("[AUTO-UPDATE] Update pulled but a session started during the pull; deferring restart")
                    continue
                print("[AUTO-UPDATE] Update pulled; restarting to apply...")
                _restart_for_update()
        except Exception as e:
            print(f"[AUTO-UPDATE] Periodic self-update error: {e}")


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/restart", methods=["POST"])(restart_transcription)
    app.route("/api/server/restart", methods=["POST"])(restart_server)
    app.route("/api/server/update", methods=["POST"])(update_server)
    app.route("/api/server/access-token", methods=["POST"])(generate_access_token)
