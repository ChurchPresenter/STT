"""Handing over to the checkout's watchdog, restarting it, and its status and commands.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import json
import logging
import os
import subprocess
import sys
import threading
import time

wd: Any = None


def _source_head():
    """Short git HEAD of the SOURCE checkout, or '' if unavailable.

    Used to tell whether an auto-update has advanced the on-disk watchdog code
    past what the running process launched with (i.e. a restart would apply it).
    """
    git = wd._which("git")  # augmented path: finds MinGit/fresh installs too
    if not (git and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git"))):
        return ""
    try:
        r = subprocess.run([git, "-C", wd.SOURCE_DIR, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10,
                           creationflags=wd._CREATE_NO_WINDOW)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _relaunch_watchdog(pm=None):
    """Restart the watchdog by re-running the current launcher. Never returns.

    Re-execs the *same* entry point: a frozen .app re-runs the app (so macOS
    keeps its identity/icon), whose main() then loads the latest source
    in-process; a source install re-runs its script. Clearing STT_WD_FROMSOURCE
    makes the fresh run pick up any newer pulled source. Stops the managed
    server first so it isn't orphaned; the fresh watchdog starts its own.
    """
    if pm is not None:
        try:
            pm.stop(timeout=20)  # also sets no_restart so the crash thread stays quiet
        except Exception as e:
            logging.warning(f"[WATCHDOG] Could not stop STT before relaunch: {e}")
    os.environ.pop("STT_WD_FROMSOURCE", None)  # let the fresh run re-load the latest source
    if wd._FROZEN:
        exe, argv = sys.argv[0], list(sys.argv)      # re-run the .app itself
    else:
        exe, argv = sys.executable, [sys.executable, *sys.argv]  # python + script + flags
    logging.info(f"[WATCHDOG] Relaunching: {' '.join(argv)}")
    if wd.IS_WINDOWS:
        # os.execv is unreliable under a frozen build on Windows; spawn + exit.
        subprocess.Popen(argv, close_fds=False, creationflags=wd._CREATE_NO_WINDOW)
        os._exit(0)
    else:
        os.execv(exe, argv)


def _maybe_handoff_to_source(args):
    """Frozen binary: run the pulled SOURCE watchdog *in-process* so updates apply.

    Once provisioned, the frozen bootstrapper loads SOURCE_DIR/stt/watchdog.py
    (the git-updated code) and runs its main() within this very process, instead
    of exec-ing into the venv python. Staying inside the .app keeps its identity
    and Dock icon (and its bundled Tcl/Tk), while still running the latest
    watchdog code — for the daemon and the GUI window alike. The watchdog only
    needs stdlib + tkinter + certifi + sentry, all bundled, so no venv is needed
    (only the server subprocess uses the venv). Source installs run directly.

    Guarded against loops (STT_WD_FROMSOURCE) and broken pulls (py_compile); any
    load/run failure falls back to the bundled code so a bad pull can't brick it.
    """
    if not wd._FROZEN or os.environ.get("STT_WD_FROMSOURCE"):
        return
    if not wd.is_provisioned():
        return  # first run: no source yet — provision as the frozen binary first
    if not os.path.isfile(wd.WATCHDOG_SCRIPT):
        return
    # Broken-pull guard: don't run source that won't even compile.
    try:
        import py_compile
        py_compile.compile(wd.WATCHDOG_SCRIPT, doraise=True)
    except Exception as e:
        logging.warning(f"[WATCHDOG] Source watchdog won't compile ({e}); staying on bundled code")
        return
    os.environ["STT_WD_FROMSOURCE"] = "1"  # so the source's own hand-off check no-ops (no re-entry)
    # The source swaps in its own stt package (_adopt_own_stt_package); a failed
    # hand-off puts the bundled one back for the code that carries on below.
    bundled = {n: m for n, m in sys.modules.items() if n == "stt" or n.startswith("stt.")}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("stt_watchdog_source", wd.WATCHDOG_SCRIPT)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {wd.WATCHDOG_SCRIPT}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        logging.info("[WATCHDOG] Running source watchdog in-process (keeps app identity/icon)")
        mod.main()
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        logging.error(f"[WATCHDOG] Source watchdog failed in-process ({e}); using bundled code")
        os.environ.pop("STT_WD_FROMSOURCE", None)
        for name in [n for n in sys.modules if n == "stt" or n.startswith("stt.")]:
            del sys.modules[name]
        sys.modules.update(bundled)
        return  # fall through: frozen main() continues with the bundled code


def _fresh_provisioner(log):
    """A Provisioner bound to the just-pulled source, not whatever Provisioner
    was already imported when this process (or its last handoff) started.

    `git reset --hard` only changes files on disk — it does not touch this
    process's already-imported modules. A caller that reinstalls deps right
    after a pull by calling the in-process `Provisioner` is testing the *old*
    install logic against the *new* requirements.txt. That is exactly how a
    fix to the install logic itself (e.g. wheel_policy's --only-binary) can
    never reach a machine via auto-update: the reinstall fails the same way it
    always did, the caller rolls the pull back to undo it, and the fix is
    discarded along with everything else in the commit.

    Loads SOURCE_DIR/stt/watchdog.py fresh, the same way _maybe_handoff_to_source
    does, and falls back to the already-imported Provisioner on any failure — a
    pull that doesn't even compile must not block the rollback path, which still
    needs to reinstall deps for the commit being restored.

    Reads SOURCE_DIR at call time rather than the WATCHDOG_SCRIPT constant
    (fixed at import), since a test-swapped or otherwise-relocated SOURCE_DIR
    should not have this method reach outside it.
    """
    try:
        import importlib.util
        script = os.path.join(wd.SOURCE_DIR, "stt", "watchdog.py")
        spec = importlib.util.spec_from_file_location("stt_watchdog_fresh", script)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Provisioner(log=log)
    except Exception as e:
        logging.warning(f"[WATCHDOG] Could not load fresh install logic ({e}); "
                         f"reinstalling with the running watchdog's own Provisioner")
        return wd.Provisioner(log=log)


def _sync_source_to_bundle():
    """Bring the source checkout up to the installed app's version.

    A newer .app installed over an older source checkout leaves the running
    ('run') version behind the app ('app') version until the scheduled/manual
    auto-update catches up. When the frozen bundle is newer than the source,
    fast-forward the source to the bundle's release tag (and reinstall deps,
    which may have changed) so a fresh install is immediately in sync. Frozen +
    provisioned only; run it before handing off so the newer code is loaded.
    """
    if not wd._FROZEN or os.environ.get("STT_WD_FROMSOURCE"):
        return
    git = wd._which("git")  # augmented path: finds MinGit/fresh installs too
    if not (git and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git"))):
        return
    try:
        bundle = wd.read_bundle_version()
        source = wd.read_version()
        if wd.parse_version(source) >= wd.parse_version(bundle):
            return  # source already at least as new as the app
        logging.info(f"[WATCHDOG] Source ({source}) is behind the app ({bundle}); syncing…")
        subprocess.run([git, "-C", wd.SOURCE_DIR, "fetch", "--depth", "1", "--force",
                        "origin", "+refs/tags/*:refs/tags/*"],
                       capture_output=True, timeout=120, creationflags=wd._CREATE_NO_WINDOW)
        target = None
        for ref in (f"v{bundle}", bundle):
            if subprocess.run([git, "-C", wd.SOURCE_DIR, "rev-parse", "--verify", "--quiet", ref],
                              capture_output=True, creationflags=wd._CREATE_NO_WINDOW).returncode == 0:
                target = ref
                break
        if not target:
            logging.warning(f"[WATCHDOG] No tag for {bundle}; leaving auto-update to catch up")
            return
        subprocess.run([git, "-C", wd.SOURCE_DIR, "reset", "--hard", target],
                       capture_output=True, timeout=60, creationflags=wd._CREATE_NO_WINDOW)
        subprocess.run([git, "-C", wd.SOURCE_DIR, "clean", "-fd"], capture_output=True, timeout=60,
                       creationflags=wd._CREATE_NO_WINDOW)
        try:
            wd._fresh_provisioner(lambda m: logging.info(f"[SYNC] {m}")).install_deps_only()
        except Exception as e:
            logging.warning(f"[WATCHDOG] Dep sync after source bump failed: {e}")
        logging.info(f"[WATCHDOG] Source synced to {wd.read_version()}")
    except Exception as e:
        logging.warning(f"[WATCHDOG] Source sync skipped: {e}")


def _quit_watchdog(pm=None):
    """Fully stop STT: stop the managed server, and on macOS boot the LaunchAgents
    out so KeepAlive doesn't relaunch the daemon. Never returns.

    macOS: the daemon is a per-user LaunchAgent (KeepAlive=true) — a bare exit
    would be relaunched, so `launchctl bootout` the daemon and the control-window
    agent (which also closes any monitor window). Linux/Windows: the supervisor
    doesn't restart a clean exit, so stopping + exiting is enough."""
    try:
        if pm is not None:
            pm.stop(timeout=15)
    except Exception as e:
        logging.warning(f"[WATCHDOG] Error stopping STT during quit: {e}")
    if wd.IS_MACOS:
        uid = str(os.getuid())  # type: ignore[attr-defined]  # guarded by IS_MACOS
        agents = os.path.join(os.path.expanduser("~"), "Library", "LaunchAgents")
        for label in ("com.stt.gui", "com.stt.watchdog"):
            plist = os.path.join(agents, f"{label}.plist")
            try:
                subprocess.run(["launchctl", "bootout", f"gui/{uid}", plist],
                               capture_output=True, timeout=10)
            except Exception:
                pass
    logging.info("[WATCHDOG] Quit requested — STT stopped.")
    os._exit(0)


def _write_wd_status(state, updater):
    """Publish the daemon's update status so a client (monitor) window — which
    has no access to the daemon's in-memory state — can display it."""
    try:
        # A restart is needed when the daemon's running code is behind the pulled
        # source (its launch commit != the current source HEAD).
        cur = wd._source_head()
        restart_needed = bool(wd._LAUNCH_HEAD) and bool(cur) and cur != wd._LAUNCH_HEAD
        data = {
            "last_update_check": state.get("last_update_check"),
            "last_update_result": state.get("last_update_result"),
            "pending": bool(getattr(updater, "_pending_update", None)),
            "status": state.get("status"),  # process-level: so a client can show Starting/Running/…
            "restart_needed": restart_needed,
        }
        tmp = wd.WD_STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, wd.WD_STATUS_FILE)
    except Exception:
        pass


def _watchdog_control_loop(state, pm, updater):
    """Let a client (monitor) window drive this daemon's updater.

    The client can't call the updater directly (separate process), so it drops a
    one-word command file; here we execute it and publish status back. Runs only
    in the owning daemon (GUI or headless), never in a monitor window."""
    busy = threading.Event()

    def _run_check():
        busy.set()
        try:
            updater.check_for_update()
        finally:
            busy.clear()

    def _run_update():
        busy.set()
        try:
            updater.check_for_update()
            updater.apply_pending_update()  # stops the server, applies, restarts
        finally:
            busy.clear()

    try:
        if os.path.exists(wd.WD_CMD_FILE):
            os.remove(wd.WD_CMD_FILE)  # discard a stale command from a previous run
    except OSError:
        pass

    while not state.get("stop_requested"):
        wd._write_wd_status(state, updater)
        try:
            if os.path.exists(wd.WD_CMD_FILE):
                with open(wd.WD_CMD_FILE, encoding="utf-8") as f:
                    cmd = f.read().strip()
                os.remove(wd.WD_CMD_FILE)
                if cmd == "restart":
                    wd._relaunch_watchdog(pm)  # never returns
                elif cmd == "quit":
                    wd._quit_watchdog(pm)  # never returns
                elif not busy.is_set():
                    if cmd == "check":
                        threading.Thread(target=_run_check, daemon=True).start()
                    elif cmd == "update":
                        threading.Thread(target=_run_update, daemon=True).start()
        except Exception:
            pass
        time.sleep(2)
