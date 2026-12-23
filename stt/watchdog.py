#!/usr/bin/env python3
"""
STT Watchdog — crash recovery and auto-updater for speech_to_text.py

Responsibilities:
  - Starts speech_to_text.py as a managed child process
  - Restarts it on crash with exponential backoff
  - Checks GitHub releases hourly; applies updates after 10 minutes of idle while preserving config.json
  - Supports headless daemon mode and desktop GUI (tkinter)
  - Cross-platform: Linux, macOS, Windows

Usage:
  python3 watchdog.py             # auto-detect GUI vs headless
  python3 watchdog.py --gui       # force GUI window
  python3 watchdog.py --headless  # force headless daemon
  python3 watchdog.py --check-update         # one-shot update check then exit
  python3 watchdog.py --channel stable       # set update channel and run
"""

import argparse
import datetime
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import ssl
import urllib.error
import urllib.request
import webbrowser
import zipfile
from typing import ClassVar, Optional

# Root running from a checkout somebody else owns must not leave root-owned
# __pycache__ in it (see stt/owner_exec.py). Before the stt imports below.
if not getattr(sys, "frozen", False) and sys.platform != "win32" and os.geteuid() == 0:
    try:
        if os.stat(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).st_uid != 0:
            sys.dont_write_bytecode = True
    except OSError:
        pass


def _adopt_own_stt_package() -> None:
    """Make ``stt`` mean the package this file sits in, not one already imported.

    A frozen bootstrapper hands off by exec'ing the checkout's watchdog.py inside
    its own process (``_maybe_handoff_to_source``), where ``stt`` is already in
    sys.modules as the *bundled* package. ``from stt import x`` then searches the
    bundle, which is whatever the installed binary was built with: every module
    added since is missing, and the rest are old copies. Seen in the field as
    "cannot import name 'fd_limit' from 'stt' (C:\\Program Files\\STT\\_internal\\
    stt\\__init__.py)" the day fd_limit landed — the hand-off failed and the
    machine stayed on bundled watchdog code, so no watchdog fix could reach it.

    Evicts the other ``stt`` and loads this one explicitly, so its submodules are
    searched for here. The objects the bundled code already holds are untouched.
    """
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    loaded = sys.modules.get("stt")
    if loaded is None:
        return
    own = os.path.normcase(pkg_dir)
    if any(os.path.normcase(os.path.abspath(p)) == own for p in getattr(loaded, "__path__", ())):
        return
    import importlib
    import importlib.util
    for name in [n for n in sys.modules if n == "stt" or n.startswith("stt.")]:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "stt", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
    if spec is None or spec.loader is None:
        return
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["stt"] = pkg
    spec.loader.exec_module(pkg)
    importlib.invalidate_caches()


_adopt_own_stt_package()

try:
    from stt import fd_limit as _fd_limit
    from stt import win_job as _win_job
    from stt.crash_reports import redact_home_paths, scrub_event
    from stt.wheel_policy import only_binary_args
    from stt.server_port import DEFAULT_PORT
    from stt import owner_exec as _owner_exec
    from stt.env_errors import environment_problem as _environment_problem
    from stt.server_restart import RESTART_EXIT_CODE
except ImportError:  # pragma: no cover - depends on how the process was started
    # deploy/stt-watchdog.service and com.stt.watchdog.plist run this file as a
    # plain script, so sys.path[0] is stt/ and the package is not importable.
    # crash_reports is stdlib-only, which is what lets the bootstrapper use it.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from stt import fd_limit as _fd_limit
    from stt import win_job as _win_job
    from stt.crash_reports import redact_home_paths, scrub_event
    from stt.wheel_policy import only_binary_args
    from stt.server_port import DEFAULT_PORT
    from stt import owner_exec as _owner_exec
    from stt.env_errors import environment_problem as _environment_problem
    from stt.server_restart import RESTART_EXIT_CODE

try:
    import certifi
    _SSL_CTX: Optional[ssl.SSLContext] = ssl.create_default_context(cafile=certifi.where())
except Exception as e:
    logging.warning(f"[SSL] certifi unavailable ({e}); using system default certificates")
    _SSL_CTX = None

IS_WINDOWS = sys.platform == "win32"
# Console-window suppression for child processes. The watchdog runs windowless
# (GUI build / hidden daemon), so on Windows every console child — git version
# polls, ffmpeg cleanup, taskkill — would otherwise flash a console window
# (seen in the field as constant flashing). 0 off-Windows: safe to pass always.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IS_MACOS = sys.platform == "darwin"

# ---------------------------------------------------------------------------
# Crash reporting is fully local: crashes are written to logs/crashes/ and
# nothing is ever sent off the machine.
# ---------------------------------------------------------------------------

_FROZEN = getattr(sys, 'frozen', False)

# Layout separates DATA (config/models/logs — never touched by updates) from
# SOURCE (the git checkout + its venv). DATA always lives under ~/.stt so the
# worker's data dir is the per-user, always-writable location and matches what a
# direct-launch server uses (speech_to_text.py resolves the same ~/.stt). When
# frozen, the bootstrapper provisions SOURCE under DATA_DIR/app; run-from-repo
# keeps SOURCE as the checkout so a git pull advances it in place.
DATA_DIR = os.path.join(os.path.expanduser("~"), ".stt")
if _FROZEN:
    SOURCE_DIR = os.path.join(DATA_DIR, "app")
else:
    # This file lives in <repo>/stt/ — the repo root is one level up
    SOURCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = DATA_DIR  # config/logs/crash dumps live in DATA
os.makedirs(APP_DIR, exist_ok=True)

GITHUB_REPO = "ChurchPresenter/STT"
GITHUB_REPO_URL = f"https://github.com/{GITHUB_REPO}"
GITHUB_API_BASE = f"https://api.github.com/repos/{GITHUB_REPO}"
VERSION_FILE = os.path.join(SOURCE_DIR, "VERSION")  # git-managed
CONFIG_DIR = os.path.join(DATA_DIR, "config")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")
LOG_DIR = os.path.join(DATA_DIR, "logs")
MODELS_DIR = os.path.join(DATA_DIR, "models")  # mirrors speech_to_text.py MODELS_DIR
def migrate_config_layout():
    """One-time layout migration: live config files used to sit in DATA_DIR root.
    speech_to_text.py performs the same move-if-absent migration; whichever
    process starts first wins, the other finds nothing left to move. Called
    from main() (not at import) so merely importing this module has no side
    effects — tests import it."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    for name in ("config.json", "custom_dictionary.json", "word_highlighting.json",
                 "whisper_models.json", "faster_whisper_models.json"):
        old = os.path.join(DATA_DIR, name)
        new = os.path.join(CONFIG_DIR, name)
        if os.path.exists(old) and not os.path.exists(new):
            try:
                shutil.move(old, new)
                print(f"[MIGRATE] {name} -> config/{name}")
            except OSError as e:
                print(f"[MIGRATE] Could not move {name}: {e}")

# The worker always runs as a real script from the venv (frozen or dev).
STT_SCRIPT = os.path.join(SOURCE_DIR, "speech_to_text.py")
# The watchdog's own source (in the git-managed checkout). A git pull advances
# this; a frozen binary hands off to it so watchdog updates take effect too.
WATCHDOG_SCRIPT = os.path.join(SOURCE_DIR, "stt", "watchdog.py")

# uv-provisioned Python for the venv (see requirements.txt / CI).
UV_PYTHON_VERSION = "3.11"
# `uv python install` can die with "untrusted mount point" (os error 448) on
# Windows: OneDrive's Files-On-Demand filter driver and the Win11 24H2
# mount-point hardening both refuse the *junction* uv creates as the store's
# minor-version link (astral-sh/uv#19616) — seen in the field, where the
# interpreter extracted fine into two different stores and only the link step
# failed, so relocating the store alone does not recover. Recovery ladder in
# _step_python: salvage the already-extracted interpreter out of the store
# (no junction needed), else retry with the store relocated here —
# %LOCALAPPDATA% is never OneDrive-synced or roamed (the workaround endorsed
# in uv#19616) — then salvage from that.
if IS_WINDOWS:
    UV_PYTHON_FALLBACK_DIR = os.path.join(
        os.environ.get("LOCALAPPDATA")
        or os.path.join(os.path.expanduser("~"), "AppData", "Local"),
        "uv", "python")
else:
    UV_PYTHON_FALLBACK_DIR = os.path.join(DATA_DIR, "uv-python")
# Salvaged interpreters are copied here: a plain directory outside any uv
# store. In-store paths won't do — `uv venv` silently rewrites a store
# interpreter's base to the minor-version link (pyvenv.cfg `home`), which
# resurrects the very junction that could not be created.
UV_SALVAGED_PYTHON_DIR = os.path.join(DATA_DIR, "python")

# Port used only for single-instance lock (never serves traffic)
_LOCK_PORT = 57337
# Separate lock so only one desktop control window opens at a time (57337 guards
# the daemon; monitors don't take it, so they need their own guard).
_GUI_LOCK_PORT = 57339

# Control channel so a client (monitor) window can drive the headless daemon's
# updater: the client drops a one-word command; the daemon publishes status.
WD_CMD_FILE = os.path.join(DATA_DIR, ".wd-cmd")
WD_STATUS_FILE = os.path.join(DATA_DIR, ".wd-status.json")

# SOURCE git commit this process launched with; set in main(). A later divergence
# from the current source HEAD means a restart would apply a pulled update.
_LAUNCH_HEAD = None

BACKOFF = [5, 10, 30, 60]       # seconds between crash restarts; capped at last entry
STABLE_RUN_THRESHOLD = 30        # seconds of uptime before resetting crash counter
UPDATE_CHECK_INTERVAL_S = 3600   # how often the channel is checked for a newer version
STARTUP_UPDATE_DELAY_S = 120     # grace after boot before the first update check
CATCHUP_IDLE_SETTLE_S = 600      # idle needed before a pending update applies
CATCHUP_POLL_S = 60              # how often a pending update looks for idle

# Files/dirs inside SOURCE never replaced wholesale by the zipball-fallback
# update path. "config" is never swapped as a directory — live user settings
# live in DATA_DIR/config, but anything a source install left here must survive,
# so the archive contributes only its tracked *.default.json templates, file by
# file (see _iter_update_items). Without that, an archive-updated install would
# keep the templates it was first installed with forever: new settings would
# never get their defaults and corrupt-config recovery would restore a stale
# template.
_UPDATE_PRESERVE = frozenset({".venv", "config"})


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging():
    from logging.handlers import RotatingFileHandler
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    handlers: "list[logging.Handler]" = [logging.StreamHandler(sys.stdout)]
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        handlers.insert(0, RotatingFileHandler(
            os.path.join(LOG_DIR, "watchdog.log"),
            maxBytes=5_000_000, backupCount=3, encoding="utf-8",
        ))
    except OSError:
        pass
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


def _rotate_if_large(path, max_bytes, backups):
    """Roll path -> path.1 -> path.2 ... when it exceeds max_bytes. Called while
    no process holds the file open (e.g. before (re)launching the STT worker), so
    a plain rename is safe. Best-effort: never raises."""
    try:
        if not os.path.exists(path) or os.path.getsize(path) < max_bytes:
            return
        for i in range(backups - 1, 0, -1):
            src, dst = f"{path}.{i}", f"{path}.{i + 1}"
            if os.path.exists(src):
                os.replace(src, dst)
        os.replace(path, f"{path}.1")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def venv_python(venv_dir=None):
    """Path the venv's Python would live at (whether or not it exists yet)."""
    venv_dir = venv_dir or os.path.join(SOURCE_DIR, ".venv")
    if IS_WINDOWS:
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python3")


def get_python_bin():
    """Return the SOURCE venv Python if present, else the current interpreter."""
    venv_dir = os.path.join(SOURCE_DIR, ".venv")
    if IS_WINDOWS:
        candidates = [
            os.path.join(venv_dir, "Scripts", "python.exe"),
            os.path.join(venv_dir, "Scripts", "python3.exe"),
        ]
    else:
        candidates = [
            os.path.join(venv_dir, "bin", "python3"),
            os.path.join(venv_dir, "bin", "python"),
        ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return sys.executable


def _source_head():
    """Short git HEAD of the SOURCE checkout, or '' if unavailable.

    Used to tell whether an auto-update has advanced the on-disk watchdog code
    past what the running process launched with (i.e. a restart would apply it).
    """
    git = _which("git")  # augmented path: finds MinGit/fresh installs too
    if not (git and os.path.isdir(os.path.join(SOURCE_DIR, ".git"))):
        return ""
    try:
        r = subprocess.run([git, "-C", SOURCE_DIR, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10,
                           creationflags=_CREATE_NO_WINDOW)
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
    if _FROZEN:
        exe, argv = sys.argv[0], list(sys.argv)      # re-run the .app itself
    else:
        exe, argv = sys.executable, [sys.executable, *sys.argv]  # python + script + flags
    logging.info(f"[WATCHDOG] Relaunching: {' '.join(argv)}")
    if IS_WINDOWS:
        # os.execv is unreliable under a frozen build on Windows; spawn + exit.
        subprocess.Popen(argv, close_fds=False, creationflags=_CREATE_NO_WINDOW)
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
    if not _FROZEN or os.environ.get("STT_WD_FROMSOURCE"):
        return
    if not is_provisioned():
        return  # first run: no source yet — provision as the frozen binary first
    if not os.path.isfile(WATCHDOG_SCRIPT):
        return
    # Broken-pull guard: don't run source that won't even compile.
    try:
        import py_compile
        py_compile.compile(WATCHDOG_SCRIPT, doraise=True)
    except Exception as e:
        logging.warning(f"[WATCHDOG] Source watchdog won't compile ({e}); staying on bundled code")
        return
    os.environ["STT_WD_FROMSOURCE"] = "1"  # so the source's own hand-off check no-ops (no re-entry)
    # The source swaps in its own stt package (_adopt_own_stt_package); a failed
    # hand-off puts the bundled one back for the code that carries on below.
    bundled = {n: m for n, m in sys.modules.items() if n == "stt" or n.startswith("stt.")}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("stt_watchdog_source", WATCHDOG_SCRIPT)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {WATCHDOG_SCRIPT}")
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
        script = os.path.join(SOURCE_DIR, "stt", "watchdog.py")
        spec = importlib.util.spec_from_file_location("stt_watchdog_fresh", script)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Provisioner(log=log)
    except Exception as e:
        logging.warning(f"[WATCHDOG] Could not load fresh install logic ({e}); "
                         f"reinstalling with the running watchdog's own Provisioner")
        return Provisioner(log=log)


def _sync_source_to_bundle():
    """Bring the source checkout up to the installed app's version.

    A newer .app installed over an older source checkout leaves the running
    ('run') version behind the app ('app') version until the scheduled/manual
    auto-update catches up. When the frozen bundle is newer than the source,
    fast-forward the source to the bundle's release tag (and reinstall deps,
    which may have changed) so a fresh install is immediately in sync. Frozen +
    provisioned only; run it before handing off so the newer code is loaded.
    """
    if not _FROZEN or os.environ.get("STT_WD_FROMSOURCE"):
        return
    git = _which("git")  # augmented path: finds MinGit/fresh installs too
    if not (git and os.path.isdir(os.path.join(SOURCE_DIR, ".git"))):
        return
    try:
        bundle = read_bundle_version()
        source = read_version()
        if parse_version(source) >= parse_version(bundle):
            return  # source already at least as new as the app
        logging.info(f"[WATCHDOG] Source ({source}) is behind the app ({bundle}); syncing…")
        subprocess.run([git, "-C", SOURCE_DIR, "fetch", "--depth", "1", "--force",
                        "origin", "+refs/tags/*:refs/tags/*"],
                       capture_output=True, timeout=120, creationflags=_CREATE_NO_WINDOW)
        target = None
        for ref in (f"v{bundle}", bundle):
            if subprocess.run([git, "-C", SOURCE_DIR, "rev-parse", "--verify", "--quiet", ref],
                              capture_output=True, creationflags=_CREATE_NO_WINDOW).returncode == 0:
                target = ref
                break
        if not target:
            logging.warning(f"[WATCHDOG] No tag for {bundle}; leaving auto-update to catch up")
            return
        subprocess.run([git, "-C", SOURCE_DIR, "reset", "--hard", target],
                       capture_output=True, timeout=60, creationflags=_CREATE_NO_WINDOW)
        subprocess.run([git, "-C", SOURCE_DIR, "clean", "-fd"], capture_output=True, timeout=60,
                       creationflags=_CREATE_NO_WINDOW)
        try:
            _fresh_provisioner(lambda m: logging.info(f"[SYNC] {m}")).install_deps_only()
        except Exception as e:
            logging.warning(f"[WATCHDOG] Dep sync after source bump failed: {e}")
        logging.info(f"[WATCHDOG] Source synced to {read_version()}")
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
    if IS_MACOS:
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
        cur = _source_head()
        restart_needed = bool(_LAUNCH_HEAD) and bool(cur) and cur != _LAUNCH_HEAD
        data = {
            "last_update_check": state.get("last_update_check"),
            "last_update_result": state.get("last_update_result"),
            "pending": bool(getattr(updater, "_pending_update", None)),
            "status": state.get("status"),  # process-level: so a client can show Starting/Running/…
            "restart_needed": restart_needed,
        }
        tmp = WD_STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, WD_STATUS_FILE)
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
        if os.path.exists(WD_CMD_FILE):
            os.remove(WD_CMD_FILE)  # discard a stale command from a previous run
    except OSError:
        pass

    while not state.get("stop_requested"):
        _write_wd_status(state, updater)
        try:
            if os.path.exists(WD_CMD_FILE):
                with open(WD_CMD_FILE, encoding="utf-8") as f:
                    cmd = f.read().strip()
                os.remove(WD_CMD_FILE)
                if cmd == "restart":
                    _relaunch_watchdog(pm)  # never returns
                elif cmd == "quit":
                    _quit_watchdog(pm)  # never returns
                elif not busy.is_set():
                    if cmd == "check":
                        threading.Thread(target=_run_check, daemon=True).start()
                    elif cmd == "update":
                        threading.Thread(target=_run_update, daemon=True).start()
        except Exception:
            pass
        time.sleep(2)


class _DeferredCatchup:
    """A pending update that waits for the server to go idle before applying.

    Updates apply once the server has been idle for ``settle_s`` without a
    break, at whatever hour that happens. The settle is there because an
    operator stopping between parts of a service is not done for the day, and
    the restart that follows an update is not something to spring on them then.
    It replaced a fixed 1am window, which a machine switched on only for
    services never reached: it booted, transcribed, and was off again before
    1am, so an install logged a watchdog error for days after its fix was on
    main.
    """

    def __init__(self, settle_s: float = CATCHUP_IDLE_SETTLE_S) -> None:
        self.settle_s = settle_s
        self.armed = False
        self._idle_since: Optional[float] = None

    def arm(self) -> None:
        self.armed = True
        self._idle_since = None

    def disarm(self) -> None:
        self.armed = False
        self._idle_since = None

    def due(self, active: bool, now: float) -> bool:
        """Record one idle observation; True when the owed update should apply."""
        if not self.armed:
            return False
        if active:
            self._idle_since = None
            return False
        if self._idle_since is None:
            self._idle_since = now
        return now - self._idle_since >= self.settle_s


def load_config():
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(cfg):
    tmp = CONFIG_FILE + ".watchdog.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CONFIG_FILE)


def read_version():
    # The release tag the checkout is pinned to is the truth; the VERSION file
    # in historic tags can lag behind the tag itself. Fall back to
    # SOURCE/VERSION, then the bundled VERSION inside the frozen bootstrapper
    # before source is cloned.
    git = _which("git")  # augmented path: finds MinGit/fresh installs too
    if git and os.path.isdir(os.path.join(SOURCE_DIR, ".git")):
        try:
            r = subprocess.run(
                [git, "-C", SOURCE_DIR, "describe", "--tags", "--exact-match", "HEAD"],
                capture_output=True, text=True, timeout=10,
                creationflags=_CREATE_NO_WINDOW,
            )
            tag = r.stdout.strip().lstrip("v") if r.returncode == 0 else ""
            if tag:
                return tag
        except (OSError, subprocess.SubprocessError):
            pass
    candidates = [VERSION_FILE]
    if _FROZEN:
        candidates.append(os.path.join(sys._MEIPASS, "VERSION"))  # type: ignore[attr-defined]
    for path in candidates:
        try:
            with open(path) as f:
                v = f.read().strip()
            if v:
                return v
        except (FileNotFoundError, OSError):
            pass
    return "0.0.0"


def read_display_version():
    """Human version string for UI display, matching the server's format.

    Folds git describe's commits-since-tag count into the patch number
    ('26.1.2-17-g398f75e' -> '26.1.19-398f75e'); an exact tag shows as-is.
    The 'g' git describe prefixes onto the hash is stripped for display.
    Falls back to read_version() when the checkout has no git metadata.
    Display only — update comparisons must keep using read_version().
    """
    git = _which("git")  # augmented path: finds MinGit/fresh installs too
    if git and os.path.isdir(os.path.join(SOURCE_DIR, ".git")):
        try:
            r = subprocess.run(
                [git, "-C", SOURCE_DIR, "describe", "--tags", "--always"],
                capture_output=True, text=True, timeout=10,
                creationflags=_CREATE_NO_WINDOW,
            )
            desc = r.stdout.strip().lstrip("v") if r.returncode == 0 else ""
            if desc:
                m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)-(\d+)-g([0-9a-f]+)", desc)
                if m:
                    return f"{m.group(1)}.{m.group(2)}.{int(m.group(3)) + int(m.group(4))}-{m.group(5)}"
                return desc
        except (OSError, subprocess.SubprocessError):
            pass
    return read_version()


def read_bundle_version():
    """Version of the installed .app/.exe itself (frozen build), matching the
    macOS 'About STT' / Info.plist CFBundleShortVersionString. Distinct from
    read_version(), which tracks the auto-updated SOURCE checkout that git pull
    advances. In dev-from-repo the two coincide.
    """
    if _FROZEN:
        try:
            with open(os.path.join(sys._MEIPASS, "VERSION")) as f:  # type: ignore[attr-defined] # noqa: SLF001
                v = f.read().strip()
            if v:
                return v
        except (OSError, AttributeError):
            pass
    return read_version()


def write_version(version):
    tmp = VERSION_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write(version + "\n")
    os.replace(tmp, VERSION_FILE)


def parse_version(v):
    """'1.2.3' → (1, 2, 3); non-numeric parts become 0."""
    parts = v.lstrip("v").split(".")
    result = []
    for p in parts:
        try:
            result.append(int(p))
        except ValueError:
            result.append(0)
    return tuple(result)


def acquire_lock(open_browser_if_taken=False):
    """Single-instance guard: bind a local socket. Released automatically on exit."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    try:
        sock.bind(("127.0.0.1", _LOCK_PORT))
    except OSError:
        if open_browser_if_taken:
            return None  # caller will open monitoring GUI
        print("[ERROR] Another watchdog instance is already running.", file=sys.stderr)
        sys.exit(1)
    return sock  # keep reference alive; OS releases on process exit


def acquire_gui_lock():
    """Single-control-window guard.

    Only one desktop control window should exist at a time. On macOS several
    launches can race in (the com.stt.gui LaunchAgent, the post-install open,
    a user re-opening the app) — each would otherwise pop its own window.
    Binding a dedicated loopback port lets the first control window win and
    later ones detect it and exit. Returns the socket (keep alive) or None if a
    control window is already up. Separate from the daemon lock (57337), which
    monitors deliberately don't take."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    try:
        sock.bind(("127.0.0.1", _GUI_LOCK_PORT))
    except OSError:
        return None
    return sock


# ---------------------------------------------------------------------------
# First-run provisioning (thin bootstrapper)
# ---------------------------------------------------------------------------

PROVISION_MARKER = os.path.join(DATA_DIR, ".provisioned")


def _dep_failure_marker():
    """Path of the file recording the commit whose dependency install failed, so
    the updater does not re-attempt the same doomed target on every launch (see
    AutoUpdater._dep_failure_blocks). Resolved per call, not at import: DATA_DIR
    is what tests redirect, and a stray marker under a real ~/.stt would silently
    block that install's updates."""
    return os.path.join(DATA_DIR, ".dep-failure")


_FFMPEG_BIN_DIR = os.path.join(DATA_DIR, "bin")
# Last resort: imageio-ffmpeg's wheels carry a static ffmpeg, and a file on
# files.pythonhosted.org is never taken down — the evermeet.cx 410 stranded a
# release whose sources were all single hosts. Pinned, so the URL is immutable;
# both builds were checked for the capture devices (avfoundation, dshow).
_PYPI_FFMPEG_WHEELS = {
    "darwin": "https://files.pythonhosted.org/packages/40/5c/f3d8a657d362cc93b81aab8feda487317da5b5d31c0e1fdfd5e986e55d17/"
              "imageio_ffmpeg-0.6.0-py3-none-macosx_11_0_arm64.whl",
    "win32": "https://files.pythonhosted.org/packages/2c/c6/fa760e12a2483469e2bf5058c5faff664acf66cadb4df2ad6205b016a73d/"
             "imageio_ffmpeg-0.6.0-py3-none-win_amd64.whl",
}
# Static ffmpeg sources, tried in order. BtbN's GitHub builds back up the two
# single-host mirrors; _extract_ffmpeg takes the binaries by basename, so their
# bin/ layout needs nothing special.
_STATIC_FFMPEG_URLS = {
    "linux": (
        "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
    ),
    # evermeet.cx, the old source, answers 410 since 2026-10 and was x86_64 only.
    # Martin Riedl's release build is arm64; the backup is a bare gzipped binary.
    # HEAD on the redirect answers 404 — only GET resolves it.
    "darwin": (
        "https://ffmpeg.martin-riedl.de/redirect/latest/macos/arm64/release/ffmpeg.zip",
        "https://github.com/eugeneware/ffmpeg-static/releases/latest/download/ffmpeg-darwin-arm64.gz",
        _PYPI_FFMPEG_WHEELS["darwin"],
    ),
    "win32": (
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        _PYPI_FFMPEG_WHEELS["win32"],
    ),
}


def _static_ffmpeg_platform():
    """The _STATIC_FFMPEG_URLS key for this machine ('' when there is none)."""
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "darwin"
    return "win32" if IS_WINDOWS else ""
# Portable MinGit install (Windows fallback when winget is absent/blocked —
# clean installs often ship without a working winget). git.exe lands in
# _MINGIT_DIR\cmd, which _augmented_path() lists.
_MINGIT_DIR = os.path.join(DATA_DIR, "git")


def _is_app_control_block(message):
    """True when a failed command was refused by Windows Application Control.

    os error 4551 is ERROR_APPHOST_BLOCKED / "an application control policy has
    blocked this file", whatever language Windows reports it in.
    """
    return "os error 4551" in message


class ProvisionError(Exception):
    pass


class UnsupportedPlatformError(ProvisionError):
    """A ProvisionError that retrying cannot fix: the machine itself cannot run
    STT. Subclasses ProvisionError so every existing handler still catches it;
    the headless loop checks for it to stop retrying a permanent condition."""


class InsufficientDiskError(ProvisionError):
    """Not enough free space to finish setup. The operator's disk, not our code:
    reported to Sentry as a warning under one fingerprint, so it is counted
    without filing an error, and Retry stays enabled for after they free space."""


#: Free space setup asks for, in GB, by which torch build it will install.
#: Measured 2026-10-18 with no model present (setup downloads none):
#:   CUDA (Linux, RTX 3080): environment ~7.8 GB, 6.3 of it torch + nvidia + triton,
#:     plus ~1 GB of uv cache beyond the hard-linked wheels -> ~9 GB.
#:   CPU (macOS arm64): environment 1.3 GB + uv cache 0.6 + Python 0.2 -> ~2.1 GB.
#:   CPU (Windows 11 VM, fresh 26.3.131, free-space delta): setup 2.62 GB, torch
#:     alone 1.19 GB; the small model added 0.46 GB -> 3.1 GB in all.
#: Each leaves headroom for a first model: large-v3 (2.9 GB) on a GPU box, small
#: (~0.5 GB) on a CPU one. A flat 8 GB had refused CPU machines that fit and let
#: GPU machines start an install that then ran out of space mid-way.
_DISK_NEED_CUDA_GB = 12.0
_DISK_NEED_CPU_GB = 4.0


def _installs_cuda_torch(has_nvidia, sys_platform=None, machine=None):
    """Whether setup's torch will be the multi-GB CUDA build.

    An NVIDIA card gets the CUDA index. Without one, plain PyPI torch is CPU-only
    on Windows and macOS but is the CUDA build on Linux x86_64, which pulls the
    nvidia-* wheels whether or not a card exists.
    """
    sys_platform = sys.platform if sys_platform is None else sys_platform
    machine = platform.machine() if machine is None else machine
    if has_nvidia:
        return True
    return sys_platform.startswith("linux") and machine.lower() in ("x86_64", "amd64")


def _disk_label(path, sys_platform=None):
    """How to name the disk holding ``path`` to an operator: "C:" on Windows,
    the folder elsewhere (with the home directory as ~, since this message
    reaches Sentry)."""
    sys_platform = sys.platform if sys_platform is None else sys_platform
    if sys_platform == "win32":
        import ntpath  # os.path on Windows; explicit so the rule is testable anywhere
        drive = ntpath.splitdrive(path)[0]
        if drive:
            return drive
    return redact_home_paths(path)


def _disk_shortfall_message(free_gb, need_gb, disk, cuda):
    """What to do, not just what is wrong: the amount to free and where."""
    build = "GPU (CUDA) build" if cuda else "CPU build"
    short = max(0.1, need_gb - free_gb)
    return (f"Not enough disk space: {free_gb:.1f} GB free on {disk}, "
            f"~{need_gb:.0f} GB needed for the {build} of PyTorch and a first model. "
            f"Free at least {short:.1f} GB on {disk} and press Retry.")


def _mac_hardware_is_arm64():
    """True when this Mac's *hardware* is Apple Silicon, regardless of the arch
    of the running process. platform.machine() reports the process arch, which
    is x86_64 for an Intel build under Rosetta on an M-series Mac — reading the
    hardware directly keeps that case from being told to buy a new computer.
    Falls back to the process arch when sysctl is unavailable."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.optional.arm64"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() == "1"
    except Exception:
        pass
    return platform.machine() == "arm64"


#: Oldest macOS that can install the dependency stack. scipy and scikit-learn
#: — both pulled in by librosa, which panns-inference requires — have never
#: published an arm64 wheel tagged below macosx_12_0 for the Python we install,
#: so on Big Sur there is no wheel to find and no version to fall back to.
MIN_MACOS_MAJOR = 12
MIN_MACOS_NAME = "Monterey (12)"


def _macos_major():
    """This Mac's major macOS version, or None when it cannot be read."""
    try:
        release = platform.mac_ver()[0]
    except Exception:
        return None
    try:
        return int(str(release).split(".")[0])
    except (AttributeError, IndexError, ValueError):
        return None


def _unsupported_platform_reason():
    """None when this machine can run STT, else a user-facing explanation.

    Two permanent conditions, both Macs. A Mac that is not Apple Silicon:
    PyTorch published its last macOS x86_64 wheels with 2.2.2, so the pinned
    torch in requirements.txt can never resolve there. And an Apple Silicon Mac
    on macOS 11 or older: the compiled scientific packages stopped tagging
    their arm64 wheels for it, and no older release of scipy or scikit-learn
    ever carried one, so there is nothing for the resolver to fall back to.

    That second case reached us as an install retrying every ten minutes for
    hours. uv found no matching llvmlite wheel, quietly fell back to the source
    distribution, and failed to compile it on a machine with no toolchain — a
    two-hour failure that said "build error", not "your macOS is too old".

    Both are permanent, not transient setup failures. Every other OS/arch
    returns None — this is not a general allowlist."""
    if sys.platform != "darwin":
        return None
    if not _mac_hardware_is_arm64():
        return (
            "This Mac has an Intel processor. STT needs PyTorch, which no longer "
            "publishes Intel-Mac builds, so its dependencies cannot be installed "
            "here. Run STT on an Apple Silicon Mac (M1 or newer), or on a "
            "Windows or Linux PC."
        )
    if platform.machine() != "arm64":
        return (
            "This is an Intel build of STT running under Rosetta on an Apple "
            "Silicon Mac, and its dependencies have no Intel-Mac builds. Install "
            "the Apple Silicon (arm64) build of STT instead."
        )
    major = _macos_major()
    # An unreadable version is not a refusal: let setup try and report what it
    # actually hits, rather than turning a failed lookup into a locked-out Mac.
    if major is not None and major < MIN_MACOS_MAJOR:
        return (
            f"This Mac runs macOS {major}, and STT needs macOS "
            f"{MIN_MACOS_NAME} or later — the audio libraries it depends on "
            "stopped publishing builds for older versions. The update is free "
            "for every Apple Silicon Mac: open System Preferences → Software "
            "Update, install it, then start STT again."
        )
    return None


_RESOLUTION_FAILURE_SIGNS = (
    "no solution found when resolving dependencies",
    "no wheels with a matching platform tag",
    "are unsatisfiable",
)


_BUILD_FAILURE_SIGNS = (
    "build failures usually indicate",
    "failed to build",
    "returned non-zero exit status",
)


def _is_permanent_dep_failure(message):
    """True when a dependency install cannot succeed on this machine as it stands.

    Two shapes, both hopeless on repeat: uv gave up resolving, or it fell back
    to a source distribution and the compile failed (no wheel for this
    interpreter, no toolchain to build one). Neither is a network blip, so the
    retry loop must not keep hammering every ten minutes — but it must not give
    up either: someone can install the missing toolchain an hour later and the
    next attempt then succeeds. Callers stretch the interval instead.
    """
    low = (message or "").lower()
    return any(sign in low for sign in _RESOLUTION_FAILURE_SIGNS + _BUILD_FAILURE_SIGNS)


def _newer_release_hint(message):
    """"Download the latest installer" line when a permanent dep failure during
    first-run SETUP could be fixed by a newer release, or None otherwise.

    SETUP runs on the bootstrapper baked into *this* executable, before any
    source checkout or venv exists — there is no auto-update, no
    _fresh_provisioner, no self-healing of any kind available to it. A machine
    stuck here (e.g. no wheel for a dependency on this platform, later fixed by
    wheel_policy) can only be unstuck by a person downloading a build that
    already has the fix. This is the one failure path that must say so,
    because every other repair mechanism is structurally unreachable from it.
    """
    if not _is_permanent_dep_failure(message):
        return None
    try:
        latest = Provisioner(log=lambda m: None)._latest_release_tag()
        if not latest:
            return None
        if parse_version(latest.lstrip("v")) <= parse_version(read_bundle_version()):
            return None
    except Exception:
        return None
    return (f"A newer STT version ({latest}) is available and may fix this — "
            f"download it from {GITHUB_REPO_URL}/releases/latest")


def _is_resolution_failure(message):
    """True when uv gave up while *resolving* requirements, before installing.

    A resolution failure never reaches the venv: nothing is downloaded and no
    installed package is replaced, so the environment is exactly what it was
    before the attempt. The updater uses this to skip the repair reinstall it
    would otherwise run over a venv that was never damaged — a reinstall that
    fails for the same reason a moment later, and reports itself as a second
    error."""
    low = (message or "").lower()
    return any(sign in low for sign in _RESOLUTION_FAILURE_SIGNS)


def is_provisioned():
    """True when SOURCE is checked out with a venv the worker can run from.

    Checks the venv interpreter *file* exists rather than 'get_python_bin() !=
    sys.executable' — that comparison is False whenever this process already is
    the venv python (i.e. after the hand-off), which made a handed-off watchdog
    re-run first-time setup on every launch.
    """
    have_source = os.path.isdir(os.path.join(SOURCE_DIR, ".git")) or os.path.exists(PROVISION_MARKER)
    return (
        have_source
        and os.path.isfile(STT_SCRIPT)
        and os.path.isfile(venv_python())
    )


def _registry_path():
    """Machine+user PATH read live from the registry (Windows; '' elsewhere).

    The process copy of PATH is frozen at launch, so anything installed while
    setup is running — git to a custom directory, a tool the user added after
    a failed step — is invisible to it. Folding the current registry PATH in
    makes the setup window's Retry button genuinely sufficient: no 'restart
    the app to pick up PATH changes' ever."""
    if not IS_WINDOWS:
        return ""
    try:
        import winreg
    except ModuleNotFoundError:
        return ""  # IS_WINDOWS forced on a POSIX host (tests)
    parts = []
    for root, key in ((winreg.HKEY_LOCAL_MACHINE,  # type: ignore[attr-defined]
                       r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      (winreg.HKEY_CURRENT_USER, r"Environment")):  # type: ignore[attr-defined]
        try:
            with winreg.OpenKey(root, key) as k:  # type: ignore[attr-defined]
                val, _ = winreg.QueryValueEx(k, "Path")  # type: ignore[attr-defined]
                if val:
                    parts.append(os.path.expandvars(val))
        except OSError:
            pass
    return os.pathsep.join(parts)


def _augmented_path():
    """PATH with the common uv/git/ffmpeg install locations prepended. A tool
    winget just installed is not on the running process's PATH (Windows never
    updates live processes), so the canonical install dirs are listed
    explicitly — that lets _which() see it in the same provisioning run, and
    _run() hands this PATH to subprocesses, so uv can shell out to git for
    VCS requirements (seen in the field: `uv pip install` died on the whisper
    git URL right after winget had installed git). The live registry PATH is
    appended as well, covering installs to non-canonical locations."""
    home = os.path.expanduser("~")
    extra = [
        os.path.join(home, ".local", "bin"),
        os.path.join(home, ".cargo", "bin"),
        _FFMPEG_BIN_DIR,
    ]
    if IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if base:
                extra.append(os.path.join(base, "Git", "cmd"))
        extra += [
            # User-scope Git for Windows installer.
            os.path.join(local, "Programs", "Git", "cmd"),
            # Our portable MinGit fallback (see _install_mingit).
            os.path.join(_MINGIT_DIR, "cmd"),
            # winget's shims for portable packages (e.g. Gyan.FFmpeg) — without
            # this, a successful winget ffmpeg install went unseen and a
            # redundant static build was downloaded on top.
            os.path.join(local, "Microsoft", "WinGet", "Links"),
        ]
    elif sys.platform == "darwin":
        # A GUI app gets launchd's PATH, not the shell's, so Homebrew (and the
        # ffmpeg it installs) went unseen and setup downloaded one regardless.
        extra += ["/opt/homebrew/bin", "/usr/local/bin"]
    tail = os.environ.get("PATH", "")
    reg = _registry_path()
    if reg:
        tail = tail + os.pathsep + reg
    return os.pathsep.join(extra) + os.pathsep + tail


def _which(name):
    return shutil.which(name, path=_augmented_path())


def _git_usable():
    """True when a real git is on PATH. On macOS without the Command Line
    Tools, /usr/bin/git is an xcode-select shim that pops Apple's GUI install
    dialog and exits 1 on first use — treat that shim as no git so provisioning
    falls back to the archive download instead of failing.

    Windows gets the same treatment for a different shim: an App Execution
    Alias under %LOCALAPPDATA%\\Microsoft\\WindowsApps answers PATH lookups
    with a 0-byte reparse point, and spawning it raises OSError [WinError 1920]
    when no Store app backs it. Being on PATH proves nothing there, so run git
    and see. Deliberately uncached — _step_git re-checks after installing git
    and has to observe the change."""
    git = _which("git")
    if not git:
        return False
    if sys.platform == "darwin" and os.path.realpath(git).startswith("/usr/bin"):
        try:
            return subprocess.run(["xcode-select", "-p"], capture_output=True).returncode == 0
        except OSError:
            return False
    if IS_WINDOWS:
        try:
            return subprocess.run([git, "--version"], capture_output=True, timeout=30,
                                  creationflags=_CREATE_NO_WINDOW).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return True


def _iter_update_items(src_root):
    """Yield SOURCE-relative paths to swap in from an update archive.

    Top-level entries as a whole, minus _UPDATE_PRESERVE, plus the archive's
    config/*.default.json templates individually so archive-updated installs
    still receive new defaults."""
    for item in sorted(os.listdir(src_root)):
        if item == "config":
            cfg_src = os.path.join(src_root, item)
            if not os.path.isdir(cfg_src):
                continue
            for name in sorted(os.listdir(cfg_src)):
                if name.endswith(".default.json"):
                    yield os.path.join(item, name)
        elif item not in _UPDATE_PRESERVE:
            yield item


def _have_git_checkout():
    """True when the managed source can actually be updated with git.

    Both halves matter: _git_usable() over _which() sees a MinGit installed
    after this process started and rejects the macOS xcode-select shim, and a
    zipball-provisioned SOURCE has no .git at all. Callers fall back to the
    source-archive update path when this is False."""
    return _git_usable() and os.path.isdir(os.path.join(SOURCE_DIR, ".git"))


def _requirements_need_git(text):
    """True when a requirements file holds a VCS requirement needing the git CLI.

    `uv pip install` has no bundled git and shells out for VCS requirements, so
    provisioning checks this before it starts. Requirement lines only: the file
    is heavily commented, and prose mentioning a git+ URL must not strand an
    install that has no real VCS dependency. Matches a bare `git+https://...`
    line and the PEP 508 direct reference `name @ git+https://...`.
    """
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, sep, _ = line.partition(" #")   # inline comment, as pip parses it
        if sep:
            line = head.strip()
        _, at, target = line.partition("@")
        candidate = target.strip() if at else line
        if candidate.lower().startswith(("git+", "git:")):
            return True
    return False


_PROGRESS_SPINNER = {"-", "\\", "|", "/"}


def _is_progress_noise(line):
    """True for progress-animation frames some installers (winget) write to a
    pipe: spinner characters and block-element progress bars. Each \r-redrawn
    frame arrives as its own 'line' (universal newlines), so one download can
    drown the provisioning log in hundreds of them (seen in the field)."""
    s = line.strip()
    return s in _PROGRESS_SPINNER or "█" in s or "▒" in s


def _pick_mingit_asset(assets, machine):
    """browser_download_url of the right MinGit zip from a git-for-windows
    release asset list, or None. Prefers the standard build over busybox
    (busybox is accepted as a last resort), matching the CPU architecture."""
    arch = "arm64" if machine.lower() in ("arm64", "aarch64") else "64-bit"
    fallback = None
    for a in assets:
        name = a.get("name", "")
        if not (name.startswith("MinGit-") and name.endswith(".zip") and arch in name):
            continue
        if "busybox" in name.lower():
            fallback = fallback or a.get("browser_download_url")
        else:
            return a.get("browser_download_url")
    return fallback


def _is_untrusted_mount_error(msg):
    """True when uv extracted the interpreter but could not create the store's
    minor-version link: Windows' 'untrusted mount point' (os error 448) — see the
    UV_PYTHON_FALLBACK_DIR comment for the scenarios that raise it — or uv's
    'Missing expected target directory for Python minor version link', the same step
    failing because the link's target is absent (a half-written store, seen on a
    machine with a roamed %APPDATA%). Both recover the same way: use the extracted
    interpreter directly, else relocate the store."""
    return ("untrusted mount point" in msg or "os error 448" in msg
            or "minor version link" in msg)


def _uv_default_python_store():
    """Where `uv python install` puts interpreters when we don't relocate it
    (mirrors uv's own resolution order)."""
    explicit = os.environ.get("UV_PYTHON_INSTALL_DIR")
    if explicit:
        return explicit
    data_dir = os.environ.get("UV_DATA_DIR")
    if data_dir:
        return os.path.join(data_dir, "python")
    if IS_WINDOWS:
        base = os.environ.get("APPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(base, "uv", "python")
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "uv", "python")


class Provisioner:
    """Builds the local runtime on first launch: uv, Python, git, ffmpeg, source
    checkout, venv, and dependencies. Each step is idempotent and retriable; the
    marker is only written once every step has succeeded. `log` is a callback
    (message) -> None used by both the GUI pane and headless logging."""

    # Ordered (label, method-name) — drives the "Step k/N" display.
    STEPS: ClassVar[list] = [
        ("Checking disk space",        "_step_disk"),
        ("Installing uv",              "_step_uv"),
        ("Installing Python",          "_step_python"),
        ("Installing git",             "_step_git"),
        ("Installing ffmpeg",          "_step_ffmpeg"),
        ("Downloading application",     "_step_source"),
        ("Creating environment",       "_step_venv"),
        ("Installing dependencies",    "_step_deps"),
    ]

    def __init__(self, log=None):
        self.log = log or (lambda m: logging.info(m))
        self._uv = None  # resolved uv path
        # Extra env for uv python/venv steps; set when the managed-Python store
        # is relocated to UV_PYTHON_FALLBACK_DIR (see _step_python).
        self._uv_env = None
        # Absolute path of a salvaged interpreter (untrusted-mount recovery);
        # when set, _step_venv pins `uv venv --python` to it.
        self._uv_python = None

    # -- orchestration -------------------------------------------------------

    def run(self):
        """Run every step in order. Raises ProvisionError on the first failure."""
        self._preflight()
        total = len(self.STEPS)
        for i, (label, meth) in enumerate(self.STEPS, 1):
            self.log(f"[{i}/{total}] {label}...")
            getattr(self, meth)()
        self._write_marker()
        self.log("Setup complete.")

    def _preflight(self):
        """Refuse a machine that can never finish setup, before anything is
        downloaded. Deliberately not a ninth STEP: the "[k/8]" labels the GUI
        parses stay stable, and this has to run ahead of uv/Python/git/ffmpeg
        and the source checkout, which are minutes of work on the way to a
        failure that was knowable at launch."""
        reason = _unsupported_platform_reason()
        if reason:
            raise UnsupportedPlatformError(reason)

    def _write_marker(self):
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(PROVISION_MARKER, "w", encoding="utf-8") as f:
                json.dump({
                    "version": read_version(),
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "gpu": self._has_nvidia(),
                    "source_dir": SOURCE_DIR,
                }, f, indent=2)
        except OSError as e:
            self.log(f"[WARN] Could not write provision marker: {e}")

    # -- process helper ------------------------------------------------------

    def _run(self, cmd, desc=None, check=True, timeout=3600, extra_env=None):
        """Run a subprocess, streaming stdout to the log callback.

        git and uv act on the checkout, so under a root service they run as its owner
        first and as root only if that fails (stt/owner_exec). Everything else — sudo,
        brew, winget, installers — runs as this process always has.
        """
        if desc:
            self.log(f"  $ {desc}")
        env = dict(os.environ)
        env["PATH"] = _augmented_path()
        if extra_env:
            env.update(extra_env)
        tool = os.path.basename(str(cmd[0])).lower()
        owner = (_owner_exec.foreign_owner(SOURCE_DIR)
                 if tool in ("git", "uv") and os.path.isdir(SOURCE_DIR) else None)
        if owner is not None:
            _owner_exec.reclaim(SOURCE_DIR, owner)
            code = self._run_once(cmd, False, timeout, env, _owner_exec.owner_popen_kwargs(owner, env))
            if code == 0:
                return 0
            self.log(f"  [WARN] {tool} failed as {owner.name}; retrying as root")
        return self._run_once(cmd, check, timeout, env, {})

    def _run_once(self, cmd, check, timeout, env, as_user):
        """One attempt of _run; ``as_user`` carries user=/group=/env= for a dropped child."""
        env = as_user.pop("env", env) if as_user else env
        as_user = as_user or {}
        # Windows resolves a bare program name against *this* process's PATH,
        # not the env passed to the child — so a tool installed moments ago
        # (winget git, MinGit, static ffmpeg) is visible to _which() yet not
        # spawnable by name (verified: CreateProcess ignores the child env for
        # lookup). Resolve through the augmented path up front.
        cmd = [_which(str(cmd[0])) or cmd[0], *cmd[1:]]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                # uv/git emit UTF-8 on every platform; the locale default
                # (cp1252 on Windows) is strict and dies on bytes like 0x81 —
                # e.g. a Cyrillic username in a path echoed by uv.
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                creationflags=_CREATE_NO_WINDOW, **as_user,
            )
        except OSError as e:
            # FileNotFoundError means the tool is absent; PermissionError
            # ([WinError 5] Access is denied) means AppLocker/AV/EDR refused to
            # spawn it — seen in the field on powershell.exe under
            # C:\Program Files\STT. Both are a failed command, not a crash: a
            # check=False caller still gets to try its fallback.
            reason = "not found" if isinstance(e, FileNotFoundError) else "could not be started"
            if check:
                raise ProvisionError(f"{cmd[0]} {reason}: {e}") from e
            self.log(f"  [WARN] {cmd[0]} {reason}: {e}")
            return 1
        tail = []
        # The read loop below blocks on the pipe, so proc.wait(timeout=...)
        # alone never fires for a command that hangs without closing stdout
        # (an installer waiting on a prompt nobody can answer). Kill it from a
        # timer instead, which ends the read loop and lands on the normal
        # nonzero-exit path with a message that says what happened.
        timed_out = threading.Event()

        def _kill_hung():
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass  # already gone

        timer = threading.Timer(timeout, _kill_hung)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdout is not None  # stdout=PIPE above
            for line in proc.stdout:
                line = line.rstrip()
                if line and not _is_progress_noise(line):
                    self.log("    " + line)
                    tail.append(line)
                    if len(tail) > 5:
                        tail.pop(0)
            code = proc.wait()
        finally:
            timer.cancel()
        if timed_out.is_set():
            msg = f"timed out after {timeout}s: {' '.join(str(c) for c in cmd)}"
            if check:
                raise ProvisionError(msg)
            self.log(f"  [WARN] {msg}")
            return 1
        if check and code != 0:
            # Include the last output lines so remote crash reports carry the
            # actual error, not just the exit code.
            detail = f" — last output: {' | '.join(tail)}" if tail else ""
            # The command line names the venv interpreter and the requirements
            # file, both under the operator's home directory, and this message
            # travels to Sentry as an issue title and as a log record. Sentry
            # Logs bypass before_send, so redact at the source rather than in
            # the hook.
            raise ProvisionError(redact_home_paths(
                f"command failed ({code}): {' '.join(str(c) for c in cmd)}{detail}"))
        return code

    # -- environment detection ----------------------------------------------

    def _has_nvidia(self):
        return _which("nvidia-smi") is not None

    def _compute_capability(self):
        """The lowest CUDA compute capability present, as nvidia-smi prints it.

        None when there is no card, no driver, or a driver too old to answer — which
        stt.cuda_index treats as "do not choose a CUDA index" rather than guessing.
        """
        if not self._has_nvidia():
            return None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30)
        except Exception:
            return None
        if out.returncode != 0:
            return None
        caps = []
        for line in (out.stdout or "").splitlines():
            try:
                caps.append(float(line.strip()))
            except ValueError:
                continue  # a header, "N/A" on an old driver, an error line
        # Lowest wins: the wheels have to run on every card in the box.
        return min(caps) if caps else None

    def _torch_index_url(self):
        """The torch wheel index this machine's GPU needs, or None for plain PyPI.

        Mirrors stt/cuda_index.py — see the note at the call site for why it is not
        imported. None on an unreadable capability, because guessing cu128 on a card
        that has no kernels for it is precisely the failure this replaced.
        """
        cap = self._compute_capability()
        if cap is None:
            return None
        return ("https://download.pytorch.org/whl/cu128" if cap >= 7.0
                else "https://download.pytorch.org/whl/cu126")

    def _is_mac_arm(self):
        return sys.platform == "darwin" and platform.machine() == "arm64"

    # -- steps ---------------------------------------------------------------

    def _step_disk(self):
        # DATA_DIR may not exist yet on a first run; its drive is what matters.
        probe = DATA_DIR if os.path.isdir(DATA_DIR) else os.path.dirname(DATA_DIR)
        try:
            free_gb = shutil.disk_usage(probe).free / (1024 ** 3)
        except OSError:
            return
        cuda = _installs_cuda_torch(self._has_nvidia())
        need_gb = _DISK_NEED_CUDA_GB if cuda else _DISK_NEED_CPU_GB
        self.log(f"  {free_gb:.1f} GB free, ~{need_gb:.0f} GB needed")
        if free_gb < need_gb:
            raise InsufficientDiskError(
                _disk_shortfall_message(free_gb, need_gb, _disk_label(DATA_DIR), cuda))

    def _step_uv(self):
        uv = _which("uv")
        if uv:
            self._uv = uv
            self.log(f"  uv present: {uv}")
            return
        self.log("  downloading uv installer...")
        if IS_WINDOWS:
            # Force TLS 1.2 — PowerShell on stock Windows may still default to
            # TLS 1.0, which astral.sh rejects (observed in the field).
            ps = ("$ErrorActionPreference='Stop';"
                  "[Net.ServicePointManager]::SecurityProtocol="
                  "[Net.ServicePointManager]::SecurityProtocol -bor 3072;"
                  "irm https://astral.sh/uv/install.ps1 | iex")
            code = self._run(["powershell", "-NoProfile", "-Command", ps],
                             desc="install uv (astral.sh)", check=False)
            if code != 0 or not _which("uv"):
                # Installer script blocked (proxy/AV/TLS)? Fetch the official
                # zip directly over our certifi-backed urllib instead.
                self.log("  installer script failed; downloading uv zip from GitHub...")
                arch = "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
                url = f"https://github.com/astral-sh/uv/releases/latest/download/uv-{arch}-pc-windows-msvc.zip"
                dest_dir = os.path.join(os.path.expanduser("~"), ".local", "bin")
                os.makedirs(dest_dir, exist_ok=True)
                tmp = os.path.join(tempfile.gettempdir(), "uv-windows.zip")
                self._download_file(url, tmp)
                with zipfile.ZipFile(tmp) as zf:
                    zf.extractall(dest_dir)
                os.remove(tmp)
        else:
            script = self._download_text("https://astral.sh/uv/install.sh")
            tmp = os.path.join(tempfile.gettempdir(), "uv-install.sh")
            with open(tmp, "w") as f:
                f.write(script)
            self._run(["sh", tmp], desc="install uv (astral.sh)")
        self._uv = _which("uv")
        if not self._uv:
            raise ProvisionError("uv installation did not put 'uv' on PATH")
        self.log(f"  uv installed: {self._uv}")

    def _step_python(self):
        # uv-managed Python removes any dependency on a system Python.
        try:
            self._run([self._uv, "python", "install", UV_PYTHON_VERSION],
                      desc=f"uv python install {UV_PYTHON_VERSION}")
            return
        except ProvisionError as e:
            if not _is_untrusted_mount_error(str(e)):
                raise
        # os error 448: the junction uv creates as the store's minor-version
        # link was refused (see UV_PYTHON_FALLBACK_DIR). The interpreter
        # itself usually extracted fine — use it directly instead of
        # re-downloading into a store that will fail the same way.
        if self._salvage_python(_uv_default_python_store()):
            self.log("  store link was refused (untrusted mount point); "
                     f"using the extracted interpreter directly: {self._uv_python}")
            return
        # Nothing extracted → the store dir itself is unreachable (e.g. a
        # redirected %APPDATA%). Retry with a relocated store, then salvage
        # from that as the last resort.
        self.log("  default uv Python dir is behind an untrusted mount point; "
                 f"retrying with the store under {UV_PYTHON_FALLBACK_DIR}")
        self._uv_env = {"UV_PYTHON_INSTALL_DIR": UV_PYTHON_FALLBACK_DIR}
        try:
            self._run([self._uv, "python", "install", UV_PYTHON_VERSION],
                      desc=f"uv python install {UV_PYTHON_VERSION} (fallback dir)",
                      extra_env=self._uv_env)
        except ProvisionError as e:
            if not _is_untrusted_mount_error(str(e)) or \
                    not self._salvage_python(UV_PYTHON_FALLBACK_DIR):
                raise
            self.log("  relocated store link was refused too; "
                     f"using the extracted interpreter directly: {self._uv_python}")

    def _find_store_python(self, store_dir):
        """Newest fully-extracted CPython UV_PYTHON_VERSION.x in a uv store, or
        None. Matches only patch-versioned dirs (cpython-3.11.15-<platform>) —
        never the minor-version link (cpython-3.11-<platform>, no patch dot),
        which is exactly the junction whose creation fails. uv extracts to a
        temp dir and renames into place, so a matching dir is complete."""
        prefix = f"cpython-{UV_PYTHON_VERSION}."
        best_ver, best_exe = None, None
        try:
            names = os.listdir(store_dir)
        except OSError:
            return None
        for name in names:
            if not name.startswith(prefix):
                continue
            d = os.path.join(store_dir, name)
            exe = (os.path.join(d, "python.exe") if IS_WINDOWS
                   else os.path.join(d, "bin", "python3"))
            if not os.path.isfile(exe):
                continue
            ver = parse_version(name.split("-")[1])
            if best_ver is None or ver > best_ver:
                best_ver, best_exe = ver, exe
        return best_exe

    def _salvage_python(self, store_dir):
        """Copy an interpreter that uv extracted (before dying on the store's
        junction) into UV_SALVAGED_PYTHON_DIR and record it for _step_venv.
        The copy is required, not defensive: `uv venv --python <store path>`
        writes the minor-version *link* as the venv's base (pyvenv.cfg home),
        and that link is what could not be created. Returns True on success."""
        src_exe = self._find_store_python(store_dir)
        if not src_exe:
            return False
        # store/<name>/python.exe (win) or store/<name>/bin/python3 (posix)
        src_dir = (os.path.dirname(src_exe) if IS_WINDOWS
                   else os.path.dirname(os.path.dirname(src_exe)))
        dest_dir = os.path.join(UV_SALVAGED_PYTHON_DIR, os.path.basename(src_dir))
        dest_exe = os.path.join(dest_dir, os.path.relpath(src_exe, src_dir))
        try:
            if not os.path.isfile(dest_exe):
                if os.path.isdir(dest_dir):
                    shutil.rmtree(dest_dir)  # broken/partial previous copy
                os.makedirs(UV_SALVAGED_PYTHON_DIR, exist_ok=True)
                self.log(f"  copying extracted interpreter out of the store: "
                         f"{src_dir} -> {dest_dir}")
                shutil.copytree(src_dir, dest_dir, symlinks=True)
        except OSError as e:
            self.log(f"  [WARN] could not copy interpreter out of the store: {e}")
            return False
        if self._run([dest_exe, "--version"], desc=f"{dest_exe} --version",
                     check=False) != 0:
            self.log("  [WARN] salvaged interpreter failed to run")
            return False
        self._uv_python = dest_exe
        return True

    def _step_git(self):
        if _git_usable():
            self.log("  git present")
            return
        self.log("  git missing; attempting to install...")
        try:
            if IS_WINDOWS and _which("winget"):
                self._run(["winget", "install", "--id", "Git.Git", "-e",
                           "--accept-source-agreements", "--accept-package-agreements"],
                          desc="winget install Git.Git")
            elif sys.platform == "darwin" and _which("brew"):
                self._run(["brew", "install", "git"], desc="brew install git")
            elif _which("apt-get"):
                self._run(["sudo", "-n", "apt-get", "install", "-y", "git"],
                          desc="apt-get install git", check=False)
        except ProvisionError as e:
            self.log(f"  [WARN] git install failed: {e}")
        if IS_WINDOWS and not _git_usable():
            # Clean Windows installs often have no working winget (missing App
            # Installer, store agreements, elevation). MinGit is a portable zip
            # — no installer, no admin — mirroring the uv-zip and static-ffmpeg
            # fallbacks. Without git, deps fail on the whisper VCS requirement.
            try:
                self._install_mingit()
            except Exception as e:
                self.log(f"  [WARN] MinGit fallback failed: {e}")
        # Not fatal here: source can still be fetched via zipball fallback
        # (_step_deps re-checks and fails with instructions if git is needed).
        if not _git_usable():
            self.log("  [WARN] git unavailable; will fetch source as an archive "
                     "(auto-updates will use archive fallback).")

    def _install_mingit(self):
        """Provision portable MinGit from the latest git-for-windows release
        into DATA_DIR/git (its cmd/ dir is on the augmented path)."""
        self.log("  downloading MinGit (portable git)...")
        data = json.loads(self._download_text(
            "https://api.github.com/repos/git-for-windows/git/releases/latest"))
        url = _pick_mingit_asset(data.get("assets", []), platform.machine())
        if not url:
            raise ProvisionError("no MinGit asset in the latest git-for-windows release")
        tmp = os.path.join(tempfile.gettempdir(), "mingit.zip")
        self._download_file(url, tmp)
        if os.path.isdir(_MINGIT_DIR):
            shutil.rmtree(_MINGIT_DIR, ignore_errors=True)  # broken previous attempt
        os.makedirs(_MINGIT_DIR, exist_ok=True)
        with zipfile.ZipFile(tmp) as zf:
            zf.extractall(_MINGIT_DIR)  # zip root holds cmd/, mingw64/, etc.
        os.remove(tmp)
        if not _git_usable():
            raise ProvisionError(f"MinGit extracted to {_MINGIT_DIR} but git is still not runnable")
        self.log(f"  MinGit installed to {_MINGIT_DIR}")

    def _step_ffmpeg(self):
        if _which("ffmpeg"):
            self.log("  ffmpeg present")
            return
        self.log("  ffmpeg missing; attempting to install...")
        try:
            if IS_WINDOWS and _which("winget"):
                self._run(["winget", "install", "--id", "Gyan.FFmpeg", "-e",
                           "--accept-source-agreements", "--accept-package-agreements"],
                          desc="winget install Gyan.FFmpeg", check=False)
            elif sys.platform == "darwin" and _which("brew"):
                self._run(["brew", "install", "ffmpeg"], desc="brew install ffmpeg", check=False)
            elif _which("apt-get"):
                self._run(["sudo", "-n", "apt-get", "install", "-y", "ffmpeg"],
                          desc="apt-get install ffmpeg", check=False)
        except ProvisionError as e:
            self.log(f"  [WARN] package-manager ffmpeg install failed: {e}")
        if _which("ffmpeg"):
            self.log("  ffmpeg installed")
            return
        # Static-binary fallback into DATA_DIR/bin (prepended to worker PATH).
        self._install_static_ffmpeg()

    def _install_static_ffmpeg(self):
        import tarfile
        os.makedirs(_FFMPEG_BIN_DIR, exist_ok=True)
        urls = _STATIC_FFMPEG_URLS.get(_static_ffmpeg_platform())
        if not urls:
            raise ProvisionError("no static ffmpeg source for this platform")
        # One mirror down (gyan.dev answered a Windows setup with 503) is not a
        # reason to fail setup while another one serves the same thing.
        failures = []
        for url in urls:
            self.log(f"  downloading static ffmpeg from {url}")
            archive = os.path.join(tempfile.gettempdir(), os.path.basename(url.split("?")[0]) or "ffmpeg.pkg")
            try:
                self._download_file(url, archive)
                self._extract_ffmpeg(archive, _FFMPEG_BIN_DIR)
            except (OSError, zipfile.BadZipFile, tarfile.TarError) as e:
                # OSError covers urllib's HTTPError/URLError and socket timeouts.
                self.log(f"  [WARN] {url} failed: {e}")
                failures.append(f"{url}: {e}")
                continue
            if _which("ffmpeg"):
                self.log(f"  static ffmpeg installed to {_FFMPEG_BIN_DIR}")
                return
            failures.append(f"{url}: archive held no runnable ffmpeg")
        raise ProvisionError(
            "ffmpeg could not be provisioned; install it manually and re-run setup. "
            + "; ".join(failures)
        )

    def _extract_ffmpeg(self, archive, dest):
        """Extract just the ffmpeg (+ffprobe) binaries from a static archive into dest.

        A bare ``.gz`` (not ``.tar.gz``) is one gzipped ffmpeg binary."""
        import gzip
        import tarfile
        wanted = ("ffmpeg", "ffprobe", "ffmpeg.exe", "ffprobe.exe")
        if archive.endswith((".tar.xz", ".tar.gz", ".txz", ".tgz")):
            with tarfile.open(archive) as tf:
                for m in tf.getmembers():
                    base = os.path.basename(m.name)
                    if base in wanted and m.isfile():
                        m.name = base
                        tf.extract(m, dest)
                        os.chmod(os.path.join(dest, base), 0o755)
        elif archive.endswith(".gz"):
            target = os.path.join(dest, "ffmpeg.exe" if IS_WINDOWS else "ffmpeg")
            with gzip.open(archive) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            if not IS_WINDOWS:
                os.chmod(target, 0o755)
        else:  # zip (a .whl is one too)
            with zipfile.ZipFile(archive) as zf:
                for n in zf.namelist():
                    base = os.path.basename(n)
                    # imageio-ffmpeg names its binary ffmpeg-<os>-<arch>-v<ver>[.exe].
                    if n.startswith("imageio_ffmpeg/binaries/ffmpeg-"):
                        base = "ffmpeg.exe" if base.endswith(".exe") else "ffmpeg"
                    if base in wanted:
                        with zf.open(n) as src, open(os.path.join(dest, base), "wb") as out:
                            shutil.copyfileobj(src, out)
                        if not IS_WINDOWS:
                            os.chmod(os.path.join(dest, base), 0o755)

    def _step_source(self):
        if os.path.isfile(STT_SCRIPT) and os.path.isdir(os.path.join(SOURCE_DIR, ".git")):
            # Valid checkout — leave it on whatever ref the auto-updater pinned;
            # resetting to origin/HEAD here would drag releases back to main.
            self.log("  source checkout present")
            return
        os.makedirs(os.path.dirname(SOURCE_DIR) or DATA_DIR, exist_ok=True)
        if _git_usable():
            if os.path.isdir(SOURCE_DIR) and os.listdir(SOURCE_DIR):
                # Non-git leftovers — clear so clone can proceed (DATA is separate).
                shutil.rmtree(SOURCE_DIR, ignore_errors=True)
            try:
                self._run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, SOURCE_DIR],
                          desc=f"git clone {GITHUB_REPO_URL}")
                self._pin_latest_release()
            except ProvisionError as e:
                # git passed _git_usable() and still could not clone — a proxy
                # blocking the git protocol, a filtered github.com, a partial
                # install. The archive path already exists for the git-less
                # case and needs only HTTPS, so use it rather than ending setup.
                self.log(f"  [WARN] git clone failed ({e}); falling back to the source archive")
                shutil.rmtree(SOURCE_DIR, ignore_errors=True)  # partial clone
                self._fetch_source_zipball()
        else:
            self._fetch_source_zipball()
        if not os.path.isfile(STT_SCRIPT):
            raise ProvisionError("source checkout did not produce speech_to_text.py")

    def _pin_latest_release(self):
        """Move a fresh clone from the default branch to the newest release tag so
        installs and auto-updates track the same refs. No tags → stay on main.

        A tag is only followed when it is an ancestor of the branch. A release
        workflow that tags and pushes the branch in two steps can leave a tag on a
        commit that reached no branch — and that is exactly the newest tag, so a
        fresh install would pin to it and silently run code that was never
        released. Observed once, from a branch push rejected as non-fast-forward
        while its tag went through.
        """
        self._run(["git", "-C", SOURCE_DIR, "fetch", "--depth", "1", "--force",
                   "origin", "+refs/tags/*:refs/tags/*"],
                  desc="git fetch --tags", check=False)
        try:
            r = subprocess.run([_which("git") or "git", "-C", SOURCE_DIR, "tag", "--list"],
                               capture_output=True, text=True, timeout=120,
                               creationflags=_CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError) as e:
            # This one call bypasses _run, so a git that cannot be spawned here
            # would escape as a bare OSError and crash setup. Staying on the
            # default branch is the same answer as "no tags" below.
            self.log(f"  [WARN] could not list tags ({e}) — staying on default branch")
            return
        tags = [t.strip() for t in r.stdout.splitlines() if t.strip()] if r.returncode == 0 else []
        if not tags:
            self.log("  no release tags — staying on default branch")
            return
        for tag in sorted(tags, key=parse_version, reverse=True):
            if not self._tag_is_on_branch(tag):
                self.log(f"  skipping {tag} — tagged commit is on no branch "
                         f"(a release that half-published)")
                continue
            self.log(f"  pinning to release {tag}")
            self._run(["git", "-C", SOURCE_DIR, "reset", "--hard", tag],
                      desc=f"git reset --hard {tag}", check=False)
            return
        self.log("  no release tag is on the branch — staying on default branch")

    def _tag_is_on_branch(self, tag):
        """Whether ``tag`` is an ancestor of the checked-out branch.

        Fails **open** (True) when the answer cannot be determined — a shallow
        clone has no history to walk, and refusing every tag there would leave
        every install on the default branch instead. The check exists to catch a
        tag that git can positively prove is unreachable, not to demand proof of
        reachability.
        """
        git = _which("git") or "git"
        try:
            r = subprocess.run([git, "-C", SOURCE_DIR, "rev-parse", "--is-shallow-repository"],
                               capture_output=True, text=True, creationflags=_CREATE_NO_WINDOW)
            if r.returncode != 0 or r.stdout.strip() == "true":
                return True
            r = subprocess.run([git, "-C", SOURCE_DIR, "merge-base", "--is-ancestor", tag, "HEAD"],
                               capture_output=True, text=True, creationflags=_CREATE_NO_WINDOW)
            return r.returncode == 0
        except OSError:
            return True

    def _latest_release_tag(self):
        """Latest release tag from the GitHub API, or None (offline / no releases)."""
        try:
            data = json.loads(self._download_text(f"{GITHUB_API_BASE}/releases/latest"))
            return data.get("tag_name") or None
        except Exception:
            return None

    def _fetch_source_zipball(self):
        """git-less fallback: download the latest-release source archive (default
        branch when no releases exist)."""
        tag = self._latest_release_tag()
        if tag:
            url = f"{GITHUB_REPO_URL}/archive/refs/tags/{tag}.zip"
        else:
            url = f"{GITHUB_REPO_URL}/archive/refs/heads/main.zip"
        self.log(f"  downloading source archive {url}")
        archive = os.path.join(tempfile.gettempdir(), "stt-source.zip")
        self._download_file(url, archive)
        os.makedirs(SOURCE_DIR, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            root = zf.namelist()[0].split("/")[0]
            for member in zf.infolist():
                rel = member.filename[len(root) + 1:]
                if not rel:
                    continue
                target = os.path.join(SOURCE_DIR, rel)
                # zip-slip guard
                if not os.path.abspath(target).startswith(os.path.abspath(SOURCE_DIR)):
                    continue
                if member.is_dir():
                    os.makedirs(target, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with zf.open(member) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)

    def _step_venv(self):
        venv_dir = os.path.join(SOURCE_DIR, ".venv")
        # Skip when the venv interpreter already exists (keying off its file, not
        # '!= sys.executable', which is False when we're running the venv python).
        if os.path.isfile(venv_python(venv_dir)):
            self.log("  venv present")
            return
        # --clear: we only get here when no *valid* venv exists, but a broken or
        # partial .venv dir may still be present (e.g. an interrupted first run).
        # Without --clear, `uv venv` fails with "already exists" (exit 2) and
        # provisioning aborts forever. Matches install.sh's `uv venv --clear`.
        # _uv_env carries UV_PYTHON_INSTALL_DIR when _step_python fell back to
        # the relocated store — uv must look there to find the interpreter.
        # _uv_python pins the exact exe when the store was unusable and the
        # extracted interpreter was copied out (untrusted-mount salvage); the
        # absolute path keeps uv from routing the venv through store links.
        py = self._uv_python or UV_PYTHON_VERSION
        self._run([self._uv, "venv", venv_dir, "--clear", "--python", py],
                  desc="uv venv", extra_env=self._uv_env)

    def install_deps_only(self, log=None):
        """Resolve uv and (re)install dependencies — reused by the auto-updater."""
        if log:
            self.log = log
        self._preflight()
        self._uv = _which("uv") or self._uv
        if not self._uv:
            self._step_uv()
        self._step_deps()

    def _step_deps(self):
        req = os.path.join(SOURCE_DIR, "requirements.txt")
        # uv shells out to git for VCS requirements. The shipped requirements
        # have none (whisper comes from PyPI), so this is a guard for anyone
        # adding one back: fail up front with instructions instead of uv's
        # mid-install "Git executable not found" — _step_git only warns,
        # because a git-less install is fine for everything else.
        try:
            with open(req, encoding="utf-8") as f:
                needs_git = _requirements_need_git(f.read())
        except OSError:
            needs_git = False  # let uv report the missing/broken file itself
        if needs_git and not _git_usable():
            raise ProvisionError(
                "requirements.txt contains git-based packages but git is not "
                "available. Install Git (https://git-scm.com/downloads), then "
                "press Retry — setup resumes where it left off."
            )
        py = venv_python()
        # --only-binary: uv falls back to a source build when no wheel matches
        # the platform, which on a machine with no compiler fails after a long
        # download and looks like "setup is stuck". Refusing the fallback makes
        # uv backtrack to a release that does publish a wheel here instead.
        cmd = [self._uv, "pip", "install", "--python", py, "-r", req]
        cmd += only_binary_args()
        gpu = self._has_nvidia()
        if gpu and sys.platform.startswith(("linux", "win")):
            # Chosen by compute capability, not by the presence of nvidia-smi: cu128
            # carries no sm_61 kernels, so on a Pascal card it installs cleanly,
            # reports cuda.is_available() True, and then fails every kernel launch.
            #
            # Duplicated from stt/cuda_index.py rather than imported: this file is a
            # standalone bootstrapper, frozen with stdlib only, and it runs before the
            # repo it would import from has been cloned. That module is the source of
            # truth and carries the tests; keep the threshold here in step with it.
            index_url = self._torch_index_url()
            if index_url:
                cmd += ["--extra-index-url", index_url]
                self.log(f"  NVIDIA GPU detected — installing CUDA wheels from {index_url}")
            else:
                self.log("  NVIDIA GPU detected but its compute capability could not be "
                         "read — installing default wheels")
        elif self._is_mac_arm():
            self.log("  Apple Silicon — installing MPS/CPU wheels")
        else:
            self.log("  no NVIDIA GPU — installing CPU wheels")
        try:
            self._run(cmd, desc="uv pip install -r requirements.txt", timeout=7200)
        except ProvisionError as e:
            if not _is_app_control_block(str(e)):
                raise
            # Windows Application Control (WDAC/AppLocker) refused to run the
            # throwaway interpreter uv creates under its cache to build
            # openai-whisper, which has no wheel on PyPI. The venv's own python
            # is the one the app runs as, so it is allowed: build there instead
            # of in uv's isolated build environment.
            self.log("  Application Control blocked uv's build environment — "
                     "retrying with openai-whisper built in the project venv")
            self._run([self._uv, "pip", "install", "--python", py, "setuptools", "wheel"],
                      desc="uv pip install build tools", timeout=1800)
            self._run([*cmd, "--no-build-isolation-package", "openai-whisper"],
                      desc="uv pip install -r requirements.txt (no build isolation)",
                      timeout=7200)

    # -- download helpers ----------------------------------------------------

    def _download_text(self, url):
        req = urllib.request.Request(url, headers={"User-Agent": "STT-Bootstrapper"})
        with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as resp:
            return resp.read().decode("utf-8", "replace")

    def _download_file(self, url, dest):
        # Staged: an interrupted transfer must not leave a file at `dest` that
        # the next attempt takes for a whole archive.
        part = dest + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "STT-Bootstrapper"})
        try:
            with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp, \
                    open(part, "wb") as out:
                shutil.copyfileobj(resp, out)
            os.replace(part, dest)
        finally:
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Shared state (thread-safe)
# ---------------------------------------------------------------------------

class WatchdogState:
    def __init__(self):
        self._lock = threading.Lock()
        self.status = "stopped"          # "starting"|"running"|"stopped"|"crashed"|"updating"
        self.process = None              # subprocess.Popen | None
        self.consecutive_crashes = 0
        self.last_update_check = ""
        self.last_update_result = ""
        self.stop_requested = False      # set True on watchdog shutdown

    def get(self, attr):
        with self._lock:
            return getattr(self, attr)

    def set(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)


# ---------------------------------------------------------------------------
# Process manager
# ---------------------------------------------------------------------------

class ProcessManager:
    def __init__(self, state, no_restart_event):
        self.state = state
        self._no_restart = no_restart_event   # set = don't auto-restart on exit
        self._python = get_python_bin()
        self._log_fh = None
        # One start at a time: the crash thread, the updater and the control
        # channel all call start(), and a second one closes the log handle the
        # first is about to hand to Popen.
        self._start_lock = threading.Lock()
        # Windows job object binding the server's whole tree; see stt/win_job.py.
        # Unbound on POSIX, where start_new_session + killpg already do this.
        self._job = _win_job.JobResult(None, False)

    def start(self):
        with self._start_lock:
            return self._start_locked()

    def _start_locked(self):
        with self.state._lock:
            if self.state.process and self.state.process.poll() is None:
                logging.warning("[PM] STT is already running")
                return False

        self._no_restart.clear()   # allow crash recovery once running
        log_path = os.path.join(LOG_DIR, "stt.log")
        try:
            if self._log_fh:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
            # Bound stt.log across restarts (the worker holds it open via Popen
            # while running, so rotate now that the old handle is closed).
            _rotate_if_large(log_path, max_bytes=10_000_000, backups=5)
            self._log_fh = open(log_path, "a", encoding="utf-8")
            # Resolve the venv python fresh (provisioning may have created it after
            # this manager was constructed). Always run the real script from SOURCE.
            self._python = get_python_bin()
            cmd = [self._python, STT_SCRIPT]
            # Keep DATA and SOURCE separate for the worker, and expose any
            # provisioned ffmpeg (DATA_DIR/bin) so audio_capture's bare 'ffmpeg' resolves.
            env = dict(os.environ)
            env["STT_DATA_DIR"] = DATA_DIR
            env["STT_MANAGED"] = "1"  # tells the server it's watchdog-managed (skip its own git self-update)
            env["PYTHONUNBUFFERED"] = "1"
            # UTF-8 mode: the worker's config/templates and its transcription
            # output are UTF-8 (Cyrillic phrase lists and captions), but Windows
            # defaults every open() and non-console stdout to cp1252, which
            # can't even decode bytes like 0x81 (field crash on 26.1.146, and
            # a latent UnicodeEncodeError for any printed Cyrillic caption).
            # stt.log is opened as UTF-8 above, so worker output stays coherent.
            env["PYTHONUTF8"] = "1"
            # Full augmented PATH (not just DATA_DIR/bin): the worker starts
            # with this as its own environment, so provisioned ffmpeg AND
            # git (MinGit / fresh installs) resolve inside it — git_describe
            # display and any VCS pip installs need git on the worker's PATH.
            env["PATH"] = _augmented_path()
            proc = subprocess.Popen(
                cmd,
                cwd=SOURCE_DIR,
                env=env,
                # stdin pipe = graceful-shutdown channel: stop() writes
                # 'shutdown' and the worker runs the same teardown its POSIX
                # signal handler does. Windows offers no cross-process SIGTERM,
                # so without this every stop was a TerminateProcess mid-write.
                stdin=subprocess.PIPE,
                stdout=self._log_fh,
                stderr=self._log_fh,
                close_fds=not IS_WINDOWS,
                creationflags=_CREATE_NO_WINDOW,
                # POSIX: give the worker its own session/process group (setsid) so
                # stop() can sweep the entire tree — the multiprocessing spawn
                # workers and their resource_tracker — with one killpg. Without
                # this a non-graceful kill (e.g. an update mid-transcription)
                # orphans those children to init, where they linger across
                # restarts and leak memory. No-op on Windows.
                start_new_session=not IS_WINDOWS,
            )
            # Windows has no process groups to sweep, so bind the server and
            # everything it spawns into a job that dies when we close its handle.
            # Without it, terminating the server orphans its multiprocessing
            # children — measured in the field at four strays holding ~1.1 GB,
            # one with a Whisper model still resident. See stt/win_job.py.
            self._job = _win_job.bind_process_tree(proc.pid)
            if IS_WINDOWS and not self._job.bound:
                logging.warning(f"[PM] Could not bind STT to a job object "
                                f"({self._job.error}); its children may outlive it")
            self.state.set(process=proc, status="running", consecutive_crashes=0)
            logging.info(f"[PM] STT started (PID {proc.pid})")
            return True
        except Exception as e:
            # A policy block on this machine (STT-2X) is the operator's to fix;
            # at error it becomes a Sentry issue nobody can act on in the code.
            if _environment_problem(e):
                logging.warning(f"[PM] Failed to start STT: {e} — {_environment_problem(e)}")
            else:
                logging.error(f"[PM] Failed to start STT: {e}")
            self.state.set(status="stopped")
            return False

    def stop(self, timeout=15, graceful_timeout=10):
        with self.state._lock:
            proc = self.state.process

        if proc is None or proc.poll() is not None:
            self.state.set(status="stopped", process=None)
            return True

        self._no_restart.set()   # tell crash thread this stop is intentional
        logging.info(f"[PM] Stopping STT (PID {proc.pid})...")
        # Capture the POSIX process-group id while the worker is still alive, so
        # after teardown we can sweep any multiprocessing children that outlived
        # the main process (see the killpg at the end of stop()).
        pgid = None
        if not IS_WINDOWS:
            try:
                pgid = os.getpgid(proc.pid)  # type: ignore[attr-defined]  # guarded by IS_WINDOWS
            except (ProcessLookupError, OSError):
                pgid = None
        # Graceful first: ask over the stdin channel (the only cross-process
        # "signal" Windows has; the worker runs its normal shutdown handler and
        # exits cleanly — no mid-write cuts to the DB/backup files). Escalate
        # to terminate (SIGTERM on POSIX — same handler), then kill.
        try:
            assert proc.stdin is not None  # stdin=PIPE in start()
            proc.stdin.write(b"shutdown\n")
            proc.stdin.flush()
            proc.wait(timeout=graceful_timeout)
            logging.info("[PM] STT shut down gracefully")
        except Exception:
            if proc.poll() is None:
                logging.warning("[PM] Graceful shutdown not answered; terminating...")
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                logging.warning("[PM] STT did not stop in time, killing...")
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass

        # Best-effort: clean up orphaned ffmpeg subprocesses
        try:
            if IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/IM", "ffmpeg.exe"],
                    capture_output=True, timeout=5, creationflags=_CREATE_NO_WINDOW,
                )
            else:
                subprocess.run(
                    ["pkill", "-f", r"ffmpeg.*pipe:1"],
                    capture_output=True, timeout=5,
                )
        except Exception:
            pass

        # POSIX: sweep the worker's whole process group so any surviving
        # multiprocessing spawn workers + resource_tracker die with it instead
        # of orphaning to init. Guarded so we never signal the watchdog's own
        # group (would only happen if start_new_session didn't take effect).
        if pgid is not None:
            try:
                if pgid != os.getpgid(0):  # type: ignore[attr-defined]
                    # POSIX-only process-group kill; pgid is None on Windows,
                    # so this block never runs there.
                    os.killpg(pgid, signal.SIGKILL)  # type: ignore[attr-defined]
            except (ProcessLookupError, OSError):
                pass

        # Windows equivalent of the killpg above: closing the job handle kills
        # everything still in it, children included.
        if _win_job.release(self._job):
            logging.info("[PM] Job object closed; any surviving children went with it")
        self._job = _win_job.JobResult(None, False)

        self.state.set(process=None, status="stopped")
        logging.info("[PM] STT stopped")
        return True

    def is_alive(self):
        with self.state._lock:
            p = self.state.process
        return p is not None and p.poll() is None


# ---------------------------------------------------------------------------
# Crash recovery thread
# ---------------------------------------------------------------------------

class CrashRecoveryThread(threading.Thread):
    def __init__(self, state, pm, no_restart_event, crash_reporter=None):
        super().__init__(daemon=True, name="CrashRecovery")
        self.state = state
        self.pm = pm
        self._no_restart = no_restart_event
        self._crash_reporter = crash_reporter

    def run(self):
        last_proc = None
        while not self.state.get("stop_requested"):
            with self.state._lock:
                proc = self.state.process

            if proc is None or proc is last_proc:
                time.sleep(0.5)
                continue

            last_proc = proc
            start_time = time.monotonic()
            returncode = proc.wait()     # blocks until the process exits
            elapsed = time.monotonic() - start_time

            # Intentional stop (pm.stop() sets _no_restart) or shutdown
            if self._no_restart.is_set() or self.state.get("stop_requested"):
                continue

            # The server asked to be restarted (the web UI's Restart button): start it
            # again now — no backoff, no crash count, no crash report.
            if returncode == RESTART_EXIT_CODE:
                logging.info(f"[CR] STT asked to be restarted (code {returncode}); restarting now")
                self.pm.start()
                continue

            # Clean exit — don't restart
            if returncode == 0:
                self.state.set(status="stopped")
                logging.info("[CR] STT exited cleanly (code 0)")
                continue

            # Crash — apply backoff then restart
            if elapsed >= STABLE_RUN_THRESHOLD:
                self.state.set(consecutive_crashes=0)

            with self.state._lock:
                n = self.state.consecutive_crashes + 1
                self.state.consecutive_crashes = n

            delay = BACKOFF[min(n - 1, len(BACKOFF) - 1)]
            logging.warning(
                f"[CR] STT crashed (code {returncode}), "
                f"restarting in {delay}s (crash #{n})"
            )
            self.state.set(status="crashed")
            if self._crash_reporter:
                self._crash_reporter.report(returncode, n)

            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                if self._no_restart.is_set() or self.state.get("stop_requested"):
                    break
                time.sleep(0.1)
            else:
                self.pm.start()


# ---------------------------------------------------------------------------
# Auto-updater
# ---------------------------------------------------------------------------

class AutoUpdater:
    def __init__(self, state, pm):
        self.state = state
        self.pm = pm
        self._pending_update = None  # (remote_version, assets) when update detected but not yet applied
        self._unsupported_reported = False  # report a permanently-unsupported machine once per process

    def _transcription_active(self):
        """True if a transcription is currently running on the local server.

        Used to defer updates until idle. Fails open: if the server is
        unreachable (down means nothing is transcribing) we return False so
        updates are never blocked forever.

        Reads the *status* string, not the boolean `running`. `running` only goes
        true once the worker has finished loading its model, so a start still in
        progress read as idle here — and an auto-update would then restart STT
        part-way through a model load, on the machine least able to afford it. A
        start that is genuinely wedged is not held open by this: the server's own
        stalled-start check moves it to "error" first."""
        try:
            cfg = load_config()
            port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/transcription/status", timeout=2
            ) as r:
                data = json.loads(r.read())
            state = data.get("state", {})
            if state.get("status") in ("starting", "running", "stopping"):
                return True
            return bool(state.get("running", False))
        except Exception:
            return False

    # -- GitHub API ----------------------------------------------------------

    def _api_get(self, url):
        headers = {
            "User-Agent": f"STT-Watchdog/{read_version()}",
            "Accept": "application/vnd.github.v3+json",
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            return json.loads(resp.read().decode())

    def get_latest_release(self, channel):
        """Return (tag_name, zipball_url, assets) or (None, None, {}) if no releases exist.

        Any non-'main' channel (including a legacy 'beta' left in old configs)
        resolves to the latest full release."""
        try:
            release = self._api_get(f"{GITHUB_API_BASE}/releases/latest")
            assets = {a["name"]: a["browser_download_url"]
                      for a in release.get("assets", [])}
            return release.get("tag_name"), release.get("zipball_url"), assets
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None, {}   # no releases yet
            raise

    # -- Check & update ------------------------------------------------------

    def _updates_paused(self):
        """True when this machine can never install an update, so the updater
        must not start one.

        Without this the permanent condition reads as a transient dependency
        failure: apply stops the server, resets the checkout, fails on uv, rolls
        back and restarts — every boot and every check, forever. Checked here
        rather than in Provisioner._preflight() alone because preflight only
        runs once the server is already down and the checkout already moved."""
        reason = _unsupported_platform_reason()
        if not reason:
            return False
        self._pending_update = None
        self.state.set(last_update_result=f"Updates paused: {reason}")
        if not getattr(self, "_unsupported_reported", False):
            self._unsupported_reported = True
            # warning, not error: an error log is itself a Sentry event, and one
            # per hourly check is what made this a recurring issue. Report once.
            logging.warning(f"[AU] Updates paused — {reason}")
            _sentry_capture(UnsupportedPlatformError(reason))
        return True

    def check_for_update(self):
        """Detect an available update and store it as pending. Does not download or apply.

        Channel 'main' tracks the repo's main branch via git (the default);
        'stable' remains release-pinned via the GitHub Releases API."""
        if self._updates_paused():
            return
        cfg = load_config()
        channel = cfg.get("watchdog", {}).get("update_channel", "main")
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        self.state.set(last_update_check=now)
        logging.info(f"[AU] Checking for updates (channel: {channel})...")

        if channel == "main":
            if _have_git_checkout():
                self._check_for_branch_update()
                return
            # Archive-provisioned install (no usable git): branch tracking has
            # no archive equivalent, so follow tagged releases rather than never
            # updating at all — the default channel is 'main', and a headless
            # box has nobody to notice it has gone stale.
            logging.info("[AU] no git checkout; main channel following stable releases")
            channel = "stable"

        self._check_for_release_update(channel)

    def _check_for_release_update(self, channel):
        """Release-pinned check: latest GitHub release vs the local version."""
        try:
            tag, zipball_url, assets = self.get_latest_release(channel)
        except Exception as e:
            result = f"Check failed: {e}"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return

        if tag is None:
            self.state.set(last_update_result="No releases yet")
            return

        current = read_version()
        remote = tag.lstrip("v")

        if parse_version(current) >= parse_version(remote):
            self._pending_update = None
            result = f"Up to date ({current})"
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return

        logging.info(f"[AU] Update available: {current} → {remote}")
        self._pending_update = (remote, zipball_url, assets)
        self.state.set(last_update_result=f"Update available: {remote}")

    _BRANCH_TARGET = "origin/main"  # sentinel remote for branch-tracking updates

    def _check_for_branch_update(self):
        """'main' channel: update available iff local HEAD != origin/main.

        Pure git — no GitHub REST call, so no API quota. Requires the managed
        source to be a git checkout (the normal provisioned state)."""
        if not _have_git_checkout():
            # Safety net: check_for_update routes git-less installs to the
            # release path before reaching here.
            result = "Main channel needs a git checkout; switch update_channel to 'stable' or reprovision"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        try:
            # --tags keeps `git describe` (version display) accurate on main.
            self._git("fetch", "--tags", "--force", "origin", "main", check=False)
            local = self._git("rev-parse", "HEAD", check=False).stdout.strip()
            remote = self._git("rev-parse", self._BRANCH_TARGET, check=False).stdout.strip()
        except Exception as e:
            result = f"Check failed: {e}"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if not local or not remote:
            result = "Check failed: could not resolve HEAD/origin/main"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if local == remote:
            self._pending_update = None
            result = f"Up to date (main @ {local[:9]})"
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        logging.info(f"[AU] Update available: main {local[:9]} → {remote[:9]}")
        self._pending_update = (self._BRANCH_TARGET, None, {})
        self.state.set(last_update_result=f"Update available: main @ {remote[:9]}")

    def apply_pending_update(self):
        """Apply the pending update (if any) via git; fall back to source archive."""
        if not self._pending_update:
            return
        # Insurance for the callers that apply without checking first (the
        # control-channel 'update' command, the GUI's Update Now).
        if self._updates_paused():
            return
        remote, zipball_url, _assets = self._pending_update
        self._pending_update = None
        self._apply_git_update(remote, zipball_url)

    def check_and_update(self):
        """Check for update and immediately apply if one is found (manual update)."""
        self.check_for_update()
        self.apply_pending_update()

    def _git(self, *args, check=True):
        # _which: bare 'git' won't spawn when git was installed (MinGit,
        # winget) after this process started — see _run for the semantics.
        # As the checkout's owner under a root service (stt/owner_exec); check= is
        # applied here, after any fallback to root, so the retry is not cut short.
        r = _owner_exec.run([_which("git") or "git", "-C", SOURCE_DIR, *args],
                            owned_by=SOURCE_DIR, reclaim_dirs=(SOURCE_DIR,),
                            capture_output=True, text=True,
                            check=False, creationflags=_CREATE_NO_WINDOW)
        if check:
            r.check_returncode()
        return r

    def _resolve_target(self, remote):
        """Fetch, then resolve `remote` to (git ref, commit sha) for the reset."""
        logging.info(f"[AU] Fetching {remote}...")
        self._git("fetch", "--tags", "--force", "origin", check=False)
        if remote == self._BRANCH_TARGET:
            # 'main' channel: track the branch head directly.
            target = self._BRANCH_TARGET
        else:
            # Reset to the release tag (with or without a leading 'v'); else default branch.
            target = None
            for ref in (f"v{remote}", remote):
                if self._git("rev-parse", "--verify", "--quiet", ref, check=False).returncode == 0:
                    target = ref
                    break
            if target is None:
                # Fall back to the fetched default branch head
                self._git("fetch", "--depth", "1", "origin", check=False)
                target = "origin/HEAD"
        sha = self._git("rev-parse", "--verify", "--quiet", target, check=False).stdout.strip()
        return target, sha

    def _record_dep_failure(self, target_sha):
        """Remember that this commit's dependencies could not be installed."""
        if not target_sha:
            return
        try:
            with open(_dep_failure_marker(), "w", encoding="utf-8") as f:
                f.write(target_sha)
        except OSError as e:
            logging.warning(f"[AU] Could not record the failed update ({e})")

    def _clear_dep_failure(self):
        try:
            os.remove(_dep_failure_marker())
        except OSError:
            pass

    def _dep_failure_blocks(self, remote, target_sha):
        """True when this exact commit already failed its dependency install.

        One attempt per release, not one per launch. A dependency failure is
        usually a property of the machine (a wheel that does not exist for its
        platform), not of the moment, so retrying the same commit on every boot
        and every check buys nothing and costs a stop/reset/rollback/restart each
        time. Any new commit on the channel clears the block and is tried
        normally — the next release is exactly what might fix it.
        """
        if not target_sha:
            return False
        try:
            with open(_dep_failure_marker(), encoding="utf-8") as f:
                failed = f.read().strip()
        except OSError:
            return False
        if failed != target_sha:
            return False
        self._pending_update = None
        result = (f"Update to {remote} skipped: its dependencies failed to install "
                  f"here. Waiting for a newer version.")
        if not getattr(self, "_dep_block_reported", False):
            self._dep_block_reported = True
            logging.warning(f"[AU] {result}")
        self.state.set(last_update_result=result)
        return True

    def _apply_git_update(self, remote, zipball_url):
        """Update the managed checkout: git fetch + reset to the release, reinstall
        dependencies (deps may have changed), then restart. Data dir is untouched."""
        if not _have_git_checkout():
            if remote == self._BRANCH_TARGET:
                # Branch tracking has no archive equivalent (no zipball URL).
                result = "Main-channel update needs a git checkout; skipped"
                logging.warning(f"[AU] {result}")
                self.state.set(last_update_result=result)
                return
            logging.info("[AU] git unavailable; using source-archive update")
            self._apply_update(remote, zipball_url)
            return

        # Fetch and resolve the target *before* stopping the server: the guard
        # below needs the target's commit, and a refused update must cost the
        # operator no downtime at all.
        try:
            target, target_sha = self._resolve_target(remote)
        except Exception as e:
            result = f"Update failed: {e}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if self._dep_failure_blocks(remote, target_sha):
            return

        self.state.set(status="updating")
        self.pm.stop(timeout=20)
        try:
            prev = self._git("rev-parse", "HEAD", check=False).stdout.strip() or None
            logging.info(f"[AU] Resetting to {target}")
            self._git("reset", "--hard", target)
            self._git("clean", "-fd", check=False)

            try:
                logging.info("[AU] Reinstalling dependencies...")
                _fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
            except Exception as e:
                # Remember the commit that failed so the next launch does not
                # repeat the whole stop/reset/fail/roll-back/restart cycle for it.
                self._record_dep_failure(target_sha)
                # New source with old/broken deps won't run — put the old source
                # back so the restarted app matches the venv it has.
                if prev:
                    # warning, not error: the summary logged below is the one
                    # Sentry issue this failure should raise, and these two lines
                    # group separately.
                    logging.warning(f"[AU] Dependency install failed; rolling back to {prev[:12]}")
                    self._git("reset", "--hard", prev, check=False)
                    self._git("clean", "-fd", check=False)
                    if _is_resolution_failure(str(e)):
                        # uv never reached the venv, so there is nothing to repair
                        # — and repairing it would fail again the same way.
                        logging.info("[AU] Dependencies untouched (resolution failed); "
                                     "skipping the repair reinstall")
                    else:
                        try:
                            _fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
                        except Exception as e2:
                            _log_grouped(logging.WARNING,
                                         f"[AU] Dep reinstall after rollback also failed: {e2}",
                                         _dep_failure_fingerprint("repair", str(e2)))
                    result = f"Update to {remote} failed (deps); rolled back: {e}"
                else:
                    result = f"Update to {remote} failed (deps): {e}"
                _log_grouped(logging.ERROR, f"[AU] {result}",
                             _dep_failure_fingerprint("update", str(e)))
                self.state.set(last_update_result=result)
                return

            self._clear_dep_failure()
            if remote != self._BRANCH_TARGET:
                write_version(remote)
            # Branch mode: leave the VERSION file at the last release so
            # parse_version comparisons stay sane if the install switches back
            # to 'stable'; read_display_version reports the true main state.
            result = (f"Updated to {read_display_version()} "
                      f"({datetime.datetime.now().strftime('%Y-%m-%d %H:%M')})")
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
        except Exception as e:
            # CalledProcessError's own str() drops stderr, which is the only
            # place git says *why* (locked index, missing ref, disk/AV
            # interference) — without it every failure here is unactionable.
            stderr = getattr(e, "stderr", None)
            detail = f"{e}: {stderr.strip()}" if stderr else str(e)
            result = f"Update failed: {detail}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)
        finally:
            self.pm.start()

    def _apply_update(self, remote, zipball_url):
        # git-less fallback: refresh the SOURCE checkout from a release/source archive.
        # Download BEFORE stopping the app so it keeps running during the transfer
        tmpdir = tempfile.mkdtemp(prefix="stt-update-", dir=DATA_DIR)
        zip_path = os.path.join(tmpdir, "update.zip")
        extract_dir = os.path.join(tmpdir, "extracted")

        try:
            logging.info(f"[AU] Downloading {remote}...")
            headers = {"User-Agent": f"STT-Watchdog/{read_version()}"}
            req = urllib.request.Request(zipball_url, headers=headers)
            with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
                with open(zip_path, "wb") as f:
                    shutil.copyfileobj(resp, f)

            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                # Guard against zip-slip: no absolute paths or traversal outside extract_dir
                extract_root = os.path.abspath(extract_dir)
                for member in zf.infolist():
                    target = os.path.abspath(os.path.join(extract_root, member.filename))
                    if not target.startswith(extract_root + os.sep):
                        raise ValueError(f"Unsafe path in update zip: {member.filename}")
                zf.extractall(extract_dir)

            # GitHub source zips contain one top-level dir, e.g. "ChurchPresenter-STT-<sha>/"
            dirs = [e for e in os.listdir(extract_dir)
                    if os.path.isdir(os.path.join(extract_dir, e))]
            src_root = os.path.join(extract_dir, dirs[0]) if dirs else extract_dir

        except Exception as e:
            logging.error(f"[AU] Download/extract failed: {e}")
            shutil.rmtree(tmpdir, ignore_errors=True)
            self.state.set(last_update_result=f"Download failed: {e}")
            return

        # Stop the app (pm.stop() sets _no_restart so crash thread stays quiet),
        # swap SOURCE items with the staged tree (preserving .venv), reinstall
        # deps, restart. Old items are parked in a backup dir so any failure
        # restores the previous version instead of leaving a mixed tree.
        self.state.set(status="updating")
        self.pm.stop(timeout=20)
        backup_dir = os.path.join(tmpdir, "backup")
        os.makedirs(backup_dir, exist_ok=True)
        moved: "list[tuple[str, bool]]" = []  # (item, had_backup) in swap order

        def _restore():
            for item, had_backup in reversed(moved):
                dst = os.path.join(SOURCE_DIR, item)
                bak = os.path.join(backup_dir, item)
                try:
                    if os.path.lexists(dst):
                        if os.path.isdir(dst) and not os.path.islink(dst):
                            shutil.rmtree(dst, ignore_errors=True)
                        else:
                            os.remove(dst)
                    if had_backup:
                        shutil.move(bak, dst)
                except OSError as re:
                    logging.error(f"[AU] Rollback of {item} failed: {re}")

        try:
            try:
                for item in _iter_update_items(src_root):
                    src = os.path.join(src_root, item)
                    dst = os.path.join(SOURCE_DIR, item)
                    bak = os.path.join(backup_dir, item)
                    had_backup = os.path.lexists(dst)
                    if had_backup:
                        os.makedirs(os.path.dirname(bak), exist_ok=True)
                        shutil.move(dst, bak)
                    moved.append((item, had_backup))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)

                logging.info("[AU] Reinstalling dependencies...")
                _fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
            except Exception:
                _restore()
                raise

            write_version(remote)
            result = (
                f"Updated to {read_version()} "
                f"({datetime.datetime.now().strftime('%Y-%m-%d %H:%M')})"
            )
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)

        except Exception as e:
            result = f"Update to {remote} failed; previous version restored: {e}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)

        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            self.pm.start()   # clears _no_restart, starts fresh process

    # -- Scheduler -----------------------------------------------------------

    def run_scheduler(self):
        t = threading.Thread(
            target=self._scheduler_loop, daemon=True, name="UpdateScheduler"
        )
        t.start()

    def _scheduler_loop(self):
        # Grace first so pm.start() (which runs right after run_scheduler) has
        # launched the server before we might restart it.
        for _ in range(STARTUP_UPDATE_DELAY_S // 5):
            if self.state.get("stop_requested"):
                return
            time.sleep(5)

        # An update applies after the server has been idle for CATCHUP_IDLE_SETTLE_S,
        # whatever the hour; the channel is re-checked every UPDATE_CHECK_INTERVAL_S.
        idle = _DeferredCatchup()
        next_check = 0.0
        while not self.state.get("stop_requested"):
            now = time.monotonic()
            if now >= next_check:
                self.check_for_update()
                next_check = now + UPDATE_CHECK_INTERVAL_S
            if self._pending_update:
                if not idle.armed:
                    idle.arm()
                    logging.info("[AU] Update pending — applying once idle for %d min",
                                 CATCHUP_IDLE_SETTLE_S // 60)
                if idle.due(self._transcription_active(), time.monotonic()):
                    logging.info("[AU] idle auto-apply triggered")
                    self.apply_pending_update()
                    idle.disarm()
            else:
                idle.disarm()  # applied, or nothing newer on the channel
            time.sleep(CATCHUP_POLL_S)


# ---------------------------------------------------------------------------
# Desktop GUI (tkinter — optional; falls back to headless if unavailable)
# ---------------------------------------------------------------------------

class GuiWindow:
    def __init__(self, state, pm, updater, monitoring=False):
        import tkinter as tk
        from tkinter import messagebox
        self._tk = tk
        self._mb = messagebox
        self.state = state
        self.pm = pm
        self.updater = updater
        self._monitoring = monitoring
        self.root = tk.Tk()
        self._transcription_running = False
        # SOURCE commit at launch; if the checkout later advances (auto-update),
        # a watchdog restart would apply the newer code — surfaced on the button.
        self._launch_head = _source_head()
        self._restart_needed = False  # published by the daemon (monitor mode)
        self._set_icon()
        self._build_ui()
        self.root.after(500, self._poll)

    def _set_icon(self):
        try:
            icon_path = os.path.join(sys._MEIPASS if _FROZEN else  # type: ignore[attr-defined]
                                     os.path.dirname(os.path.abspath(__file__)),
                                     "icon.ico")
            if os.path.exists(icon_path):
                self.root.iconbitmap(icon_path)
        except Exception:
            pass

    def _build_ui(self):
        tk = self._tk
        root = self.root
        root.title(f"STT v{read_display_version()}")
        # Suppress Tk's auto-populated macOS menubar (File/Edit/…): this app
        # uses none of it. An empty menubar clears the stock entries; macOS
        # still provides the standard app menu (and its own Window/Help).
        root.config(menu=tk.Menu(root))
        root.resizable(False, False)
        # Fixed width, but let the height track the content (Tk sizes the window
        # to its packed widgets when no explicit height is forced) — otherwise a
        # hard-coded height clips the lower buttons as sections are added/shown.
        root.minsize(340, 1)

        pad = {"padx": 12, "pady": 4}

        # ── Web UI row ───────────────────────────────────────────────────────
        sf = tk.Frame(root)
        sf.pack(fill="x", **pad)
        tk.Label(sf, text="Web UI:", width=13, anchor="w").pack(side="left")
        self._status_lbl = tk.Label(
            sf, text="● Stopped", fg="red", font=("", 10, "bold")
        )
        self._status_lbl.pack(side="left", expand=True, anchor="w")
        if self._monitoring:
            tk.Label(sf, text="Daemon managed", fg="gray", font=("", 8)).pack(side="right")
            self._toggle_btn = None
        else:
            self._toggle_btn = tk.Button(
                sf, text="Start", width=10, command=self._on_toggle
            )
            self._toggle_btn.pack(side="right")

        # ── Transcription row ────────────────────────────────────────────────
        tf = tk.Frame(root)
        tf.pack(fill="x", **pad)
        tk.Label(tf, text="Transcription:", width=13, anchor="w").pack(side="left")
        self._transcription_lbl = tk.Label(
            tf, text="● Stopped", fg="red", font=("", 10, "bold")
        )
        self._transcription_lbl.pack(side="left", expand=True, anchor="w")
        self._transcription_btn = tk.Button(
            tf, text="Start", width=10, command=self._on_toggle_transcription,
            state="disabled"
        )
        self._transcription_btn.pack(side="right")

        tk.Frame(root, height=1, bg="#cccccc").pack(fill="x", padx=12, pady=4)

        # ── Getting started ─────────────────────────────────────────────────
        # A live checklist of the prerequisites for transcription to work:
        # server running → a model downloaded → a microphone selected. Each row
        # flips to green as its step is done; once all three pass the rows
        # collapse to a single "Ready" line so the checklist gets out of the way.
        tk.Label(root, text="── Getting started ──").pack()
        # Container holds this slot in the root's pack order; _refresh_checklist
        # swaps between the rows and the "Ready" line inside it so collapsing
        # never reorders the surrounding widgets.
        self._checklist_container = tk.Frame(root)
        self._checklist_container.pack(fill="x", padx=12, pady=(0, 2))
        self._checklist_frame = tk.Frame(self._checklist_container)
        self._checklist_frame.pack(fill="x")
        self._ready_lbl = tk.Label(
            self._checklist_container,
            text="✓ Ready — press Start under Transcription",
            fg="green", font=("", 9, "bold"),
        )  # packed/unpacked by _refresh_checklist when all steps pass

        def _step_row(text, action=None):
            row = tk.Frame(self._checklist_frame)
            row.pack(fill="x", pady=1)
            mark = tk.Label(row, text="☐", fg="red", width=2, font=("", 11))
            mark.pack(side="left")
            tk.Label(row, text=text, anchor="w").pack(side="left")
            if action:
                label, path = action
                tk.Button(
                    row, text=label, font=("", 8),
                    command=lambda p=path: self._on_open_browser(p),
                ).pack(side="right")
            return mark

        self._chk_server = _step_row("Start the web server")
        self._chk_model = _step_row("Download & select a model (faster-whisper recommended)", ("Model Manager", "/model-manager"))
        self._chk_mic = _step_row("Select a microphone", ("Settings", "/live-settings"))
        # Cache the disk/config-derived checks so _poll doesn't re-listdir every
        # second; recomputed on a counter tick or when config.json changes.
        self._checklist_tick = 0
        self._checklist_cfg_mtime = None
        self._model_ready = False
        self._mic_ready = False

        # ── Configuration ───────────────────────────────────────────────────
        tk.Label(root, text="── Configuration ──").pack()
        cf = tk.Frame(root)
        cf.pack(fill="x", **pad)

        tk.Label(cf, text="Port:", width=11, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        self._port_var = tk.StringVar()
        tk.Entry(cf, textvariable=self._port_var, width=14).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(cf, text="Password:", width=11, anchor="w").grid(
            row=1, column=0, sticky="w", pady=3
        )
        self._pass_var = tk.StringVar()
        tk.Entry(cf, textvariable=self._pass_var, width=14, show="•").grid(
            row=1, column=1, sticky="w"
        )

        tk.Label(cf, text="Channel:", width=11, anchor="w").grid(
            row=2, column=0, sticky="w"
        )
        self._chan_var = tk.StringVar(value="Main")
        tk.OptionMenu(cf, self._chan_var, "Main", "Stable").grid(
            row=2, column=1, sticky="w"
        )

        # Microphone: populated from the running server's /api/audio-devices;
        # saving on change goes through /api/config (sets the flag + hot-reloads).
        tk.Label(cf, text="Microphone:", width=11, anchor="w").grid(
            row=3, column=0, sticky="w", pady=3
        )
        self._mic_var = tk.StringVar(value="— start server —")
        self._mic_map = {}  # display label -> device_id
        self._mic_menu = tk.OptionMenu(cf, self._mic_var, self._mic_var.get())
        self._mic_menu.config(width=13, font=("", 9))
        self._mic_menu.grid(row=3, column=1, sticky="w")

        # Load current values without triggering the auto-save trace below.
        self._suppress_autosave = True
        self._reload_config()
        self._suppress_autosave = False

        # Auto-save whenever any field changes — no Save button needed.
        for _var in (self._port_var, self._pass_var, self._chan_var):
            _var.trace_add("write", self._on_config_change)

        tk.Label(
            root,
            text="Changes save automatically · port applies after restart",
            fg="gray",
            font=("", 8),
        ).pack(pady=(2, 0))
        bf = tk.Frame(root)
        bf.pack(pady=2)
        tk.Button(
            bf, text="Main Page", command=lambda: self._on_open_browser("/")
        ).pack(side="left", padx=2)
        tk.Button(
            bf, text="Settings", command=lambda: self._on_open_browser("/live-settings")
        ).pack(side="left", padx=2)
        tk.Button(
            bf, text="URL Builder", command=lambda: self._on_open_browser("/url-builder")
        ).pack(side="left", padx=2)
        # Two manual update actions: "Check for Updates" reports availability
        # without touching anything; "Update Now" applies it (idle-gated). A
        # client (monitor) window has no updater of its own, so its buttons
        # command the background daemon over the control-file channel instead.
        uf = tk.Frame(root)
        uf.pack(pady=2)
        self._check_btn = tk.Button(
            uf, text="Check for Updates", command=self._on_check_update
        )
        self._check_btn.pack(side="left", padx=2)
        self._update_now_btn = tk.Button(
            uf, text="Update Now", command=self._on_update_now
        )
        self._update_now_btn.pack(side="left", padx=2)

        # "Restart" applies a pulled update (reloads the watchdog + server, and
        # this window, from source). Hidden until a restart is actually needed;
        # the container holds its slot so showing it doesn't shift other widgets.
        self._restart_container = tk.Frame(root)
        self._restart_container.pack(fill="x")
        self._restart_wd_btn = tk.Button(
            self._restart_container, text="Restart", command=self._on_restart_watchdog
        )  # packed on demand by _refresh_checklist

        # Fully stop STT (server + background daemon). Closing the window only
        # hides it; this is how a user quits when it runs as a daemon.
        tk.Button(
            root, text="Quit STT", fg="#b00020", command=self._on_quit_stt
        ).pack(pady=(0, 2))

        tk.Frame(root, height=1, bg="#cccccc").pack(fill="x", padx=12, pady=4)

        _footer = tk.Frame(root)
        _footer.pack(fill="x", padx=12)
        self._check_lbl = tk.Label(
            _footer, text="Last check: —", fg="gray", font=("", 8)
        )
        self._check_lbl.pack(side="left")
        # Show both the installed app version and the running (auto-updated) code
        # version. They diverge once git-pull updates advance the source checkout
        # ahead of the installed .app/.exe; collapse to one when they match.
        _installed = read_bundle_version()
        _running = read_display_version()
        _ver_text = f"v{_running}" if _running == _installed else f"app v{_installed} · run v{_running}"
        tk.Label(
            _footer, text=_ver_text, fg="gray", font=("", 8)
        ).pack(side="right")
        self._result_lbl = tk.Label(root, text="", fg="gray", font=("", 9))
        self._result_lbl.pack()

    @staticmethod
    def _selected_model_downloaded(cfg):
        """True when the *currently selected* transcription model is on disk.

        Mirrors _selected_model_downloaded / ModelFactory._load_* in
        speech_to_text.py (the watchdog can't import the server), so this is
        'downloaded AND set' — a different downloaded model doesn't satisfy it.
        """
        model_cfg = cfg.get("model", {})
        mtype = model_cfg.get("type", "whisper")
        if mtype == "whisper":
            name = model_cfg.get("whisper", {}).get("model", "small")
            if model_cfg.get("backend", "whisper") == "faster-whisper":
                return os.path.isdir(os.path.join(MODELS_DIR, f"faster-whisper-{name}"))
            if os.path.isdir(os.path.join(MODELS_DIR, f"whisper-{name}")):
                return True
            return os.path.exists(os.path.expanduser(f"~/.cache/whisper/{name}.pt"))
        if mtype == "huggingface":
            model_id = model_cfg.get("huggingface", {}).get("model_id", "openai/whisper-tiny")
            return os.path.isdir(os.path.join(MODELS_DIR, model_id.replace("/", "--")))
        if mtype == "custom":
            return os.path.exists(model_cfg.get("custom", {}).get("model_path", ""))
        return False

    @staticmethod
    def _mic_configured(cfg):
        """True when an audio input is configured. The system default ('default')
        counts — on a single-mic machine it's the only option, so requiring an
        explicit non-default pick was a dead-end. Only a truly empty value reads
        as 'no mic configured'. Mirrors _mic_explicitly_selected in the server.
        """
        audio = cfg.get("audio", {})
        return bool(audio.get("default_microphone")) or \
            bool(audio.get("default_microphone_name")) or \
            bool(audio.get("microphone_selected"))

    def _refresh_checklist(self, status):
        """Update the getting-started rows. Cheap config/HTTP-derived row 1 is
        refreshed every call; the disk/config-derived model + mic checks are
        recomputed only every 5th tick or when config.json changes."""
        self._checklist_tick += 1
        try:
            mtime = os.path.getmtime(CONFIG_FILE)
        except OSError:
            mtime = None
        if (self._checklist_tick % 5 == 1) or mtime != self._checklist_cfg_mtime:
            self._checklist_cfg_mtime = mtime
            cfg = load_config()
            self._model_ready = self._selected_model_downloaded(cfg)
            self._mic_ready = self._mic_configured(cfg)
            # Show the Restart button only when a restart would apply a pulled
            # update, hidden otherwise. Owner: the source advanced past what this
            # process launched with. Client: the daemon says it's behind, or this
            # frozen window is behind the pulled source (a window update waits).
            if self._restart_wd_btn.cget("text") != "Restarting…":
                if self._monitoring:
                    needs_restart = self._restart_needed
                    try:
                        if read_version() != read_bundle_version():
                            needs_restart = True
                    except Exception:
                        pass
                else:
                    cur = _source_head()
                    needs_restart = bool(self._launch_head) and bool(cur) and cur != self._launch_head
                if needs_restart and not self._restart_wd_btn.winfo_manager():
                    self._restart_wd_btn.pack(pady=(0, 2))
                elif not needs_restart and self._restart_wd_btn.winfo_manager():
                    self._restart_wd_btn.pack_forget()

        def _set(mark, ok):
            mark.config(text="☑" if ok else "☐", fg="green" if ok else "red")

        server_ok = status == "running"
        _set(self._chk_server, server_ok)
        _set(self._chk_model, self._model_ready)
        _set(self._chk_mic, self._mic_ready)

        # Grey out the transcription Start button until setup is complete. When
        # transcription is already active, always leave Stop clickable.
        if server_ok and not self._transcription_running:
            self._transcription_btn.config(
                state="normal" if (self._model_ready and self._mic_ready) else "disabled"
            )

        all_ok = server_ok and self._model_ready and self._mic_ready
        if all_ok and self._checklist_frame.winfo_manager():
            self._checklist_frame.pack_forget()
            self._ready_lbl.pack(fill="x")
        elif not all_ok and self._ready_lbl.winfo_manager():
            self._ready_lbl.pack_forget()
            self._checklist_frame.pack(fill="x")

    def _reload_config(self):
        cfg = load_config()
        self._port_var.set(str(cfg.get("web_server", {}).get("port", DEFAULT_PORT)))
        self._pass_var.set(
            cfg.get("web_server", {})
               .get("password_auth", {})
               .get("password", "")
        )
        ch = cfg.get("watchdog", {}).get("update_channel", "main")
        # Legacy 'beta' configs display (and save back) as Stable.
        self._chan_var.set({"beta": "Stable", "stable": "Stable"}.get(ch, "Main"))

    def _poll(self):
        cfg = load_config()
        port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
        # Is the web server actually serving yet?
        web_ok = False
        try:
            import urllib.request as _ur
            _ur.urlopen(f"http://127.0.0.1:{port}/api/transcription/status", timeout=1)
            web_ok = True
        except Exception:
            web_ok = False
        # Process-level status: the owner reads its own state; a client reads the
        # daemon's published status.
        if self._monitoring:
            proc = None
            try:
                with open(WD_STATUS_FILE, encoding="utf-8") as f:
                    proc = json.load(f).get("status")
            except (OSError, ValueError):
                pass
        else:
            proc = self.state.get("status")
        # Derive the Web UI status, surfacing "starting" — the process is up but
        # the web server hasn't bound yet — between stopped and running.
        if web_ok:
            status = "running"
        elif proc in ("running", "starting"):
            status = "starting"
        elif proc in ("crashed", "updating", "stopped"):
            status = proc
        else:
            status = "stopped"
        colors = {
            "running": "green",
            "stopped": "red",
            "crashed": "orange",
            "starting": "#aaaa00",
            "updating": "#0066cc",
        }
        self._status_lbl.config(
            text=f"● {status.capitalize()}", fg=colors.get(status, "gray")
        )
        if self._toggle_btn:
            self._toggle_btn.config(
                text="Stop" if status == "running" else "Start"
            )

        # ── Transcription button ─────────────────────────────────────────────
        if status == "running":
            self._transcription_btn.config(state="normal")
            try:
                import urllib.request, json as _json
                cfg = load_config()
                port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/transcription/status", timeout=1
                ) as r:
                    data = _json.loads(r.read())
                tstate = data.get("state", {})
                running = tstate.get("running", False)
                # "Starting" is its own thing here: during a model load `running`
                # is still false, and labelling that "Stopped" invited an operator
                # to press Start again on a worker already busy coming up.
                starting = tstate.get("status") == "starting"
                self._transcription_lbl.config(
                    text="● Starting" if starting else ("● Active" if running else "● Stopped"),
                    fg="orange" if starting else ("green" if running else "red"),
                )
                self._transcription_btn.config(
                    text="Stop" if (running or starting) else "Start"
                )
                self._transcription_running = running or starting
            except Exception:
                self._transcription_lbl.config(text="● Unknown", fg="gray")
        else:
            self._transcription_btn.config(state="disabled", text="Start")
            self._transcription_lbl.config(text="● Stopped", fg="red")
            self._transcription_running = False

        # Update status: the owner reads its own state; a client (monitor) reads
        # the status file the daemon publishes over the control channel.
        if self._monitoring:
            chk = res = None
            pending = False
            try:
                with open(WD_STATUS_FILE, encoding="utf-8") as f:
                    _st = json.load(f)
                chk = _st.get("last_update_check")
                res = _st.get("last_update_result")
                pending = bool(_st.get("pending"))
                self._restart_needed = bool(_st.get("restart_needed"))
            except (OSError, ValueError):
                pass
        else:
            chk = self.state.get("last_update_check")
            res = self.state.get("last_update_result")
            pending = bool(self.updater._pending_update)
        if chk:
            self._check_lbl.config(text=f"Last check: {chk}")
        if res:
            # Colour the outcome so "up to date" reads as a clear success rather
            # than looking like nothing happened after a check.
            _rl = res.lower()
            if "up to date" in _rl:
                _fg = "green"
            elif "available" in _rl or "updated to" in _rl:
                _fg = "#0066cc"
            elif "fail" in _rl or "error" in _rl:
                _fg = "red"
            else:
                _fg = "gray"
            self._result_lbl.config(text=res, fg=_fg)
        # Update Now is clickable only when an update is actually available
        # (pending, from a manual check or the hourly scheduler); otherwise it's
        # disabled. Left alone while a click is in flight.
        if self._update_now_btn.cget("text") not in ("Updating…",):
            self._update_now_btn.config(
                text="Update Now ●" if pending else "Update Now",
                state="normal" if pending else "disabled",
            )

        self._refresh_checklist(status)

        # Populate the microphone dropdown once the server is up (it enumerates
        # devices via ffmpeg, so fetch only until we have the list).
        if status == "running" and not self._mic_map:
            self._refresh_mic_options()

        self.root.after(1000, self._poll)

    def _on_toggle(self):
        if self.pm.is_alive():
            threading.Thread(target=self.pm.stop, daemon=True).start()
        else:
            threading.Thread(target=self.pm.start, daemon=True).start()

    def _on_toggle_transcription(self):
        import urllib.request, urllib.error
        cfg = load_config()
        port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
        action = "stop" if self._transcription_running else "start"
        def _call():
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/transcription/{action}",
                    data=b"", method="POST"
                )
                urllib.request.urlopen(req, timeout=5)
            except Exception as e:
                logging.warning(f"[GUI] Transcription {action} failed: {e}")
        threading.Thread(target=_call, daemon=True).start()

    def _refresh_mic_options(self):
        """Fetch audio devices from the running server and fill the dropdown.
        Runs off the Tk thread (ffmpeg enumeration is slow); the menu is rebuilt
        back on the main thread via root.after."""
        if getattr(self, "_mic_fetching", False):
            return
        self._mic_fetching = True
        port = load_config().get("web_server", {}).get("port", DEFAULT_PORT)
        def _work():
            labels, mapping, current = [], {}, "default"
            try:
                import urllib.request, json as _json
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/audio-devices", timeout=3
                ) as r:
                    data = _json.loads(r.read())
                for d in (data.get("devices") or []):
                    name = d.get("name") or d.get("device_id") or "?"
                    label = f"{name} (Default)" if d.get("is_default") else name
                    mapping[label] = d.get("device_id") or "default"
                    labels.append(label)
                current = load_config().get("audio", {}).get("default_microphone", "default")
            except Exception:
                pass
            finally:
                self._mic_fetching = False
            if labels:
                self.root.after(0, lambda: self._apply_mic_options(labels, mapping, current))
        threading.Thread(target=_work, daemon=True).start()

    def _apply_mic_options(self, labels, mapping, current):
        self._mic_map = mapping
        menu = self._mic_menu["menu"]
        menu.delete(0, "end")
        for label in labels:
            menu.add_command(label=label, command=lambda l=label: self._on_mic_change(l))
        sel = next((l for l, did in mapping.items() if did == current), None) or labels[0]
        self._mic_var.set(sel)  # programmatic set doesn't fire _on_mic_change

    def _on_mic_change(self, label):
        """Save the picked mic via /api/config (sets the flag + hot-reloads)."""
        self._mic_var.set(label)
        device_id = self._mic_map.get(label, "default")
        port = load_config().get("web_server", {}).get("port", DEFAULT_PORT)
        def _work():
            try:
                import urllib.request, json as _json
                body = _json.dumps({"audio": {"default_microphone": device_id}}).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/config", data=body, method="POST",
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)
                logging.info(f"[GUI] Microphone set to {device_id}")
            except Exception as e:
                logging.warning(f"[GUI] Saving microphone failed: {e}")
        threading.Thread(target=_work, daemon=True).start()

    def _send_wd_command(self, cmd):
        """Client (monitor) window: ask the background daemon to run an update
        action, since we have no updater/pm of our own."""
        try:
            with open(WD_CMD_FILE, "w", encoding="utf-8") as f:
                f.write(cmd)
        except OSError as e:
            logging.warning(f"[GUI] Could not send '{cmd}' to daemon: {e}")

    def _on_check_update(self):
        """Check for an available update and report it — never applies."""
        self._check_btn.config(state="disabled", text="Checking…")
        # Immediate acknowledgment; _poll replaces it with the colour-coded
        # outcome (e.g. green "Up to date …") once the check finishes.
        self._result_lbl.config(text="Checking for updates…", fg="gray")
        if self._monitoring:
            self._send_wd_command("check")
            self.root.after(4000, lambda: self._check_btn.config(
                state="normal", text="Check for Updates"))
            return
        def _run():
            try:
                self.updater.check_for_update()  # sets last_update_result + _pending_update
            finally:
                self.root.after(0, lambda: self._check_btn.config(
                    state="normal", text="Check for Updates"))
        threading.Thread(target=_run, daemon=True).start()

    def _on_update_now(self):
        """Check and apply immediately (idle-gated so it never interrupts a run)."""
        # Idle-gate on the client side too: don't ask the daemon to update while
        # a transcription is running.
        if self._transcription_running:
            self._result_lbl.config(text="Transcription running — stop it to update")
            return
        self._update_now_btn.config(state="disabled", text="Updating…")
        if self._monitoring:
            self._send_wd_command("update")
            self.root.after(6000, lambda: self._update_now_btn.config(
                state="normal", text="Update Now"))
            return
        def _run():
            try:
                self.updater.check_for_update()
                self.updater.apply_pending_update()  # may restart the process
            finally:
                self.root.after(0, lambda: self._update_now_btn.config(
                    state="normal", text="Update Now"))
        threading.Thread(target=_run, daemon=True).start()

    def _on_restart_watchdog(self):
        """Restart to apply a pulled update — reloads the watchdog, server, and
        this window from source (keeping the app icon via the in-process load)."""
        if self._transcription_running and not self._mb.askyesno(
            "Restart",
            "This stops transcription briefly and restarts STT to apply the "
            "update. Continue?",
        ):
            return
        self._restart_wd_btn.config(state="disabled", text="Restarting…")
        if self._monitoring:
            # Ask the daemon to restart itself (reloads watchdog + restarts the
            # server from updated source), then re-run this window so its code
            # updates too. Re-exec ends the Tk loop, which is expected.
            self._send_wd_command("restart")
            threading.Thread(target=lambda: _relaunch_watchdog(None), daemon=True).start()
            return
        # Owner window: re-exec restarts the watchdog, server, and this window.
        threading.Thread(target=lambda: _relaunch_watchdog(self.pm), daemon=True).start()

    def _on_quit_stt(self):
        """Fully stop STT (server + background daemon), not just close the window."""
        if not self._mb.askyesno(
            "Quit STT",
            "Stop STT completely?\n\nThis stops transcription and the background "
            "service. Re-open STT from Applications to start it again.",
        ):
            return
        if self._monitoring:
            # The daemon owns the process/LaunchAgents; ask it to quit, then close
            # this client window (the daemon also boots out the control-window agent).
            self._send_wd_command("quit")
            self.root.destroy()
            return
        # Owner window: stop everything from here.
        threading.Thread(target=lambda: _quit_watchdog(self.pm), daemon=True).start()

    def _on_config_change(self, *_args):
        """Trace callback: persist config whenever a field changes."""
        if getattr(self, "_suppress_autosave", False):
            return
        self._persist_config()

    def _persist_config(self):
        try:
            port = int(self._port_var.get())
        except ValueError:
            # Half-typed / empty port entry: skip silently and save once it's a
            # valid number, so auto-save never writes a partial value or nags.
            return
        cfg = load_config()
        if "web_server" not in cfg:
            cfg["web_server"] = {}
        cfg["web_server"]["port"] = port
        if "password_auth" not in cfg["web_server"]:
            cfg["web_server"]["password_auth"] = {}
        cfg["web_server"]["password_auth"]["password"] = self._pass_var.get()
        if "watchdog" not in cfg:
            cfg["watchdog"] = {}
        cfg["watchdog"]["update_channel"] = (
            "stable" if self._chan_var.get() == "Stable" else "main"
        )
        save_config(cfg)

    def _on_open_browser(self, path="/"):
        cfg = load_config()
        port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
        webbrowser.open(f"http://127.0.0.1:{port}{path}")

    def mainloop(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Crash reporting (fully local — nothing is sent off the machine)
# ---------------------------------------------------------------------------

def _crash_fingerprint(log_tail: str) -> str:
    """Stable 12-char hash of the crash signature (traceback, minus line numbers)."""
    lines = log_tail.splitlines()
    sig_lines = []
    for line in lines[-60:]:
        s = line.strip()
        if any(kw in s for kw in ('Error', 'Exception', 'Traceback', 'CRITICAL', 'File "',
                                   'dyld', 'library load', 'system policy')):
            # Strip line numbers so the same bug hashes identically across versions
            sig_lines.append(re.sub(r',\s*line\s+\d+', '', s))
    signature = '\n'.join(sig_lines) if sig_lines else log_tail[-300:]
    return hashlib.sha256(signature.encode('utf-8', errors='replace')).hexdigest()[:12]


class CrashReporter:
    """Writes crash reports to logs/crashes/ as self-contained files. Nothing is
    ever sent off the machine. Reports are deduped by fingerprint (a hash of the
    traceback) with a cooldown so a crash-loop writes one file per distinct bug,
    and the directory is pruned to the most recent _MAX_FILES dumps.
    """

    _STATE_FILE    = os.path.join(LOG_DIR, 'crash_reporter.json')
    _CRASH_DIR     = os.path.join(LOG_DIR, 'crashes')
    _COOLDOWN      = 600    # cooldown per fingerprint (seconds) — collapses crash-loops
    _LOG_LINES     = 400    # lines of stt.log tail to embed (full detail, local only)
    _MAX_FILES     = 50     # keep at most this many crash dumps

    def __init__(self):
        self._state = self._load_state()

    # -- Persistence ---------------------------------------------------------

    def _load_state(self):
        try:
            with open(self._STATE_FILE) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_state(self):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(self._STATE_FILE, 'w') as f:
                json.dump(self._state, f)
        except Exception:
            pass

    # -- Rate limiting -------------------------------------------------------

    def _is_rate_limited(self, fingerprint: str) -> bool:
        return (time.time() - self._state.get(fingerprint, 0)) < self._COOLDOWN

    def _mark_written(self, fingerprint: str):
        self._state[fingerprint] = time.time()
        cutoff = time.time() - 86400
        self._state = {k: v for k, v in self._state.items() if v > cutoff}
        self._save_state()

    # -- Public API ----------------------------------------------------------

    def report(self, exit_code: int, consecutive_crashes: int):
        """Non-blocking: fire-and-forget daemon thread."""
        cfg = load_config()
        if not cfg.get('crash_reporting', {}).get('enabled', True):
            return
        threading.Thread(
            target=self._write_local,
            args=(exit_code, consecutive_crashes, cfg),
            daemon=True,
            name='CrashReport',
        ).start()

    # -- Internal ------------------------------------------------------------

    def _collect_log(self) -> str:
        # Full detail, unsanitized — the file never leaves this machine.
        try:
            with open(os.path.join(LOG_DIR, 'stt.log'), 'r',
                      encoding='utf-8', errors='replace') as f:
                return ''.join(f.readlines()[-self._LOG_LINES:])
        except Exception:
            return '(stt.log unavailable)'

    def _prune(self):
        """Keep only the most recent _MAX_FILES crash dumps."""
        try:
            files = sorted(
                (os.path.join(self._CRASH_DIR, n) for n in os.listdir(self._CRASH_DIR)
                 if n.startswith('crash_') and n.endswith('.txt')),
                key=os.path.getmtime,
            )
            for old in files[:-self._MAX_FILES]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        except OSError:
            pass

    def _write_local(self, exit_code: int, consecutive_crashes: int, cfg: dict):
        log_tail    = self._collect_log()
        fingerprint = _crash_fingerprint(log_tail)

        if self._is_rate_limited(fingerprint):
            logging.debug(f'[CrashReport] Skipped — rate limited ({fingerprint})')
            return

        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        header = (
            f"STT crash report\n"
            f"timestamp           : {datetime.datetime.now().isoformat(timespec='seconds')}\n"
            f"version             : {read_version()}\n"
            f"platform            : {platform.system()} {platform.release()} {platform.machine()}\n"
            f"python_version      : {platform.python_version()}\n"
            f"exit_code           : {exit_code}\n"
            f"consecutive_crashes : {consecutive_crashes}\n"
            f"fingerprint         : {fingerprint}\n"
            f"gpu_enabled         : {cfg.get('performance', {}).get('use_gpu', False)}\n"
            f"whisper_model       : {cfg.get('model', {}).get('whisper', {}).get('model', 'unknown')}\n"
            f"audio_backend       : {cfg.get('audio', {}).get('backend', 'unknown')}\n"
            f"{'-' * 60}\n"
        )

        try:
            os.makedirs(self._CRASH_DIR, exist_ok=True)
            path = os.path.join(self._CRASH_DIR, f'crash_{ts}_{fingerprint}.txt')
            with open(path, 'w', encoding='utf-8', errors='replace') as f:
                f.write(header)
                f.write(log_tail)
            logging.info(f'[CrashReport] Wrote {path}')
            self._mark_written(fingerprint)
            self._prune()
        except Exception as e:
            logging.warning(f'[CrashReport] Could not write crash dump: {e}')


# ---------------------------------------------------------------------------
# GUI availability detection
# ---------------------------------------------------------------------------

def detect_gui():
    """Return True if a functional tkinter display is available."""
    # Linux requires an X11 or Wayland display; macOS and Windows use native APIs.
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False
    try:
        import tkinter as tk
        r = tk.Tk()
        r.destroy()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _run_crash_report_test():
    setup_logging()
    reporter = CrashReporter()
    # Synthesize a crash and write it locally (bypass the cooldown for the test).
    reporter._state = {}
    reporter._write_local(exit_code=1, consecutive_crashes=1, cfg=load_config())
    latest = None
    try:
        files = [os.path.join(reporter._CRASH_DIR, n) for n in os.listdir(reporter._CRASH_DIR)]
        latest = max(files, key=os.path.getmtime) if files else None
    except OSError:
        pass
    if latest:
        print(f"[test] OK — wrote local crash dump: {latest}")
    else:
        print("[test] FAIL — no crash dump was written (check logs/ permissions)")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# First-run setup UI
# ---------------------------------------------------------------------------

#: Backoff ceilings, in seconds. A transient failure is worth re-checking every
#: ten minutes; one that needs a human (a missing compiler, an unsatisfiable
#: requirement) is worth re-checking a few times a day, and no more.
_RETRY_CAP_TRANSIENT = 600
_RETRY_CAP_PERMANENT = 21600  # 6 hours


def _run_provisioning_headless(max_attempts=None):
    """Provision with retry+backoff (30s doubling, unbounded by default).
    Headless means unattended — an autostarted kiosk must self-heal from a
    transient failure (network blip mid-download, a prerequisite installed a
    minute later) instead of exiting and staying down until someone logs in.
    Steps are idempotent, so a retry resumes where it left off; the GUI path
    has its Retry button for the same purpose.

    The backoff ceiling depends on what failed. A dependency install that
    cannot resolve, or that fell back to a source build and could not compile
    it, will fail identically on the next attempt: those stretch to six hours
    rather than ten minutes, so a machine waiting on someone to install a
    toolchain still heals itself without re-running a doomed install 144 times
    a day.

    Only the first failure is reported, through _sentry_capture. Every log line
    here is a warning: an error record becomes a Sentry issue of its own, which
    duplicates the capture and, on retries, mints a fresh issue per attempt
    because the attempt number is in the message."""
    delay, attempt = 30, 0
    while True:
        attempt += 1
        try:
            Provisioner(log=lambda m: logging.info(f"[SETUP] {m}")).run()
            return True
        except UnsupportedPlatformError as e:
            # Permanent: retrying re-downloads and re-resolves every 10 minutes
            # forever on a machine that can never finish. Report once, give up,
            # and let main() park instead of exiting into a service restart.
            # warning: an error record is itself a Sentry issue, and the
            # capture below already reports this one.
            logging.warning(f"[SETUP] Cannot run on this computer: {e}")
            _sentry_capture(e)
            raise
        except Exception as e:
            permanent = _is_permanent_dep_failure(str(e))
            if attempt == 1:
                # warning: an error record is itself a Sentry issue, so logging
                # at error here filed every failure twice.
                logging.warning(f"[SETUP] Provisioning failed: {e}")
                _sentry_capture(e, fingerprint=_provision_fingerprint(e), level=_provision_level(e))
                hint = _newer_release_hint(str(e))
                if hint:
                    logging.warning(f"[SETUP] {hint}")
            else:
                logging.warning(f"[SETUP] Provisioning failed again (attempt {attempt}): {e}")
            if max_attempts is not None and attempt >= max_attempts:
                return False
            logging.info(f"[SETUP] Retrying in {delay}s...")
            time.sleep(delay)
            delay = min(delay * 2,
                        _RETRY_CAP_PERMANENT if permanent else _RETRY_CAP_TRANSIENT)


class ProvisionWindow:
    """First-run setup window: runs the Provisioner on a worker thread, streams
    its log into a text pane with a step label + progress bar, and offers
    Retry/Cancel on failure. Returns success via mainloop()."""

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk, scrolledtext
        import queue
        self._tk = tk
        self.root = tk.Tk()
        self.root.title(f"STT Setup v{read_version()}")
        self.root.geometry("580x440")
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self.success = False
        self._set_icon()

        self._step = tk.Label(self.root, text="Preparing setup…", anchor="w",
                              font=("", 11, "bold"))
        self._step.pack(fill="x", padx=12, pady=(12, 4))
        self._bar = ttk.Progressbar(self.root, mode="indeterminate")
        self._bar.pack(fill="x", padx=12)
        self._logw = scrolledtext.ScrolledText(self.root, height=18, state="disabled",
                                                font=("monospace", 9))
        self._logw.pack(fill="both", expand=True, padx=12, pady=8)
        row = tk.Frame(self.root)
        row.pack(fill="x", padx=12, pady=(0, 12))
        self._retry = tk.Button(row, text="Retry", command=self._start, state="disabled")
        self._retry.pack(side="right", padx=4)
        tk.Button(row, text="Cancel", command=self._on_cancel).pack(side="right")

        self.root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.root.after(120, self._pump)
        self._start()

    def _set_icon(self):
        try:
            icon = os.path.join(sys._MEIPASS if _FROZEN else  # type: ignore[attr-defined]
                                os.path.dirname(os.path.abspath(__file__)), "icon.ico")
            if os.path.exists(icon):
                self.root.iconbitmap(icon)
        except Exception:
            pass

    def _emit(self, m):
        self._q.put(("log", m))

    def _start(self):
        self._retry.config(state="disabled")
        self._bar.start(12)

        def work():
            try:
                Provisioner(log=self._emit).run()
                self._q.put(("done", True))
            except UnsupportedPlatformError as e:
                # Retry is a slower version of the same failure — keep it disabled.
                self._q.put(("log", f"[ERROR] {e}"))
                self._q.put(("fatal", str(e)))
                _sentry_capture(e)
            except Exception as e:
                self._q.put(("log", f"[ERROR] {e}"))
                hint = _newer_release_hint(str(e))
                if hint:
                    self._q.put(("log", f"[SETUP] {hint}"))
                self._q.put(("done", False))
                # Same grouping as the headless path: an operator pressing
                # Retry five times must not mint five issues.
                _sentry_capture(e, fingerprint=_provision_fingerprint(e), level=_provision_level(e))

        threading.Thread(target=work, daemon=True).start()

    def _append(self, m):
        self._logw.config(state="normal")
        self._logw.insert("end", m + "\n")
        self._logw.see("end")
        self._logw.config(state="disabled")

    def _pump(self):
        try:
            while True:
                kind, payload = self._q.get_nowait()
                if kind == "log":
                    self._append(payload)
                    if payload.startswith("[") and "/" in payload[:6]:
                        self._step.config(text=payload.lstrip("[0123456789/] "))
                elif kind == "fatal":
                    self.success = False
                    self._bar.stop()
                    self._step.config(text="STT cannot run on this computer — see log below.")
                else:  # done
                    self.success = bool(payload)
                    self._bar.stop()
                    if self.success:
                        self._step.config(text="Setup complete — starting STT…")
                        self.root.after(700, self.root.destroy)
                    else:
                        self._step.config(text="Setup failed — see log below. Retry or Cancel.")
                        self._retry.config(state="normal")
        except Exception:
            pass
        self.root.after(150, self._pump)

    def _on_cancel(self):
        self.success = False
        self.root.destroy()

    def mainloop(self):
        self.root.mainloop()
        return self.success


def run_provisioning(use_gui):
    """Provision the runtime. GUI shows a progress window; headless logs to stdout.

    Raises UnsupportedPlatformError when this machine can never be provisioned."""
    if use_gui:
        try:
            return ProvisionWindow().mainloop()
        except UnsupportedPlatformError:
            raise
        except Exception as e:
            logging.warning(f"[SETUP] GUI unavailable ({e}); running headless setup")
    return _run_provisioning_headless()


def _park_unsupported(reason):
    """Idle forever after a permanent setup failure.

    Exiting would be worse than looping: the launchd plist and the systemd unit
    both restart the watchdog unconditionally, which turns a 10-minute retry
    loop into a ~10-second respawn loop. Staying alive and idle keeps one Sentry
    report, a quiet log, and no CPU."""
    logging.error(f"[SETUP] {reason}")
    logging.error("[SETUP] Setup cannot continue; idling. Uninstall STT or move "
                  "it to a supported computer.")
    while True:
        time.sleep(3600)
        logging.error(f"[SETUP] Still unable to run on this computer: {reason}")


def main():
    # freeze_support() is harmless here; the STT worker runs as a real venv
    # script (not via a frozen re-exec), so multiprocessing spawns re-import
    # speech_to_text.py as __main__ natively — no --run-stt shim needed.
    import multiprocessing
    multiprocessing.freeze_support()

    setup_logging()

    # launchd starts an agent with a soft maxfiles of 256, which the server and
    # worker inherit and have exhausted in the field; see stt/fd_limit.py.
    _fds = _fd_limit.raise_nofile_limit()
    if _fds and _fds[0] != _fds[1]:
        logging.info(f"[FDLIMIT] soft open-file limit {_fds[0]} -> {_fds[1]}")

    parser = argparse.ArgumentParser(description="STT Watchdog")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--gui", action="store_true", help="Force GUI mode")
    grp.add_argument("--headless", action="store_true", help="Force headless mode")
    grp.add_argument(
        "--monitor",
        action="store_true",
        help="Open the control window only (client of a running daemon); never manages the server",
    )
    parser.add_argument(
        "--check-update",
        action="store_true",
        help="Run one update check then exit",
    )
    parser.add_argument(
        "--reprovision",
        action="store_true",
        help="Re-run first-time setup (rebuild venv, refresh source, reinstall deps)",
    )
    parser.add_argument(
        "--channel",
        choices=["main", "stable"],
        help="Set update channel (saved to config.json): main = track latest code, stable = tagged releases",
    )
    parser.add_argument(
        "--test-crash-report",
        action="store_true",
        help="Write a synthetic local crash dump to logs/crashes/ and exit",
    )
    args = parser.parse_args()

    # Headless daemon only (clients would race on git): if a newer .app was
    # installed over an older source checkout, fast-forward the source to the
    # app's version before handing off, so 'run' matches 'app' immediately.
    if not (args.monitor or args.gui or (not args.headless and detect_gui())):
        _sync_source_to_bundle()

    # Frozen binary: run the git-updated source watchdog in-process so watchdog.py
    # updates take effect while keeping the .app identity/icon. No-op for source
    # installs and after a hand-off.
    _maybe_handoff_to_source(args)

    # Record the source commit this (now-final) code launched with, so a later
    # auto-update advancing the checkout surfaces the "Restart" affordance.
    global _LAUNCH_HEAD
    _LAUNCH_HEAD = _source_head()

    if args.test_crash_report:
        _run_crash_report_test()
        return

    if args.monitor:
        # Control-window-only mode: a client of the (separately running) daemon.
        # Never acquires the single-instance lock and never manages the server —
        # closing the window leaves the daemon untouched.
        cfg = load_config()
        if not cfg.get("watchdog", {}).get("show_control_window", True):
            logging.info("[MONITOR] show_control_window is false; not opening window.")
            return
        _gui_lock = acquire_gui_lock()  # noqa: F841 — keep socket alive for the window's lifetime
        if _gui_lock is None:
            logging.info("[MONITOR] A control window is already open; not opening another.")
            return
        try:
            gui = GuiWindow(state=None, pm=None, updater=None, monitoring=True)
            gui.mainloop()
        except Exception as e:
            logging.warning(f"[MONITOR] GUI unavailable ({e}); opening browser instead.")
            port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
            webbrowser.open(f"http://127.0.0.1:{port}")
        return

    _will_be_gui = args.gui or (not args.headless and detect_gui())
    _lock = acquire_lock(open_browser_if_taken=_will_be_gui)  # noqa: F841 — keep socket alive

    if _lock is None:
        # Headless daemon is already running — open a monitoring-only GUI, unless
        # a control window is already up (avoid stacking duplicate windows).
        _gui_lock = acquire_gui_lock()  # noqa: F841 — keep socket alive
        if _gui_lock is None:
            logging.info("[MONITOR] A control window is already open; exiting.")
            return
        try:
            gui = GuiWindow(state=None, pm=None, updater=None, monitoring=True)
            gui.mainloop()
        except Exception:
            cfg = load_config()
            port = cfg.get("web_server", {}).get("port", DEFAULT_PORT)
            webbrowser.open(f"http://127.0.0.1:{port}")
        return

    if args.channel:
        cfg = load_config()
        if "watchdog" not in cfg:
            cfg["watchdog"] = {}
        cfg["watchdog"]["update_channel"] = args.channel
        save_config(cfg)
        logging.info(f"[WATCHDOG] Update channel set to: {args.channel}")

    no_restart = threading.Event()
    state = WatchdogState()
    pm = ProcessManager(state, no_restart)
    crash_reporter = CrashReporter()
    crash_thread = CrashRecoveryThread(state, pm, no_restart, crash_reporter)
    updater = AutoUpdater(state, pm)

    if args.check_update:
        updater.check_and_update()
        sys.exit(0)

    def shutdown(signum=None, frame=None):
        logging.info("[WATCHDOG] Shutting down...")
        state.set(stop_requested=True)
        no_restart.set()
        pm.stop(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    if not IS_WINDOWS:
        signal.signal(signal.SIGTERM, shutdown)

    use_gui = args.gui or (not args.headless and detect_gui())

    logging.info(
        f"[WATCHDOG] Starting STT Watchdog v{read_version()} "
        f"({'GUI' if use_gui else 'headless'} mode)"
    )

    # First-run (or repair): provision the local runtime before starting the app.
    if args.reprovision or not is_provisioned():
        logging.info("[WATCHDOG] Runtime not provisioned; running first-time setup...")
        try:
            provisioned = run_provisioning(use_gui)
        except UnsupportedPlatformError as e:
            _park_unsupported(str(e))
            return
        if not provisioned:
            logging.error("[WATCHDOG] Setup did not complete; exiting.")
            sys.exit(1)

    crash_thread.start()
    updater.run_scheduler()
    # Control channel so a client (monitor) window can drive this daemon's
    # updater (Check / Update Now / Restart / Quit) even when we run headless.
    threading.Thread(target=_watchdog_control_loop, args=(state, pm, updater),
                     daemon=True).start()
    pm.start()

    _gui_lock = acquire_gui_lock() if use_gui else None  # noqa: F841 — keep socket alive
    if use_gui and _gui_lock is None:
        # A control window is already open (e.g. a --monitor client); don't open a
        # second one — keep managing the server headlessly.
        logging.info("[WATCHDOG] A control window is already open; running headless.")
        use_gui = False
    if use_gui:
        try:
            gui = GuiWindow(state, pm, updater)
            gui.mainloop()
            shutdown()   # window closed by user
        except Exception as e:
            logging.error(f"[GUI] Failed to start GUI: {e}. Falling back to headless.")
            _block_until_stopped(state)
    else:
        _block_until_stopped(state)


def _block_until_stopped(state):
    try:
        while not state.get("stop_requested"):
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        pass


# Project default DSN (ingest-only key), same as speech_to_text.py. Overridable
# via crash_reporting.sentry_dsn; disable with crash_reporting.sentry_enabled=false.
_SENTRY_DEFAULT_DSN = "https://eff01fdec5e9330b80ffd96093038588@o4511050918723584.ingest.us.sentry.io/4511714251702272"


def _provision_fingerprint(exc):
    """A stable Sentry grouping key for a provisioning failure.

    The raw message cannot group: it ends in the last five lines of uv output,
    which name a per-run temporary build directory, so every machine and every
    attempt lands on its own issue. Keep the part that identifies the failure —
    the command, with home directories already redacted by ``Provisioner._run``
    — and whether it is the kind that a retry can fix.
    """
    if isinstance(exc, InsufficientDiskError):
        # The message carries this machine's free GB; one issue for all of them.
        return ["provisioning", type(exc).__name__]
    message = redact_home_paths(str(exc))
    command = message.split(" — last output:")[0].strip()
    kind = "permanent" if _is_permanent_dep_failure(message) else "transient"
    return ["provisioning", type(exc).__name__, command, kind]


def _provision_level(exc):
    """Sentry level for a provisioning failure: a full disk is the operator's to
    fix, so it is counted as a warning rather than filed as an error."""
    return "warning" if isinstance(exc, InsufficientDiskError) else None


def _dep_failure_fingerprint(stage, message):
    """Grouping key for an auto-update dependency failure.

    The logged message ends in uv's last output, which names a per-run temporary
    build directory, so grouping on it minted one Sentry issue per retry. Keep
    the command and whether a retry can fix it, as _provision_fingerprint does."""
    command = redact_home_paths(message).split(" — last output:")[0].strip()
    kind = "permanent" if _is_permanent_dep_failure(message) else "transient"
    return ["auto-update", stage, command, kind]


def _log_grouped(level, message, fingerprint):
    """logging.log with a Sentry fingerprint on the event the record becomes."""
    try:
        import sentry_sdk
        scope_cm = sentry_sdk.new_scope()
    except Exception:
        scope_cm = None
    if scope_cm is None:
        logging.log(level, message)
        return
    with scope_cm as scope:
        scope.fingerprint = fingerprint
        logging.log(level, message)


def _sentry_capture(exc, fingerprint=None, level=None):
    """Best-effort capture+flush of a watchdog-side exception (e.g. a
    provisioning failure). Silent no-op when the SDK is absent or Sentry is
    disabled; the flush matters because the headless path exits right after.
    ``level`` overrides the event's level, e.g. "warning" for a condition of the
    operator's machine rather than a fault of ours."""
    try:
        import sentry_sdk
    except Exception:
        return
    scope_cm = None
    if fingerprint or level:
        try:
            scope_cm = sentry_sdk.new_scope()
        except Exception:
            # An SDK too old for new_scope, or a scope API that moved. Grouping
            # is a nicety; the report is the point, so fall through without it.
            scope_cm = None
    try:
        if scope_cm is not None:
            with scope_cm as scope:
                if fingerprint:
                    scope.fingerprint = fingerprint
                if level:
                    scope.level = level
                sentry_sdk.capture_exception(exc)
        else:
            sentry_sdk.capture_exception(exc)
        sentry_sdk.flush(timeout=5)
    except Exception:
        pass


def _init_sentry():
    """Sentry error reporting + logs, on by default. Silent no-op when disabled
    in config or the SDK is absent. The frozen bootstrapper bundles the SDK
    (see packaging/watchdog.spec) so even first-run provisioning failures are
    reported; source runs report once the venv provides sentry-sdk."""
    try:
        cr = load_config().get("crash_reporting", {})
    except Exception:
        cr = {}
    if not cr.get("sentry_enabled", True):
        return
    dsn = (cr.get("sentry_dsn", "") or "").strip() or _SENTRY_DEFAULT_DSN
    try:
        import sentry_sdk
        release = None
        try:
            release = "stt@" + read_version()
        except Exception:
            pass
        sentry_sdk.init(
            dsn=dsn,
            release=release,
            # PII off: no client IP addresses, headers or cookies. Opt-in via a
            # new key — see the note in speech_to_text.py's _init_sentry.
            send_default_pii=bool(cr.get("sentry_send_pii_optin", False)),
            # Frame locals can hold install paths and config values.
            include_local_variables=False,
            # Drops sys.argv and rewrites home directories to <home>. Without
            # it a provisioning failure puts the operator's username in the
            # issue title, which the server process has never done.
            # Annotated with plain dicts, which is what the hook actually
            # receives; the SDK's stub says Event (a TypedDict) and the two do
            # not unify. crash_reports must stay stdlib-only — it is imported
            # by the frozen bootstrapper — so it cannot import the type.
            before_send=scrub_event,  # type: ignore[arg-type]
            # Otherwise the SDK sends socket.gethostname().
            server_name="stt",
            # The watchdog logs via the logging module — these become Sentry Logs
            enable_logs=bool(cr.get("sentry_enable_logs", True)),
        )
        sentry_sdk.set_tag("process", "watchdog")
        # A dependency failure on macOS x86_64 means one of two different
        # things — an Intel Mac, or the Intel build running under Rosetta on
        # Apple Silicon — and the advice differs. Neither the platform tag in
        # uv's error nor anything else in the report tells them apart.
        sentry_sdk.set_tag("arch", platform.machine())
        if sys.platform == "darwin":
            sentry_sdk.set_tag("mac_hardware",
                               "arm64" if _mac_hardware_is_arm64() else "x86_64")
        print("[SENTRY] Error reporting enabled")
    except ImportError:
        pass
    except Exception as e:
        print(f"[SENTRY] Init failed (continuing without): {e}")


if __name__ == "__main__":
    migrate_config_layout()
    _init_sentry()
    main()
