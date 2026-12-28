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
    from stt import uv_release as _uv_release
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
    from stt import uv_release as _uv_release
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
# The server's working parts live in stt/watchdog_parts; this file keeps their shared state and starts them.
# Nothing here may rebind one of their functions: they call each other by this file's names.
from stt import watchdog_parts as _parts
from stt.watchdog_parts.crash_reports import _crash_fingerprint, _init_sentry, _run_crash_report_test
from stt.watchdog_parts.environment import is_provisioned
from stt.watchdog_parts.files import acquire_gui_lock, acquire_lock, load_config, migrate_config_layout, read_version, save_config
from stt.watchdog_parts.handover import _maybe_handoff_to_source, _source_head, _sync_source_to_bundle, _watchdog_control_loop
from stt.watchdog_parts.processes import CrashRecoveryThread, ProcessManager, WatchdogState
from stt.watchdog_parts.setup_window import _park_unsupported, run_provisioning
from stt.watchdog_parts.updater import AutoUpdater
from stt.watchdog_parts.window import GuiWindow

_parts.bind(sys.modules.get(__name__), globals())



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


# ---------------------------------------------------------------------------
# First-run provisioning (thin bootstrapper)
# ---------------------------------------------------------------------------

PROVISION_MARKER = os.path.join(DATA_DIR, ".provisioned")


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


# Portable MinGit install (Windows fallback when winget is absent/blocked —
# clean installs often ship without a working winget). git.exe lands in
# _MINGIT_DIR\cmd, which _augmented_path() lists.
_MINGIT_DIR = os.path.join(DATA_DIR, "git")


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


#: Oldest macOS that can install the dependency stack. scipy and scikit-learn
#: — both pulled in by librosa, which panns-inference requires — have never
#: published an arm64 wheel tagged below macosx_12_0 for the Python we install,
#: so on Big Sur there is no wheel to find and no version to fall back to.
MIN_MACOS_MAJOR = 12
MIN_MACOS_NAME = "Monterey (12)"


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


_PROGRESS_SPINNER = {"-", "\\", "|", "/"}


# ---------------------------------------------------------------------------
# Shared state (thread-safe)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Process manager
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Crash recovery thread
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Auto-updater
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Desktop GUI (tkinter — optional; falls back to headless if unavailable)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Crash reporting (fully local — nothing is sent off the machine)
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# First-run setup UI
# ---------------------------------------------------------------------------

#: Backoff ceilings, in seconds. A transient failure is worth re-checking every
#: ten minutes; one that needs a human (a missing compiler, an unsatisfiable
#: requirement) is worth re-checking a few times a day, and no more.
_RETRY_CAP_TRANSIENT = 600
_RETRY_CAP_PERMANENT = 21600  # 6 hours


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


if __name__ == "__main__":
    migrate_config_layout()
    _init_sentry()
    main()
