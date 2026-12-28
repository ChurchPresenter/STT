"""The watchdog's config, version files and single-instance locks.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import json
import os
import re
import shutil
import socket
import subprocess
import sys

wd: Any = None


def migrate_config_layout():
    """One-time layout migration: live config files used to sit in DATA_DIR root.
    speech_to_text.py performs the same move-if-absent migration; whichever
    process starts first wins, the other finds nothing left to move. Called
    from main() (not at import) so merely importing this module has no side
    effects — tests import it."""
    os.makedirs(wd.CONFIG_DIR, exist_ok=True)
    for name in ("config.json", "custom_dictionary.json", "word_highlighting.json",
                 "whisper_models.json", "faster_whisper_models.json"):
        old = os.path.join(wd.DATA_DIR, name)
        new = os.path.join(wd.CONFIG_DIR, name)
        if os.path.exists(old) and not os.path.exists(new):
            try:
                shutil.move(old, new)
                print(f"[MIGRATE] {name} -> config/{name}")
            except OSError as e:
                print(f"[MIGRATE] Could not move {name}: {e}")


def load_config():
    try:
        with open(wd.CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(cfg):
    tmp = wd.CONFIG_FILE + ".watchdog.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    os.replace(tmp, wd.CONFIG_FILE)


def read_version():
    # The release tag the checkout is pinned to is the truth; the VERSION file
    # in historic tags can lag behind the tag itself. Fall back to
    # SOURCE/VERSION, then the bundled VERSION inside the frozen bootstrapper
    # before source is cloned.
    git = wd._which("git")  # augmented path: finds MinGit/fresh installs too
    if git and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git")):
        try:
            r = subprocess.run(
                [git, "-C", wd.SOURCE_DIR, "describe", "--tags", "--exact-match", "HEAD"],
                capture_output=True, text=True, timeout=10,
                creationflags=wd._CREATE_NO_WINDOW,
            )
            tag = r.stdout.strip().lstrip("v") if r.returncode == 0 else ""
            if tag:
                return tag
        except (OSError, subprocess.SubprocessError):
            pass
    candidates = [wd.VERSION_FILE]
    if wd._FROZEN:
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
    git = wd._which("git")  # augmented path: finds MinGit/fresh installs too
    if git and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git")):
        try:
            r = subprocess.run(
                [git, "-C", wd.SOURCE_DIR, "describe", "--tags", "--always"],
                capture_output=True, text=True, timeout=10,
                creationflags=wd._CREATE_NO_WINDOW,
            )
            desc = r.stdout.strip().lstrip("v") if r.returncode == 0 else ""
            if desc:
                m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)-(\d+)-g([0-9a-f]+)", desc)
                if m:
                    return f"{m.group(1)}.{m.group(2)}.{int(m.group(3)) + int(m.group(4))}-{m.group(5)}"
                return desc
        except (OSError, subprocess.SubprocessError):
            pass
    return wd.read_version()


def read_bundle_version():
    """Version of the installed .app/.exe itself (frozen build), matching the
    macOS 'About STT' / Info.plist CFBundleShortVersionString. Distinct from
    read_version(), which tracks the auto-updated SOURCE checkout that git pull
    advances. In dev-from-repo the two coincide.
    """
    if wd._FROZEN:
        try:
            with open(os.path.join(sys._MEIPASS, "VERSION")) as f:  # type: ignore[attr-defined] # noqa: SLF001
                v = f.read().strip()
            if v:
                return v
        except (OSError, AttributeError):
            pass
    return wd.read_version()


def write_version(version):
    tmp = wd.VERSION_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write(version + "\n")
    os.replace(tmp, wd.VERSION_FILE)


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
        sock.bind(("127.0.0.1", wd._LOCK_PORT))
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
        sock.bind(("127.0.0.1", wd._GUI_LOCK_PORT))
    except OSError:
        return None
    return sock
