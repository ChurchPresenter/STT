"""Paths, permissions and bundled files in the data folder.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
from datetime import datetime

from stt import paths as _paths
from stt.model_disk import dir_is_writable

srv: Any = None


def safe_managed_path(path, base_dir=None):
    """Resolve a file-manager path and return its realpath only if it stays
    inside base_dir (defaults to APP_DIR). See stt/paths.py."""
    return _paths.safe_managed_path(path, base_dir if base_dir is not None else srv.APP_DIR)


def _seed_from_bundle(filename):
    """Return the live path of a config file (CONFIG_DIR/<filename>), seeding it
    from the bundled template (config/<stem>.default.json) on first run."""
    import shutil
    stem, ext = os.path.splitext(filename)
    dst = os.path.join(srv.CONFIG_DIR, filename)
    src = os.path.join(srv.BUNDLE_DIR, "config", f"{stem}.default{ext}")
    if not os.path.exists(dst) and os.path.exists(src):
        try:
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"[INIT] Could not seed {filename} from bundle: {e}")
    return dst


def _chmod_quiet(path, mode):
    """Best-effort chmod; ignore failures (not owner, fs without unix perms, etc.)."""
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def make_db_world_readable(db_path):
    """Make a DB file and its WAL/SHM/journal sidecars world-readable (a+r, 0644),
    so databases written by the service (often as root) can be read by all users
    and downstream consumers."""
    if not db_path:
        return
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = db_path + suffix
        if os.path.exists(p):
            _chmod_quiet(p, 0o644)


def make_dirs_world_readable(leaf_dir, base_dir=None):
    """Make leaf_dir world-readable and traversable (a+rx, 0755). When base_dir is
    given and contains leaf_dir, every directory from base_dir down to leaf_dir is
    updated too, so DB files written inside are reachable by all users."""
    if not leaf_dir:
        return
    leaf = os.path.abspath(leaf_dir)
    if not base_dir:
        _chmod_quiet(leaf, 0o755)
        return
    base = os.path.abspath(base_dir)
    _chmod_quiet(base, 0o755)
    if leaf == base:
        return
    if leaf.startswith(base + os.sep):
        cur = base
        for part in os.path.relpath(leaf, base).split(os.sep):
            cur = os.path.join(cur, part)
            _chmod_quiet(cur, 0o755)
    else:
        _chmod_quiet(leaf, 0o755)


def make_tree_world_readable(root):
    """Recursively make every directory (a+rx, 0755) and file (a+r, 0644) under
    root readable by all users. Best-effort; skips entries it cannot chmod. Used to
    sweep the whole DB/backup folder, including files created during stop cleanup."""
    if not root or not os.path.isdir(root):
        return
    _chmod_quiet(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        for d in dirnames:
            _chmod_quiet(os.path.join(dirpath, d), 0o755)
        for f in filenames:
            _chmod_quiet(os.path.join(dirpath, f), 0o644)


def set_file_mover_running(trigger):
    """Mark the file mover as actively running (so the UI shows a live indicator)."""
    with srv._file_mover_runtime_lock:
        srv.file_mover_runtime.update({
            "state": "running",
            "trigger": trigger,
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "message": "File move in progress...",
        })


def set_file_mover_result(trigger, result):
    """Record the outcome of a completed file mover run."""
    with srv._file_mover_runtime_lock:
        srv.file_mover_runtime.update({
            "state": "success" if result.get("success") else "error",
            "trigger": trigger,
            "finished_at": datetime.now().isoformat(),
            "moved": result.get("moved", 0),
            "failed": result.get("failed", 0),
            "message": result.get("message", ""),
        })


def get_file_mover_runtime():
    """Return a thread-safe copy of the current file mover runtime status."""
    with srv._file_mover_runtime_lock:
        return dict(srv.file_mover_runtime)


def _models_not_writable_response():
    """Return a JSON error response when MODELS_DIR can't be written, else None.

    Model downloads run in a background thread; without this up-front check the
    UI shows a brief "downloading" and then the thread dies with an opaque
    errno 13, so it looks like nothing happened. Checking here lets every
    download route fail fast with a clear, actionable message instead."""
    if dir_is_writable(srv.MODELS_DIR):
        return None
    return srv.jsonify({
        "success": False,
        "error": (f"Cannot write to the models folder ({srv.MODELS_DIR}). It is not "
                  f"writable by the user running the server — run the server as "
                  f"that folder's owner, or fix its ownership/permissions."),
    }), 503
