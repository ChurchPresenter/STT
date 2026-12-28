"""The File Manager and network-share (file mover) routes.

Moved out of speech_to_text.py unchanged. What they need from the server comes in through
``Host``. The settings and the session state are functions because the server replaces both
objects while it runs: a copy taken at start-up would go stale.

Flask is imported when the routes are registered, not when this module is, so ``stt`` still
imports with the standard library alone.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from sys import platform
from typing import Any, Callable, Dict, Iterator, List, Tuple

from stt import config_secrets as _config_secrets
from stt import session_cleanup as _session_cleanup
from stt import session_edit as _session_edit
from stt import wav_edit as _wav_edit
from stt.coercion import coerce_float, coerce_int
from stt.file_mover import execute_file_move
from stt.formatting import format_file_size
from stt.http_params import parse_json_body as _parse_json_body
from stt.session_meta import load_session_meta as _load_session_meta

def _dev_scan_sessions(root: str, thresholds: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Any]:
    """(sessions, summary) for a directory — every session with its verdict.

    Shared by the scan and the delete so both judge by the same rule; the delete
    re-runs this rather than trusting the verdict the page was showing, which may
    be minutes old and describe a session that has since started recording.
    """
    sessions, orphans = _session_cleanup.scan(root)
    now = time.time()
    out = []
    for s in sessions:
        verdict, why = _session_cleanup.classify_live(
            s, now=now,
            service_minutes=thresholds["service_minutes"],
            substantial_rows=thresholds["substantial_rows"])
        out.append({
            "db_path": s.db_path,
            "name": s.name,
            "started_at": s.started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "minutes": round(s.minutes, 1),
            "rows": s.rows,
            "bytes": s.total_bytes,
            "files": list(s.files),
            "file_count": len(s.files),
            "verdict": verdict,
            "why": why,
            "deletable": verdict not in _session_cleanup.UNDELETABLE,
            "recording": _session_cleanup.pick_recording(s.files),
        })
    return out, orphans


def _dev_thresholds(source: Any) -> Dict[str, Any]:
    """Operator-supplied classifier thresholds, clamped to sane bounds.

    Exposed because the shipped defaults were tuned against an archive where a
    test meant a microphone left open with 99 lines. A developer replaying real
    audio produces hundreds of lines in twelve minutes, which lands on the wrong
    side of the 300-row default — so the numbers have to be the operator's.
    """
    return {
        "service_minutes": coerce_float(source.get("service_minutes"), 90.0, lo=1.0, hi=600.0),
        "substantial_rows": coerce_int(source.get("substantial_rows"), 300, lo=0, hi=100000),
    }


# Output formats offered for on-the-fly conversion (fixed allowlist → no shell
# injection): fmt -> (ffmpeg -f value, file extension, mime type).
_CONVERT_FORMATS = {
    "mp3": ("mp3", "mp3", "audio/mpeg"),
    "wav": ("wav", "wav", "audio/wav"),
}

@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    app_dir: str
    config_file: str
    config: Callable[[], Dict[str, Any]]
    save_config: Callable[[Dict[str, Any]], Any]
    state: Callable[[], Any]
    state_get: Callable[..., Any]
    check_ip_whitelist: Callable[[], bool]
    control_params: Callable[..., Dict[str, Any]]
    safe_managed_path: Callable[..., Any]
    make_db_world_readable: Callable[[str], Any]
    sweep_db_sidecars: Callable[[], Any]
    mover_running: Callable[[str], Any]
    mover_result: Callable[[str, Any], Any]
    mover_runtime: Callable[[], Any]


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import Response, jsonify, render_template, request, send_from_directory, stream_with_context

    APP_DIR = host.app_dir
    CONFIG_FILE = host.config_file
    save_config = host.save_config
    _ts_get = host.state_get
    check_ip_whitelist = host.check_ip_whitelist
    _control_params = host.control_params
    safe_managed_path = host.safe_managed_path
    make_db_world_readable = host.make_db_world_readable
    sweep_db_sidecars = host.sweep_db_sidecars
    set_file_mover_running = host.mover_running
    set_file_mover_result = host.mover_result
    get_file_mover_runtime = host.mover_runtime
    _wav_peaks_cache = _wav_edit.PeaksCache()

    @app.route("/file-manager")
    def file_manager_page() -> Any:
        """Render file manager page"""
        if not check_ip_whitelist():
            return render_template("auth-required.html"), 403
        return render_template("file-manager.html")

    @app.route("/api/file-manager/browse", methods=["GET"])
    def browse_files() -> Any:
        """API endpoint to browse files and directories"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            # Get query parameters
            path = request.args.get("path", APP_DIR)
            show_hidden = request.args.get("show_hidden", "false").lower() == "true"

            # Confine browsing to APP_DIR (resolves symlinks so links inside the
            # tree can't be used to escape it).
            path = safe_managed_path(path)
            if path is None:
                return jsonify({"success": False, "error": "Access denied"}), 403

            # Security check: ensure path is not trying to escape
            if not os.path.exists(path):
                return jsonify({"success": False, "error": "Path does not exist"}), 404

            if not os.path.isdir(path):
                return jsonify({"success": False, "error": "Path is not a directory"}), 400

            # Get parent directory — never above the confinement root
            app_root = os.path.realpath(APP_DIR)
            parent_dir = os.path.dirname(path) if path != app_root else None

            # Get hidden items from host.config()
            hidden_items = host.config().get("file_manager", {}).get("hidden_items", [])
            working_dir = APP_DIR

            # Default-clean root view: at the app root only allowlisted items are
            # shown (backups by default) so end users don't wade through app
            # internals. "Show hidden items" reveals everything; deeper folders
            # browse normally; empty list disables the allowlist.
            root_visible = list(host.config().get("file_manager", {}).get("root_visible_items", ["_AUTOMATIC_BACKUP"]))
            _custom_db = (host.config().get("database", {}).get("path", "") or "").strip()
            if _custom_db:
                _db_abs = os.path.abspath(_custom_db if os.path.isabs(_custom_db) else os.path.join(APP_DIR, _custom_db))
                if _db_abs.startswith(os.path.abspath(APP_DIR) + os.sep):
                    # A custom backup location inside the app dir stays visible
                    root_visible.append(os.path.relpath(_db_abs, APP_DIR).split(os.sep)[0])
            limit_to_visible = (not show_hidden and root_visible
                                and os.path.abspath(path) == os.path.abspath(APP_DIR))

            # List directory contents
            items = []
            try:
                for item_name in os.listdir(path):
                    item_path = os.path.join(path, item_name)

                    # Skip dotfiles unless show_hidden is True
                    if not show_hidden and item_name.startswith("."):
                        continue

                    # Skip __pycache__ directories unless show_hidden is True
                    if not show_hidden and item_name == "__pycache__":
                        continue

                    # At the app root, show only allowlisted items unless show_hidden
                    if limit_to_visible and item_name not in root_visible:
                        continue

                    # Skip items in hidden list unless show_hidden is True
                    if not show_hidden:
                        try:
                            rel_path = os.path.relpath(item_path, working_dir)
                        except ValueError:
                            rel_path = item_path

                        if rel_path in hidden_items:
                            continue

                    try:
                        stat_info = os.stat(item_path)
                        is_dir = os.path.isdir(item_path)

                        # Format file size
                        size = stat_info.st_size
                        size_formatted = format_file_size(size) if not is_dir else "-"

                        # Format modification time
                        modified = datetime.fromtimestamp(stat_info.st_mtime).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        # Check if item is in hidden list
                        try:
                            rel_path = os.path.relpath(item_path, working_dir)
                        except ValueError:
                            rel_path = item_path
                        is_hidden = rel_path in hidden_items

                        items.append(
                            {
                                "name": item_name,
                                "path": item_path,
                                "type": "directory" if is_dir else "file",
                                "size": size if not is_dir else 0,
                                "size_formatted": size_formatted,
                                "modified": modified,
                                "extension": os.path.splitext(item_name)[1]
                                if not is_dir
                                else "",
                                "is_hidden": is_hidden,
                            }
                        )
                    except (PermissionError, OSError):
                        # Skip items we can't access
                        continue
            except PermissionError:
                return jsonify({"success": False, "error": "Permission denied"}), 403

            # Sort: directories first, then files, alphabetically
            items.sort(key=lambda x: (x["type"] != "directory", x["name"].lower()))

            return jsonify(
                {
                    "success": True,
                    "current_path": path,
                    "parent_path": parent_dir,
                    "items": items,
                    "show_hidden": show_hidden,
                }
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/delete", methods=["POST"])
    def delete_file() -> Any:
        """API endpoint to delete a file or directory"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            data = request.get_json()
            path = data.get("path")

            if not path:
                return jsonify({"success": False, "error": "Path is required"}), 400

            # Confine to APP_DIR (resolves symlinks)
            path = safe_managed_path(path)
            if path is None:
                return jsonify({"success": False, "error": "Access denied"}), 403

            # Security check: prevent deletion of critical files
            if path == os.path.realpath(APP_DIR) or path in [
                os.path.realpath(os.path.join(APP_DIR, "speech_to_text.py")),
                os.path.realpath(CONFIG_FILE),
            ]:
                return jsonify(
                    {
                        "success": False,
                        "error": "Cannot delete critical files or current directory",
                    }
                ), 403

            if not os.path.exists(path):
                return jsonify({"success": False, "error": "Path does not exist"}), 404

            # Delete file or directory
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)

            return jsonify({"success": True, "message": "Deleted successfully"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/rename", methods=["POST"])
    def rename_file() -> Any:
        """API endpoint to rename a file or directory"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            data = request.get_json()
            old_path = data.get("old_path")
            new_name = data.get("new_name")

            if not old_path or not new_name:
                return jsonify(
                    {"success": False, "error": "Old path and new name are required"}
                ), 400

            # Confine source to APP_DIR
            old_path = safe_managed_path(old_path)
            if old_path is None:
                return jsonify({"success": False, "error": "Access denied"}), 403

            if not os.path.exists(old_path):
                return jsonify({"success": False, "error": "Path does not exist"}), 404

            # Create new path — reject a new_name that contains path separators or
            # otherwise resolves outside the source's directory.
            parent_dir = os.path.dirname(old_path)
            new_path = safe_managed_path(os.path.join(parent_dir, new_name), base_dir=parent_dir)
            if new_path is None or os.path.dirname(new_path) != parent_dir:
                return jsonify({"success": False, "error": "Invalid new name"}), 400

            if os.path.exists(new_path):
                return jsonify(
                    {
                        "success": False,
                        "error": "A file or directory with that name already exists",
                    }
                ), 400

            # Rename
            os.rename(old_path, new_path)

            return jsonify(
                {"success": True, "message": "Renamed successfully", "new_path": new_path}
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/create-folder", methods=["POST"])
    def create_folder() -> Any:
        """API endpoint to create a new folder"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            data = request.get_json()
            parent_path = data.get("parent_path")
            folder_name = data.get("folder_name")

            if not parent_path or not folder_name:
                return jsonify(
                    {"success": False, "error": "Parent path and folder name are required"}
                ), 400

            # Confine parent to APP_DIR
            parent_path = safe_managed_path(parent_path)
            if parent_path is None:
                return jsonify({"success": False, "error": "Access denied"}), 403

            if not os.path.exists(parent_path):
                return jsonify(
                    {"success": False, "error": "Parent directory does not exist"}
                ), 404

            if not os.path.isdir(parent_path):
                return jsonify(
                    {"success": False, "error": "Parent path is not a directory"}
                ), 400

            # Create new folder path — folder_name must stay directly under parent
            new_folder_path = safe_managed_path(os.path.join(parent_path, folder_name), base_dir=parent_path)
            if new_folder_path is None or os.path.dirname(new_folder_path) != parent_path:
                return jsonify({"success": False, "error": "Invalid folder name"}), 400

            if os.path.exists(new_folder_path):
                return jsonify(
                    {
                        "success": False,
                        "error": "A file or directory with that name already exists",
                    }
                ), 400

            # Create folder
            os.makedirs(new_folder_path)

            return jsonify(
                {
                    "success": True,
                    "message": "Folder created successfully",
                    "path": new_folder_path,
                }
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/cleanup-sidecars", methods=["POST"])
    def file_manager_cleanup_sidecars() -> Any:
        """Retire -wal/-shm files left beside finished session databases.

        Runs automatically at startup; exposed here so an operator who notices them
        can clear them without waiting for a restart, and see what happened.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        result = sweep_db_sidecars()
        return jsonify({"success": True, **result})

    @app.route("/api/file-manager/dev-scan", methods=["GET"])
    def file_manager_dev_scan() -> Any:
        """Classify the sessions under a directory. Read-only — deletes nothing."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            root = safe_managed_path(request.args.get("path", APP_DIR))
            if root is None:
                return jsonify({"success": False, "error": "Access denied"}), 403
            if not os.path.isdir(root):
                return jsonify({"success": False, "error": "Path is not a directory"}), 400

            thresholds = _dev_thresholds(request.args)
            sessions, orphan_paths = _dev_scan_sessions(root, thresholds)

            # Orphans are reported as rows of their own, not just counted. They are
            # the leftovers of a session whose database is already gone, so nothing
            # groups them and a session sweep cannot reach them — which is exactly
            # how "related files" get left behind. A file still being written is a
            # recording whose database does not exist yet, and is held back.
            now = time.time()
            orphans = []
            for p in orphan_paths:
                idle_min = (now - _session_cleanup.last_written([p])) / 60.0
                live = idle_min < _session_cleanup.LIVE_MINUTES
                orphans.append({
                    "path": p,
                    "name": os.path.basename(p),
                    "bytes": os.path.getsize(p) if os.path.exists(p) else 0,
                    "verdict": "in progress" if live else "orphan",
                    "why": (f"written {idle_min:.0f} min ago" if live
                            else "no database within 30 minutes"),
                    "deletable": not live,
                })

            totals: Dict[str, Any] = {}
            for s in sessions:
                bucket = totals.setdefault(s["verdict"], {"count": 0, "bytes": 0})
                bucket["count"] += 1
                bucket["bytes"] += s["bytes"]
            sweepable = [s for s in sessions if s["deletable"]]
            loose = [o for o in orphans if o["deletable"]]

            return jsonify({
                "success": True,
                "path": root,
                "sessions": sessions,
                "orphans": orphans,
                "totals": totals,
                "orphan_count": len(orphans),
                # What the page reports as "N small files found" — the files a sweep
                # could actually remove, not the session count, because one session
                # is up to six files. Orphans count too: they are files on disk that
                # nothing else will ever clear.
                "small_file_count": sum(s["file_count"] for s in sweepable) + len(loose),
                "small_session_count": len(sweepable),
                "small_bytes": (sum(s["bytes"] for s in sweepable)
                                + sum(o["bytes"] for o in loose)),
                "thresholds": thresholds,
            })
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/dev-delete", methods=["POST"])
    def file_manager_dev_delete() -> Any:
        """Delete whole sessions the caller names, after re-judging every one.

        The request carries database paths, never verdicts: a page that has been
        open for a while may be describing a session that has since started
        recording, so the decision is made here against the state on disk.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            data = request.get_json() or {}
            wanted = data.get("db_paths") or []
            wanted_orphans = data.get("orphan_paths") or []
            if not isinstance(wanted, list) or not isinstance(wanted_orphans, list):
                return jsonify({"success": False, "error": "db_paths must be a list"}), 400
            if not wanted and not wanted_orphans:
                return jsonify({"success": False, "error": "nothing selected"}), 400

            root = safe_managed_path(data.get("path", APP_DIR))
            if root is None or not os.path.isdir(root):
                return jsonify({"success": False, "error": "Access denied"}), 403

            sessions, orphan_paths = _dev_scan_sessions(root, _dev_thresholds(data))

            # Every safety decision is made in stt.session_cleanup.plan_deletion, so
            # it is covered by tests rather than only by whatever this handler does.
            # Paths are confined first; one that escapes APP_DIR is passed through
            # unresolved so it matches no session and comes back as a refusal —
            # dropping it here instead would block it silently, and an operator who
            # asked for something impossible should be told.
            targets = [safe_managed_path(raw) or raw for raw in wanted]
            to_delete, refused = _session_cleanup.plan_deletion(
                sessions, targets, live_db=_ts_get("db_name") or "")

            # Orphans are planned separately: they have no session to belong to, and
            # the guard that protects them is age, not verdict.
            orphan_targets = [safe_managed_path(raw) or raw for raw in wanted_orphans]
            orphan_delete, orphan_refused = _session_cleanup.plan_orphan_deletion(
                orphan_paths, orphan_targets)
            to_delete += orphan_delete
            refused += orphan_refused

            deleted, freed, failed = 0, 0, []
            for f in to_delete:
                try:
                    size = os.path.getsize(f)
                    os.remove(f)
                    deleted += 1
                    freed += size
                except OSError as e:
                    # Report each failure and carry on: the NAS mount refuses writes
                    # per file, and pretending otherwise is worse.
                    failed.append({"path": os.path.basename(f), "error": str(e)})

            return jsonify({"success": True, "deleted": deleted, "bytes_freed": freed,
                            "refused": [{"path": r.name, "reason": r.reason} for r in refused],
                            "failed": failed})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/copy-to-root", methods=["POST"])
    def file_manager_copy_to_root() -> Any:
        """Copy one recording into the app root, beside the other test recordings.

        A copy, not a move: the archive keeps its own. Refuses to overwrite, so a
        second copy of the same session cannot quietly replace the first.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            source = safe_managed_path((request.get_json() or {}).get("path"))
            if source is None or not os.path.isfile(source):
                return jsonify({"success": False, "error": "Access denied"}), 403
            if not source.lower().endswith((".wav", ".ts")):
                return jsonify({"success": False, "error": "Only .wav and .ts recordings"}), 400

            dest = os.path.join(os.path.realpath(APP_DIR), os.path.basename(source))
            if os.path.exists(dest):
                return jsonify({"success": False,
                                "error": f"{os.path.basename(dest)} is already in the root"}), 409

            free = shutil.disk_usage(os.path.realpath(APP_DIR)).free
            size = os.path.getsize(source)
            if size > free:
                return jsonify({"success": False,
                                "error": f"Needs {size // 1048576} MB, {free // 1048576} MB free"}), 507

            shutil.copy2(source, dest)
            return jsonify({"success": True, "path": dest,
                            "name": os.path.basename(dest), "bytes": size})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/wav-analyze", methods=["POST"])
    def file_manager_wav_analyze() -> Any:
        """Length of a recording and where the speech in it starts and ends.

        Read-only. The length is worth reporting on its own: these captures are
        written as a stream and never patch their size fields, so the duration a
        player shows can be wildly short of what is actually in the file.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            path = safe_managed_path((request.get_json() or {}).get("path"))
            if path is None or not os.path.isfile(path):
                return jsonify({"success": False, "error": "Access denied"}), 403
            if not path.lower().endswith(".wav"):
                return jsonify({"success": False, "error": "Only .wav files"}), 400

            info = _wav_edit.read_info(path)
            # The gate is the operator's: a hall with air conditioning sits higher
            # than a quiet room, and the right value is the one that matches what
            # they can see on the waveform.
            threshold_db = coerce_float((request.get_json() or {}).get("threshold_db"),
                                        _wav_edit.DEFAULT_SILENCE_DB, lo=-90.0, hi=0.0)
            first, last = _wav_edit.find_speech_bounds(
                path, _wav_edit.db_to_amplitude(threshold_db), info=info)
            return jsonify({
                "threshold_db": threshold_db,
                "threshold_amplitude": round(_wav_edit.db_to_amplitude(threshold_db), 6),
                "success": True,
                "name": os.path.basename(path),
                "seconds": round(info.seconds, 2),
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "bytes": os.path.getsize(path),
                "header_is_stale": info.header_is_stale,
                "header_seconds": round(info.header_frames / info.sample_rate, 2)
                if info.sample_rate else 0,
                "speech_start": round(first, 2),
                "speech_end": round(last, 2),
            })
        except _wav_edit.WavError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/wav-peaks", methods=["POST"])
    def file_manager_wav_peaks() -> Any:
        """Loudness envelope of a range, for drawing the waveform. Read-only.

        Zooming asks for a narrower range rather than more detail over the whole
        file, so only the part being looked at is ever read.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            data = request.get_json() or {}
            path = safe_managed_path(data.get("path"))
            if path is None or not os.path.isfile(path):
                return jsonify({"success": False, "error": "Access denied"}), 403
            if not path.lower().endswith(".wav"):
                return jsonify({"success": False, "error": "Only .wav files"}), 400

            info = _wav_edit.read_info(path)
            buckets = coerce_int(data.get("buckets"), 900, lo=16, hi=4000)
            start = coerce_float(data.get("start"), 0.0, lo=0.0, hi=86400.0)
            end_raw = data.get("end")
            end = None if end_raw in (None, "") else coerce_float(end_raw, 0.0, lo=0.0, hi=86400.0)

            return jsonify({"success": True,
                            "peaks": _wav_peaks_cache.envelope(path, buckets, start, end, info=info),
                            "start": start,
                            "end": info.seconds if end is None else end,
                            "seconds": round(info.seconds, 2)})
        except _wav_edit.WavError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/wav-trim", methods=["POST"])
    def file_manager_wav_trim() -> Any:
        """Write a trimmed copy of a recording beside it. Never edits in place.

        The cut is a byte range out of the PCM, so the output is sample-identical to
        that stretch of the input — no decode, no re-encode, and no ffmpeg.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403
        try:
            data = request.get_json() or {}
            path = safe_managed_path(data.get("path"))
            if path is None or not os.path.isfile(path):
                return jsonify({"success": False, "error": "Access denied"}), 403
            if not path.lower().endswith(".wav"):
                return jsonify({"success": False, "error": "Only .wav files"}), 400

            start = coerce_float(data.get("start"), 0.0, lo=0.0, hi=86400.0)
            end_raw = data.get("end")
            end = None if end_raw in (None, "") else coerce_float(end_raw, 0.0, lo=0.0, hi=86400.0)

            dest = _wav_edit.trimmed_name(path)
            free = shutil.disk_usage(os.path.dirname(path)).free
            info = _wav_edit.read_info(path)
            _start_frame, count = _wav_edit.clamp_range(info, start, end)
            needed = count * info.frame_size + 44
            if needed > free:
                return jsonify({"success": False,
                                "error": f"Needs {needed // 1048576} MB, "
                                         f"{free // 1048576} MB free"}), 507

            out = _wav_edit.trim(path, dest, start, end)
            return jsonify({"success": True, "name": os.path.basename(dest), "path": dest,
                            "seconds": round(out.seconds, 2),
                            "bytes": os.path.getsize(dest),
                            "removed_seconds": round(info.seconds - out.seconds, 2)})
        except _wav_edit.WavError as e:
            return jsonify({"success": False, "error": str(e)}), 400
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/hidden-items", methods=["GET"])
    def get_hidden_items() -> Any:
        """API endpoint to get list of hidden files/folders"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            hidden_items = host.config().get("file_manager", {}).get("hidden_items", [])
            return jsonify({"success": True, "hidden_items": hidden_items})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/hide", methods=["POST"])
    def hide_item() -> Any:
        """API endpoint to hide a specific file or folder"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            data = _control_params(keep_blank=True)
            path = data.get("path")

            if not path:
                return jsonify({"success": False, "error": "Path is required"}), 400

            # Confine to the managed tree (rejects ../ and symlink escapes) — same
            # guard the sibling file-manager handlers use — then store relative to APP_DIR.
            resolved = safe_managed_path(path)
            if resolved is None:
                return jsonify({"success": False, "error": "Access denied"}), 403
            try:
                rel_path = os.path.relpath(resolved, APP_DIR)
            except ValueError:
                # On Windows, relpath fails if paths are on different drives
                rel_path = resolved

            # Get current hidden items
            if "file_manager" not in host.config():
                host.config()["file_manager"] = {}

            hidden_items = host.config()["file_manager"].get("hidden_items", [])

            # Add if not already hidden
            if rel_path not in hidden_items:
                hidden_items.append(rel_path)
                host.config()["file_manager"]["hidden_items"] = hidden_items
                save_config(host.config())

            return jsonify(
                {
                    "success": True,
                    "message": "Item hidden successfully",
                    "hidden_items": hidden_items,
                }
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/unhide", methods=["POST"])
    def unhide_item() -> Any:
        """API endpoint to unhide a specific file or folder"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            data = _control_params(keep_blank=True)
            path = data.get("path")

            if not path:
                return jsonify({"success": False, "error": "Path is required"}), 400

            # Confine to the managed tree, then store relative to APP_DIR.
            resolved = safe_managed_path(path)
            if resolved is None:
                return jsonify({"success": False, "error": "Access denied"}), 403
            try:
                rel_path = os.path.relpath(resolved, APP_DIR)
            except ValueError:
                rel_path = resolved

            # Get current hidden items
            if "file_manager" not in host.config():
                host.config()["file_manager"] = {}

            hidden_items = host.config()["file_manager"].get("hidden_items", [])

            # Remove if hidden
            if rel_path in hidden_items:
                hidden_items.remove(rel_path)
                host.config()["file_manager"]["hidden_items"] = hidden_items
                save_config(host.config())

            return jsonify(
                {
                    "success": True,
                    "message": "Item unhidden successfully",
                    "hidden_items": hidden_items,
                }
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/download", methods=["GET"])
    def download_file() -> Any:
        """API endpoint to download a file"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        try:
            path = request.args.get("path")

            if not path:
                return jsonify({"success": False, "error": "Path is required"}), 400

            # Security: confine to APP_DIR. safe_managed_path uses commonpath +
            # realpath, so a sibling dir sharing the prefix (e.g. STT_secrets) and
            # symlink escapes are both rejected — unlike a bare startswith check.
            abs_path = safe_managed_path(path)
            if abs_path is None:
                return jsonify({"success": False, "error": "Access denied"}), 403

            # Check if file exists
            if not os.path.exists(abs_path):
                return jsonify({"success": False, "error": "File not found"}), 404

            # Check if it's a file (not a directory)
            if not os.path.isfile(abs_path):
                return jsonify({"success": False, "error": "Not a file"}), 400

            # Send the file
            directory = os.path.dirname(abs_path)
            filename = os.path.basename(abs_path)
            return send_from_directory(directory, filename, as_attachment=True)

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-manager/convert-download", methods=["GET"])
    def convert_download() -> Any:
        """Transcode a media file (e.g. the MPEG-TS capture backup, which browsers
        can't play) to MP3/WAV and stream it as a download. ffmpeg runs on the
        confined input with a fixed-allowlist output format — no shell injection or
        traversal."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        path = request.args.get("path")
        if not path:
            return jsonify({"success": False, "error": "Path is required"}), 400

        fmt = (request.args.get("format") or "mp3").lower()
        if fmt not in _CONVERT_FORMATS:
            return jsonify({"success": False, "error": "Unsupported format"}), 400
        ff_fmt, ext, mimetype = _CONVERT_FORMATS[fmt]

        abs_path = safe_managed_path(path)  # commonpath + realpath confinement
        if abs_path is None:
            return jsonify({"success": False, "error": "Access denied"}), 403
        if not os.path.isfile(abs_path):
            return jsonify({"success": False, "error": "File not found"}), 404

        import shutil as _shutil
        import subprocess
        ffmpeg = _shutil.which("ffmpeg") or "ffmpeg"
        proc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", abs_path, "-vn", "-f", ff_fmt, "pipe:1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

        assert proc.stdout is not None
        pipe = proc.stdout

        def _gen() -> Iterator[bytes]:
            try:
                while True:
                    chunk = pipe.read(64 * 1024)
                    if not chunk:
                        break
                    yield chunk
            finally:
                # Stop ffmpeg on client disconnect / completion so it never lingers.
                try:
                    proc.kill()
                except Exception:
                    pass

        stem = os.path.splitext(os.path.basename(abs_path))[0]
        return Response(
            stream_with_context(_gen()),
            mimetype=mimetype,
            headers={"Content-Disposition": f'attachment; filename="{stem}.{ext}"'},
        )

    @app.route("/api/file-manager/preview-db", methods=["GET"])
    def preview_db() -> Any:
        """Preview a SQLite .db as a generic, schema-agnostic table dump: every
        column, every row (capped). Opens read-only so an actively-recording session
        DB is never locked or mutated. Deliberately unfiltered — denied/partial rows
        show too — and columns come from the live schema, so new migrations appear
        here with no code change."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        path = request.args.get("path")
        if not path:
            return jsonify({"success": False, "error": "Path is required"}), 400

        abs_path = safe_managed_path(path)  # commonpath + realpath confinement
        if abs_path is None:
            return jsonify({"success": False, "error": "Access denied"}), 403
        if not os.path.isfile(abs_path):
            return jsonify({"success": False, "error": "File not found"}), 404

        LIMIT_ROWS = 2000
        CELL_MAX = 300  # elide huge blobs (e.g. words_json) so the payload/table stay sane

        def _cell(v: Any) -> Any:
            if v is None:
                return ""
            s = v if isinstance(v, str) else str(v)
            return (s[:CELL_MAX] + "…") if len(s) > CELL_MAX else s

        try:
            with sqlite3.connect(f"file:{abs_path}?mode=ro", uri=True) as conn:
                cur = conn.cursor()
                # Pick the table generically: prefer the session table, else the first
                # user table — so this also handles renames / non-transcription DBs.
                names = [r[0] for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]
                if not names:
                    return jsonify({"success": False, "error": "No tables in this database"}), 400
                table = "transcriptions" if "transcriptions" in names else names[0]
                quoted = '"' + table.replace('"', '""') + '"'

                total = cur.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
                # Order by id when the table has one; otherwise leave natural order.
                has_id = any(c[1] == "id" for c in cur.execute(f"PRAGMA table_info({quoted})").fetchall())
                order = " ORDER BY id ASC" if has_id else ""
                cur.execute(f"SELECT * FROM {quoted}{order} LIMIT ?", (LIMIT_ROWS,))
                columns = [d[0] for d in cur.description]
                rows = [[_cell(v) for v in r] for r in cur.fetchall()]
        except sqlite3.Error:
            # Not a SQLite DB / unreadable / encrypted.
            return jsonify({"success": False, "error": "Could not read database"}), 400

        return jsonify({
            "success": True,
            "table": table,
            "columns": columns,
            "rows": rows,
            "total": total,
            "truncated": total > len(rows),
        })

    @app.route("/api/file-manager/db-rows", methods=["GET"])
    def db_rows_for_edit() -> Any:
        """The editable columns of a session database, at full length.

        Separate from preview-db, which elides every cell at 300 characters: an editor
        that loaded a truncated caption would write the ellipsis back into the row. Only
        the columns stt/session_edit.py will accept are returned, so the payload of a
        long service stays small and nothing offers to edit a words_json blob.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        path = request.args.get("path")
        if not path:
            return jsonify({"success": False, "error": "Path is required"}), 400
        abs_path = safe_managed_path(path)
        if abs_path is None:
            return jsonify({"success": False, "error": "Access denied"}), 403
        if not os.path.isfile(abs_path):
            return jsonify({"success": False, "error": "File not found"}), 404

        try:
            with sqlite3.connect(f"file:{abs_path}?mode=ro", uri=True) as conn:
                tables = {r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                if _session_edit.TABLE not in tables:
                    return jsonify({"success": False,
                                    "error": "This is not a session database."}), 400
                present = [c for c in conn.execute(
                    f'PRAGMA table_info("{_session_edit.TABLE}")')]
                columns = [c for c in _session_edit.EDITABLE if c in {p[1] for p in present}]
                selected = ", ".join(f'"{c}"' for c in ["id", *columns])
                rows = [dict(zip(["id", *columns], r)) for r in conn.execute(
                    f'SELECT {selected} FROM "{_session_edit.TABLE}" ORDER BY ts_ms, id')]
        except sqlite3.Error:
            return jsonify({"success": False, "error": "Could not read database"}), 400

        live = _session_edit.is_live_database(abs_path, host.state().get("db_name"))
        return jsonify({"success": True, "columns": columns, "rows": rows,
                        "total": len(rows), "live": live})

    @app.route("/api/file-manager/db-edit", methods=["POST"])
    def db_edit() -> Any:
        """Apply caption/translation/timing edits to a session database.

        The decisions live in stt/session_edit.py; this route is the three things that
        need the monolith: path confinement, whether the recorder holds this file, and
        the connection. ``backup`` is not defaulted — the caller has to say, because
        rewriting a recorded service is a decision somebody should have made on purpose.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        body = request.get_json(silent=True) or \
            _parse_json_body(request.get_data(as_text=True)) or {}
        path = body.get("path")
        if not path:
            return jsonify({"success": False, "error": "Path is required"}), 400
        abs_path = safe_managed_path(path)
        if abs_path is None:
            return jsonify({"success": False, "error": "Access denied"}), 403
        if not os.path.isfile(abs_path):
            return jsonify({"success": False, "error": "File not found"}), 404

        # Never the session being recorded. The live path has its own writer and its own
        # lock; a second connection editing rows underneath it is how a service loses
        # the minutes either side of the edit.
        if _session_edit.is_live_database(abs_path, host.state().get("db_name")):
            return jsonify({"success": False,
                            "error": ("This session is being recorded right now. "
                                      "Stop transcription, or use the Corrections page.")}), 409

        backup = str(body.get("backup", "")).strip().lower()
        if backup not in ("keep", "none"):
            return jsonify({"success": False,
                            "error": "Say whether to keep a copy first: backup=keep or none."}), 400

        try:
            edits = _session_edit.parse_edits(body.get("edits"))
        except _session_edit.EditError as err:
            return jsonify({"success": False, "error": str(err)}), 400

        backup_at = None
        try:
            if backup == "keep":
                backup_at = _session_edit.make_backup(abs_path)
        except OSError as err:
            return jsonify({"success": False,
                            "error": f"Could not write the backup: {err}"}), 500

        conn = sqlite3.connect(abs_path)
        try:
            with conn:  # commits on success, rolls the whole batch back on any exception
                counts = _session_edit.apply_edits(conn, edits)
        except _session_edit.EditError as err:
            return jsonify({"success": False, "error": str(err)}), 400
        except sqlite3.Error as err:
            return jsonify({"success": False, "error": f"Could not write: {err}"}), 500
        finally:
            conn.close()

        make_db_world_readable(abs_path)
        print(f"[DB-EDIT] {os.path.basename(abs_path)}: {counts}"
              + (f" (copy at {os.path.basename(backup_at)})" if backup_at else ""))
        return jsonify({"success": True, "counts": counts,
                        "backup": os.path.basename(backup_at) if backup_at else None})

    @app.route("/api/file-manager/session-meta", methods=["GET"])
    def session_meta_for_db() -> Any:
        """Which models and settings produced a session, from its session_meta table.

        Opens read-only, so this is safe against a session that is still recording.
        Sessions recorded before provenance existed simply have no such table — that
        is normal and returns an empty mapping, not an error, so the UI can render an
        empty state instead of a failure. A database that could not be READ is
        reported separately: collapsing the two would make a healthy session look
        like an unrecorded one and send the reader after the wrong problem."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access denied"}), 403

        path = request.args.get("path")
        if not path:
            return jsonify({"success": False, "error": "Path is required"}), 400

        abs_path = safe_managed_path(path)  # commonpath + realpath confinement
        if abs_path is None:
            return jsonify({"success": False, "error": "Access denied"}), 403
        if not os.path.isfile(abs_path):
            return jsonify({"success": False, "error": "File not found"}), 404

        meta, read_error = _load_session_meta(abs_path)
        return jsonify({
            "success": True,
            "meta": meta,
            "recorded": bool(meta),
            "read_error": read_error,
        })

    # File Mover Endpoints
    @app.route("/api/file-mover/status", methods=["GET"])
    def get_file_mover_status() -> Any:
        """Get file mover status and configuration"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            mover_config = host.config().get("file_manager", {}).get("file_mover", {})
            return jsonify({
                "success": True,
                "config": _config_secrets.masked(mover_config),
                "runtime": get_file_mover_runtime(),
            })
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-mover/configure", methods=["POST"])
    def configure_file_mover() -> Any:
        """Update file mover configuration"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()

            if "file_manager" not in host.config():
                host.config()["file_manager"] = {}
            if "file_mover" not in host.config()["file_manager"]:
                host.config()["file_manager"]["file_mover"] = {}

            # Update configuration
            mover_config = host.config()["file_manager"]["file_mover"]

            if "smb_password" in data:
                try:
                    data["smb_password"] = _config_secrets.share_password(
                        data["smb_password"], mover_config.get("smb_password"),
                        data.get("destination_path", mover_config.get("destination_path")),
                        mover_config.get("destination_path"))
                except ValueError as e:
                    return jsonify({"success": False, "error": str(e)}), 400

            if "enabled" in data:
                mover_config["enabled"] = bool(data["enabled"])
            if "move_on_transcription_stop" in data:
                mover_config["move_on_transcription_stop"] = bool(
                    data["move_on_transcription_stop"]
                )
            if "destination_path" in data:
                mover_config["destination_path"] = data["destination_path"]
            if "smb_username" in data:
                mover_config["smb_username"] = data["smb_username"]
            if "smb_password" in data:
                mover_config["smb_password"] = data["smb_password"]
            if "smb_domain" in data:
                mover_config["smb_domain"] = data["smb_domain"]
            if "source_patterns" in data:
                mover_config["source_patterns"] = data["source_patterns"]
            if "delete_source" in data:
                mover_config["delete_source"] = bool(data["delete_source"])
            if "preserve_structure" in data:
                mover_config["preserve_structure"] = bool(data["preserve_structure"])
            if "retry_on_failure" in data:
                mover_config["retry_on_failure"] = bool(data["retry_on_failure"])

            save_config(host.config())

            return jsonify({"success": True, "message": "Configuration updated"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-mover/test", methods=["POST"])
    def test_file_mover_connection() -> Any:
        """Test connection to destination"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            from stt.file_mover import test_destination_accessible

            data = request.get_json()
            dest_path = data.get("destination_path", "")
            username = data.get("smb_username", "")
            _saved = host.config().get("file_manager", {}).get("file_mover", {})
            try:
                password = _config_secrets.share_password(
                    data.get("smb_password", ""), _saved.get("smb_password"), dest_path, _saved.get("destination_path"))
            except ValueError as e:
                return jsonify({"success": False, "error": str(e)}), 400
            domain = data.get("smb_domain", "")

            if not dest_path:
                return jsonify(
                    {"success": False, "error": "No destination path provided"}
                ), 400

            accessible = test_destination_accessible(dest_path, username, password, domain)

            if accessible:
                return jsonify({"success": True, "message": "Destination is accessible"})
            else:
                return jsonify({"success": False, "error": "Destination is not accessible"})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-mover/trigger", methods=["POST"])
    def trigger_file_mover_endpoint() -> Any:
        """API endpoint to manually trigger file mover check"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            # Use the core file move function for consistency
            set_file_mover_running("manual")
            result = execute_file_move(host.config, APP_DIR)
            set_file_mover_result("manual", result)

            if not result['success']:
                return jsonify({
                    "success": False,
                    "error": result.get('message', 'Unknown error'),
                    "errors": result.get('errors', [])
                }), 400

            return jsonify({
                "success": True,
                "moved": result['moved'],
                "failed": result['failed'],
                "errors": result.get('errors', []),
                "message": result['message'],
                "delete_source": result.get('delete_source', True)
            })

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/file-mover/browse-remote", methods=["POST"])
    def browse_remote_destination() -> Any:
        """Browse files in the remote SMB destination"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            from stt.file_mover import test_destination_accessible

            data = request.get_json()
            dest_path = data.get("destination_path", "").strip()
            username = data.get("smb_username", "").strip()
            _saved = host.config().get("file_manager", {}).get("file_mover", {})
            try:
                password = _config_secrets.share_password(
                    data.get("smb_password", ""), _saved.get("smb_password"), dest_path, _saved.get("destination_path"))
            except ValueError as e:
                return jsonify({"success": False, "error": str(e)}), 400
            domain = data.get("smb_domain", "").strip()
            subpath = data.get("subpath", "").strip()

            if not dest_path:
                return jsonify(
                    {"success": False, "error": "No destination path specified"}
                ), 400

            # Build full path with subpath
            if subpath:
                full_path = os.path.join(dest_path, subpath)
            else:
                full_path = dest_path

            # Test/mount the destination
            if not test_destination_accessible(dest_path, username, password, domain):
                return jsonify(
                    {"success": False, "error": "Cannot access remote destination"}
                ), 400

            # On Linux, we need to use the mount point
            if platform == "linux":
                from stt.file_mover import is_smb_path

                if is_smb_path(dest_path):
                    # Extract server and share to build mount point path
                    unc_path = dest_path.replace("\\", "/")
                    if not unc_path.startswith("//"):
                        unc_path = "//" + unc_path
                    parts = unc_path.replace("//", "").split("/")
                    if len(parts) >= 2:
                        server = parts[0]
                        share = parts[1]
                        if "darwin" in platform:
                            mount_point = f"/Volumes/{share}"
                        else:
                            mount_point = f"/mnt/{server}_{share}"

                        # Replace dest_path with mount point
                        remaining_path = "/".join(parts[2:]) if len(parts) > 2 else ""
                        if subpath:
                            full_path = os.path.join(mount_point, remaining_path, subpath)
                        elif remaining_path:
                            full_path = os.path.join(mount_point, remaining_path)
                        else:
                            full_path = mount_point

            # List files in the remote path
            items = []
            try:
                for item_name in os.listdir(full_path):
                    item_path = os.path.join(full_path, item_name)

                    try:
                        stat_info = os.stat(item_path)
                        is_dir = os.path.isdir(item_path)

                        size = stat_info.st_size
                        size_formatted = format_file_size(size) if not is_dir else "-"
                        modified = datetime.fromtimestamp(stat_info.st_mtime).strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        items.append(
                            {
                                "name": item_name,
                                "path": os.path.join(subpath, item_name)
                                if subpath
                                else item_name,
                                "type": "directory" if is_dir else "file",
                                "size": size if not is_dir else 0,
                                "size_formatted": size_formatted,
                                "modified": modified,
                                "extension": os.path.splitext(item_name)[1]
                                if not is_dir
                                else "",
                            }
                        )
                    except (PermissionError, OSError):
                        continue
            except PermissionError:
                return jsonify({"success": False, "error": "Permission denied"}), 403

            # Sort: directories first, then files
            items.sort(key=lambda x: (x["type"] != "directory", x["name"].lower()))

            # Calculate parent path
            parent_path = os.path.dirname(subpath) if subpath else ""

            return jsonify(
                {
                    "success": True,
                    "current_path": subpath,
                    "parent_path": parent_path,
                    "items": items,
                }
            )

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
