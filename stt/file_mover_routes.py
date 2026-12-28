"""The network-share (file mover) routes of the File Manager."""
from __future__ import annotations

import os
from datetime import datetime
from sys import platform
from typing import Any

from stt import config_secrets as _config_secrets
from stt.file_manager_routes import Host
from stt.file_mover import execute_file_move
from stt.formatting import format_file_size


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    APP_DIR = host.app_dir
    save_config = host.save_config
    check_ip_whitelist = host.check_ip_whitelist
    set_file_mover_running = host.mover_running
    set_file_mover_result = host.mover_result
    get_file_mover_runtime = host.mover_runtime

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
