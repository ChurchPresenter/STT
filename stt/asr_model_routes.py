"""The speech recognition model routes: search, download, choose and remove.

Moved out of speech_to_text.py unchanged. ``Host`` names what these routes use of the server.
Flask and the machine-learning libraries are imported only when used, so ``stt`` still imports
with the standard library alone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from stt import downloads as _downloads
from stt import model_files as _model_files
from stt import speech_engines
from stt import tts_backends
from stt.asr_catalog import WHISPER_MODEL_SIZES, get_faster_whisper_models_list
from stt.downloads import (
    active_downloads,
    active_downloads_lock,
    cancelled_downloads,
    finish_download,
    network_error_message,
    save_download_progress,
    select_repo_files,
    set_download_total,
    start_download_monitor,
    try_register_download,
)
from stt.paths import safe_model_path
from stt.repo_download import download_hf_repo_files


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    models_dir: str
    config: Callable[[], Dict[str, Any]]
    save_config: Callable[[Dict[str, Any]], Any]
    state_get: Callable[..., Any]
    check_ip_whitelist: Callable[[], bool]
    models_not_writable_response: Callable[[], Any]
    lazy_import_ml_libraries: Callable[[], Any]
    remove_tts_model: Callable[[], Any]
    piper_model_dir: Callable[[str], Optional[str]]
    supertonic_dir: Callable[[], str]
    is_piper_model_downloaded: Callable[[str], bool]
    is_supertonic_downloaded: Callable[[], bool]


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    MODELS_DIR = host.models_dir
    save_config = host.save_config
    _ts_get = host.state_get
    check_ip_whitelist = host.check_ip_whitelist
    _models_not_writable_response = host.models_not_writable_response
    _lazy_import_ml_libraries = host.lazy_import_ml_libraries

    @app.route("/api/models/download", methods=["POST"])
    def download_model() -> Any:
        """Download/cache a model (Hugging Face or Whisper)
        Example: POST /api/models/download {"model_type": "whisper", "model_name": "small"}"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        not_writable = _models_not_writable_response()
        if not_writable:
            return not_writable

        try:
            data = request.get_json()
            model_type = data.get("model_type")

            if model_type == "whisper":
                # Handle Whisper model download
                model_name = data.get("model_name")
                if not model_name:
                    return jsonify(
                        {
                            "success": False,
                            "error": "model_name required for Whisper models",
                        }
                    ), 400

                print(f"[DOWNLOAD] Downloading Whisper model: {model_name}")

                _lazy_import_ml_libraries()

                # Create custom download directory in ./models
                models_dir = MODELS_DIR
                os.makedirs(models_dir, exist_ok=True)

                whisper_dir = os.path.join(models_dir, f"whisper-{model_name}")
                os.makedirs(whisper_dir, exist_ok=True)

                # Set environment variable to use custom download directory
                os.environ["WHISPER_CACHE"] = whisper_dir


                model_key = f"whisper-{model_name}"
                if not try_register_download(model_key, total=WHISPER_MODEL_SIZES.get(model_name)):
                    return jsonify({"success": False, "error": "Download already in progress"}), 409

                try:
                    start_download_monitor(
                        model_key, os.path.join(whisper_dir, f"{model_name}.pt")
                    )

                    # Download the model file without loading it into GPU memory
                    # Using custom download function that computes SHA256 during download
                    # This avoids the blocking post-download verification that reads the whole file
                    from whisper import _MODELS
                    import hashlib

                    if model_name not in _MODELS:
                        raise ValueError(f"Unknown Whisper model: {model_name}. Available: {list(_MODELS.keys())}")

                    url = _MODELS[model_name]
                    expected_sha256 = url.split("/")[-2]
                    download_target = os.path.join(whisper_dir, os.path.basename(url))

                    # Check if already downloaded with correct checksum
                    if os.path.isfile(download_target):
                        print(f"[INFO] File exists, verifying checksum: {download_target}")
                        sha256_hash = hashlib.sha256()
                        with open(download_target, "rb") as f:
                            for chunk in iter(lambda: f.read(8192), b""):
                                sha256_hash.update(chunk)
                        if sha256_hash.hexdigest() == expected_sha256:
                            print("[OK] Existing file checksum matches")
                            model_path = download_target
                        else:
                            print("[WARN] Existing file checksum mismatch, re-downloading")
                            os.remove(download_target)
                            model_path = None
                    else:
                        model_path = None

                    if model_path is None:
                        # Staged, verified and resumable, like every other download.
                        # This used to stream straight to download_target, so a process
                        # killed mid-transfer left a truncated .pt under its real name.
                        # That file then reached whisper.load_model, which notices the
                        # bad checksum and quietly re-downloads it with
                        # urllib.request.urlopen(url) and *no timeout* — inside the
                        # transcription worker, on a connection that may stall rather
                        # than refuse. The same shape as the tokenizer.json hang: a
                        # loader reaching for the network with no deadline we can set.
                        # Staging means a killed download leaves a .part and the real
                        # name never holds bytes that failed their checksum.
                        print(f"[INFO] Downloading Whisper model to {download_target}")
                        outcome = _downloads.download_url_to_file(
                            url, download_target,
                            cancel_check=lambda: model_key in cancelled_downloads,
                            expected_sha256=expected_sha256,
                        )
                        if outcome == "cancelled":
                            print(f"[CANCELLED] Whisper download cancelled: {model_name}")
                            finish_download(model_key, cancelled=True)
                            return jsonify({"success": False, "message": "Download cancelled"})

                        model_path = download_target
                        print("[OK] Download complete, checksum verified")

                    message = f"Whisper {model_name} model downloaded to {model_path}"

                    print(f"[OK] {message}")

                    finish_download(model_key)
                except Exception as e:
                    print(f"[ERROR] Whisper model download failed: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    finish_download(model_key, error=e)
                    raise

                return jsonify(
                    {
                        "success": True,
                        "message": f"downloaded to {whisper_dir}",
                        "model_name": model_name,
                        "path": whisper_dir,
                    }
                )

            else:
                # Handle HuggingFace model download (original logic)
                model_id = data.get("model_id")
                local_dir = data.get("local_dir")

                if not model_id:
                    return jsonify({"success": False, "error": "model_id required"}), 400

                print(f"[DOWNLOAD] Downloading HuggingFace model: {model_id}")

                _lazy_import_ml_libraries()

                # If no local_dir specified, download to ./models directory
                if not local_dir:
                    models_dir = MODELS_DIR
                    os.makedirs(models_dir, exist_ok=True)

                    # Use model name as directory (replace / with --)
                    model_dir_name = model_id.replace("/", "--")
                    local_dir = os.path.join(models_dir, model_dir_name)


                if not try_register_download(model_id):
                    return jsonify({"success": False, "error": "Download already in progress"}), 409

                # A GGUF repo publishes a dozen quantisations of the same model, so the
                # caller names the one file it wants; without this the download pulls
                # 40+ GB to obtain the ~2-5 GB the operator picked.
                _include = data.get("include") or data.get("gguf_file") or None
                if isinstance(_include, str):
                    _include = [_include]

                # Byte progress needs a denominator and something to measure. Without
                # both, a single-file download reports nothing at all until it finishes:
                # the file-count progress inside download_hf_repo_files is written before
                # each file starts, so one file means one update, at 0%. A 7 GB GGUF then
                # sat at "starting download" for its whole ten minutes, which reads as a
                # hang — the file was arriving the entire time.
                #
                # The file itself is measured when exactly one was asked for, rather than
                # the directory: a repo folder that already holds another quantisation
                # would otherwise start the new download somewhere past 50%.
                _dl_total = None
                _dl_watch = local_dir
                try:
                    from huggingface_hub import HfApi as _HfApi
                    _sizes = {s.rfilename: (s.size or 0)
                              for s in (_HfApi().model_info(model_id, files_metadata=True).siblings or [])}
                    _wanted = select_repo_files(list(_sizes), _include)
                    _dl_total = sum(_sizes.get(f, 0) for f in _wanted) or None
                    if len(_wanted) == 1:
                        _dl_watch = os.path.join(local_dir, _wanted[0])
                except Exception as _e:
                    # Sizing is progress reporting, not the download. A gated repo or an
                    # offline metadata call must not stop the bytes from being fetched.
                    print(f"[DOWNLOAD] could not size {model_id} ({type(_e).__name__}: {_e}); "
                          f"progress will report bytes without a percentage")
                set_download_total(model_id, _dl_total)
                start_download_monitor(model_id, _dl_watch, total=_dl_total)

                try:
                    # Per-file download with resume + cancellation
                    # (huggingface_hub's snapshot_download hangs on large files)
                    outcome = download_hf_repo_files(model_id, local_dir, model_id,
                                                     include=_include)
                    if outcome == "cancelled":
                        print(f"[CANCELLED] Download cancelled for {model_id}")
                        finish_download(model_id, cancelled=True)
                        return jsonify({"success": False, "message": "Download cancelled"})

                    path = local_dir
                    message = f"Model {model_id} downloaded to: {path}"

                    print(f"[OK] {message}")

                    finish_download(model_id)
                except Exception as e:
                    finish_download(model_id, error=e)
                    raise

                return jsonify(
                    {
                        "success": True,
                        "message": message,
                        "model_id": model_id,
                        "path": path,
                    }
                )

        except Exception as e:
            # A dropped connection gets a sentence the operator can act on rather
            # than the transport library's own text ("_ssl.c:1016" names nothing).
            friendly = network_error_message(e)
            print(f"[{'WARNING' if friendly else 'ERROR'}] Error downloading model: {e}")
            return jsonify({"success": False, "error": friendly or str(e)}), 500

    @app.route("/api/models/download-status", methods=["GET"])
    def download_status() -> Any:
        """Get download status with real-time progress tracking"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            with active_downloads_lock:
                download_list = [
                    {
                        "model": name,
                        "downloaded": info.get("downloaded", 0),
                        "total": info.get("total"),
                        "percentage": info.get("percentage"),
                        "status": info.get("status", "downloading"),
                        "error": info.get("error"),
                        "completion_time": info.get("completion_time"),
                    }
                    for name, info in active_downloads.items()
                ]

            # Separate by status
            downloading = [d for d in download_list if d["status"] == "downloading"]
            completed = [d for d in download_list if d["status"] == "completed"]
            failed = [d for d in download_list if d["status"] == "failed"]

            return jsonify(
                {
                    "status": "active" if downloading else "idle",
                    "active_downloads": download_list,
                    "downloading": downloading,
                    "completed": completed,
                    "failed": failed,
                    "message": f"{len(downloading)} active, {len(completed)} completed, {len(failed)} failed"
                    if download_list
                    else "No active downloads",
                }
            )
        except Exception as e:
            print(f"[ERROR] Error getting download status: {e}")
            return jsonify({"status": "error", "error": str(e)}), 500

    @app.route("/api/models/cancel-download", methods=["POST"])
    def cancel_download() -> Any:
        """Cancel an active download and clean up"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        data = request.get_json()
        model_id = data.get("model_id") if data else None

        if not model_id:
            return jsonify({"success": False, "error": "model_id required"}), 400

        try:
            with active_downloads_lock:
                entry = active_downloads.get(model_id)
                was_downloading = entry is not None and entry.get("status") == "downloading"
                if was_downloading:
                    # Signal the download thread to stop
                    cancelled_downloads.add(model_id)
                if entry is not None:
                    del active_downloads[model_id]

            # Save outside the lock to avoid deadlock (save_download_progress acquires the same lock)
            save_download_progress()

            if not was_downloading:
                # Completed/failed entry (or already gone): this is a dismiss, not a
                # cancel — never delete files for a download that isn't in flight
                return jsonify({"success": True, "message": f"Dismissed {model_id}"})

            # What has already arrived is kept. This used to rmtree the whole model
            # directory, on the reasoning that a cancelled download should not leave
            # something looking downloaded — but transfers resume now, so those bytes
            # are hours of progress on a slow link, and the × on a stalled progress
            # card silently destroyed them. A partial directory reports as Incomplete
            # on its own (see model_files.faster_whisper_status), so nothing mistakes
            # it for a finished model, and Repair continues from here. Remove is the
            # button that deletes, and it is one click away.
            # model_id already includes prefix (e.g., "whisper-small.en" or "faster-whisper-base.en")
            # For HuggingFace models like "facebook/nllb-200-distilled-600M", slashes become double dashes
            dir_name = model_id.replace("/", "--")
            model_path = safe_model_path(MODELS_DIR, dir_name)
            if model_path is None:
                return jsonify({"success": False, "error": "Invalid model id"}), 400
            kept = ""
            if os.path.exists(model_path):
                kept_bytes = _model_files.bytes_on_disk(model_path)
                if kept_bytes:
                    kept = f" — {_model_files.describe_bytes(kept_bytes)} kept; press Repair to continue"
                    print(f"[INFO] Cancelled; keeping partial download: {model_path} "
                          f"({_model_files.describe_bytes(kept_bytes)})")

            # For whisper .pt files in cache, extract base name (e.g., "whisper-small.en" -> "small.en")
            if model_id.startswith("whisper-") and not model_id.startswith("whisper-faster"):
                whisper_cache = os.path.expanduser("~/.cache/whisper")
                base_name = model_id[8:]  # Remove "whisper-" prefix to get "small.en"
                pt_file = os.path.join(whisper_cache, f"{base_name}.pt")
                if os.path.exists(pt_file):
                    try:
                        os.remove(pt_file)
                        print(f"[INFO] Cleaned up partial download: {pt_file}")
                    except Exception as e:
                        print(f"[WARNING] Failed to clean up {pt_file}: {e}")

            return jsonify({"success": True, "message": f"Cancelled {model_id}{kept}"})
        except Exception as e:
            print(f"[ERROR] Error cancelling download: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/upload", methods=["POST"])
    def upload_model() -> Any:
        """Upload a local model to Hugging Face"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()
            token = data.get("token")
            model_path = data.get("model_path")
            repo_id = data.get("repo_id")
            commit_message = data.get("commit_message", "Upload model")
            private = data.get("private", False)

            if not all([token, model_path, repo_id]):
                return jsonify(
                    {"success": False, "error": "token, model_path, and repo_id required"}
                ), 400

            _lazy_import_ml_libraries()
            from huggingface_hub import HfApi
            from pathlib import Path

            model_path = Path(model_path)
            if not model_path.exists():
                return jsonify(
                    {"success": False, "error": f"Model path not found: {model_path}"}
                ), 404

            api = HfApi(token=token)

            # Create repository if it doesn't exist
            try:
                api.create_repo(
                    repo_id=repo_id,
                    token=token,
                    private=private,
                    repo_type="model",
                    exist_ok=True,
                )
                print(f"[OK] Repository ready: {repo_id}")
            except Exception as e:
                print(f"[WARNING] Repository creation: {e}")

            # Upload files
            if model_path.is_file():
                # Single file upload
                api.upload_file(
                    path_or_fileobj=str(model_path),
                    path_in_repo=model_path.name,
                    repo_id=repo_id,
                    token=token,
                    commit_message=commit_message,
                )
            else:
                # Directory upload
                api.upload_folder(
                    folder_path=str(model_path),
                    repo_id=repo_id,
                    token=token,
                    commit_message=commit_message,
                )

            print(f"[OK] Model uploaded successfully to: https://huggingface.co/{repo_id}")

            return jsonify(
                {
                    "success": True,
                    "message": f"Model uploaded successfully to: https://huggingface.co/{repo_id}",
                    "repo_id": repo_id,
                    "url": f"https://huggingface.co/{repo_id}",
                }
            )

        except Exception as e:
            print(f"[ERROR] Error uploading model: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    # Model Manager Endpoints
    @app.route("/api/models/manager", methods=["GET"])
    def get_model_manager() -> Any:
        """Get centralized model configuration for both live and file transcription"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:

            # Get live transcription model config
            live_model_config = host.config().get("model", {})
            engine = speech_engines.selected(host.config())

            # Get file transcription model config
            ft_config = host.config().get("file_transcription", {})
            ft_model_config = ft_config.get("model", {})

            # If file transcription doesn't have model config, use live config as fallback
            if not ft_model_config:
                ft_model_config = live_model_config.copy()

            return jsonify(
                {
                    "success": True,
                    # The streaming model in Whisper's place, or null (stt/engine_routes.py)
                    "live_engine": {"id": engine.id, "label": engine.label, "languages": list(engine.languages)}
                    if engine else None,
                    "live_model": {
                        "type": live_model_config.get("type", "whisper"),
                        "backend": live_model_config.get("backend", ""),
                        "whisper": {
                            "model": live_model_config.get("whisper", {}).get(
                                "model", "tiny"
                            ),
                        },
                        "huggingface": {
                            "model_id": live_model_config.get("huggingface", {}).get(
                                "model_id", "openai/whisper-base"
                            ),
                            "use_flash_attention": live_model_config.get(
                                "huggingface", {}
                            ).get("use_flash_attention", False),
                        },
                        "custom": {
                            "model_path": live_model_config.get("custom", {}).get(
                                "model_path", ""
                            ),
                            "model_type": live_model_config.get("custom", {}).get(
                                "model_type", "whisper"
                            ),
                        },
                    },
                    "file_transcription_model": {
                        "type": ft_model_config.get("type", "whisper"),
                        "backend": ft_model_config.get("backend", ""),
                        "whisper": {
                            "model": ft_model_config.get("whisper", {}).get(
                                "model", "base"
                            ),
                        },
                        "huggingface": {
                            "model_id": ft_model_config.get("huggingface", {}).get(
                                "model_id", "openai/whisper-base"
                            ),
                            "use_flash_attention": ft_model_config.get(
                                "huggingface", {}
                            ).get("use_flash_attention", False),
                        },
                        "custom": {
                            "model_path": ft_model_config.get("custom", {}).get(
                                "model_path", ""
                            ),
                            "model_type": ft_model_config.get("custom", {}).get(
                                "model_type", "whisper"
                            ),
                        },
                    },
                }
            )
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/manager", methods=["POST"])
    def update_model_manager() -> Any:
        """Update centralized model configuration"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()

            # Update live transcription model config
            if "live_model" in data:
                live_model = data["live_model"]
                # The streaming model is chosen on its own (stt/engine_routes.py); saving the
                # Whisper model, which is then its stand-in, must not switch it off.
                engine = (host.config().get("model") or {}).get("engine", "whisper")
                host.config()["model"] = {"engine": engine, "type": live_model.get("type", "whisper")}

                if live_model.get("type") == "whisper":
                    host.config()["model"]["whisper"] = {
                        "model": live_model.get("whisper", {}).get("model", "tiny"),
                    }
                    # Always save backend setting (faster-whisper vs standard whisper)
                    host.config()["model"]["backend"] = live_model.get("backend")
                elif live_model.get("type") == "huggingface":
                    host.config()["model"]["huggingface"] = {
                        "model_id": live_model.get("huggingface", {}).get(
                            "model_id", "openai/whisper-base"
                        ),
                        "use_flash_attention": live_model.get("huggingface", {}).get(
                            "use_flash_attention", False
                        ),
                    }
                elif live_model.get("type") == "custom":
                    host.config()["model"]["custom"] = {
                        "model_path": live_model.get("custom", {}).get("model_path", ""),
                        "model_type": live_model.get("custom", {}).get(
                            "model_type", "whisper"
                        ),
                    }

            # Update file transcription model config
            if "file_transcription_model" in data:
                ft_model = data["file_transcription_model"]

                if "file_transcription" not in host.config():
                    host.config()["file_transcription"] = {}

                host.config()["file_transcription"]["model"] = {
                    "type": ft_model.get("type", "whisper")
                }

                if ft_model.get("type") == "whisper":
                    host.config()["file_transcription"]["model"]["whisper"] = {
                        "model": ft_model.get("whisper", {}).get("model", "base"),
                    }
                    # Always save backend setting (faster-whisper vs standard whisper)
                    host.config()["file_transcription"]["model"]["backend"] = ft_model.get("backend")
                elif ft_model.get("type") == "huggingface":
                    host.config()["file_transcription"]["model"]["huggingface"] = {
                        "model_id": ft_model.get("huggingface", {}).get(
                            "model_id", "openai/whisper-base"
                        ),
                        "use_flash_attention": ft_model.get("huggingface", {}).get(
                            "use_flash_attention", False
                        ),
                    }
                elif ft_model.get("type") == "custom":
                    host.config()["file_transcription"]["model"]["custom"] = {
                        "model_path": ft_model.get("custom", {}).get("model_path", ""),
                        "model_type": ft_model.get("custom", {}).get(
                            "model_type", "whisper"
                        ),
                    }

            # Save configuration
            save_config(host.config())

            return jsonify(
                {"success": True, "message": "Model configurations updated successfully"}
            )

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/sync", methods=["POST"])
    def sync_model_configs() -> Any:
        """Sync model configuration between live and file transcription"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()
            direction = data.get("direction", "live_to_file")  # or 'file_to_live'


            if direction == "live_to_file":
                # Copy live model config to file transcription
                live_model_config = host.config().get("model", {}).copy()
                live_model_config.pop("engine", None)  # live only

                if "file_transcription" not in host.config():
                    host.config()["file_transcription"] = {}

                host.config()["file_transcription"]["model"] = live_model_config

                message = "Live model configuration copied to file transcription"

            elif direction == "file_to_live":
                # Copy file transcription model config to live
                ft_model_config = (
                    host.config().get("file_transcription", {}).get("model", {}).copy()
                )

                if ft_model_config:
                    engine = (host.config().get("model") or {}).get("engine", "whisper")
                    host.config()["model"] = {**ft_model_config, "engine": engine}
                    message = "File transcription model configuration copied to live"
                else:
                    return jsonify(
                        {
                            "success": False,
                            "error": "No file transcription model configuration found",
                        }
                    )

            # Save configuration
            save_config(host.config())

            return jsonify({"success": True, "message": message})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/remove-whisper", methods=["POST"])
    def remove_whisper_model() -> Any:
        """Remove a Whisper model from both old cache and new ./models directory"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()
            model_name = data.get("model_name")

            if not model_name:
                return jsonify({"success": False, "error": "Model name is required"}), 400

            files_removed = []
            dirs_removed = []

            # Check old Whisper cache directory
            whisper_cache_old = os.path.expanduser("~/.cache/whisper")
            if os.path.exists(whisper_cache_old):
                for filename in os.listdir(whisper_cache_old):
                    if filename.endswith(".pt"):
                        # Check if this file matches the model name
                        base_name = filename.replace(".pt", "").replace(".en", "")
                        if base_name == model_name:
                            file_path = os.path.join(whisper_cache_old, filename)
                            try:
                                os.remove(file_path)
                                files_removed.append(filename)
                                print(
                                    f"[OK] Removed Whisper model file from cache: {filename}"
                                )
                            except Exception as e:
                                print(f"[ERROR] Failed to remove {filename}: {e}")

            # Check new ./models/whisper-* directory
            whisper_model_dir = safe_model_path(MODELS_DIR, f"whisper-{model_name}")
            if whisper_model_dir is None:
                return jsonify({"success": False, "error": "Invalid model name"}), 400

            if os.path.exists(whisper_model_dir):
                try:
                    import shutil

                    shutil.rmtree(whisper_model_dir)
                    dirs_removed.append(f"whisper-{model_name}")
                    print(f"[OK] Removed Whisper model directory: {whisper_model_dir}")
                except Exception as e:
                    print(f"[ERROR] Failed to remove directory {whisper_model_dir}: {e}")

            if files_removed or dirs_removed:
                message_parts = []
                if files_removed:
                    message_parts.append(f"{len(files_removed)} file(s) from cache")
                if dirs_removed:
                    message_parts.append(f"{len(dirs_removed)} directory from models")

                return jsonify(
                    {
                        "success": True,
                        "message": f'Successfully removed Whisper model "{model_name}" ({", ".join(message_parts)})',
                        "files_removed": files_removed,
                        "dirs_removed": dirs_removed,
                    }
                )
            else:
                return jsonify(
                    {
                        "success": False,
                        "error": f'No files or directories found for model "{model_name}"',
                    }
                ), 404

        except Exception as e:
            print(f"[ERROR] Error removing Whisper model: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/faster-whisper/list", methods=["GET"])
    def list_faster_whisper_models() -> Any:
        """List available faster-whisper models with download status"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            models_dir = MODELS_DIR
            models_list = []

            # Use dynamic model list instead of hardcoded
            available_models = get_faster_whisper_models_list()

            for model_name, details in available_models.items():
                model_path = os.path.join(models_dir, f"faster-whisper-{model_name}")
                # Three states, not two. A directory that exists but is missing a
                # required file used to be hidden here — while the loader still
                # picked it up and hung on it, and the UI disabled Remove because it
                # keyed off this same flag. So the operator saw a model they could
                # not select, could not delete, and could not stop the worker from
                # loading.
                status = _model_files.faster_whisper_status(model_path)
                downloaded = status.complete

                models_list.append({
                    "name": model_name,
                    "repo": details["repo"],
                    "size": details["size"],
                    "params": details["params"],
                    "lang": details["lang"],
                    "downloaded": downloaded,
                    "state": status.state,
                    "missing": status.missing,
                    "missing_text": _model_files.describe_missing(status.missing),
                    # What Remove would discard. With resume working, an incomplete
                    # directory is accumulated progress, not junk — the operator
                    # needs to see which it is before choosing Repair or Remove.
                    "bytes_on_disk": (_model_files.bytes_on_disk(model_path)
                                      if status.state != "absent" else 0),
                    "on_disk_text": (_model_files.describe_bytes(
                        _model_files.bytes_on_disk(model_path))
                        if status.state != "absent" else ""),
                    "path": model_path if status.state != "absent" else None,
                })

            # Reverse order to match Whisper models (smallest first)
            models_list.reverse()

            return jsonify({
                "success": True,
                "models": models_list,
                "count": len(models_list),
            })

        except Exception as e:
            print(f"[ERROR] Error listing faster-whisper models: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/faster-whisper/download", methods=["POST"])
    def download_faster_whisper_model() -> Any:
        """Download a faster-whisper model from HuggingFace"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        not_writable = _models_not_writable_response()
        if not_writable:
            return not_writable

        try:
            data = request.get_json()
            model_name = data.get("model_name")

            if not model_name:
                return jsonify({"success": False, "error": "model_name required"}), 400

            # Use dynamic model list instead of hardcoded
            available_models = get_faster_whisper_models_list()

            if model_name not in available_models:
                return jsonify({"success": False, "error": f"Unknown model: {model_name}. Try refreshing the model list."}), 400

            model_info = available_models[model_name]
            repo_id = model_info["repo"]

            print(f"[DOWNLOAD] Downloading faster-whisper model: {model_name} from {repo_id}")

            models_dir = MODELS_DIR
            os.makedirs(models_dir, exist_ok=True)
            local_dir = os.path.join(models_dir, f"faster-whisper-{model_name}")

            # Best-effort total size so the UI can show a real percentage
            total_size = None
            try:
                from huggingface_hub import HfApi
                repo_info = HfApi().model_info(repo_id, files_metadata=True)
                total_size = sum(f.size or 0 for f in repo_info.siblings or []) or None
            except Exception as e:
                print(f"[WARNING] Could not get size of {repo_id}: {e}")

            download_key = f"faster-whisper-{model_name}"
            if not try_register_download(download_key, total=total_size):
                return jsonify({"success": False, "error": "Download already in progress"}), 409

            try:
                start_download_monitor(download_key, local_dir, total=total_size)

                # Per-file download with resume + cancellation (snapshot_download
                # can't be interrupted once started)
                outcome = download_hf_repo_files(repo_id, local_dir, download_key)
                if outcome == "cancelled":
                    print(f"[CANCELLED] Download cancelled for {download_key}")
                    finish_download(download_key, cancelled=True)
                    return jsonify({"success": False, "message": "Download cancelled"})

                message = f"faster-whisper {model_name} downloaded to: {local_dir}"
                print(f"[OK] {message}")

                finish_download(download_key)

            except Exception as e:
                finish_download(download_key, error=e)
                raise

            return jsonify({
                "success": True,
                "message": message,
                "model_name": model_name,
                "path": local_dir,
            })

        except Exception as e:
            # A dropped connection gets a sentence the operator can act on rather
            # than the transport library's own text ("_ssl.c:1016" names nothing).
            friendly = network_error_message(e)
            print(f"[{'WARNING' if friendly else 'ERROR'}] Error downloading faster-whisper model: {e}")
            return jsonify({"success": False, "error": friendly or str(e)}), 500

    @app.route("/api/models/faster-whisper/remove", methods=["POST"])
    def remove_faster_whisper_model() -> Any:
        """Remove a downloaded faster-whisper model"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()
            model_name = data.get("model_name")

            if not model_name:
                return jsonify({"success": False, "error": "model_name required"}), 400

            model_path = safe_model_path(MODELS_DIR, f"faster-whisper-{model_name}")
            if model_path is None:
                return jsonify({"success": False, "error": "Invalid model name"}), 400

            if not os.path.exists(model_path):
                return jsonify({
                    "success": False,
                    "error": f"Model not found: faster-whisper-{model_name}",
                }), 404

            # Deleting a directory the worker holds open fails on Windows with an
            # opaque permissions error and a 500 — which is exactly the state someone
            # is in when they are removing a model *because* the worker hung loading
            # it. Say what to do instead of surfacing the errno.
            if _ts_get("status") not in (None, "", "stopped", "error"):
                return jsonify({
                    "success": False,
                    "error": ("Stop transcription before removing a model — the worker "
                              "may still have its files open."),
                }), 409

            import shutil
            shutil.rmtree(model_path)
            print(f"[OK] Removed faster-whisper model: {model_path}")

            return jsonify({
                "success": True,
                "message": f"Successfully removed faster-whisper-{model_name}",
                "model_name": model_name,
            })

        except Exception as e:
            print(f"[ERROR] Error removing faster-whisper model: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/remove", methods=["POST"])
    def remove_model() -> Any:
        """Remove a downloaded model"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            data = request.get_json()
            model_name = data.get("model_name")
            model_type = data.get("model_type")  # 'whisper', 'huggingface', 'local', 'piper', 'supertonic'

            if not model_name:
                return jsonify({"success": False, "error": "Model name is required"})

            if model_type in (tts_backends.PIPER, tts_backends.SUPERTONIC):
                # TTS models live under models/tts/, not MODELS_DIR, and may be
                # loaded — hand them to the TTS removal path, which unloads first.
                return host.remove_tts_model()

            if model_type == "whisper":
                # Can't remove built-in Whisper models
                return jsonify(
                    {"success": False, "error": "Cannot remove built-in Whisper models"}
                )

            elif model_type == "huggingface":
                # Remove HuggingFace model directory
                # Convert model ID (org/name) to directory name (org--name)
                model_dir_name = model_name.replace("/", "--")
                model_path = safe_model_path(MODELS_DIR, model_dir_name)
                if model_path is None:
                    return jsonify({"success": False, "error": "Invalid model name"}), 400

                if os.path.exists(model_path):
                    import shutil

                    shutil.rmtree(model_path)
                    return jsonify(
                        {"success": True, "message": f"Successfully removed {model_name}"}
                    )
                else:
                    return jsonify(
                        {"success": False, "error": f"Model {model_name} not found"}
                    )

            elif model_type == "local":
                # Remove local model directory
                model_path = safe_model_path(MODELS_DIR, model_name)
                if model_path is None:
                    return jsonify({"success": False, "error": "Invalid model name"}), 400

                if os.path.exists(model_path):
                    import shutil

                    shutil.rmtree(model_path)
                    return jsonify(
                        {"success": True, "message": f"Successfully removed {model_name}"}
                    )
                else:
                    return jsonify(
                        {"success": False, "error": f"Model {model_name} not found"}
                    )

            else:
                return jsonify({"success": False, "error": "Invalid model type"})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})
