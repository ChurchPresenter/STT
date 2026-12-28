"""The speech recognition model routes: search, download, choose and remove.

Moved out of speech_to_text.py unchanged. ``Host`` names what these routes use of the server.
Flask and the machine-learning libraries are imported only when used, so ``stt`` still imports
with the standard library alone.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from stt import asr_catalog as _asr_catalog
from stt import downloads as _downloads
from stt import model_catalog as _model_catalog
from stt import model_disk as _model_disk
from stt import model_files as _model_files
from stt import tts_backends
from stt.asr_catalog import FASTER_WHISPER_MODELS, WHISPER_MODEL_SIZES, get_faster_whisper_models_list, get_whisper_models_list, save_faster_whisper_models_to_file, save_whisper_models_to_file
from stt.downloads import active_downloads, active_downloads_lock, cancelled_downloads, finish_download, network_error_message, save_download_progress, select_repo_files, set_download_total, start_download_monitor, try_register_download
from stt.model_disk import _CT2_MARKER
from stt.paths import safe_model_path
from stt.repo_download import download_hf_repo_files
from stt.tts_catalog import PIPER_MODELS_CATALOG as _PIPER_MODELS_CATALOG
from stt.voice_model_routes import _SUPERTONIC_CATALOG_ENTRY, SUPERTONIC_MODEL_ID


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
    _get_piper_model_dir = host.piper_model_dir
    _get_supertonic_dir = host.supertonic_dir
    _is_piper_model_downloaded = host.is_piper_model_downloaded
    _is_supertonic_downloaded = host.is_supertonic_downloaded

    @app.route("/api/models/search", methods=["GET"])
    def search_models() -> Any:
        """Search for ASR models on Hugging Face"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            query = request.args.get("query", "whisper")
            limit = int(request.args.get("limit", 20))

            # Search Hugging Face for ASR models
            from huggingface_hub import HfApi, model_info
            api = HfApi()
            models = api.list_models(
                filter="automatic-speech-recognition",
                search=query,
                sort="downloads",
                direction=-1,
                limit=limit,
            )

            model_list = []
            for model in models:
                try:
                    info = model_info(model.modelId)

                    # Calculate approximate model size from safetensors files
                    size_bytes = 0
                    size_str = "Unknown"
                    try:
                        if hasattr(info, "siblings") and info.siblings:
                            for sibling in info.siblings:
                                if hasattr(sibling, "rfilename") and hasattr(
                                    sibling, "size"
                                ):
                                    # Sum up sizes of model files
                                    if any(
                                        ext in sibling.rfilename
                                        for ext in [".safetensors", ".bin", ".pt", ".onnx"]
                                    ):
                                        size_bytes += sibling.size or 0

                            # Convert to readable format
                            if size_bytes > 0:
                                size_mb = size_bytes / (1024 * 1024)
                                if size_mb > 1024:
                                    size_str = f"{size_mb / 1024:.2f} GB"
                                else:
                                    size_str = f"{size_mb:.0f} MB"
                    except OSError:
                        pass

                    model_list.append(
                        {
                            "id": model.modelId,
                            "downloads": model.downloads
                            if hasattr(model, "downloads")
                            else 0,
                            "likes": model.likes if hasattr(model, "likes") else 0,
                            "tags": model.tags if hasattr(model, "tags") else [],
                            "library": info.library_name
                            if hasattr(info, "library_name")
                            else "unknown",
                            "size": size_str,
                            "size_bytes": size_bytes,
                        }
                    )
                except (KeyError, ValueError, OSError, AttributeError):
                    model_list.append(
                        {
                            "id": model.modelId,
                            "downloads": model.downloads
                            if hasattr(model, "downloads")
                            else 0,
                            "likes": model.likes if hasattr(model, "likes") else 0,
                            "tags": model.tags if hasattr(model, "tags") else [],
                            "library": "unknown",
                            "size": "Unknown",
                            "size_bytes": 0,
                        }
                    )

            return jsonify(
                {"success": True, "models": model_list, "count": len(model_list)}
            )

        except Exception as e:
            return jsonify({"success": False, "error": str(e), "models": []}), 500

    @app.route("/api/models/popular", methods=["GET"])
    def get_popular_models() -> Any:
        """Get a curated list of popular ASR models"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        popular_models = {
            "Whisper (OpenAI)": [
                {
                    "id": "openai/whisper-tiny",
                    "description": "Fastest, smallest Whisper model (39M params)",
                    "size": "39M",
                },
                {
                    "id": "openai/whisper-base",
                    "description": "Base Whisper model (74M params)",
                    "size": "74M",
                },
                {
                    "id": "openai/whisper-small",
                    "description": "Small Whisper model (244M params)",
                    "size": "244M",
                },
                {
                    "id": "openai/whisper-medium",
                    "description": "Medium Whisper model (769M params)",
                    "size": "769M",
                },
                {
                    "id": "openai/whisper-large-v3",
                    "description": "Latest large Whisper model (1.5B params)",
                    "size": "1.5B",
                },
            ],
            "Distil-Whisper (Faster Whisper)": [
                {
                    "id": "distil-whisper/distil-small.en",
                    "description": "6x faster than Whisper, English only (166M params)",
                    "size": "166M",
                },
                {
                    "id": "distil-whisper/distil-medium.en",
                    "description": "6x faster than Whisper, English only (394M params)",
                    "size": "394M",
                },
                {
                    "id": "distil-whisper/distil-large-v2",
                    "description": "6x faster than large-v2, multilingual (756M params)",
                    "size": "756M",
                },
                {
                    "id": "distil-whisper/distil-large-v3",
                    "description": "Latest distilled large model, 6x faster (756M params)",
                    "size": "756M",
                },
            ],
            "Wav2Vec2 (Meta)": [
                {
                    "id": "facebook/wav2vec2-base-960h",
                    "description": "Base Wav2Vec2 trained on LibriSpeech (95M params)",
                    "size": "95M",
                },
                {
                    "id": "facebook/wav2vec2-large-960h",
                    "description": "Large Wav2Vec2 trained on LibriSpeech (317M params)",
                    "size": "317M",
                },
                {
                    "id": "facebook/wav2vec2-large-960h-lv60-self",
                    "description": "Large Wav2Vec2 with self-training (317M params)",
                    "size": "317M",
                },
            ],
            "Other Popular Models": [
                {
                    "id": "facebook/s2t-small-librispeech-asr",
                    "description": "Speech2Text small model",
                    "size": "77M",
                },
                {
                    "id": "nvidia/stt_en_conformer_ctc_large",
                    "description": "NVIDIA Conformer-CTC model",
                    "size": "120M",
                },
            ],
        }

        return jsonify({"success": True, "models": popular_models})

    @app.route("/api/models/info", methods=["GET"])
    def get_model_info() -> Any:
        """Get detailed information about a specific model"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            model_id = request.args.get("model_id")
            if not model_id:
                return jsonify({"success": False, "error": "model_id required"}), 400

            from huggingface_hub import model_info
            info = model_info(model_id)

            # Calculate model size from file siblings
            size_bytes = 0
            size_str = "Unknown"
            try:
                if hasattr(info, "siblings") and info.siblings:
                    for sibling in info.siblings:
                        if hasattr(sibling, "rfilename") and hasattr(sibling, "size"):
                            # Sum up sizes of model files
                            if any(
                                ext in sibling.rfilename
                                for ext in [".safetensors", ".bin", ".pt", ".onnx"]
                            ):
                                size_bytes += sibling.size or 0

                    # Convert to readable format
                    if size_bytes > 0:
                        size_mb = size_bytes / (1024 * 1024)
                        if size_mb > 1024:
                            size_str = f"{size_mb / 1024:.2f} GB"
                        else:
                            size_str = f"{size_mb:.0f} MB"
            except OSError:
                pass

            model_details: Dict[str, Any] = {
                "id": model_id,
                "author": info.author if hasattr(info, "author") else "unknown",
                "downloads": info.downloads if hasattr(info, "downloads") else 0,
                "likes": info.likes if hasattr(info, "likes") else 0,
                "tags": info.tags if hasattr(info, "tags") else [],
                "pipeline_tag": info.pipeline_tag
                if hasattr(info, "pipeline_tag")
                else "unknown",
                "library": info.library_name
                if hasattr(info, "library_name")
                else "unknown",
                "languages": [],
                "size": size_str,
                "size_bytes": size_bytes,
            }

            # Extract language tags
            if hasattr(info, "tags"):
                for tag in info.tags or []:
                    if tag.startswith("language:"):
                        model_details["languages"].append(tag.replace("language:", ""))

            return jsonify({"success": True, "model": model_details})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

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

    @app.route("/api/models/local", methods=["GET"])
    def get_local_models() -> Any:
        """Get list of local models in directory"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            directory = request.args.get("directory", "./models")
            models_path = Path(directory)

            if not models_path.exists():
                return jsonify(
                    {
                        "success": True,
                        "models": [],
                        "message": f"Directory not found: {directory}",
                    }
                )

            models = []
            for item in models_path.iterdir():
                if item.is_dir():
                    # Check for model files
                    model_files = (
                        list(item.glob("*.bin"))
                        + list(item.glob("*.safetensors"))
                        + list(item.glob("*.pt"))
                    )
                    if model_files:
                        size_mb = sum(f.stat().st_size for f in model_files) / (1024 * 1024)
                        models.append(
                            {
                                "name": item.name,
                                "path": str(item),
                                "files": [f.name for f in model_files],
                                "size_mb": size_mb,
                            }
                        )

            return jsonify({"success": True, "models": models, "count": len(models)})

        except Exception as e:
            return jsonify({"success": False, "error": str(e), "models": []}), 500

    @app.route("/api/models/cached", methods=["GET"])
    def get_cached_models() -> Any:
        """Get list of cached/downloaded models"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            import os

            # Get Hugging Face cache directory
            cache_dir = os.getenv(
                "HF_HOME",
                os.getenv("TRANSFORMERS_CACHE", os.path.expanduser("~/.cache/huggingface")),
            )
            models_dir = os.path.join(cache_dir, "hub")

            cached_models = []

            if os.path.exists(models_dir):
                # List all model directories
                for item in os.listdir(models_dir):
                    if item.startswith("models--"):
                        # Extract model name from directory
                        model_name = item.replace("models--", "").replace("--", "/")
                        model_path = os.path.join(models_dir, item)

                        # Get directory size
                        total_size = 0
                        for dirpath, _dirnames, filenames in os.walk(model_path):
                            for f in filenames:
                                fp = os.path.join(dirpath, f)
                                if os.path.exists(fp):
                                    total_size += os.path.getsize(fp)

                        # Convert to readable format
                        size_mb = total_size / (1024 * 1024)
                        if size_mb > 1024:
                            size_str = f"{size_mb / 1024:.2f} GB"
                        else:
                            size_str = f"{size_mb:.2f} MB"

                        cached_models.append(
                            {
                                "id": model_name,
                                "size": size_str,
                                "size_bytes": total_size,
                                "path": model_path,
                            }
                        )

            # Also check for Whisper models
            whisper_cache = os.path.expanduser("~/.cache/whisper")
            if os.path.exists(whisper_cache):
                for item in os.listdir(whisper_cache):
                    if item.endswith(".pt"):
                        model_path = os.path.join(whisper_cache, item)
                        size_bytes = os.path.getsize(model_path)
                        size_mb = size_bytes / (1024 * 1024)
                        if size_mb > 1024:
                            size_str = f"{size_mb / 1024:.2f} GB"
                        else:
                            size_str = f"{size_mb:.2f} MB"

                        cached_models.append(
                            {
                                "id": f"whisper/{item.replace('.pt', '')}",
                                "size": size_str,
                                "size_bytes": size_bytes,
                                "path": model_path,
                            }
                        )

            return jsonify(
                {
                    "success": True,
                    "models": cached_models,
                    "count": len(cached_models),
                    "cache_dir": cache_dir,
                }
            )

        except Exception as e:
            return jsonify({"success": False, "error": str(e), "models": []}), 500

    # Model Manager Endpoints
    @app.route("/api/models/manager", methods=["GET"])
    def get_model_manager() -> Any:
        """Get centralized model configuration for both live and file transcription"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:

            # Get live transcription model config
            live_model_config = host.config().get("model", {})

            # Get file transcription model config
            ft_config = host.config().get("file_transcription", {})
            ft_model_config = ft_config.get("model", {})

            # If file transcription doesn't have model config, use live config as fallback
            if not ft_model_config:
                ft_model_config = live_model_config.copy()

            return jsonify(
                {
                    "success": True,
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
                host.config()["model"] = {"type": live_model.get("type", "whisper")}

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
                    host.config()["model"] = ft_model_config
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

    @app.route("/api/models/refresh-faster-whisper", methods=["POST"])
    def refresh_faster_whisper_models() -> Any:
        """Discover available Faster-Whisper models from HuggingFace"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403


        try:
            from huggingface_hub import HfApi

            api = HfApi()

            # Search for Systran's faster-whisper models
            models = list(api.list_models(author="Systran", search="faster-whisper"))

            # Known model specifications for size/params estimation
            model_specs = {
                "tiny": {"size": "~75MB", "params": "39M"},
                "base": {"size": "~145MB", "params": "74M"},
                "small": {"size": "~465MB", "params": "244M"},
                "medium": {"size": "~1.5GB", "params": "769M"},
                "large": {"size": "~3GB", "params": "1550M"},
                "distil": {"size": "~1.5GB", "params": "756M"},
                "turbo": {"size": "~1.6GB", "params": "809M"},
            }

            discovered_models = {}
            old_models = _asr_catalog._faster_whisper_models_cache or FASTER_WHISPER_MODELS

            for model in models:
                repo_id = model.id  # e.g., "Systran/faster-whisper-large-v3"
                # Accept both faster-whisper and faster-distil-whisper repos
                if not (repo_id.startswith("Systran/faster-whisper") or repo_id.startswith("Systran/faster-distil-whisper")):
                    continue

                # Extract model name from repo_id
                if repo_id.startswith("Systran/faster-distil-whisper-"):
                    model_name = "distil-" + repo_id.replace("Systran/faster-distil-whisper-", "")
                else:
                    model_name = repo_id.replace("Systran/faster-whisper-", "")

                # Determine specs based on model name
                size = "~3GB"
                params = "1550M"
                lang = "Multilingual"

                for key, specs in model_specs.items():
                    if key in model_name.lower():
                        size = specs["size"]
                        params = specs["params"]
                        break

                if ".en" in model_name:
                    lang = "English-only"

                discovered_models[model_name] = {
                    "repo": repo_id,
                    "size": size,
                    "params": params,
                    "lang": lang,
                }

            # Find new and removed models
            old_names = set(old_models.keys())
            new_names = set(discovered_models.keys())
            added = new_names - old_names
            removed = old_names - new_names

            # Discovery searches Systran only, so it can add models this release did
            # not know about but must not drop the ones it ships — large-v3-turbo is
            # no longer a Systran repo at all, and a refresh would otherwise delete
            # it from the list every time.
            merged = _model_catalog.merge_catalog(FASTER_WHISPER_MODELS, discovered_models)
            removed -= set(FASTER_WHISPER_MODELS)

            # Update cache
            _asr_catalog._faster_whisper_models_cache = merged
            _asr_catalog._faster_whisper_models_cache_time = time.time()

            # Save to file
            save_faster_whisper_models_to_file(merged)

            return jsonify({
                "success": True,
                "message": f"Found {len(merged)} Faster-Whisper models",
                "count": len(merged),
                "new_models": list(added),
                "removed_models": list(removed),
            })

        except Exception as e:
            print(f"[ERROR] Error refreshing Faster-Whisper models: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/refresh-whisper", methods=["POST"])
    def refresh_whisper_models() -> Any:
        """Discover available Whisper models from the whisper package"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403


        try:
            # Check whisper package for available models
            try:
                import whisper

                available_models = whisper.available_models()

                # Known model specifications
                model_specs = {
                    "tiny": {
                        "params": "39M",
                        "size": "~75MB",
                        "desc": "Fastest",
                        "lang": "Multilingual",
                    },
                    "tiny.en": {
                        "params": "39M",
                        "size": "~75MB",
                        "desc": "Fastest",
                        "lang": "English-only",
                    },
                    "base": {
                        "params": "74M",
                        "size": "~142MB",
                        "desc": "Balanced",
                        "lang": "Multilingual",
                    },
                    "base.en": {
                        "params": "74M",
                        "size": "~142MB",
                        "desc": "Balanced",
                        "lang": "English-only",
                    },
                    "small": {
                        "params": "244M",
                        "size": "~466MB",
                        "desc": "Good accuracy",
                        "lang": "Multilingual",
                    },
                    "small.en": {
                        "params": "244M",
                        "size": "~466MB",
                        "desc": "Good accuracy",
                        "lang": "English-only",
                    },
                    "medium": {
                        "params": "769M",
                        "size": "~1.5GB",
                        "desc": "Better accuracy",
                        "lang": "Multilingual",
                    },
                    "medium.en": {
                        "params": "769M",
                        "size": "~1.5GB",
                        "desc": "Better accuracy",
                        "lang": "English-only",
                    },
                    "large": {
                        "params": "1550M",
                        "size": "~3GB",
                        "desc": "Best accuracy",
                        "lang": "Multilingual",
                    },
                    "large-v1": {
                        "params": "1550M",
                        "size": "~3GB",
                        "desc": "Best accuracy v1",
                        "lang": "Multilingual",
                    },
                    "large-v2": {
                        "params": "1550M",
                        "size": "~3GB",
                        "desc": "Best accuracy v2",
                        "lang": "Multilingual",
                    },
                    "large-v3": {
                        "params": "1550M",
                        "size": "~3GB",
                        "desc": "Best accuracy v3",
                        "lang": "Multilingual",
                    },
                    "large-v3-turbo": {
                        "params": "809M",
                        "size": "~1.6GB",
                        "desc": "Fast large model",
                        "lang": "Multilingual",
                    },
                    "turbo": {
                        "params": "809M",
                        "size": "~1.6GB",
                        "desc": "Fastest large model",
                        "lang": "Multilingual",
                    },
                }

                # Get previous models to detect removals
                old_models = (
                    set(_asr_catalog._whisper_models_cache.keys()) if _asr_catalog._whisper_models_cache else set()
                )

                # Build models dict from discovered models
                discovered_models = {}
                new_models_found = []

                for model_name in available_models:
                    # Skip if already added
                    if model_name in discovered_models:
                        continue

                    # Use known specs or create generic entry for new models
                    if model_name in model_specs:
                        discovered_models[model_name] = model_specs[model_name]
                    else:
                        # New model found - determine if it's English-only based on .en suffix
                        is_english_only = model_name.endswith(".en")
                        discovered_models[model_name] = {
                            "params": "Unknown",
                            "size": "Unknown",
                            "desc": "New model",
                            "lang": "English-only" if is_english_only else "Multilingual",
                        }
                        # Only count as new if not in old cache
                        if model_name not in old_models:
                            new_models_found.append(model_name)

                # Detect removed models
                current_models = set(discovered_models.keys())
                removed_models = list(old_models - current_models)

                # Update memory cache
                _asr_catalog._whisper_models_cache = discovered_models
                _asr_catalog._whisper_models_cache_time = time.time()

                # Save to file for persistence across restarts
                save_whisper_models_to_file(discovered_models)

                print(
                    f"[OK] Whisper models refreshed: {len(discovered_models)} total, {len(new_models_found)} new, {len(removed_models)} removed"
                )

                return jsonify(
                    {
                        "success": True,
                        "message": f"Discovered {len(discovered_models)} Whisper models",
                        "total_models": len(discovered_models),
                        "models": list(discovered_models.keys()),
                        "new_models": new_models_found,
                        "removed_models": removed_models,
                    }
                )

            except ImportError:
                return jsonify(
                    {"success": False, "error": "Whisper package not installed"}
                ), 500

        except Exception as e:
            print(f"[ERROR] Error refreshing Whisper models: {e}")
            return jsonify({"success": False, "error": str(e)}), 500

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

    @app.route("/api/models/list", methods=["GET"])
    def list_models() -> Any:
        """List available and downloaded models"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            # Get available Whisper models (from cache or defaults)
            all_whisper_models = get_whisper_models_list()

            downloaded_whisper = []

            # Check both old Whisper cache directory and new ./models location
            whisper_cache_old = os.path.expanduser("~/.cache/whisper")
            models_dir = MODELS_DIR

            # Check old cache location for backward compatibility
            if os.path.exists(whisper_cache_old):
                for item in os.listdir(whisper_cache_old):
                    if item.endswith(".pt"):
                        # Extract model name from filename (e.g., 'base.pt' -> 'base')
                        model_name = item.replace(".pt", "")
                        # Handle .en variants
                        if model_name.endswith(".en"):
                            base_name = model_name.replace(".en", "")
                            if base_name not in downloaded_whisper:
                                downloaded_whisper.append(base_name)
                        else:
                            downloaded_whisper.append(model_name)

            # Check new ./models/whisper-* directories
            if os.path.exists(models_dir):
                for item in os.listdir(models_dir):
                    if item.startswith("whisper-"):
                        whisper_model_dir = os.path.join(models_dir, item)
                        if os.path.isdir(whisper_model_dir):
                            # Check if directory contains .pt files
                            for file in os.listdir(whisper_model_dir):
                                if file.endswith(".pt"):
                                    # Extract model name from directory (e.g., 'whisper-base' -> 'base')
                                    model_name = item.replace("whisper-", "")
                                    if model_name not in downloaded_whisper:
                                        downloaded_whisper.append(model_name)
                                    break

            # Create whisper models list with download status and details
            whisper_models = []
            for model_name, details in all_whisper_models.items():
                whisper_models.append(
                    {
                        "name": model_name,
                        "downloaded": model_name in downloaded_whisper,
                        "params": details["params"],
                        "size": details["size"],
                        "desc": details["desc"],
                        "lang": details["lang"],
                    }
                )

            # Get downloaded/custom models (this would scan a models directory)
            downloaded_models: List[Dict[str, Any]] = []
            models_dir = MODELS_DIR
            if os.path.exists(models_dir):
                for item in os.listdir(models_dir):
                    if os.path.isdir(os.path.join(models_dir, item)):
                        # Skip internal cache/data directories
                        if item.startswith(".") or item in ("tts", "piper"):
                            continue

                        # A directory with no weight file is a partial delete or an
                        # interrupted download. It used to be skipped outright — but
                        # hiding a folder that still occupies disk, and that the
                        # loader still picks up, is the worst of both: it could not be
                        # removed from here either. List it as incomplete instead, so
                        # Remove has something to act on.
                        _item_path = os.path.join(models_dir, item)
                        # A converted model keeps its weights in a "-ct2-" sibling and
                        # the original directory is often stripped afterwards to
                        # reclaim the space — which model_presence has always counted
                        # as downloaded. Judging on this directory's own weights alone
                        # badged a working translation model orange "Incomplete".
                        _item_state = ("complete"
                                       if _model_disk.model_presence(models_dir, item).downloaded
                                       else "incomplete")

                        # Detect if it's a HuggingFace model (contains --)
                        if "--" in item:
                            # A conversion is not a repo. Mangling "--" back to "/"
                            # turned google--madlad400-3b-mt-ct2-int8_float16 into a
                            # model id that has never existed on the Hub, which is
                            # then what the operator is invited to search for.
                            if _CT2_MARKER in item:
                                _parent, _, _compute = item.partition(_CT2_MARKER)
                                model_id = f"{_parent.replace('--', '/')} (converted, {_compute})"
                            else:
                                model_id = item.replace("--", "/")
                            downloaded_models.append(
                                {
                                    "name": model_id,
                                    "type": "huggingface",
                                    "path": _item_path,
                                    "directory": item,
                                    "state": _item_state,
                                }
                            )
                        else:
                            # Local/uploaded model
                            downloaded_models.append(
                                {
                                    "name": item,
                                    "type": "local",
                                    "path": _item_path,
                                    "directory": item,
                                    "state": _item_state,
                                }
                            )

            # Add downloaded Piper TTS models
            for m in _PIPER_MODELS_CATALOG:
                if _is_piper_model_downloaded(m["id"]):
                    downloaded_models.append(
                        {
                            "name": m["name"],
                            "type": "piper",
                            "path": _get_piper_model_dir(m["id"]),
                            "directory": m["id"],
                        }
                    )

            if _is_supertonic_downloaded():
                downloaded_models.append(
                    {
                        "name": _SUPERTONIC_CATALOG_ENTRY["name"],
                        "type": "supertonic",
                        "path": _get_supertonic_dir(),
                        "directory": SUPERTONIC_MODEL_ID,
                    }
                )

            return jsonify(
                {
                    "success": True,
                    "whisper_models": whisper_models,
                    "downloaded_models": downloaded_models,
                }
            )

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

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
