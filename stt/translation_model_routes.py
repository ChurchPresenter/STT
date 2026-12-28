"""The routes for translation models and for the music and speech detectors.

Moved out of speech_to_text.py unchanged. ``Host`` names what these routes use of the server.
Flask and the machine-learning libraries are imported only when used, so ``stt`` still imports
with the standard library alone.
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict

from stt import model_files as _model_files
from stt.downloads import active_downloads, active_downloads_lock, call_with_retry, cancelled_downloads, download_url_to_file, finish_download, network_error_message, start_download_monitor, try_register_download
from stt.model_disk import has_weight_file, is_weight_file
from stt.nllb_catalog import get_default_madlad_models, get_default_nllb_models, get_nllb_model_description
from stt.paths import safe_model_path
from stt.repo_download import _annotate_download_state, hf_file_expectations

# Track NLLB download progress globally
nllb_download_progress = {"status": "idle", "progress": 0, "message": ""}
# Cache for NLLB models list
_nllb_models_cache: Dict[str, Any] = {"models": [], "last_updated": 0}
# ============== PANNs music/speech detector status + download ==============
PANNS_CKPT_SIZE = 327_000_000  # ~312 MB CNN14 checkpoint (approx, for progress %)


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    app_dir: str
    models_dir: str
    check_ip_whitelist: Callable[[], bool]
    models_not_writable_response: Callable[[], Any]
    ensure_panns_labels_csv: Callable[..., Any]
    panns_checkpoint_ok: Callable[..., bool]
    panns_checkpoint_path: Callable[..., str]
    panns_labels_home_path: Callable[[], str]
    panns_checkpoint_url: str
    panns_labels_min_bytes: int


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    APP_DIR = host.app_dir
    MODELS_DIR = host.models_dir
    check_ip_whitelist = host.check_ip_whitelist
    _models_not_writable_response = host.models_not_writable_response
    ensure_panns_labels_csv = host.ensure_panns_labels_csv
    panns_checkpoint_ok = host.panns_checkpoint_ok
    panns_checkpoint_path = host.panns_checkpoint_path
    panns_labels_home_path = host.panns_labels_home_path
    PANNS_CHECKPOINT_URL = host.panns_checkpoint_url
    _PANNS_LABELS_MIN_BYTES = host.panns_labels_min_bytes

    def panns_package_installed() -> Any:
        try:
            import importlib.util
            return importlib.util.find_spec("panns_inference") is not None
        except Exception:
            return False

    @app.route("/api/models/nllb-status", methods=["GET"])
    def nllb_status() -> Any:
        """Check if NLLB translation model is downloaded"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            models_dir = MODELS_DIR

            # Check ALL translation model directories (NLLB + MADLAD), not just 600M
            if os.path.exists(models_dir):
                for item in os.listdir(models_dir):
                    if (item.startswith("facebook--nllb-") or item.startswith("google--madlad400-")) and os.path.isdir(os.path.join(models_dir, item)):
                        nllb_path = os.path.join(models_dir, item)
                        has_model = False
                        total_size = 0
                        for root, _dirs, files in os.walk(nllb_path):
                            for f in files:
                                file_path = os.path.join(root, f)
                                total_size += os.path.getsize(file_path)
                                if is_weight_file(f):
                                    has_model = True

                        if has_model:
                            size_gb = total_size / (1024 * 1024 * 1024)
                            model_id = item.replace("--", "/")
                            return jsonify({
                                "success": True,
                                "downloaded": True,
                                "path": nllb_path,
                                "model_id": model_id,
                                "size": f"{size_gb:.2f} GB"
                            })

            # Also check HuggingFace cache as fallback
            hf_cache = os.path.expanduser("~/.cache/huggingface/hub/models--facebook--nllb-200-distilled-600M")
            if os.path.exists(hf_cache):
                # Check if download is complete by looking for model files in snapshots
                snapshots_dir = os.path.join(hf_cache, "snapshots")
                if os.path.exists(snapshots_dir):
                    for snapshot in os.listdir(snapshots_dir):
                        snapshot_path = os.path.join(snapshots_dir, snapshot)
                        if os.path.isdir(snapshot_path) and has_weight_file(os.listdir(snapshot_path)):
                            # Model exists in cache, offer to move it
                            return jsonify({
                                "success": True,
                                "downloaded": False,
                                "in_cache": True,
                                "cache_path": hf_cache,
                                "message": "Model found in HuggingFace cache. Click download to move it to ./models/"
                            })

                # Partial download exists
                return jsonify({
                    "success": True,
                    "downloaded": False,
                    "partial": True,
                    "message": "Partial download found in cache. Click download to complete."
                })

            return jsonify({
                "success": True,
                "downloaded": False,
                "message": "NLLB model not downloaded"
            })

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/nllb-download-progress", methods=["GET"])
    def nllb_download_progress_endpoint() -> Any:
        """Get NLLB download progress"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        global nllb_download_progress
        return jsonify({"success": True, **nllb_download_progress})

    @app.route("/api/models/nllb-list", methods=["GET"])
    def list_nllb_models() -> Any:
        """List available NLLB translation models from HuggingFace"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        global _nllb_models_cache
        import time

        # Check if we should use cache (valid for 1 hour)
        refresh = request.args.get("refresh", "false").lower() == "true"
        cache_valid = (time.time() - _nllb_models_cache["last_updated"]) < 3600

        if cache_valid and _nllb_models_cache["models"] and not refresh:
            models = _nllb_models_cache["models"]
        else:
            # Fetch from HuggingFace API
            try:
                import requests  # type: ignore[import-untyped]

                # Search for NLLB models from Facebook
                response = requests.get(
                    "https://huggingface.co/api/models",
                    params={
                        "search": "nllb",
                        "author": "facebook",
                        "filter": "translation",
                        "limit": 50
                    },
                    timeout=10
                )

                if response.status_code == 200:
                    hf_models = response.json()
                    models = []

                    for m in hf_models:
                        model_id = m.get("modelId", "")
                        # Only include NLLB models
                        if "nllb" in model_id.lower():
                            # Determine size from model name
                            size = "Unknown"
                            if "distilled-600M" in model_id:
                                size = "~1.2 GB"
                                size_order = 1
                            elif "distilled-1.3B" in model_id:
                                size = "~2.6 GB"
                                size_order = 2
                            elif "1.3B" in model_id:
                                size = "~5.2 GB"
                                size_order = 3
                            elif "3.3B" in model_id:
                                size = "~13 GB"
                                size_order = 4
                            elif "moe" in model_id.lower():
                                size = "~17 GB"
                                size_order = 5
                            else:
                                size_order = 10

                            models.append({
                                "model_id": model_id,
                                "name": model_id.split("/")[-1],
                                "size": size,
                                "size_order": size_order,
                                "downloads": m.get("downloads", 0),
                                "likes": m.get("likes", 0),
                                "description": get_nllb_model_description(model_id)
                            })

                    # Sort by size order
                    models.sort(key=lambda x: x["size_order"])

                    # Update cache
                    _nllb_models_cache = {"models": models, "last_updated": time.time()}
                else:
                    # Fallback to known models if API fails
                    models = get_default_nllb_models()

            except Exception as e:
                print(f"[WARN] Failed to fetch NLLB models from HuggingFace: {e}")
                models = get_default_nllb_models()

        # Check which models are downloaded
        for model in models:
            _annotate_download_state(model, MODELS_DIR)

        return jsonify({"success": True, "models": models})

    @app.route("/api/models/madlad-list", methods=["GET"])
    def list_madlad_models() -> Any:
        """List available MADLAD-400 translation models (static catalog + downloaded
        flags). MADLAD has only a couple of relevant sizes, so no live HF search."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        models = get_default_madlad_models()
        for model in models:
            _annotate_download_state(model, MODELS_DIR)
        return jsonify({"success": True, "models": models})

    # Silero VAD comes with its pip package (silero-vad>=4.0.0), so there is nothing to download.
    @app.route("/api/models/silero-vad-status", methods=["GET"])
    def silero_vad_status() -> Any:
        """Check if Silero VAD is available (via pip package)"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            # Check if silero-vad pip package is installed
            import importlib.util
            if importlib.util.find_spec("silero_vad") is None:
                raise ImportError("silero_vad not installed")
            return jsonify({
                "success": True,
                "downloaded": True,
                "source": "pip package (silero-vad)",
                "message": "Silero VAD available via pip package"
            })
        except ImportError:
            return jsonify({
                "success": True,
                "downloaded": False,
                "message": "Install with: pip install silero-vad"
            })
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/panns-status", methods=["GET"])
    def panns_status() -> Any:
        """Report whether the PANNs package is installed and the checkpoint downloaded."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        installed = panns_package_installed()
        ckpt = panns_checkpoint_path()
        downloaded = panns_checkpoint_ok(ckpt)
        truncated = os.path.exists(ckpt) and not downloaded
        # Self-heal the AudioSet label CSV so a missing/0-byte file doesn't silently
        # break detection; then report whether labels are present.
        ensure_panns_labels_csv()
        labels_csv = panns_labels_home_path()
        labels_ok = os.path.exists(labels_csv) and os.path.getsize(labels_csv) >= _PANNS_LABELS_MIN_BYTES
        if not installed:
            msg = "panns-inference not installed. Install with: pip install panns-inference"
        elif truncated:
            msg = ("PANNs CNN14 checkpoint is incomplete — the download was "
                   "interrupted. Download it again to repair it.")
        elif not downloaded:
            msg = "PANNs CNN14 checkpoint not downloaded."
        elif not labels_ok:
            msg = "PANNs AudioSet labels missing; detection will not classify music."
        else:
            msg = "PANNs music/speech detector ready."
        return jsonify({
            "success": True,
            "package_installed": installed,
            "downloaded": bool(installed and downloaded and labels_ok),
            "checkpoint_path": ckpt,
            "labels_present": bool(labels_ok),
            "message": msg,
        })

    @app.route("/api/models/panns/download", methods=["POST"])
    def download_panns_model() -> Any:
        """Download the PANNs CNN14 checkpoint in the background (progress via the
        shared download tracker, same as other model downloads)."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        if not panns_package_installed():
            return jsonify({"success": False, "error": "panns-inference is not installed. Install it first: pip install panns-inference"}), 400

        dest = panns_checkpoint_path()
        # "Already downloaded" has to mean "already whole". Skipping on mere existence
        # meant a truncated checkpoint could never be repaired from here: the button
        # reported success and changed nothing, for the life of the file.
        if panns_checkpoint_ok(dest):
            ensure_panns_labels_csv()  # checkpoint present but labels may still be missing
            return jsonify({"success": True, "message": "Checkpoint already downloaded"})

        key = "panns_cnn14"
        if not try_register_download(key, total=PANNS_CKPT_SIZE):
            return jsonify({"success": False, "error": "Download already in progress"}), 409

        def worker() -> Any:
            try:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                # The checkpoint is useless without the AudioSet label CSV, so make sure
                # it's in place too (the detector loads labels at import time).
                ensure_panns_labels_csv()
                start_download_monitor(key, dest, total=PANNS_CKPT_SIZE)
                # A short file here used to be promoted and then believed for ever,
                # because verify_file passes anything non-empty when given no size.
                if os.path.exists(dest) and not panns_checkpoint_ok(dest):
                    print("[PANNS] Existing checkpoint is short; re-fetching")
                    os.remove(dest)
                result = download_url_to_file(
                    PANNS_CHECKPOINT_URL, dest,
                    cancel_check=lambda: key in cancelled_downloads,
                )
                if result == "cancelled":
                    finish_download(key, cancelled=True)
                    return
                if not panns_checkpoint_ok(dest):
                    raise RuntimeError(
                        "The downloaded checkpoint is too small to be the CNN14 model; "
                        "the transfer was cut short.")
                finish_download(key)
                # No global reset needed: the detector runs in the worker process and
                # re-checks the checkpoint each tick, so it picks this up without a restart.
                print(f"[PANNS] Checkpoint downloaded to {dest}")
            except Exception as e:
                finish_download(key, error=e)
                print(f"[PANNS] Checkpoint download failed: {e}")

        threading.Thread(target=worker, daemon=True, name="dl-panns").start()
        return jsonify({"success": True, "message": "Download started"})

    @app.route("/api/models/translation/download", methods=["POST"])
    def download_translation_model() -> Any:
        """Download any translation model to ./models/ directory"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        not_writable = _models_not_writable_response()
        if not_writable:
            return not_writable

        global nllb_download_progress

        try:
            import threading

            data = request.get_json()
            model_id = data.get("model_id", "facebook/nllb-200-distilled-600M")

            # The status shim below is a single global, so only one translation
            # download can run at a time
            if nllb_download_progress.get("status") in ["downloading", "starting"]:
                return jsonify({"success": False, "error": "Download already in progress"})

            # Best-effort total size so progress can be a real percentage
            expected_total = None
            try:
                from huggingface_hub import HfApi
                repo_info = HfApi().model_info(model_id, files_metadata=True)
                expected_total = sum(f.size or 0 for f in repo_info.siblings or []) or None
            except Exception as e:
                print(f"[WARNING] Could not get size of {model_id}: {e}")

            # Atomic per-model registration in the shared download tracker
            if not try_register_download(model_id, total=expected_total):
                return jsonify({"success": False, "error": "Download already in progress"}), 409

            def download_model() -> Any:
                global nllb_download_progress
                import time
                import logging

                # Set up detailed logging
                log_file = os.path.join(APP_DIR, "logs", "translation_download.log")
                os.makedirs(os.path.dirname(log_file), exist_ok=True)

                # Configure file handler for this download
                file_handler = logging.FileHandler(log_file, mode='a')
                file_handler.setLevel(logging.DEBUG)
                file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

                dl_logger = logging.getLogger('translation_download')
                dl_logger.setLevel(logging.DEBUG)
                dl_logger.addHandler(file_handler)

                start_time = time.time()
                dl_logger.info("=" * 60)
                dl_logger.info(f"Starting download of {model_id}")
                dl_logger.info("=" * 60)

                try:
                    models_dir = MODELS_DIR
                    os.makedirs(models_dir, exist_ok=True)
                    model_dir_name = model_id.replace("/", "--")
                    model_path = os.path.join(models_dir, model_dir_name)

                    dl_logger.info(f"Target directory: {model_path}")
                    dl_logger.info(f"Checking if directory exists: {os.path.exists(model_path)}")

                    nllb_download_progress = {"status": "downloading", "progress": 10, "message": f"Downloading {model_id}..."}

                    # Start a background thread to monitor progress
                    stop_monitor = threading.Event()

                    def monitor_progress() -> Any:
                        """Monitor download progress by checking file sizes"""
                        # Without this, the assignment below creates a local var and
                        # the UI never sees these updates (global doesn't inherit
                        # from the enclosing function's declaration)
                        global nllb_download_progress
                        last_size = 0
                        stall_count = 0
                        while not stop_monitor.is_set():
                            try:
                                # Calculate total size of model directory
                                total_size = 0
                                incomplete_files = []
                                for root, _dirs, files in os.walk(model_path):
                                    for f in files:
                                        fp = os.path.join(root, f)
                                        try:
                                            size = os.path.getsize(fp)
                                            total_size += size
                                            if f.endswith('.incomplete'):
                                                incomplete_files.append((f, size))
                                        except OSError:
                                            pass

                                size_mb = total_size / (1024 * 1024)
                                speed = (total_size - last_size) / (1024 * 1024)  # MB in last second

                                # Log progress
                                if incomplete_files:
                                    for fname, fsize in incomplete_files:
                                        dl_logger.debug(f"Incomplete file: {fname[:30]}... = {fsize / (1024*1024):.1f} MB")

                                dl_logger.info(f"Progress: {size_mb:.1f} MB downloaded, speed: {speed:.2f} MB/s")

                                # Update progress for UI
                                if expected_total:
                                    progress = min(99, int((total_size / expected_total) * 100))
                                else:
                                    # No known total: estimate against ~2.5GB (typical NLLB)
                                    progress = min(85, int(10 + (size_mb / 2500) * 75))
                                nllb_download_progress = {
                                    "status": "downloading",
                                    "progress": progress,
                                    "message": f"Downloading: {size_mb:.0f} MB ({speed:.1f} MB/s)"
                                }

                                # Mirror into the shared download tracker (main status endpoint)
                                with active_downloads_lock:
                                    entry = active_downloads.get(model_id)
                                    if entry and entry.get("status") == "downloading":
                                        entry["downloaded"] = total_size
                                        entry["last_update"] = time.time()
                                        if expected_total:
                                            entry["percentage"] = min(int((total_size / expected_total) * 100), 99)

                                # Detect stalls
                                if total_size == last_size and total_size > 0:
                                    stall_count += 1
                                    if stall_count >= 30:  # 30 seconds of no progress
                                        dl_logger.warning(f"Download appears stalled for {stall_count} seconds!")
                                else:
                                    stall_count = 0

                                last_size = total_size
                            except Exception as e:
                                dl_logger.error(f"Monitor error: {e}")

                            time.sleep(1)

                    monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
                    monitor_thread.start()
                    dl_logger.info("Started progress monitor thread")

                    # Download files using wget for reliability (huggingface_hub hangs on large files)
                    dl_logger.info("Fetching file list from HuggingFace...")
                    try:
                        from huggingface_hub import list_repo_files, hf_hub_url

                        # Get list of files in the repo. Retried: this is one HTTPS
                        # request, and a dropped handshake here killed the whole
                        # download before a single byte had been fetched.
                        files = call_with_retry(lambda: list_repo_files(repo_id=model_id),
                                                description=f"File list for {model_id}",
                                                log=dl_logger.warning)
                        dl_logger.info(f"Found {len(files)} files to download: {files}")

                        # What the Hub says each file should weigh. A dropped
                        # connection here used to leave a truncated pytorch_model.bin
                        # under its real name, which loaded much later as
                        # "PytorchStreamReader failed reading zip archive" from
                        # whatever thread happened to touch translation next.
                        _sizes = hf_file_expectations(model_id, log=dl_logger.warning)
                        _expectations = {n: _sizes.get(n, _model_files.FileExpectation(None, None))
                                         for n in files}

                        # Download each file using wget
                        for idx, filename in enumerate(files):
                            dest_path = os.path.join(model_path, filename)
                            os.makedirs(os.path.dirname(dest_path) if os.path.dirname(dest_path) else model_path, exist_ok=True)

                            _want = _expectations[filename]
                            # "Already exists" means "exists and is the right size":
                            # a truncated file must be repaired by a re-download, not
                            # skipped past for ever.
                            if _model_files.verify_file(dest_path, _want.size):
                                dl_logger.info(f"Already exists: {filename}")
                                continue
                            if os.path.exists(dest_path):
                                dl_logger.info(f"Incomplete on disk, re-fetching: {filename}")

                            dl_logger.info(f"Downloading file {idx+1}/{len(files)}: {filename}")
                            nllb_download_progress = {
                                "status": "downloading",
                                "progress": int(10 + (idx / len(files)) * 70),
                                "message": f"Downloading {filename}..."
                            }

                            # Get download URL from HuggingFace
                            url = hf_hub_url(repo_id=model_id, filename=filename)
                            dl_logger.info(f"URL: {url}")

                            # Download with resume + retry, checking cancellation mid-file
                            outcome = download_url_to_file(
                                url, dest_path,
                                cancel_check=lambda: model_id in cancelled_downloads,
                                log=dl_logger.info,
                                expected_size=_want.size,
                                expected_sha256=_want.sha256,
                            )
                            if outcome == "cancelled":
                                dl_logger.info(f"Download cancelled for {model_id}")
                                nllb_download_progress = {"status": "error", "progress": 0, "message": "Download cancelled"}
                                finish_download(model_id, cancelled=True)
                                return

                            dl_logger.info(f"Successfully downloaded: {filename}")

                        dl_logger.info("All files downloaded successfully")
                        # Written last: the sidecar's presence is the claim that this
                        # directory finished, and is what load_translation_model
                        # checks before handing a .bin to torch.load.
                        #
                        # Only when sizes were actually learned. If the metadata call
                        # failed, every expectation is (None, None) and verify_file
                        # degrades to "any non-empty file passes" — a manifest built
                        # from that asserts a verification it can never perform, and
                        # would refuse nothing for the life of the directory. The
                        # faster-whisper path refuses to write one for the same
                        # reason; leaving none falls back to presence checks, which is
                        # merely where we were.
                        if any(w.size is not None for w in _expectations.values()):
                            _model_files.write_manifest(model_path, model_id, _expectations)
                        else:
                            dl_logger.info(
                                "No file sizes were available; leaving no manifest rather "
                                "than recording one that could never detect a short file")
                    finally:
                        stop_monitor.set()
                        dl_logger.info("Stopped progress monitor")

                    elapsed = time.time() - start_time
                    dl_logger.info(f"Download phase completed in {elapsed:.1f} seconds")

                    # Post-download: check for incomplete files and finalize them
                    nllb_download_progress = {"status": "downloading", "progress": 90, "message": "Finalizing download..."}
                    dl_logger.info("Checking for incomplete files...")

                    cache_dir = os.path.join(model_path, ".cache")
                    if os.path.exists(cache_dir):
                        dl_logger.info(f"Found cache directory: {cache_dir}")
                        # Look for incomplete files that are actually complete
                        for root, _dirs, files in os.walk(cache_dir):
                            for f in files:
                                if f.endswith(".incomplete"):
                                    incomplete_path = os.path.join(root, f)
                                    file_size = os.path.getsize(incomplete_path)
                                    dl_logger.info(f"Found incomplete file: {f[:40]}... size={file_size / (1024*1024):.1f} MB")

                                    # If file is large (>100MB), it's likely the model weights
                                    if file_size > 100_000_000:
                                        # Check if pytorch_model.bin or model.safetensors exists
                                        model_bin = os.path.join(model_path, "pytorch_model.bin")
                                        model_safetensors = os.path.join(model_path, "model.safetensors")
                                        if not os.path.exists(model_bin) and not os.path.exists(model_safetensors):
                                            dl_logger.info("Copying incomplete file to pytorch_model.bin")
                                            import shutil
                                            shutil.copy2(incomplete_path, model_bin)
                                            dl_logger.info("Copy completed")
                        # Clean up cache
                        dl_logger.info("Cleaning up cache directory")
                        import shutil
                        shutil.rmtree(cache_dir, ignore_errors=True)
                    else:
                        dl_logger.info("No cache directory found (download completed normally)")

                    # Verify final state
                    final_files = os.listdir(model_path)
                    dl_logger.info(f"Final files in model directory: {final_files}")

                    total_elapsed = time.time() - start_time
                    dl_logger.info(f"Download complete! Total time: {total_elapsed:.1f} seconds")
                    dl_logger.info("=" * 60)

                    nllb_download_progress = {"status": "complete", "progress": 100, "message": "Download complete!"}
                    finish_download(model_id)

                except Exception as e:
                    # A dropped connection on the operator's line is not a fault in
                    # this program: report it as a warning with a sentence they can
                    # act on, and keep it out of the crash reports. Anything else
                    # keeps its traceback and its error level.
                    friendly = network_error_message(e)
                    if friendly:
                        dl_logger.warning(f"Download failed: {type(e).__name__}: {e}")
                        message = friendly
                    else:
                        # One record carrying the traceback: logging it separately
                        # filed a second issue titled only "Traceback (...)".
                        dl_logger.error(f"Download failed: {type(e).__name__}: {e}", exc_info=True)
                        message = str(e)
                    nllb_download_progress = {"status": "error", "progress": 0, "message": message}
                    finish_download(model_id, error=message)
                finally:
                    dl_logger.removeHandler(file_handler)
                    file_handler.close()

            nllb_download_progress = {"status": "starting", "progress": 0, "message": "Starting download..."}
            thread = threading.Thread(target=download_model)
            thread.daemon = True
            thread.start()

            return jsonify({"success": True, "message": f"Download started for {model_id}"})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/translation/remove", methods=["POST"])
    def remove_translation_model() -> Any:
        """Remove a downloaded translation model"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            import shutil
            data = request.get_json()
            model_id = data.get("model_id")

            if not model_id:
                return jsonify({"success": False, "error": "model_id is required"})

            model_dir_name = model_id.replace("/", "--")
            model_path = safe_model_path(MODELS_DIR, model_dir_name)
            if model_path is None:
                return jsonify({"success": False, "error": "Invalid model id"}), 400

            if os.path.exists(model_path):
                shutil.rmtree(model_path)
                return jsonify({"success": True, "message": f"Removed {model_id}"})
            else:
                return jsonify({"success": False, "error": f"Model {model_id} not found"})

        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    @app.route("/api/models/upload-local", methods=["POST"])
    def upload_local_model() -> Any:
        """Upload a local model file or folder to the server"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        try:
            # Check if the post request has the file part
            if "files[]" not in request.files:
                return jsonify({"success": False, "error": "No files uploaded"}), 400

            files = request.files.getlist("files[]")
            model_name = request.form.get("model_name")

            if not model_name:
                return jsonify({"success": False, "error": "Model name is required"}), 400

            # Reject path separators / traversal so the model dir stays inside MODELS_DIR
            if not re.fullmatch(r"[\w.\- ]+", model_name) or model_name.strip(". ") == "":
                return jsonify({"success": False, "error": "Invalid model name"}), 400

            if not files or len(files) == 0:
                return jsonify({"success": False, "error": "No files selected"}), 400

            # Create models directory if it doesn't exist
            models_dir = MODELS_DIR
            os.makedirs(models_dir, exist_ok=True)

            # Create model directory
            model_path = os.path.join(models_dir, model_name)

            if os.path.exists(model_path):
                return jsonify(
                    {
                        "success": False,
                        "error": f'Model "{model_name}" already exists. Please choose a different name or remove the existing model first.',
                    }
                ), 400

            os.makedirs(model_path, exist_ok=True)

            # Save uploaded files
            saved_files = []
            for file in files:
                if file and file.filename:
                    # Sanitize filename
                    filename = os.path.basename(file.filename)
                    file_path = os.path.join(model_path, filename)

                    # Create subdirectories if needed
                    os.makedirs(os.path.dirname(file_path), exist_ok=True)

                    file.save(file_path)
                    saved_files.append(filename)

            print(f"[OK] Uploaded {len(saved_files)} files for model: {model_name}")

            return jsonify(
                {
                    "success": True,
                    "message": f'Successfully uploaded model "{model_name}" with {len(saved_files)} file(s)',
                    "model_name": model_name,
                    "files_count": len(saved_files),
                }
            )

        except Exception as e:
            print(f"[ERROR] Error uploading local model: {e}")
            return jsonify({"success": False, "error": str(e)}), 500
