"""The routes for text-to-speech voices and for the local LLM's models.

Moved out of speech_to_text.py unchanged. ``Host`` names what these routes use of the server.
Flask and the machine-learning libraries are imported only when used, so ``stt`` still imports
with the standard library alone.
"""
from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from stt import tts_backends
from stt.downloads import cancelled_downloads, download_url_to_file, finish_download, start_download_monitor, try_register_download
from stt.llm_translate import is_model_gguf as _is_model_gguf, looks_like_reasoning_name as _llm_reasoning_name, scan_gguf_models as _scan_gguf_models
from stt.tts_catalog import PIPER_MODELS_CATALOG as _PIPER_MODELS_CATALOG

# The Download & install button for llama-cpp-python. Installing is a subprocess that can
# run for minutes, so it runs on a thread and the page polls; one at a time, because two
# uv installs into one venv corrupt each other.
_gguf_runtime_install = {"state": "idle", "message": ""}
_gguf_runtime_install_lock = threading.Lock()
_tts_download_status = {"status": "idle", "model": "", "error": ""}
SUPERTONIC_MODEL_ID = "supertonic-3"
_SUPERTONIC_CATALOG_ENTRY = {
    "id": SUPERTONIC_MODEL_ID,
    "name": "Supertonic 3 (30 languages, one model)",
    "language": "multi",
    "quality": "high",
    "size": "385MB",
}
#: Rough download size, used only to give the progress bar a denominator.
_SUPERTONIC_APPROX_BYTES = 385 * 1024 * 1024


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    bundle_dir: str
    models_dir: str
    config: Callable[[], Dict[str, Any]]
    state: Callable[[], Any]
    check_ip_whitelist: Callable[[], bool]
    piper_model_dir: Callable[[str], Optional[str]]
    supertonic_dir: Callable[[], str]
    is_piper_model_downloaded: Callable[[str], bool]
    is_supertonic_downloaded: Callable[[], bool]
    supertonic_styles: Dict[str, Any]
    is_tts_model_loaded: Callable[..., bool]
    unload_tts_model: Callable[..., Any]
    local_llm_available: Callable[[], bool]


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    BUNDLE_DIR = host.bundle_dir
    MODELS_DIR = host.models_dir
    check_ip_whitelist = host.check_ip_whitelist
    _get_piper_model_dir = host.piper_model_dir
    _get_supertonic_dir = host.supertonic_dir
    _is_piper_model_downloaded = host.is_piper_model_downloaded
    _is_supertonic_downloaded = host.is_supertonic_downloaded
    _supertonic_styles = host.supertonic_styles
    is_tts_model_loaded = host.is_tts_model_loaded
    unload_tts_model = host.unload_tts_model
    local_llm_available = host.local_llm_available

    @app.route("/api/models/gguf-list", methods=["GET"])
    def list_gguf_models() -> Any:
        """Downloaded GGUF models for the LLM translation picker.

        ``runtime_available`` reports whether llama-cpp-python is importable, so the
        settings page can say plainly that the in-process provider cannot run here
        instead of letting a service discover it by falling back to the NMT model.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        models = _scan_gguf_models(MODELS_DIR)
        # A reasoning model already on disk is still the wrong model to select, so the
        # picker marks it rather than leaving it to look like any other choice.
        for entry in models:
            entry["reasoning"] = _llm_reasoning_name(entry.get("repo", ""))
        return jsonify({
            "success": True,
            "runtime_available": local_llm_available(),
            "models": models,
        })

    @app.route("/api/models/gguf-runtime/install", methods=["POST"])
    def install_gguf_runtime() -> Any:
        """Install llama-cpp-python on request, instead of at install time (it is a large,
        rarely-used package). Takes no package name: only the one optional dependency
        stt/optional_deps knows about can be installed through here."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        if local_llm_available():
            return jsonify({"success": True, "state": "done", "message": "Already installed."})
        if host.state().get("running"):
            return jsonify({"success": False, "error": "Stop transcription before installing."}), 409
        with _gguf_runtime_install_lock:
            if _gguf_runtime_install["state"] == "installing":
                return jsonify({"success": True, "state": "installing", "message": "Already installing."})
            _gguf_runtime_install.update(state="installing", message="Installing llama-cpp-python...")

        def _install() -> Any:
            from stt.optional_deps import install_module
            try:
                ok, message = install_module("llama_cpp", BUNDLE_DIR)
            except Exception as e:  # the page must always see a terminal state
                ok, message = False, f"{type(e).__name__}: {e}"
            with _gguf_runtime_install_lock:
                _gguf_runtime_install.update(state="done" if ok else "error", message=message)

        threading.Thread(target=_install, daemon=True).start()
        return jsonify({"success": True, "state": "installing", "message": "Installing llama-cpp-python..."})

    @app.route("/api/models/gguf-runtime/status", methods=["GET"])
    def gguf_runtime_status() -> Any:
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        with _gguf_runtime_install_lock:
            snapshot = dict(_gguf_runtime_install)
        return jsonify({"success": True, "runtime_available": local_llm_available(), **snapshot})

    @app.route("/api/models/gguf-repo-files", methods=["GET"])
    def list_gguf_repo_files() -> Any:
        """The .gguf files a HuggingFace repo publishes, with sizes, newest-first by name.

        A quantisation picker needs this because a GGUF repo carries a dozen variants of
        one model and only one of them should ever be downloaded.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        repo_id = (request.args.get("repo_id") or "").strip()
        if not repo_id:
            return jsonify({"success": False, "error": "repo_id required"}), 400

        try:
            from huggingface_hub import HfApi as _HfApi
            info = _HfApi().model_info(repo_id, files_metadata=True)
            # Companion GGUFs are excluded: a multimodal release ships a vision
            # projector, and Gemma 4 ships a multi-token-prediction head, both of which
            # sit beside the quantisations at a fraction of their size. Left in the list
            # they read as the cheap option and download as something that cannot answer.
            files = [{"name": s.rfilename, "size_bytes": s.size or 0}
                     for s in (info.siblings or [])
                     if _is_model_gguf(s.rfilename)]
        except Exception as e:
            return jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 502

        downloaded = set()
        try:
            local = os.path.join(MODELS_DIR, repo_id.replace("/", "--"))
            downloaded = {n for n in os.listdir(local) if n.lower().endswith(".gguf")}
        except OSError:
            pass
        for f in files:
            f["downloaded"] = f["name"] in downloaded

        return jsonify({"success": True, "repo_id": repo_id,
                        # Flagged before the download rather than after a service. A
                        # reasoning model emits its chain of thought into the reply, the
                        # validator rejects it, and every caption falls back — a slower,
                        # weaker service than the model it replaced. Several GB is a long
                        # way to travel to learn that.
                        "reasoning": _llm_reasoning_name(repo_id),
                        "files": sorted(files, key=lambda f: f["name"])})

    @app.route("/api/models/tts-list", methods=["GET"])
    def list_tts_models_catalog() -> Any:
        """List downloadable TTS models (piper voices + supertonic) with download status"""
        try:
            models = []
            for m in _PIPER_MODELS_CATALOG:
                entry: Dict[str, Any] = dict(m)
                entry["backend"] = tts_backends.PIPER
                entry["downloaded"] = _is_piper_model_downloaded(m["id"])
                models.append(entry)
            supertonic_entry: Dict[str, Any] = dict(_SUPERTONIC_CATALOG_ENTRY)
            supertonic_entry["backend"] = tts_backends.SUPERTONIC
            supertonic_entry["downloaded"] = _is_supertonic_downloaded()
            models.append(supertonic_entry)
            return jsonify({"success": True, "models": models})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/models/tts/download", methods=["POST"])
    def download_tts_model() -> Any:
        """Download a piper TTS model from HuggingFace"""
        global _tts_download_status
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        data = request.get_json() or {}
        model_name = data.get("model_name", "").strip()
        if not model_name:
            return jsonify({"success": False, "error": "model_name required"}), 400

        if model_name == SUPERTONIC_MODEL_ID:
            return _download_supertonic_model()

        # Reject any name that would resolve outside the piper cache dir before it
        # reaches os.makedirs / download.
        if _get_piper_model_dir(model_name) is None:
            return jsonify({"success": False, "error": "Invalid model name"}), 400

        # Parse model ID: e.g., "en_US-lessac-medium" -> lang "en_US", name "lessac", quality "medium"
        parts = model_name.split("-")
        if len(parts) < 3:
            return jsonify({"success": False, "error": f"Invalid piper model ID format: {model_name}"}), 400

        lang_code, voice_name, quality = parts[0], parts[1], parts[2]

        # HuggingFace piper voices URL
        lang_family = lang_code.split("_")[0]  # "en_US" -> "en"
        base_url = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang_family}/{lang_code}/{voice_name}/{quality}"
        onnx_url = f"{base_url}/{model_name}.onnx"
        json_url = f"{base_url}/{model_name}.onnx.json"

        # Best-effort total size for a real progress percentage (json config is negligible)
        total_size = None
        try:
            import urllib.request
            req = urllib.request.Request(onnx_url, method="HEAD")
            with urllib.request.urlopen(req, timeout=15) as resp:
                total_size = int(resp.headers.get("Content-Length") or 0) or None
        except Exception as e:
            print(f"[TTS] Could not get size of {model_name}: {e}")

        download_key = f"tts-{model_name}"
        if not try_register_download(download_key, total=total_size):
            return jsonify({"success": False, "error": "Download already in progress"}), 409

        def _do_download() -> Any:
            global _tts_download_status
            _tts_download_status = {"status": "downloading", "model": model_name, "error": ""}
            model_dir = _get_piper_model_dir(model_name) or ""  # checked before this started
            try:
                os.makedirs(model_dir, exist_ok=True)
                start_download_monitor(download_key, model_dir, total=total_size)

                print(f"[TTS] Downloading piper model: {model_name}")
                # total_size is the onnx weights' Content-Length, already fetched
                # above for the progress bar. Passing it here is what stops a dropped
                # TLS connection — seen in the wild twice — from leaving a truncated
                # .onnx behind: this path's error branch does no cleanup, only its
                # cancel branch does.
                for url, filename, want_size in ((onnx_url, f"{model_name}.onnx", total_size),
                                                 (json_url, f"{model_name}.onnx.json", None)):
                    print(f"[TTS]   {url}")
                    outcome = download_url_to_file(
                        url, os.path.join(model_dir, filename),
                        cancel_check=lambda: download_key in cancelled_downloads,
                        expected_size=want_size,
                    )
                    if outcome == "cancelled":
                        print(f"[TTS] Download cancelled: {model_name}")
                        # Piper models live under models/tts/piper/, which the generic
                        # cancel-route cleanup doesn't know about — clean up here
                        shutil.rmtree(model_dir, ignore_errors=True)
                        _tts_download_status = {"status": "failed", "model": model_name, "error": "Cancelled"}
                        finish_download(download_key, cancelled=True)
                        return

                # Both files, or neither. The config carries no Content-Length we can
                # check against, so confirm the pair landed rather than trusting that
                # two transfers which each returned "ok" left a loadable voice.
                if not _is_piper_model_downloaded(model_name):
                    raise RuntimeError(
                        f"The voice '{model_name}' did not download completely — it needs "
                        f"both {model_name}.onnx and {model_name}.onnx.json.")

                print(f"[TTS] Piper model downloaded: {model_name}")
                _tts_download_status = {"status": "completed", "model": model_name, "error": ""}
                finish_download(download_key)
            except Exception as e:
                print(f"[TTS ERROR] Download failed: {e}")
                _tts_download_status = {"status": "failed", "model": model_name, "error": str(e)}
                finish_download(download_key, error=e)

        threading.Thread(target=_do_download, daemon=True).start()
        return jsonify({"success": True, "message": f"Downloading {model_name}..."})

    def _download_supertonic_model() -> Any:
        """Fetch the supertonic assets into models/tts/supertonic/.

        The package pins the HuggingFace revision each release was tested against,
        so the download goes through its own loader rather than hand-built URLs; the
        progress bar rides the generic directory-size monitor over the temp dir it
        stages into."""
        global _tts_download_status

        try:
            from supertonic.loader import download_model
        except ImportError:
            return jsonify({"success": False, "error": "supertonic not installed. Run: pip install supertonic"}), 500

        download_key = f"tts-{SUPERTONIC_MODEL_ID}"
        if not try_register_download(download_key, total=_SUPERTONIC_APPROX_BYTES):
            return jsonify({"success": False, "error": "Download already in progress"}), 409

        def _do_download() -> Any:
            global _tts_download_status
            _tts_download_status = {"status": "downloading", "model": SUPERTONIC_MODEL_ID, "error": ""}
            model_dir = _get_supertonic_dir()
            # download_model() stages into a sibling temp dir and moves on success,
            # so that is where the bytes actually land while it runs.
            staging_dir = os.path.join(os.path.dirname(model_dir), f".{os.path.basename(model_dir)}.tmp")
            try:
                os.makedirs(os.path.dirname(model_dir), exist_ok=True)
                start_download_monitor(download_key, staging_dir, total=_SUPERTONIC_APPROX_BYTES)

                print(f"[TTS] Downloading supertonic model to {model_dir}")
                download_model(model_dir, model_name=SUPERTONIC_MODEL_ID)

                if download_key in cancelled_downloads:
                    # download_model has no cancel hook, so the request lands and is
                    # then discarded — same end state, just not an early exit.
                    print("[TTS] Download cancelled: supertonic")
                    shutil.rmtree(model_dir, ignore_errors=True)
                    _tts_download_status = {"status": "failed", "model": SUPERTONIC_MODEL_ID, "error": "Cancelled"}
                    finish_download(download_key, cancelled=True)
                    return

                print("[TTS] Supertonic model downloaded")
                _tts_download_status = {"status": "completed", "model": SUPERTONIC_MODEL_ID, "error": ""}
                finish_download(download_key)
            except Exception as e:
                print(f"[TTS ERROR] Supertonic download failed: {e}")
                shutil.rmtree(staging_dir, ignore_errors=True)
                _tts_download_status = {"status": "failed", "model": SUPERTONIC_MODEL_ID, "error": str(e)}
                finish_download(download_key, error=e)

        threading.Thread(target=_do_download, daemon=True).start()
        return jsonify({"success": True, "message": f"Downloading {SUPERTONIC_MODEL_ID}..."})

    @app.route("/api/models/tts/download-progress", methods=["GET"])
    def tts_download_progress() -> Any:
        """Get TTS model download progress"""
        return jsonify(_tts_download_status)

    @app.route("/api/models/tts/remove", methods=["POST"])
    def remove_tts_model() -> Any:
        """Remove a downloaded piper TTS model"""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        data = request.get_json() or {}
        model_name = data.get("model_name", "").strip()
        if not model_name:
            return jsonify({"success": False, "error": "model_name required"}), 400

        tts_config = host.config().get("live_translation", {}).get("tts", {})

        if model_name == SUPERTONIC_MODEL_ID:
            unload_tts_model(tts_backends.SUPERTONIC)
            _supertonic_styles.clear()
            model_dir = _get_supertonic_dir()
            if not os.path.isdir(model_dir):
                return jsonify({"success": False, "error": "Model not found on disk"})
            shutil.rmtree(model_dir, ignore_errors=True)
            return jsonify({"success": True, "message": f"Removed {model_name}"})

        # Unload if this is the currently loaded model
        if tts_config.get("piper_model") == model_name and is_tts_model_loaded():
            unload_tts_model(tts_backends.PIPER)

        try:
            piper_dir = _get_piper_model_dir(model_name)
            if piper_dir is None:
                return jsonify({"success": False, "error": "Invalid model name"}), 400
            if os.path.isdir(piper_dir):
                shutil.rmtree(piper_dir, ignore_errors=True)
                return jsonify({"success": True, "message": f"Removed {model_name}"})
            return jsonify({"success": False, "error": "Model not found on disk"})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500
