"""The routes that list and look up speech recognition models. Changing them is in asr_model_routes."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

from stt import asr_catalog as _asr_catalog
from stt import model_catalog as _model_catalog
from stt import model_disk as _model_disk
from stt.asr_catalog import (
    FASTER_WHISPER_MODELS,
    get_whisper_models_list,
    save_faster_whisper_models_to_file,
    save_whisper_models_to_file,
)
from stt.asr_model_routes import Host
from stt.model_disk import _CT2_MARKER
from stt.tts_catalog import PIPER_MODELS_CATALOG as _PIPER_MODELS_CATALOG
from stt.voice_model_routes import _SUPERTONIC_CATALOG_ENTRY, SUPERTONIC_MODEL_ID


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    MODELS_DIR = host.models_dir
    check_ip_whitelist = host.check_ip_whitelist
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
