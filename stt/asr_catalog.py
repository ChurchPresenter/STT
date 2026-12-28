"""The Whisper and faster-whisper models on offer, and where each list is kept between runs.

Moved out of speech_to_text.py unchanged. ``configure`` names the two files the server keeps
its lists in; until then nothing is read or written.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional, Tuple

from stt import model_catalog as _model_catalog

# Whisper model sizes in bytes (for progress tracking)
WHISPER_MODEL_SIZES = {
    "tiny.en": 75572083,
    "tiny": 75572083,
    "base.en": 145262807,
    "base": 145262807,
    "small.en": 483617219,
    "small": 483617219,
    "medium.en": 1528008539,
    "medium": 1528008539,
    "large-v1": 3087371615,
    "large-v2": 3087371615,
    "large-v3": 3087371615,
    "large": 3087371615,
    "large-v3-turbo": 1550580107,
    "turbo": 1550580107,
}
# Faster-Whisper models (CTranslate2 format, 4-10x faster)
#: The catalogue this release ships, and the floor under whatever a machine has
#: cached or discovered (see stt/model_catalog.py). Sizes are the repos' actual
#: totals, measured rather than estimated.
#:
#: large-v3-turbo is NOT a Systran repo. Systran withdrew
#: "faster-whisper-large-v3-turbo" and it now answers 401, so this points at the
#: same conversion faster_whisper.utils._MODELS itself resolves the name to —
#: i.e. the repo the library would fetch if we passed it the bare name.
FASTER_WHISPER_MODELS = {
    "tiny": {"repo": "Systran/faster-whisper-tiny", "size": "~75MB", "params": "39M", "lang": "Multilingual"},
    "tiny.en": {"repo": "Systran/faster-whisper-tiny.en", "size": "~74MB", "params": "39M", "lang": "English-only"},
    "base": {"repo": "Systran/faster-whisper-base", "size": "~141MB", "params": "74M", "lang": "Multilingual"},
    "base.en": {"repo": "Systran/faster-whisper-base.en", "size": "~141MB", "params": "74M", "lang": "English-only"},
    "small": {"repo": "Systran/faster-whisper-small", "size": "~464MB", "params": "244M", "lang": "Multilingual"},
    "small.en": {"repo": "Systran/faster-whisper-small.en", "size": "~464MB", "params": "244M", "lang": "English-only"},
    "medium": {"repo": "Systran/faster-whisper-medium", "size": "~1.4GB", "params": "769M", "lang": "Multilingual"},
    "medium.en": {"repo": "Systran/faster-whisper-medium.en", "size": "~1.4GB", "params": "769M", "lang": "English-only"},
    "large-v1": {"repo": "Systran/faster-whisper-large-v1", "size": "~2.9GB", "params": "1550M", "lang": "Multilingual"},
    "large-v2": {"repo": "Systran/faster-whisper-large-v2", "size": "~2.9GB", "params": "1550M", "lang": "Multilingual"},
    "large-v3": {"repo": "Systran/faster-whisper-large-v3", "size": "~2.9GB", "params": "1550M", "lang": "Multilingual"},
    "large-v3-turbo": {"repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo", "size": "~1.5GB", "params": "809M", "lang": "Multilingual"},
    "distil-large-v2": {"repo": "Systran/faster-distil-whisper-large-v2", "size": "~1.4GB", "params": "756M", "lang": "English-only"},
    "distil-large-v3": {"repo": "Systran/faster-distil-whisper-large-v3", "size": "~1.4GB", "params": "756M", "lang": "English-only"},
    "distil-medium.en": {"repo": "Systran/faster-distil-whisper-medium.en", "size": "~755MB", "params": "394M", "lang": "English-only"},
    "distil-small.en": {"repo": "Systran/faster-distil-whisper-small.en", "size": "~320MB", "params": "166M", "lang": "English-only"},
}
# Cache for discovered Whisper models (to avoid frequent checks)
_whisper_models_cache: Optional[Dict[str, Any]] = None
_whisper_models_cache_time: Optional[float] = None
WHISPER_CACHE_DURATION = 86400  # Cache for 24 hours (1 day)
WHISPER_MODELS_FILE = ""


def load_whisper_models_from_file() -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Load discovered Whisper models from local file"""
    try:
        if os.path.exists(WHISPER_MODELS_FILE):
            with open(WHISPER_MODELS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("models", {}), data.get("timestamp", 0)
    except Exception as e:
        print(f"[WARNING] Could not load Whisper models from file: {e}")
    return None, None


def save_whisper_models_to_file(models: Dict[str, Any]) -> None:
    """Save discovered Whisper models to local file"""
    try:
        import datetime

        data = {
            "models": models,
            "timestamp": time.time(),
            "last_updated": datetime.datetime.now().isoformat(),
        }
        with open(WHISPER_MODELS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved {len(models)} Whisper models to {WHISPER_MODELS_FILE}")
    except Exception as e:
        print(f"[ERROR] Could not save Whisper models to file: {e}")


def get_whisper_models_list() -> Dict[str, Any]:
    """Get list of available Whisper models with fallback to defaults"""
    global _whisper_models_cache, _whisper_models_cache_time

    # Check if memory cache is still valid
    if _whisper_models_cache and _whisper_models_cache_time:
        if (time.time() - _whisper_models_cache_time) < WHISPER_CACHE_DURATION:
            return _whisper_models_cache

    # Try to load from file
    file_models, file_timestamp = load_whisper_models_from_file()
    if file_models and file_timestamp:
        # Use file cache (even if expired, better than defaults)
        _whisper_models_cache = file_models
        _whisper_models_cache_time = file_timestamp
        print(
            f"[OK] Loaded {len(file_models)} Whisper models from {WHISPER_MODELS_FILE}"
        )
        return file_models

    # Default models (fallback)
    default_models = {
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
    }

    # Update memory cache
    _whisper_models_cache = default_models
    _whisper_models_cache_time = time.time()

    # Save to file for persistence
    save_whisper_models_to_file(default_models)

    return default_models
# Cache for discovered Faster-Whisper models
_faster_whisper_models_cache: Optional[Dict[str, Any]] = None
_faster_whisper_models_cache_time: Optional[float] = None
FASTER_WHISPER_MODELS_FILE = ""


def load_faster_whisper_models_from_file() -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Load discovered Faster-Whisper models from local file"""
    try:
        if os.path.exists(FASTER_WHISPER_MODELS_FILE):
            with open(FASTER_WHISPER_MODELS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("models", {}), data.get("timestamp", 0)
    except Exception as e:
        print(f"[WARNING] Could not load Faster-Whisper models from file: {e}")
    return None, None


def save_faster_whisper_models_to_file(models: Dict[str, Any]) -> None:
    """Save discovered Faster-Whisper models to local file"""
    try:
        import datetime

        data = {
            "models": models,
            "timestamp": time.time(),
            "last_updated": datetime.datetime.now().isoformat(),
        }
        with open(FASTER_WHISPER_MODELS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved {len(models)} Faster-Whisper models to {FASTER_WHISPER_MODELS_FILE}")
    except Exception as e:
        print(f"[ERROR] Could not save Faster-Whisper models to file: {e}")


def get_faster_whisper_models_list() -> Dict[str, Any]:
    """Get list of available Faster-Whisper models with fallback to defaults"""
    global _faster_whisper_models_cache, _faster_whisper_models_cache_time

    # Check if memory cache is still valid
    if _faster_whisper_models_cache and _faster_whisper_models_cache_time:
        if (time.time() - _faster_whisper_models_cache_time) < WHISPER_CACHE_DURATION:
            return _faster_whisper_models_cache

    # Try to load from file. Merged under the shipped catalogue rather than
    # returned as-is: the cache has no expiry, so once a machine wrote one the
    # dict above was never read again — and when Systran withdrew its
    # large-v3-turbo repo, every install that had pressed Refresh kept offering a
    # model that answered 401, with no code change able to correct it.
    file_models, file_timestamp = load_faster_whisper_models_from_file()
    if file_models and file_timestamp:
        merged = _model_catalog.merge_catalog(FASTER_WHISPER_MODELS, file_models)
        _faster_whisper_models_cache = merged
        _faster_whisper_models_cache_time = file_timestamp
        print(f"[OK] Loaded {len(file_models)} Faster-Whisper models from {FASTER_WHISPER_MODELS_FILE}"
              f" ({len(merged)} after merging the shipped catalogue)")
        if merged != file_models:
            save_faster_whisper_models_to_file(merged)
        return merged

    # Use hardcoded defaults as fallback
    _faster_whisper_models_cache = FASTER_WHISPER_MODELS
    _faster_whisper_models_cache_time = time.time()

    # Save to file for persistence
    save_faster_whisper_models_to_file(FASTER_WHISPER_MODELS)

    return FASTER_WHISPER_MODELS


def configure(whisper_file: str, faster_whisper_file: str) -> None:
    """Where the server keeps the two lists."""
    global WHISPER_MODELS_FILE, FASTER_WHISPER_MODELS_FILE
    WHISPER_MODELS_FILE, FASTER_WHISPER_MODELS_FILE = whisper_file, faster_whisper_file
