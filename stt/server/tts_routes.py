"""The text-to-speech settings routes.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import importlib.util
import threading

from stt import tts_backends, voice_model_routes as _voice_model_routes
from stt.tts_catalog import PIPER_MODELS_CATALOG as _PIPER_MODELS_CATALOG

srv: Any = None


def get_tts_status():
    """Get TTS status for both edge-tts and piper backends"""
    tts_config = srv.config.get("live_translation", {}).get("tts", {})
    backend = tts_backends.get_backend(srv._get_tts_backend())

    result = {
        "success": True,
        "enabled": tts_config.get("enabled", False),
        "backend": backend.id,
        "model_loaded": srv.is_tts_model_loaded(),
        "model_loading": srv.is_tts_model_loading(),
        "downloading": _voice_model_routes._tts_download_status.get("status") == "downloading",
        "speed": tts_config.get("speed", 1.0),
        # EMA of TTS synthesis time (ms); null until TTS has run.
        "synth_ms_ema": round(srv._tts_synth_ms_ema, 1) if srv._tts_synth_ms_ema is not None else None,
    }

    # The active backend's selected voice and whether its package is installed,
    # under backend-specific keys the settings page already reads.
    result[backend.voice_key] = tts_config.get(backend.voice_key) or srv._default_voice_for(backend)
    result[f"{backend.id}_available"] = importlib.util.find_spec(backend.import_name) is not None
    if backend.id == tts_backends.SUPERTONIC:
        result["supertonic_steps"] = tts_config.get("supertonic_steps", tts_backends.DEFAULT_SUPERTONIC_STEPS)
        result["supertonic_downloaded"] = srv._is_supertonic_downloaded()
        result["supertonic_language_supported"] = tts_backends.supertonic_supports(
            srv.config.get("live_translation", {}).get("target_language", "en")
        )

    return srv.jsonify(result)


def get_tts_voices():
    """Get available edge-tts voices, optionally filtered by language"""
    lang_filter = srv.request.args.get("language", "").strip().lower()
    try:
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            return srv.jsonify({"success": False, "error": "edge-tts not installed. Run: pip install edge-tts"}), 500

        voices = srv.get_edge_tts_voices()
        if not voices:
            return srv.jsonify({"success": True, "voices": [], "error": "Could not fetch voices (network issue?)"})

        result = []
        for v in voices:
            locale = v.get("Locale", "").lower()
            if lang_filter and not locale.startswith(lang_filter):
                continue
            result.append({
                "id": v.get("ShortName", ""),
                "name": v.get("FriendlyName", v.get("ShortName", "")),
                "gender": v.get("Gender", ""),
                "locale": v.get("Locale", ""),
            })
        return srv.jsonify({"success": True, "voices": result})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def save_tts_settings():
    """Save TTS settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)

    if "live_translation" not in srv.config:
        srv.config["live_translation"] = {}
    if "tts" not in srv.config["live_translation"]:
        srv.config["live_translation"]["tts"] = {}

    tts_section = srv.config["live_translation"]["tts"]
    old_enabled = tts_section.get("enabled", False)
    old_backend = tts_backends.get_backend(tts_section.get("backend"))
    old_voice = tts_section.get(old_backend.voice_key, "")

    voice_keys = [b.voice_key for b in tts_backends.BACKENDS.values()]
    allowed_keys = ["enabled", "backend", "speed", "supertonic_steps", *voice_keys]
    for key in allowed_keys:
        if key in data:
            tts_section[key] = data[key]

    # Save manual voice/model selection as per-language preference
    target_lang = srv.config.get("live_translation", {}).get("target_language", "en")
    for descriptor in tts_backends.BACKENDS.values():
        if data.get(descriptor.voice_key):
            prefs = tts_section.setdefault(descriptor.prefs_key, {})
            prefs[target_lang] = data[descriptor.voice_key]

    srv.save_config(srv.config)

    now_enabled = tts_section.get("enabled", False)
    new_backend = tts_backends.get_backend(tts_section.get("backend"))
    new_voice = tts_section.get(new_backend.voice_key, "")

    # Load/unload local models around the change. Unloading is unconditional
    # when the previous backend was local and is no longer the one in use, so
    # switching piper -> supertonic doesn't leave piper's model resident.
    def _apply_model_change():
        if old_backend.is_local and (old_backend.id != new_backend.id or not now_enabled):
            srv.unload_tts_model(old_backend.id)
        if not new_backend.is_local:
            return
        if not now_enabled:
            srv.unload_tts_model(new_backend.id)
            return
        # A voice change only needs a reload where the voice *is* the model
        # (piper). Supertonic's presets are style files on top of one model.
        voice_changed = old_voice != new_voice and new_backend.needs_per_language_model
        if old_backend.id != new_backend.id or not old_enabled or voice_changed:
            srv.unload_tts_model(new_backend.id)
            srv.get_tts_model(backend=new_backend.id, model_name=new_voice)

    threading.Thread(target=_apply_model_change, daemon=True).start()

    return srv.jsonify({
        "success": True,
        "message": "TTS settings saved."
    })


def list_tts_models():
    """List available TTS voices/models for a backend.

    Defaults to the active one; ?backend=<id> asks about another. The settings
    page needs that: the operator switches the dropdown before saving, and
    without it the page would populate the new panel from the OLD backend's
    list — supertonic presets showing edge-tts voice names."""
    backend = tts_backends.get_backend(srv.request.args.get("backend") or srv._get_tts_backend())

    if backend.id == tts_backends.SUPERTONIC:
        # Presets, not downloads — but only once the one model is on disk.
        models = [v["id"] for v in tts_backends.SUPERTONIC_VOICES] if srv._is_supertonic_downloaded() else []
        return srv.jsonify({"success": True, "models": models})

    if backend.id == tts_backends.PIPER:
        models = [m["id"] for m in _PIPER_MODELS_CATALOG if srv._is_piper_model_downloaded(m["id"])]
        return srv.jsonify({"success": True, "models": models})

    # Edge-tts voices, optionally filtered by language
    lang_filter = srv.request.args.get("language", "").strip().lower()
    result = []
    for v in srv.get_edge_tts_voices():
        locale = v.get("Locale", "").lower()
        if lang_filter and not locale.startswith(lang_filter):
            continue
        result.append(v.get("ShortName", ""))
    return srv.jsonify({"success": True, "models": result})


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/tts/status", methods=["GET"])(get_tts_status)
    app.route("/api/tts/voices", methods=["GET"])(get_tts_voices)
    app.route("/api/tts/settings", methods=["POST"])(save_tts_settings)
    app.route("/api/tts/models", methods=["GET"])(list_tts_models)
