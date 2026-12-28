"""The translation settings and the spoken and caption languages.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import threading
import time

from stt import config_secrets as _config_secrets, model_disk as _model_disk, tts_backends
from stt.coercion import coerce_int
from stt.env_errors import environment_problem as _environment_problem
from stt.llm_translate import (
    DEFAULT_SYSTEM_PROMPT_TEMPLATE as _DEFAULT_LLM_SYSTEM_PROMPT,
    PROMPT_STYLES as _LLM_PROMPT_STYLES,
    build_system_prompt as _llm_system_prompt,
    effective_context_window as _effective_context_window,
    resolve_fallback as _llm_resolve_fallback,
    uses_local_llm as _uses_local_llm,
)
from stt.nllb_catalog import TRANSLATION_LANGUAGES, languages_for_method, supported_target
from stt.session_meta import changed_keys as _session_meta_changed_keys

srv: Any = None


def get_translation_settings():
    """API endpoint to get live translation settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    trans_config = srv.config.get("live_translation", {
        "enabled": False,
        "target_language": "en",
        "source_language": "auto",
        "translate_in_progress": False,
        "display_mode": "translated_only",
        "translation_model": "facebook/nllb-200-distilled-600M"
    })

    translation_count = srv.config.get("corrections", {}).get("n_best_alternatives", {}).get("translation_count", 3)

    # Each engine supports a different language set (NLLB ~200, MADLAD ~400), so
    # expose both maps and let the picker swap to the active method's list.
    active_method = trans_config.get("translation_method", "nllb")
    languages_by_method = {
        "nllb": languages_for_method("nllb"),
        "madlad": languages_for_method("madlad"),
        "llm": languages_for_method("llm"),
    }

    return srv.jsonify({
        "success": True,
        "settings": _config_secrets.masked(trans_config),
        "translation_count": translation_count,
        # Back-compat: the active engine's list (older callers read this directly).
        "available_languages": languages_by_method.get(active_method, languages_by_method["nllb"]),
        "available_languages_by_method": languages_by_method,
        "model_loaded": srv.is_live_translation_model_loaded(),
        "cache_size": srv.get_translation_cache().get_size()
    })


def save_translation_settings():
    """API endpoint to save live translation settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)
    _config_secrets.drop_unchanged(data)

    if "live_translation" not in srv.config:
        srv.config["live_translation"] = {}

    # Provenance snapshot before any mutation, diffed at the end of this handler.
    # Diffing the whole mapping covers every recorded setting (engine, model,
    # context_window, generation params, CT2/fp16/GPU) without enumerating them
    # here, so a setting added to build_session_meta is tracked automatically.
    _meta_before = srv._current_session_meta()

    # Track if we need to handle model loading/unloading
    was_enabled = srv.config.get("live_translation", {}).get("enabled", False)
    old_target_lang = srv.config.get("live_translation", {}).get("target_language", "en")
    old_model = srv.config.get("live_translation", {}).get("translation_model", "")
    old_use_gpu = srv.config.get("live_translation", {}).get("use_gpu", True)
    old_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
    old_use_fp16 = srv.config.get("live_translation", {}).get("use_fp16", False)
    old_use_ct2 = srv.config.get("live_translation", {}).get("use_ctranslate2", False)

    # Update settings. NOTE: target_language is deliberately NOT merged here — it
    # is applied below via _apply_translation_language_switch, which needs config
    # to still hold the OLD language so its old!=new side-effects (TTS, remote
    # push, client reset) fire.
    for key in ["enabled", "source_language", "translate_in_progress",
                "display_mode", "translation_model", "use_gpu", "translation_method"]:
        if key in data:
            srv.config["live_translation"][key] = data[key]

    # fp16 is applied at model load, so a change requires a reload (handled below).
    if "use_fp16" in data:
        srv.config["live_translation"]["use_fp16"] = bool(data["use_fp16"])

    # CTranslate2 backend + quantization are applied at model load (reload below).
    if "use_ctranslate2" in data:
        srv.config["live_translation"]["use_ctranslate2"] = bool(data["use_ctranslate2"])
    if "ct2_compute_type" in data:
        srv.config["live_translation"]["ct2_compute_type"] = str(data["ct2_compute_type"])

    # Clamp to match the UI slider (1-5); larger windows approach NLLB's 1024-token truncation
    if "context_window" in data:
        try:
            srv.config["live_translation"]["context_window"] = max(1, min(5, int(data["context_window"])))
        except (TypeError, ValueError):
            pass

    # Save generation parameters
    if "generation_params" in data:
        gp = data["generation_params"]
        srv.config["live_translation"]["generation_params"] = {
            "num_beams": max(1, min(20, int(gp.get("num_beams", 2)))),
            "length_penalty": max(0.1, min(3.0, float(gp.get("length_penalty", 1.0)))),
            "no_repeat_ngram_size": max(0, min(10, int(gp.get("no_repeat_ngram_size", 0)))),
            "repetition_penalty": max(0.5, min(3.0, float(gp.get("repetition_penalty", 1.0)))),
        }

    # Save remote translation endpoint config (preserve keys the UI doesn't send,
    # e.g. server_cache_*).
    if "remote" in data:
        _remote = dict(srv.config.get("live_translation", {}).get("remote", {}) or {})
        _remote["enabled"] = bool(data["remote"].get("enabled", False))
        _remote["endpoint"] = str(data["remote"].get("endpoint", ""))
        _remote["fallback"] = "local" if data["remote"].get("fallback") == "local" else "skip"
        # Which model Machine B should run (chosen from B's downloaded models).
        _remote["model"] = str(data["remote"].get("model", _remote.get("model", "")) or "")
        # Whether to push glossary/dictionary edits to B immediately.
        _remote["sync_dictionary_on_edit"] = bool(
            data["remote"].get("sync_dictionary_on_edit", _remote.get("sync_dictionary_on_edit", True)))
        srv.config["live_translation"]["remote"] = _remote

    # Save LLM translation config (same preserve-what-the-UI-didn't-send shape as
    # remote above, so a form that omits the GGUF fields can't wipe them).
    if "llm" in data:
        _llm = dict(srv.config.get("live_translation", {}).get("llm", {}) or {})
        _sent = data["llm"] if isinstance(data["llm"], dict) else {}
        _provider = str(_sent.get("provider", _llm.get("provider", "endpoint")) or "endpoint").lower()
        _llm["provider"] = "local" if _provider == "local" else "endpoint"
        for _key in ("endpoint", "model", "api_key", "system_prompt",
                     "gguf_repo", "gguf_file", "gguf_path"):
            if _key in _sent:
                _llm[_key] = str(_sent.get(_key) or "")
        # Prompt style is a closed set, and an unknown value must not silently become
        # one of the two: "auto" reads the model name, which is the answer that stays
        # right when the model is changed and this field is not.
        if "prompt_style" in _sent:
            _style = str(_sent.get("prompt_style") or "auto").strip().lower()
            _llm["prompt_style"] = _style if _style in _LLM_PROMPT_STYLES else "auto"
        # Fallback behaviour is a closed set too, and it decides whether several GB of
        # NMT weights are ever loaded — an unrecognised value must resolve to "nmt", the
        # reading under which a declined caption still gets translated.
        if "fallback" in _sent:
            _llm["fallback"] = _llm_resolve_fallback(_sent.get("fallback"))
        if "retry_on_reject" in _sent:
            _llm["retry_on_reject"] = bool(_sent.get("retry_on_reject"))
        # n_gpu_layers is "auto" or an int, so it is kept as a string-or-number
        # rather than coerced — resolve_gpu_layers() interprets it at load time.
        if "n_gpu_layers" in _sent:
            _llm["n_gpu_layers"] = _sent["n_gpu_layers"] if _sent["n_gpu_layers"] not in ("", None) else "auto"
        if "max_tokens" in _sent:
            _llm["max_tokens"] = coerce_int(_sent.get("max_tokens"), 160, lo=16, hi=1024)
        if "n_ctx" in _sent:
            _llm["n_ctx"] = coerce_int(_sent.get("n_ctx"), 2048, lo=srv._LLM_MIN_N_CTX, hi=32768)
        if "timeout_ms" in _sent:
            _llm["timeout_ms"] = coerce_int(_sent.get("timeout_ms"), 8000, lo=500, hi=120000)
        if "warmup_timeout_ms" in _sent:
            _llm["warmup_timeout_ms"] = coerce_int(_sent.get("warmup_timeout_ms"), 180000, lo=1000, hi=900000)
        if "keep_alive" in _sent:
            _llm["keep_alive"] = _sent["keep_alive"]
        # The LLM's own context window; the top-level one stays the NMT models'.
        if "context_window" in _sent:
            _llm["context_window"] = coerce_int(_sent.get("context_window"), 1, lo=1, hi=5)
        _llm_before = dict(srv.config.get("live_translation", {}).get("llm", {}) or {})
        srv.config["live_translation"]["llm"] = _llm
        # Only a change that affects which weights are resident forces a reload —
        # the in-process load costs seconds (minutes on a cold CUDA box), and the
        # system prompt is applied per caption, so re-reading it is free.
        _reload_keys = ("provider", "gguf_repo", "gguf_file", "gguf_path",
                        "n_gpu_layers", "n_ctx")
        if any(_llm_before.get(k) != _llm.get(k) for k in _reload_keys):
            try:
                srv.unload_local_llm()
            except Exception:
                pass  # a failed unload must not fail the save

    # Save translation alternatives count to corrections config
    if "translation_count" in data:
        srv.config.setdefault("corrections", {}).setdefault("n_best_alternatives", {})["translation_count"] = coerce_int(data.get("translation_count"), 3, lo=1, hi=10)

    srv.save_config(srv.config)

    # Push to config queue for hot-reload (so transcription subprocess picks up translation_method changes)
    if srv.config_queue:
        try:
            srv.config_queue.put({"type": "config_update", "config": srv._config_snapshot()})
        except (OSError, ValueError):
            pass

    # Handle model loading/unloading based on enabled state
    now_enabled = srv.config["live_translation"].get("enabled", False)
    new_model = srv.config["live_translation"].get("translation_model", "")
    new_use_gpu = srv.config["live_translation"].get("use_gpu", True)
    new_method = srv.config["live_translation"].get("translation_method", "nllb")
    new_use_fp16 = srv.config["live_translation"].get("use_fp16", False)
    new_use_ct2 = srv.config["live_translation"].get("use_ctranslate2", False)

    # fp16 and the CT2 backend are applied at model load, so a change needs a reload.
    model_changed = (old_model != new_model or old_use_gpu != new_use_gpu
                     or old_use_fp16 != new_use_fp16 or old_use_ct2 != new_use_ct2)
    method_changed = old_method != new_method
    using_whisper = new_method in ("whisper_translate", "whisper_forced_lang")

    if not now_enabled and was_enabled:
        # Translation just disabled - unload model
        threading.Thread(target=srv.unload_live_translation_model, daemon=True).start()
    elif using_whisper and not (old_method in ("whisper_translate", "whisper_forced_lang")):
        # Switched to Whisper method — unload NLLB model (not needed)
        threading.Thread(target=srv.unload_live_translation_model, daemon=True).start()
    elif now_enabled and not using_whisper and (not was_enabled or model_changed or method_changed):
        # Using NLLB: translation just enabled, model/GPU/method changed - reload model
        # Skip eager loading if this machine serves remote clients (Machine B) —
        # model will be loaded when Machine A starts transcription via /api/translate/preload
        _remote = srv.config.get("live_translation", {}).get("remote", {}) or {}
        _offload_no_local = (bool(_remote.get("enabled") and _remote.get("endpoint"))
                             and _remote.get("fallback", "skip") == "skip")
        if srv._trusted_translation_clients:
            if was_enabled and (model_changed or method_changed):
                # Model changed — unload old one, new one loads on next request/preload
                threading.Thread(target=srv.unload_live_translation_model, daemon=True).start()
        elif _offload_no_local:
            # Offloading with fallback=skip: this machine never runs a local NLLB
            # model (Machine B does the translating), so don't download/load one —
            # this is what avoids downloading the model on both machines.
            if was_enabled:
                threading.Thread(target=srv.unload_live_translation_model, daemon=True).start()
        else:
            def reload_translation_model():
                if was_enabled:
                    srv.unload_live_translation_model()
                use_gpu = srv.config.get("live_translation", {}).get("use_gpu", srv.config.get("performance", {}).get("use_gpu", True))
                model_id = srv.config["live_translation"].get("translation_model")
                try:
                    srv.get_live_translation_model(use_gpu, model_id)
                except _model_disk.ModelUnavailable as e:
                    # The operator's to fix in the Model Manager, not a crash.
                    print(f"[LIVE-TRANSLATION] {e}", flush=True)
                except OSError as e:
                    # A native library the machine cannot load (STT-2Y) is the
                    # operator's to fix; anything else still reaches Sentry.
                    problem = _environment_problem(e)
                    if problem is None:
                        raise
                    print(f"[LIVE-TRANSLATION] {problem} ({e})", flush=True)
            threading.Thread(target=reload_translation_model, daemon=True).start()

    # Clear cache on model or method change (stale tokenizer/model).
    # Don't clear on language change — stale-lang fallback keeps old translations.
    if model_changed or method_changed:
        srv.get_translation_cache().clear()

    # Target-language change: route through the shared helper (same as
    # /api/language) so TTS voice, the client display reset, AND a paired remote's
    # config all update — not just the translated text. Config still holds the OLD
    # language here (excluded from the merge loop above), so old!=new fires.
    if "target_language" in data and data["target_language"] != old_target_lang \
            and supported_target(data["target_language"], new_method):
        _apply_translation_language_switch(data["target_language"])

    # Settings changes are recorded by save_config via
    # _sync_session_meta_from_config. What that can't know is what the REMOTE is
    # now running, so an offload change still triggers a re-probe.
    _meta_changes = _session_meta_changed_keys(_meta_before, srv._current_session_meta())
    if any(k.startswith(("mt.offloaded", "mt.remote.")) for k in _meta_changes):
        srv._reprobe_remote_provenance_async()

    return srv.jsonify({
        "success": True,
        "message": "Translation settings saved. Changes take effect immediately."
    })


def _apply_transcription_language_switch(new_language):
    """Set the live transcription language and hot-reload the transcription
    subprocess. Shared by /api/transcription/language and /api/language so the
    two can't drift. Returns the previous language."""
    old_language = srv.config.get("audio", {}).get("language", "auto")
    if "audio" not in srv.config:
        srv.config["audio"] = {}
    srv.config["audio"]["language"] = new_language
    srv.save_config(srv.config)
    if srv.config_queue:
        try:
            srv.config_queue.put({"type": "config_update", "config": srv._config_snapshot()})
        except (OSError, ValueError):
            pass
    # The switch is recorded in the session's provenance by save_config above,
    # via _sync_session_meta_from_config.
    #
    # Say plainly when nothing changed. A fixed-language button pressed while
    # already in that language is a legitimate no-op, and logging it as
    # "Hot-switched language: ru -> ru" reads as a switch that happened — which is
    # indistinguishable from a press that failed when you're reading the log
    # afterwards trying to tell those two apart.
    if old_language == new_language:
        print(f"[TRANSCRIPTION] Language already {new_language}, no change")
    else:
        print(f"[TRANSCRIPTION] Hot-switched language: {old_language} -> {new_language}")
    return old_language


def _apply_translation_language_switch(new_language):
    """Switch the live-translation target language and fan out every side effect:
    TTS voice/model swap, transcription-subprocess reload, remote Machine B
    propagation, and the language_switched client event. Shared by
    /api/translation/language and /api/language so both stay in lock-step —
    critically, so a paired Machine B is always notified. Caller must have
    validated ``new_language`` is in NLLB_LANG_CODES.

    Returns (old_language, new_tts_voice, backend)."""
    old_language = srv.config.get("live_translation", {}).get("target_language", "en")
    if "live_translation" not in srv.config:
        srv.config["live_translation"] = {}
    srv.config["live_translation"]["target_language"] = new_language

    # Auto-switch TTS voice/model to match the new language
    new_tts_voice = None
    tts_section = srv.config["live_translation"].setdefault("tts", {})

    if old_language != new_language:
        new_tts_voice = srv._switch_tts_voice_for_language(tts_section, old_language, new_language)

    srv.save_config(srv.config)

    # Push to config queue so transcription subprocess picks up the new target language
    if srv.config_queue:
        try:
            srv.config_queue.put({"type": "config_update", "config": srv._config_snapshot()})
        except (OSError, ValueError):
            pass

    # Propagate language change to remote Machine B so its TTS/display/config also updates
    if old_language != new_language:
        _remote_ep = srv._get_remote_endpoint_safe()
        if _remote_ep:
            try:
                srv._peer_request("POST", _remote_ep, "/api/translate/language",
                              json={"target_language": new_language}, timeout=5)
            except Exception as _e:
                print(f"[HOT-SWITCH] Could not notify remote server of language change: {_e}")

    # The switch is recorded in the session's provenance by save_config above,
    # so a transcript that changed target language mid-service doesn't read as
    # though it were that language all along. The per-row translation_language
    # column shows which rows went where; provenance shows when and from what.

    # Don't clear cache — old segments keep their cached translations (stale-lang fallback).
    # Only new segments will be translated to the new language.
    language_name = TRANSLATION_LANGUAGES.get(new_language, new_language)
    # Distinguish a real switch from a no-op, for the same reason as the
    # transcription helper: otherwise the log can't tell "already there" from
    # "the press never took effect".
    if old_language == new_language:
        print(f"[LIVE-TRANSLATION] Language already {new_language} ({language_name}), no change")
    else:
        print(f"[LIVE-TRANSLATION] Hot-switched language: {old_language} -> {new_language} ({language_name})")

    # Notify clients so they can cleanly reset their display
    srv.socketio.emit("language_switched", {
        "old_language": old_language,
        "new_language": new_language,
        "language_name": language_name,
    })

    return old_language, new_tts_voice, tts_section.get("backend", tts_backends.DEFAULT_BACKEND)


def hot_switch_translation_language():
    """Hot-switch target language without restart - clears cache and re-translates.

    Accepts JSON body, form body, or query string (see stt/http_params.py)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params()
    new_language = data.get("target_language")

    if not new_language:
        srv._note_access_detail(
            f"rejected: no target_language field (json={len(srv.request.get_json(silent=True) or {})} "
            f"form={len(srv.request.form)} query={len(srv.request.args)})"
        )
        return srv.jsonify({"success": False, "error": "target_language required"}), 400

    _active_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
    if not supported_target(new_language, _active_method):
        srv._note_access_detail(f"rejected: target_language={new_language} unsupported by {_active_method}")
        return srv.jsonify({"success": False, "error": f"Invalid language: {new_language}"}), 400

    old_language, new_tts_voice, backend = _apply_translation_language_switch(new_language)
    srv._note_access_detail(
        f"translation {old_language}->{new_language} "
        f"{'changed' if old_language != new_language else 'unchanged'}")

    language_name = TRANSLATION_LANGUAGES.get(new_language, new_language)
    result = {
        "success": True,
        "changed": old_language != new_language,
        "message": (f"Switched to {language_name}. Translations will update shortly."
                    if old_language != new_language
                    else f"Already set to {language_name}; nothing changed."),
        "old_language": old_language,
        "new_language": new_language,
        "language_name": language_name,
    }
    if new_tts_voice:
        result["tts_voice"] = new_tts_voice
        result["tts_backend"] = backend
    return srv.jsonify(result)


def get_translation_status():
    """Check if translation is active and model loaded"""
    trans_config = srv.config.get("live_translation", {})
    caller_ip = srv.request.remote_addr
    is_local = srv.check_ip_whitelist()
    is_paired = srv._paired_client_ok()

    # Collect active remote clients (last seen within 60s) and prune stale ones
    with srv._translation_clients_lock:
        now = time.time()
        active = {ip: ts for ip, ts in srv._translation_clients.items() if now - ts < 60}
        srv._translation_clients.clear()
        srv._translation_clients.update(active)

    remote_cfg = trans_config.get("remote", {})
    remote_active = bool(remote_cfg.get("enabled") and remote_cfg.get("endpoint"))

    # Show Whisper model when using Whisper translation methods
    _method = trans_config.get("translation_method", "nllb")
    _using_whisper = _method in ("whisper_translate", "whisper_forced_lang")
    # An LLM session must not be described by the NMT fields. A paired machine reads
    # this endpoint to record what actually translated its captions, and reporting
    # the standby NMT model there put "google/madlad400-3b-mt, device: cpu" into a
    # transcript whose captions came from a GGUF on the GPU.
    _llm_cfg = trans_config.get("llm") or {}
    _using_llm = _method == "llm"
    _llm_local = _uses_local_llm(trans_config)
    if _using_whisper:
        _status_model = "whisper/" + srv.config.get("model", {}).get("whisper", {}).get("model", "whisper")
    elif _using_llm:
        _status_model = ((_llm_cfg.get("gguf_file") or _llm_cfg.get("gguf_repo"))
                         if _llm_local else _llm_cfg.get("model")) or "llm"
    else:
        _status_model = trans_config.get("translation_model", "facebook/nllb-200-distilled-600M")

    # Effective precision the local model actually loaded at (fp16/fp32), probed
    # off the live model; null when no local model is loaded (e.g. this box only
    # offloads). Distinct from the use_fp16 config flag (intent vs reality).
    _model_dtype = None
    try:
        if srv._live_translation_model is not None:
            _model_dtype = str(next(srv._live_translation_model.parameters()).dtype).replace("torch.", "")
    except Exception:
        pass

    result = {
        "success": True,
        "enabled": trans_config.get("enabled", False),
        "target_language": trans_config.get("target_language", "en"),
        "target_language_name": TRANSLATION_LANGUAGES.get(
            trans_config.get("target_language", "en"), "English"
        ),
        "model_loaded": (srv._local_llm is not None if _llm_local else True)
        if (remote_active or _using_whisper or _using_llm) else srv.is_live_translation_model_loaded(),
        "model_loading": False if (remote_active or _using_whisper or _using_llm) else srv.is_live_translation_model_loading(),
        "translation_model": _status_model,
        "translation_method": _method,
        "remote_active": remote_active,
        "remote_endpoint": remote_cfg.get("endpoint", "") if remote_active else "",
        "remote_reachable": srv._check_remote_reachable(srv._get_remote_endpoint_safe()) if remote_active else None,
        "remote_fallback": remote_cfg.get("fallback", "skip"),
        # Whether the "fall back to local translation" choice can actually be
        # honoured. It silently becomes "skip" when no local model is on disk,
        # and both look the same on screen: untranslated captions. Reported so
        # the page can say so before a service rather than during one. null when
        # the choice is not in play (not offloading, or set to skip).
        "local_fallback_ready": srv._local_fallback_ready() if (
            remote_active and remote_cfg.get("fallback", "skip") == "local") else None,
        "cache_size": srv.get_translation_cache().get_size(),
        "is_transcription_running": srv.transcription_state.get("running", False),
        # Device the local NLLB model actually landed on ('cuda'/'mps'/'cpu',
        # null until loaded). 'cpu' on a machine meant to accelerate is the
        # classic cause of seconds-per-sentence translations.
        "model_device": srv._llm_device_label() if _using_llm else (
            srv._live_translation_device if not (remote_active or _using_whisper) else None),
        # EMA of local NLLB per-translation latency (ms); null until a local
        # translation has run. High values flag the seconds-per-sentence problem.
        "local_translate_ms_ema": round(srv._local_translate_ms_ema, 1) if srv._local_translate_ms_ema is not None else None,
        # EMA of the offloaded round-trip latency (ms) this machine sees when it
        # sends a translation to the remote (network + remote inference); null
        # until an offloaded translation has run.
        "remote_translate_ms_ema": round(srv._remote_translate_ms_ema, 1) if srv._remote_translate_ms_ema is not None else None,
        # Server-side offload cache stats (size/hits/misses/hit_rate) — how much
        # the offloaded-translation cache is saving on this box.
        "server_cache": srv.get_server_text_cache().get_stats(),
        # Precision: intended (config flag) vs actually loaded (probed above).
        "use_fp16": None if _using_llm else bool(trans_config.get("use_fp16", False)),
        "model_dtype": _model_dtype,
        # Inference backend: intended (config) vs actually loaded. A paired
        # Machine A reads these to show what this offload box will run with.
        "use_ctranslate2": None if _using_llm else bool(trans_config.get("use_ctranslate2", False)),
        "ct2_compute_type": None if _using_llm else trans_config.get("ct2_compute_type", "auto"),
        "is_ctranslate2": None if _using_llm else (
            bool(srv._live_translation_is_ct2) if not (remote_active or _using_whisper) else None),
        # What an LLM session is actually running, so a paired machine records the
        # model that translated rather than the NMT model standing by.
        "llm_provider": (_llm_cfg.get("provider") or "endpoint") if _using_llm else None,
        "llm_model": _status_model if _using_llm else None,
        # Why a local model is not translating, when it is not. Printed once to a console
        # that scrolls on, so it is kept here for the status page and for a support helper.
        "llm_load_error": (srv._local_llm_state().get("error") if (_using_llm and _llm_local) else None),
        "llm_loaded": (srv.is_local_llm_loaded() if (_using_llm and _llm_local) else None),
        "llm_device": (srv._llm_device_label() if (_using_llm and _llm_local) else None),
        "llm_endpoint": (_llm_cfg.get("endpoint") or "") if (_using_llm and not _llm_local) else None,
        # ...and *how* it runs it. On an offloaded session these settings live only
        # on this box, so without them the paired machine's transcript records which
        # model translated but nothing about the configuration that shaped every
        # caption — the prompt above all, which is the tuning surface. A service
        # recorded that way cannot be replayed against a changed setting later,
        # because nobody can say what the setting used to be.
        "llm_max_tokens": coerce_int(_llm_cfg.get("max_tokens"), 160, lo=16, hi=1024) if _using_llm else None,
        "llm_n_ctx": (coerce_int(_llm_cfg.get("n_ctx"), 2048, lo=srv._LLM_MIN_N_CTX, hi=32768)
                      if (_using_llm and _llm_local) else None),
        "llm_retry_on_reject": srv._llm_retry_enabled(_llm_cfg) if _using_llm else None,
        "llm_fallback": ((_llm_cfg.get("fallback") or "nmt").strip().lower()
                         if _using_llm else None),
        "llm_context_window": _effective_context_window(trans_config) if _using_llm else None,
        # The effective prompt, built exactly as the caption path builds it — not the
        # configured value, which is usually blank and says nothing about what was sent.
        "llm_system_prompt": (_llm_system_prompt(
            _llm_cfg.get("system_prompt") or _DEFAULT_LLM_SYSTEM_PROMPT,
            trans_config.get("target_language"), TRANSLATION_LANGUAGES) if _using_llm else None),
    }

    # Only expose sensitive info (clients, pairs) to local/whitelisted or paired callers
    if is_local or is_paired:
        pending = [
            {"ip": ip, "code": v["code"]}
            for ip, v in list(srv._pending_pair_requests.items())
            if time.time() < v["expires"]
        ]
        result["remote_clients"] = list(active.keys())
        # Same clients with last-seen age (seconds) — a paired A that heartbeats
        # while transcribing keeps a small age here even during silence.
        result["remote_clients_detail"] = [
            {"ip": ip, "age_s": round(now - ts),
             # None until the client has heartbeated; the UI falls back to 80.
             "port": srv._translation_client_ports.get(ip)}
            for ip, ts in active.items()]
        result["trusted_clients"] = list(srv._trusted_translation_clients)
        # Which settings a paired Machine A has actually taken over. Being paired
        # is not the same as being controlled — A pushes a model only when its
        # picker names one, and a language only when it switches one — so B's
        # settings page locks these and leaves everything else editable.
        result["a_pushed"] = sorted(k for k, v in srv._a_pushed.items() if v)
        # Where each paired client's own UI lives, so this machine can link back
        # to one that is paired but idle — the durable half of the port learned at
        # pairing. Only the paired IPs, so an unpaired stale entry cannot leak.
        result["trusted_client_ports"] = {
            ip: srv._translation_client_ports[ip]
            for ip in srv._trusted_translation_clients if ip in srv._translation_client_ports}
        # Which paired machines authenticate with a token rather than by address
        # alone — the addresses, never the fingerprints. An operator can see at a
        # glance whether a pairing has upgraded yet.
        result["token_authenticated_clients"] = sorted(set(srv._pair_tokens().values()))
        result["pending_pairs"] = pending
    else:
        result["remote_clients"] = []
        result["remote_clients_detail"] = []
        result["trusted_clients"] = []
        result["a_pushed"] = []
        result["pending_pairs"] = []

    # Every page polls this endpoint every five seconds, which makes it the one place a
    # caption-path fault can reach an operator while the service is still running. A
    # missing LLM runtime is exactly that: captions keep flowing, with HTTP 200, in the
    # source language, and nothing on screen said so.
    result["degraded"] = srv.llm_runtime_warning()

    return srv.jsonify(result)


def clear_translation_cache():
    """Clear the translation cache"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    srv.get_translation_cache().clear()
    return srv.jsonify({
        "success": True,
        "message": "Translation cache cleared"
    })


def get_transcription_language():
    """Get current transcription language
    Example: GET /api/transcription/language"""
    language = srv.config.get("audio", {}).get("language", "auto")
    return srv.jsonify({
        "success": True,
        "language": language
    })


def hot_switch_transcription_language():
    """Hot-switch transcription language without restart

    Accepts the parameter as a JSON body, form-encoded body, or query string, so a
    control surface that doesn't set Content-Type isn't rejected as though it sent
    nothing (see stt/http_params.py).
    Example: POST /api/transcription/language {"language": "en"}
    Example: POST /api/transcription/language?language=auto"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params()
    new_language = data.get("language")

    if not new_language:
        srv._note_access_detail(
            f"rejected: no language field (json={len(srv.request.get_json(silent=True) or {})} "
            f"form={len(srv.request.form)} query={len(srv.request.args)})"
        )
        return srv.jsonify({"success": False, "error": "language required"}), 400

    old_language = _apply_transcription_language_switch(new_language)
    changed = old_language != new_language
    srv._note_access_detail(
        f"transcription {old_language}->{new_language} {'changed' if changed else 'unchanged'}")

    return srv.jsonify({
        "success": True,
        "changed": changed,
        "message": (f"Transcription language switched to {new_language}. Takes effect on next audio chunk."
                    if changed else f"Transcription language was already {new_language}; nothing changed."),
        "old_language": old_language,
        "new_language": new_language
    })


def get_all_languages():
    """Get current transcription and translation languages
    Example: GET /api/language"""
    transcription_lang = srv.config.get("audio", {}).get("language", "auto")
    translation_lang = srv.config.get("live_translation", {}).get("target_language", "en")
    translation_name = TRANSLATION_LANGUAGES.get(translation_lang, translation_lang)

    return srv.jsonify({
        "success": True,
        "transcription": transcription_lang,
        "translation": translation_lang,
        "translation_name": translation_name
    })


def hot_switch_all_languages():
    """Hot-switch both transcription and translation languages.

    Accepts JSON body, form body, or query string (see stt/http_params.py), and
    reports per-field whether the value actually changed — a surface that sends a
    fixed language on every press needs to distinguish "already there" from
    "didn't work".
    Example: POST /api/language {"transcription": "en", "translation": "es"}
    Example: POST /api/language?transcription=auto&translation=fr"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params()

    transcription_lang = data.get("transcription")
    translation_lang = data.get("translation")

    if not transcription_lang and not translation_lang:
        # Record which sources were present but empty-handed. A surface whose body
        # didn't arrive as expected looks identical to one that sent nothing at
        # all; the counts distinguish them. Counts only — the values can include
        # ?key=<access_token> from the query string.
        srv._note_access_detail(
            "rejected: no language fields "
            f"(json={len(srv.request.get_json(silent=True) or {})} "
            f"form={len(srv.request.form)} query={len(srv.request.args)})"
        )
        return srv.jsonify({"success": False, "error": "At least one of 'transcription' or 'translation' required"}), 400

    # Validate the translation language before mutating anything, so a bad value
    # can't leave transcription switched but translation rejected.
    _active_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
    if translation_lang and not supported_target(translation_lang, _active_method):
        srv._note_access_detail(f"rejected: translation={translation_lang} unsupported by {_active_method}")
        return srv.jsonify({"success": False, "error": f"Invalid translation language: {translation_lang}"}), 400

    results = {}

    # Delegate to the same helpers the dedicated single-language routes use, so
    # every side effect (TTS voice, subprocess reload, remote Machine B
    # propagation, client event) fires identically no matter which route is hit.
    if transcription_lang:
        old_trans = _apply_transcription_language_switch(transcription_lang)
        results["transcription"] = {
            "old": old_trans,
            "new": transcription_lang,
            "changed": old_trans != transcription_lang,
        }

    if translation_lang:
        old_target, _tts_voice, _backend = _apply_translation_language_switch(translation_lang)
        results["translation"] = {
            "old": old_target,
            "new": translation_lang,
            "language_name": TRANSLATION_LANGUAGES.get(translation_lang, translation_lang),
            "changed": old_target != translation_lang,
        }

    # Top-level `changed` so a surface can tell "applied" from "already there"
    # without inspecting each field. Both are successes; only a non-2xx is not.
    any_changed = any(r.get("changed") for r in results.values())
    srv._note_access_detail("; ".join(
        f"{field} {r['old']}->{r['new']} {'changed' if r.get('changed') else 'unchanged'}"
        for field, r in results.items()
    ) or "no fields applied")
    return srv.jsonify({
        "success": True,
        "changed": any_changed,
        "message": ("Language settings updated. Changes take effect immediately."
                    if any_changed else "Already set to the requested languages; nothing changed."),
        "changes": results
    })


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/translation/settings", methods=["GET"])(get_translation_settings)
    app.route("/api/translation/settings", methods=["POST"])(save_translation_settings)
    app.route("/api/translation/language", methods=["POST"])(hot_switch_translation_language)
    app.route("/api/translation/status", methods=["GET"])(get_translation_status)
    app.route("/api/translation/clear-cache", methods=["POST"])(clear_translation_cache)
    app.route("/api/transcription/language", methods=["GET"])(get_transcription_language)
    app.route("/api/transcription/language", methods=["POST"])(hot_switch_transcription_language)
    app.route("/api/language", methods=["GET"])(get_all_languages)
    app.route("/api/language", methods=["POST"])(hot_switch_all_languages)
