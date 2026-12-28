"""Translating and summarising for a paired machine.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import functools
import random
import secrets
import threading
import time

from stt import pair_tokens as _pair_tokens_mod
from stt.coercion import coerce_float, coerce_int
from stt.llm_priority import KIND_CAPTION as _ACT_CAPTION, KIND_HEARTBEAT as _ACT_HEARTBEAT
from stt.llm_translate import (
    DEFAULT_SYSTEM_PROMPT_TEMPLATE as _DEFAULT_LLM_SYSTEM_PROMPT,
    build_system_prompt as _llm_system_prompt,
    looks_like_reasoning_model as _llm_looks_like_reasoning,
    resolve_prompt_style as _llm_prompt_style,
    uses_local_llm as _uses_local_llm,
    uses_system_prompt as _llm_uses_system_prompt,
)
from stt.nllb_catalog import TRANSLATION_LANGUAGES, supported_target
from stt.peer_load import LOAD_KEY as _PEER_LOAD_KEY
from stt.translation_utils import should_cache_translation as _should_cache_translation

srv: Any = None


def _tracks_peer_work(view):
    """Count a paired machine's request as work in progress while it runs."""
    @functools.wraps(view)
    def _wrapped(*args, **kwargs):
        with srv._peer_work.working():
            return view(*args, **kwargs)
    return _wrapped


@_tracks_peer_work
def translate_remote():
    """Remote translation endpoint — called by a paired machine (Machine A).
    Body JSON: {text, source_lang, target_lang, return_extras, num_alternatives}
    Returns: {translated_text, confidence?, alternatives?}
    """
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"success": False, "error": "Not paired. Use the pairing flow in the Translations tab."}), 403

    data = srv.request.get_json() or {}
    text = data.get("text", "").strip()
    if not text:
        return srv.jsonify({"success": True, "translated_text": "", "confidence": None, "alternatives": []}), 200

    srv._register_translation_client(client_ip)

    cfg = srv.config.get("live_translation", {})
    # A caption is short; anything large here is a malformed or runaway payload. Reject
    # it before the model sees it and — just as important — before it becomes a
    # TextTranslationCache key, which holds the full text for up to server_cache_size
    # entries.
    _max_chars = coerce_int((cfg.get("remote", {}) or {}).get("max_text_chars"), 8000, lo=200, hi=1000000)
    if len(text) > _max_chars:
        return srv.jsonify({"success": False,
                        "error": f"Text too long: {len(text)} chars exceeds the {_max_chars}-char limit."}), 413

    # Caption work about to happen: the summariser must not take the generation lock now.
    # Recorded after the rejections above so a malformed payload cannot hold a summary back.
    srv._peer_activity.record(client_ip, _ACT_CAPTION, time.time())

    source_lang = data.get("source_lang", cfg.get("source_language", "auto"))
    target_lang = data.get("target_lang", cfg.get("target_language", "en"))
    return_extras = bool(data.get("return_extras", False))
    num_alternatives = coerce_int(data.get("num_alternatives"), 0, lo=0, hi=10)
    # Use generation_params from request (Machine A's settings) if provided
    generation_params = data.get("generation_params")

    # Server-side text cache: on the simple offload path (no extras) skip the
    # model for repeated identical requests. Only the hot path is cached —
    # extras/alternatives requests carry confidence data we don't want to stale.
    _cache_on = (not return_extras and num_alternatives == 0
                 and (cfg.get("remote", {}) or {}).get("server_cache_enabled", True))
    # Every generation param that changes the output is part of the cache key,
    # so e.g. a length_penalty change doesn't serve stale results.
    _gp = generation_params or cfg.get("generation_params", {}) or {}
    _cache_kw = {
        "length_penalty": coerce_float(_gp.get("length_penalty"), 1.0),
        "no_repeat_ngram_size": coerce_int(_gp.get("no_repeat_ngram_size"), 0),
        "repetition_penalty": coerce_float(_gp.get("repetition_penalty"), 1.0),
    }
    _num_beams = coerce_int(_gp.get("num_beams"), 2)
    if _cache_on:
        try:
            _hit = srv.get_server_text_cache().get(text, source_lang, target_lang, _num_beams, **_cache_kw)
            if _hit is not None:
                return srv.jsonify({"success": True, "translated_text": _hit.get("text", text),
                                "confidence": None, "alternatives": [],
                                **_mt_reply_fields(_hit.get("mt_engine"), _hit.get("mt_model"))})
        except Exception:
            pass  # cache must never break translation

    # local_only: we are the translation SERVER for this request — translate
    # locally and never re-offload, even if this machine is itself configured to
    # offload elsewhere (prevents chaining loops).
    result = srv.translate_live_text(text, source_lang, target_lang,
                                 return_extras=return_extras,
                                 num_alternatives=num_alternatives,
                                 generation_params=generation_params,
                                 local_only=True)
    # Which leg answered, so the peer can record it per caption (see
    # stt.session_meta.peer_provenance). Read on this thread, straight after.
    _mt_eng, _mt_lbl = srv.last_mt_label()
    _mt_fields = _mt_reply_fields(_mt_eng, _mt_lbl)

    if return_extras and isinstance(result, dict):
        return srv.jsonify({
            "success": True,
            "translated_text": result.get("text", text),
            "confidence": result.get("confidence"),
            "alternatives": result.get("alternatives", []),
            **_mt_fields,
        })

    translated = result if isinstance(result, str) else text
    # Skip caching a failed/echoed translation (would pin an untranslated answer).
    if _cache_on and isinstance(result, str) and _should_cache_translation(text, translated):
        try:
            srv.get_server_text_cache().set(text, source_lang, target_lang, _num_beams,
                                        {"text": translated, **_mt_fields}, **_cache_kw)
        except Exception:
            pass
    return srv.jsonify({"success": True, "translated_text": translated, "confidence": None, "alternatives": [],
                    **_mt_fields})


def _mt_reply_fields(engine, label):
    """The provenance fields of an /api/translate reply; absent when unknown."""
    out = {}
    if engine:
        out["mt_engine"] = engine
        if label:
            out["mt_model"] = label
    return out


@_tracks_peer_work
def summarize_remote():
    """Run one summarisation prompt on this machine's model, for a paired machine.

    The counterpart to /api/translate, and paired the same way: the machine that records the
    services is usually not the machine that holds the model, and it has no other way to
    reach one. A generic prompt runner is a wider door than caption translation, so it is
    bearer-token gated exactly as its neighbour is and never reachable by address alone
    outside an established pairing.

    Returns 503 while captions are queued here. The caller cannot see this machine's
    backlog, so the decision to defer belongs on this side of the wire — and live captions
    win it every time.
    """
    if not srv._paired_client_ok():
        return srv.jsonify({"success": False,
                        "error": "Not paired. Use the pairing flow in the Translations tab."}), 403

    data = srv.request.get_json() or {}
    system_prompt = (data.get("system") or "").strip()
    user_text = (data.get("user") or "").strip()
    if not user_text:
        return srv.jsonify({"success": False, "error": "Nothing to summarise"}), 400

    # A sermon chunk is sized to a context window; anything past this is a runaway payload
    # rather than a part of a service, and it would be this machine's memory it ran through.
    if len(user_text) + len(system_prompt) > 200_000:
        return srv.jsonify({"success": False, "error": "Prompt too long"}), 413

    llm_cfg = (srv.config.get("live_translation", {}) or {}).get("llm") or {}
    kind, detail = srv._sermon_llm_target(llm_cfg)
    # Never bounce the request onward: a peer asking a peer is a loop, and the caller asked
    # this machine because this is the one holding the model.
    if kind not in ("local", "endpoint"):
        return srv.jsonify({"success": False,
                        "error": detail if kind is None else "no model on this machine"}), 503

    _defer = srv._summarise_defer_reason()
    if _defer:
        return srv.jsonify({"success": False, "busy": True,
                        "error": f"{_defer}; try again shortly."}), 503

    # Deliberately NOT _register_translation_client here. A summarise request is not
    # caption work, and recording it kept the caller "active" for the 60s window
    # /api/translate/unload scans — so this machine refused to release its model because
    # of the summariser that had just asked for it.
    max_tokens = coerce_int(data.get("max_tokens"), 220, lo=16, hi=4096)
    try:
        text = srv._sermon_llm_generate(system_prompt, user_text, max_tokens, llm_cfg)
    except srv._SermonUnavailable as e:
        # The caller cannot read this machine's log, so what this machine knows has to travel
        # back over the wire or it is lost. Uncaught, this became a 500 and the caller
        # reported a network fault for a model that would not run.
        print(f"[SERMON] refusing a peer request: {e}", flush=True)
        return srv.jsonify({"success": False, "busy": False, "error": str(e)}), 503
    if not text:
        return srv.jsonify({"success": False, "busy": False,
                        "error": "the model returned nothing"}), 502
    return srv.jsonify({"success": True, "text": text, "model": srv._sermon_model_label(llm_cfg)})


def translate_unload():
    """Remote unload — called by a paired Machine A to ask this machine to unload its translation model.
    Only unloads if no other trusted clients have been active in the last 60 seconds."""
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"error": "Not paired"}), 403

    # Only unload if no other trusted clients are actively translating
    active_others = []
    now = time.time()
    with srv._translation_clients_lock:
        for ip, last_seen in srv._translation_clients.items():
            if ip != client_ip and (now - last_seen) < 60:
                active_others.append(ip)

    if active_others:
        return srv.jsonify({"success": False, "reason": "Other clients still active", "active": len(active_others)})

    # Free whichever engine is actually resident. Checking only the NMT flag here
    # meant an LLM session reported "Model not loaded" and kept its GGUF for the
    # life of the process — Machine A logged that reply as a successful unload.
    unloaded = []
    if srv.is_live_translation_model_loaded():
        unloaded.append(("translation model", srv.unload_live_translation_model))
    if _uses_local_llm(srv.config.get("live_translation", {})) and srv.is_local_llm_loaded():
        unloaded.append(("LLM", srv.unload_local_llm))

    if not unloaded:
        return srv.jsonify({"success": True, "message": "Model not loaded"})

    import threading as _threading
    for _, _unload in unloaded:
        _threading.Thread(target=_unload, daemon=True).start()
    return srv.jsonify({"success": True,
                    "message": "Unloading " + " and ".join(name for name, _ in unloaded),
                    "unloaded": [name for name, _ in unloaded]})


def get_llm_prompt():
    """The built-in prompt template, and the prompt actually sent to the model.

    Worth exposing because neither is visible in the settings field: an empty
    field means the built-in template is used, "{language}" is substituted, and
    the configured target language is appended in any case. An operator tuning
    terminology is editing one input to a prompt they could not otherwise read.

    ``target`` overrides the configured target language so the page can preview
    the effect of a language switch before saving it.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    lt = srv.config.get("live_translation", {})
    llm_cfg = lt.get("llm") or {}
    target = (srv.request.args.get("target") or lt.get("target_language") or "en").strip()
    # A prompt passed here is previewed without being saved, so the page can show
    # what an unsaved edit would send.
    custom = srv.request.args.get("prompt")
    if custom is None:
        custom = llm_cfg.get("system_prompt") or ""

    # The resolved style, so the page can say the prompt is not sent at all rather
    # than letting an operator tune a field the configured model never reads.
    _is_local = (llm_cfg.get("provider") or "endpoint").strip().lower() == "local"
    style = _llm_prompt_style(
        llm_cfg.get("prompt_style"),
        llm_cfg.get("gguf_repo") if _is_local else llm_cfg.get("model"),
        llm_cfg.get("gguf_file") if _is_local else None,
        llm_cfg.get("gguf_path") if _is_local else None)

    return srv.jsonify({
        "success": True,
        "default_template": _DEFAULT_LLM_SYSTEM_PROMPT,
        "is_custom": bool((custom or "").strip()),
        "prompt_style": style,
        "uses_system_prompt": _llm_uses_system_prompt(style),
        "target_language": target,
        "language_name": TRANSLATION_LANGUAGES.get(target, target),
        "effective": _llm_system_prompt(custom or _DEFAULT_LLM_SYSTEM_PROMPT,
                                        target, TRANSLATION_LANGUAGES),
    })


def test_llm_translation():
    """Translate one fixed caption with the submitted (not yet saved) LLM settings.

    Translating something real is the only check worth offering: it catches an
    unreachable endpoint, a wrong model name, a missing GGUF — and the failure that
    actually cost a service, a reasoning model that answers every caption with
    "Okay, let's tackle this translation request…". No connectivity probe reveals
    that one, which is why looks_like_reasoning_model() is reported here.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)
    llm_cfg = data.get("llm") if isinstance(data.get("llm"), dict) else data
    lt = srv.config.get("live_translation", {})
    target_lang = str(data.get("target_language") or lt.get("target_language") or "en")

    # A cold in-process load is far slower than a caption's budget, and this is an
    # explicit, operator-initiated action — so it gets the warm-up timeout, not the
    # caption one.
    timeout = coerce_float(llm_cfg.get("warmup_timeout_ms"),
                           coerce_float(lt.get("llm", {}).get("warmup_timeout_ms"), 180000),
                           lo=1000, hi=900000) / 1000.0

    # Clear a previous failed load so a corrected setting can actually be retried.
    if (llm_cfg.get("provider") or "").strip().lower() == "local":
        srv.unload_local_llm()

    source = "Да будет мир Твой, Господи, с нами всегда."
    started = time.time()
    try:
        clean, raw, extra = srv._translate_via_llm(source, "ru", target_lang,
                                               timeout_override=timeout,
                                               llm_cfg_override=llm_cfg,
                                               return_raw=True)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"})
    elapsed_ms = int((time.time() - started) * 1000)

    if raw is None:
        reason = extra if isinstance(extra, str) else None
        return srv.jsonify({"success": False,
                        "error": reason or "No output — check the model, endpoint and file path.",
                        "elapsed_ms": elapsed_ms})

    return srv.jsonify({
        "success": True,
        "source": source,
        "raw": raw,
        "translation": clean,
        "accepted": clean is not None,
        "reason": None if clean else "not a usable translation",
        "elapsed_ms": elapsed_ms,
        "reasoning_model": _llm_looks_like_reasoning(extra) if isinstance(extra, dict)
        else bool(_llm_looks_like_reasoning({"message": {"content": raw}})),
    })


def translate_preload():
    """Remote preload — called by a paired Machine A when it starts transcription.
    Loads the translation model in the background so it's ready for requests."""
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"error": "Not paired"}), 403

    cfg = srv.config.get("live_translation", {})
    if not cfg.get("enabled", False):
        return srv.jsonify({"success": False, "message": "Translation not enabled on this machine"})

    # Which engine to warm is this machine's business, not the client's — and it has
    # to be decided before the model-loaded checks below, which describe the NMT
    # model only. Asking them first meant an LLM box with the fallback resident
    # answered "already loaded" and warmed nothing.
    #
    # This route used to load the NMT model unconditionally: on an LLM box that is
    # the fallback, several GB for a model serving about one caption in a hundred,
    # while the model doing the work stayed cold. Loading is lazy, so the cost
    # landed on whoever spoke first — a measured service opened with six
    # untranslated captions, 56 seconds, while the GGUF loaded.
    method = (cfg.get("translation_method") or "nllb").strip().lower()
    if method in ("whisper_translate", "whisper_forced_lang"):
        return srv.jsonify({"success": True, "engine": "none", "loaded": False,
                        "message": "Whisper translates during transcription; nothing to preload"})

    if method == "llm":
        if (cfg.get("llm", {}) or {}).get("provider", "endpoint").strip().lower() != "local":
            return srv.jsonify({"success": True, "engine": "llm", "loaded": False,
                            "message": "LLM runs on another server; nothing to load here"})
        if srv.is_local_llm_loaded():
            return srv.jsonify({"success": True, "engine": "llm", "loaded": True,
                            "message": "LLM already loaded"})
        threading.Thread(target=srv._warm_local_llm, daemon=True).start()
        print(f"[PRELOAD] Warming the translation LLM for remote client {client_ip}...")
        return srv.jsonify({"success": True, "engine": "llm", "loaded": True,
                        "message": "Warming the translation LLM"})

    # Mark wanted BEFORE the early returns: a queued unload (quick stop->start)
    # would otherwise remove the model right after we ack "already loaded"
    srv._live_translation_model_wanted = True

    if srv.is_live_translation_model_loaded():
        return srv.jsonify({"success": True, "engine": "nmt", "message": "Model already loaded"})

    if srv.is_live_translation_model_loading():
        return srv.jsonify({"success": True, "engine": "nmt", "message": "Model already loading"})

    use_gpu = cfg.get("use_gpu", True)
    model_id = cfg.get("translation_model")

    def _preload():
        print(f"[PRELOAD] Loading translation model for remote client {client_ip}...")
        srv.get_live_translation_model(use_gpu, model_id)
        print("[PRELOAD] Translation model loaded and ready")

    threading.Thread(target=_preload, daemon=True).start()
    return srv.jsonify({"success": True, "engine": "nmt", "loaded": True,
                    "message": "Loading translation model"})


def translate_sync_dictionary():
    """Remote dictionary sync — called by a paired Machine A to push its
    glossary for this session only. Held in memory; never written to this
    machine's own custom_dictionary.json, and cleared when the pairing ends."""
    if not srv._paired_client_ok():
        return srv.jsonify({"error": "Not paired"}), 403
    data = srv.request.get_json() or {}
    srv._a_pushed["glossary"] = True
    srv._session_glossary_override = {
        "glossary": data.get("dictionary", {}).get("glossary", {}),
        # Client's glossary-enabled flag (None from an older client → fall back
        # to this machine's own config in _apply_glossary).
        "nllb_glossary_enabled": data.get("nllb_glossary_enabled"),
    }
    return srv.jsonify({"success": True})


def translation_pair_request():
    """Machine A calls this to initiate pairing. Machine B shows the code."""
    client_ip = srv.request.remote_addr
    code = str(random.randint(100000, 999999))
    now = time.time()
    with srv._pending_pair_lock:
        # Drop expired entries, then bound total pending requests so an
        # unauthenticated caller can't grow the dict without limit.
        for ip in [ip for ip, v in srv._pending_pair_requests.items() if v["expires"] < now]:
            del srv._pending_pair_requests[ip]
        if client_ip not in srv._pending_pair_requests and len(srv._pending_pair_requests) >= srv.PAIR_MAX_PENDING:
            return srv.jsonify({"error": "Too many pending pair requests, try again later"}), 429
        srv._pending_pair_requests[client_ip] = {
            "code": code, "expires": now + 300, "attempts": 0,
            # Where A's own UI lives, so B can link back to it without waiting
            # for a session (the heartbeat only runs while A transcribes).
            "port": coerce_int((srv.request.get_json(silent=True) or {}).get("port"), 0,
                               lo=0, hi=65535) or None,
        }
    srv.socketio.emit("translation_pair_request", {"ip": client_ip, "code": code})
    return srv.jsonify({"status": "pending", "message": "Check the Translations tab on Machine B for the 6-digit code"})


def translation_pair_confirm():
    """Machine A calls this with the code displayed on Machine B."""
    client_ip = srv.request.remote_addr
    data = srv.request.get_json() or {}
    code = str(data.get("code", "")).strip()
    with srv._pending_pair_lock:
        pending = srv._pending_pair_requests.get(client_ip)
        if not pending or time.time() > pending["expires"]:
            srv._pending_pair_requests.pop(client_ip, None)
            return srv.jsonify({"error": "Invalid or expired code"}), 400
        # Constant-time compare; void the pending code after too many misses so
        # the 10^6 space can't be brute-forced inside the 300 s window.
        if not secrets.compare_digest(pending["code"], code):
            pending["attempts"] += 1
            if pending["attempts"] >= srv.PAIR_MAX_ATTEMPTS:
                del srv._pending_pair_requests[client_ip]
                return srv.jsonify({"error": "Too many incorrect codes, pairing cancelled"}), 429
            return srv.jsonify({"error": "Invalid or expired code"}), 400
        _pair_port = coerce_int(data.get("port"), 0, lo=0, hi=65535) or pending.get("port")
        del srv._pending_pair_requests[client_ip]
    srv._add_trusted_client(client_ip, _pair_port)
    srv.socketio.emit("translation_pair_confirmed", {"ip": client_ip})
    return srv.jsonify({"status": "paired"})


def translation_pair_respond():
    """Machine B's Allow/Deny buttons call this."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    data = srv.request.get_json() or {}
    client_ip = data.get("ip", "")
    allow = bool(data.get("allow", False))
    if allow and client_ip:
        srv._add_trusted_client(client_ip,
                            (srv._pending_pair_requests.get(client_ip) or {}).get("port"))
        srv._pending_pair_requests.pop(client_ip, None)
        srv.socketio.emit("translation_pair_confirmed", {"ip": client_ip})
    else:
        srv._pending_pair_requests.pop(client_ip, None)
        srv.socketio.emit("translation_pair_denied", {"ip": client_ip})
    return srv.jsonify({"success": True})


def translation_pair_token():
    """Hand a paired Machine A the bearer token it authenticates with from now on.

    Claimable by an address that pairing already trusts and that holds no token
    yet — the same trust it has been exercising, exchanged for something that
    survives a change of address and that unpairing can actually revoke. Once a
    machine holds one, a replacement has to be authorized with the current token,
    so an address alone can never rotate someone else's out.

    Returned exactly once: this machine keeps only the fingerprint.
    """
    client_ip = srv.request.remote_addr
    presented = _pair_tokens_mod.parse_bearer(srv.request.headers.get("Authorization"))
    tokens = srv._pair_tokens()
    if presented:
        if not _pair_tokens_mod.authorize(tokens, srv._trusted_translation_clients,
                                          client_ip, presented).authorized:
            return srv.jsonify({"success": False, "error": "Not paired"}), 403
    elif not _pair_tokens_mod.can_claim(tokens, srv._trusted_translation_clients, client_ip,
                                        srv._pair_token_grace_ips()):
        return srv.jsonify({"success": False, "error": "Not paired"}), 403

    tokens, token = _pair_tokens_mod.issue(tokens, client_ip)
    with srv._pair_token_grace_lock:
        srv._pair_token_grace[client_ip] = time.time() + srv.PAIR_TOKEN_GRACE_SECONDS
    srv._save_pair_tokens(tokens)
    print(f"[PAIR] Issued a pairing token to {client_ip}")
    return srv.jsonify({"success": True, "token": token})


def translation_pair_status():
    """Machine A polls this to check if it is paired."""
    client_ip = srv.request.remote_addr
    return srv.jsonify({"paired": srv._paired_client_ok()})


def translation_unpair():
    """Remove a trusted client IP from the paired list."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    data = srv.request.get_json() or {}
    ip = data.get("ip", "").strip()
    if not ip:
        return srv.jsonify({"success": False, "error": "ip required"}), 400
    srv._trusted_translation_clients.discard(ip)
    trusted = srv.config.get("live_translation", {}).get("trusted_clients", [])
    if ip in trusted:
        trusted.remove(ip)
    srv._forget_client_port(ip)
    # Revoke the token too, or unpairing would only take away the address half
    # and the machine would keep translating on the secret it still holds.
    srv.config.setdefault("live_translation", {})["trusted_client_tokens"] = \
        _pair_tokens_mod.forget(srv._pair_tokens(), ip)
    srv.save_config(srv.config)
    if not srv._trusted_translation_clients:
        srv._session_glossary_override = None
        # Nobody is paired, so nothing here is A's any more.
        srv._a_pushed.update(language=False, glossary=False)
    srv.socketio.emit("translation_pair_denied", {"ip": ip})
    return srv.jsonify({"success": True})


def translate_remote_heartbeat():
    """A paired Machine A pings this while its transcription is running, so this
    offload server knows A is live even during silent stretches (no translate
    traffic). Refreshes the client's last-seen so it shows in remote_clients."""
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"error": "Not paired"}), 403
    _hb_port = coerce_int((srv.request.get_json(silent=True) or {}).get("port"), 0,
                          lo=0, hi=65535)
    srv._register_translation_client(client_ip, _hb_port or None)
    # The load-bearing signal for summary deferral: this arrives every ~20s for exactly as
    # long as that machine's transcription runs, including the silent stretches during
    # music and prayer where no caption is offloaded at all.
    srv._peer_activity.record(client_ip, _ACT_HEARTBEAT, time.time())
    if _hb_port:
        # A moved to a different port, or we learned it for the first time.
        srv._remember_client_port(client_ip, _hb_port)
    # Whether this machine is getting through its work: the client asks right after a
    # caption times out, to decide whether that caption is worth waiting for.
    return srv.jsonify({"success": True, _PEER_LOAD_KEY: srv._peer_work.snapshot()})


def translate_remote_language():
    """Paired Machine A calls this to switch Machine B's target translation language."""
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"error": "Not paired"}), 403

    data = srv.request.get_json() or {}
    new_language = data.get("target_language")
    _active_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
    if not new_language or not supported_target(new_language, _active_method):
        return srv.jsonify({"error": "Invalid language"}), 400

    old_language = srv.config.get("live_translation", {}).get("target_language", "en")
    if "live_translation" not in srv.config:
        srv.config["live_translation"] = {}
    srv.config["live_translation"]["target_language"] = new_language
    # The target language is A's from here: it switches languages mid-service,
    # and B's own setting would be overwritten again on the next switch.
    srv._a_pushed["language"] = True

    # Auto-switch TTS voice/model on Machine B to match the new language
    new_tts_voice = None
    tts_section = srv.config["live_translation"].setdefault("tts", {})
    if old_language != new_language:
        new_tts_voice = srv._switch_tts_voice_for_language(tts_section, old_language, new_language)

    srv.save_config(srv.config)
    language_name = TRANSLATION_LANGUAGES.get(new_language, new_language)
    print(f"[LIVE-TRANSLATION] Remote hot-switch: {old_language} -> {new_language} ({language_name})")
    srv.socketio.emit("language_switched", {
        "old_language": old_language,
        "new_language": new_language,
        "language_name": language_name,
    })
    return srv.jsonify({"success": True, "language_name": language_name})


def translation_unpair_me():
    """A paired Machine A calls this to remove itself from Machine B's trusted list."""
    client_ip = srv.request.remote_addr
    if not srv._paired_client_ok():
        return srv.jsonify({"success": False, "error": "Not paired"}), 403
    srv._trusted_translation_clients.discard(client_ip)
    trusted = srv.config.get("live_translation", {}).get("trusted_clients", [])
    if client_ip in trusted:
        trusted.remove(client_ip)
    srv._forget_client_port(client_ip)
    srv.config.setdefault("live_translation", {})["trusted_client_tokens"] = \
        _pair_tokens_mod.forget(srv._pair_tokens(), client_ip)
    srv.save_config(srv.config)
    # Unload model if no other clients remain
    if not srv._trusted_translation_clients:
        srv._session_glossary_override = None
        srv._a_pushed.update(language=False, glossary=False)
        if srv.is_live_translation_model_loaded():
            import threading
            threading.Thread(target=srv.unload_live_translation_model, daemon=True).start()
    srv.socketio.emit("translation_pair_denied", {"ip": client_ip})
    return srv.jsonify({"success": True, "message": f"Unpaired {client_ip}"})


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/translate", methods=["POST"])(translate_remote)
    app.route("/api/llm/summarize", methods=["POST"])(summarize_remote)
    app.route("/api/translate/unload", methods=["POST"])(translate_unload)
    app.route("/api/translate/llm-prompt", methods=["GET"])(get_llm_prompt)
    app.route("/api/translate/llm-test", methods=["POST"])(test_llm_translation)
    app.route("/api/translate/preload", methods=["POST"])(translate_preload)
    app.route("/api/translate/sync-dictionary", methods=["POST"])(translate_sync_dictionary)
    app.route("/api/translate/pair/request", methods=["POST"])(translation_pair_request)
    app.route("/api/translate/pair/confirm", methods=["POST"])(translation_pair_confirm)
    app.route("/api/translate/pair/respond", methods=["POST"])(translation_pair_respond)
    app.route("/api/translate/pair/token", methods=["POST"])(translation_pair_token)
    app.route("/api/translate/pair/status", methods=["GET"])(translation_pair_status)
    app.route("/api/translate/pair/unpair", methods=["POST"])(translation_unpair)
    app.route("/api/translate/heartbeat", methods=["POST"])(translate_remote_heartbeat)
    app.route("/api/translate/language", methods=["POST"])(translate_remote_language)
    app.route("/api/translate/pair/unpair-me", methods=["POST"])(translation_unpair_me)
