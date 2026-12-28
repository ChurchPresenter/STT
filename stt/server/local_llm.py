"""Translating with a language model, in this process or over HTTP.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import time

from stt.coercion import coerce_float, coerce_int
from stt.llm_translate import (
    DEFAULT_SYSTEM_PROMPT_TEMPLATE as _DEFAULT_LLM_SYSTEM_PROMPT,
    FALLBACK_SKIP as _LLM_FALLBACK_SKIP,
    PROMPT_STYLE_TRANSLATEGEMMA as _LLM_STYLE_TRANSLATEGEMMA,
    build_chat_messages as _llm_chat_messages,
    build_chat_payload as _llm_chat_payload,
    build_system_prompt as _llm_system_prompt,
    build_translategemma_messages as _llm_tg_messages,
    build_translategemma_prompt as _llm_tg_prompt,
    check_translation as _llm_check,
    extract_chat_text as _llm_extract_text,
    input_fits as _llm_input_fits,
    input_token_budget as _llm_input_budget,
    local_model_path as _llm_local_model_path,
    resolve_fallback as _llm_resolve_fallback,
    resolve_gpu_layers as _llm_resolve_gpu_layers,
    resolve_prompt_style as _llm_prompt_style,
    retry_system_prompt as _llm_retry_prompt,
    uses_local_llm as _uses_local_llm,
    uses_system_prompt as _llm_uses_system_prompt,
)
from stt.nllb_catalog import TRANSLATION_LANGUAGES
from stt.session_meta import peer_provenance as _session_peer_provenance

srv: Any = None


def _translation_debug_enabled():
    """Opt-in gate for the [TRANS-DBG] translation-loop trace. Read fresh each
    cycle (config is hot-reloaded), or forced on via STT_TRANSLATION_DEBUG."""
    try:
        if srv.config.get("live_translation", {}).get("debug_logging", False):
            return True
    except Exception:
        pass
    return os.environ.get("STT_TRANSLATION_DEBUG", "").strip().lower() in ("1", "true", "yes")


def _remote_translate_timeout():
    """(connect, read) seconds for one offloaded caption, from live_translation.remote."""
    _cfg = (srv.config.get("live_translation", {}) or {}).get("remote", {}) or {}
    return (coerce_int(_cfg.get("connect_timeout_seconds"), 5, lo=1, hi=60),
            coerce_int(_cfg.get("timeout_seconds"), 15, lo=2, hi=120))


def _translate_via_remote(text, source_lang, target_lang, endpoint,
                          return_extras=False, num_alternatives=0, generation_params=None,
                          raise_on_error=False):
    """Send text to a remote machine's /api/translate endpoint.

    The timeouts are configurable but the read default stays at 15s deliberately. It is not
    a latency budget for the peer's model — a healthy pair answers in about 1.5s — it is
    how long a caption may hold up the pump, which translates up to three captions serially
    per cycle. Raising it turns one slow peer into a multi-minute stall of every caption
    including the cached ones; the answer to a peer that cannot keep up is to find out why,
    not to wait longer. Connect is split out so an unplugged peer fails in seconds rather
    than burning the whole read budget per caption.
    """
    srv._mt_provenance.peer = None
    try:
        payload = {
            "text": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "return_extras": return_extras,
            "num_alternatives": num_alternatives,
        }
        if generation_params:
            payload["generation_params"] = generation_params
        _rt_t0 = time.perf_counter()
        resp = srv._peer_request("POST", endpoint, "/api/translate", json=payload,
                             timeout=_remote_translate_timeout())
        resp.raise_for_status()
        data = resp.json()
        srv._mt_provenance.peer = _session_peer_provenance(data)
        # Round-trip latency Machine A experiences for this offloaded translation
        # (network + serialization + Machine B inference). Only successful calls.
        try:
            srv._record_remote_translate_ms((time.perf_counter() - _rt_t0) * 1000.0)
        except Exception:
            pass
        if return_extras:
            return {
                "text": data.get("translated_text", text),
                "confidence": data.get("confidence"),
                "alternatives": data.get("alternatives", []),
            }
        return data.get("translated_text", text)
    except Exception as e:
        print(f"[REMOTE_TRANSLATE] Failed: {e}")
        if raise_on_error:
            raise srv._RemoteTranslateError(str(e)) from e
        if return_extras:
            return {"text": text, "confidence": None, "alternatives": []}
        return text


def local_llm_available():
    """Whether the in-process GGUF runtime is installed."""
    ok = srv._llama_probe.available()
    report = srv._llama_probe.take_report()
    if report:
        state, _ = report
        if state == "missing":
            srv._llm_runtime_missing = True
            srv._llm_passthrough_captions = 0
            print("[LLM-LOCAL] llama-cpp-python is not installed; "
                  "install it or set live_translation.llm.provider to 'endpoint'")
        else:
            srv._llm_runtime_missing = False
            print(f"[LLM-LOCAL] llama-cpp-python is available again after "
                  f"{srv._llm_passthrough_captions} caption(s) went out untranslated")
            srv._llm_passthrough_captions = 0
    return ok


def llm_runtime_warning():
    """The passthrough warning for the operator's screen, or ''.

    Probes rather than reading a flag, so a page opened after the fact says the same thing
    as one that was open when it happened — and so the five-second poll behind the banner
    is also what notices the runtime coming back. The config test matters: a box that
    offloads translation or uses NMT is not degraded by a package it never wanted.
    """
    if not _uses_local_llm(srv.config.get("live_translation", {})):
        return ""
    if local_llm_available() or not srv._llm_runtime_missing:
        return ""
    if srv._llm_passthrough_captions:
        return f"{srv._LLM_RUNTIME_MISSING} {srv._llm_passthrough_captions} caption(s) so far."
    return srv._LLM_RUNTIME_MISSING


def get_local_llm(llm_cfg_override=None):
    """Singleton in-process GGUF model, or None if unavailable.

    This is the provider that needs no server, no second installer and no extra port:
    one pip dependency and one model file, which is what makes LLM translation
    workable on a fresh Windows/Linux/macOS install where nothing else is present.
    """
    if not local_llm_available():
        # Counted here rather than in the probe: this is the call a caption makes, so this
        # is the only place the number means "captions that went out untranslated".
        srv._llm_passthrough_captions += 1
        return None  # local_llm_available says so once, not once per caption

    llm_cfg = llm_cfg_override if llm_cfg_override is not None else (
        srv.config.get("live_translation", {}).get("llm") or {})
    gguf_repo = (llm_cfg.get("gguf_repo") or "").strip()
    gguf_file = (llm_cfg.get("gguf_file") or "").strip()
    path = (llm_cfg.get("gguf_path") or "").strip()
    if not path and gguf_repo and gguf_file:
        path = _llm_local_model_path(srv.MODELS_DIR, gguf_repo, gguf_file)

    # A different model than the resident one (the settings page testing a fresh
    # choice) means the resident one is the wrong answer — swap rather than
    # silently reporting on a model the operator is no longer asking about.
    if srv._local_llm is not None and path and path != srv._local_llm_path:
        unload_local_llm()
    if srv._local_llm is not None:
        return srv._local_llm

    if not path or not os.path.isfile(path):
        print(f"[LLM-LOCAL] model file not found ({path or 'unset'}); "
              "download it in the Model Manager")
        srv._local_llm_failed = True
        srv._local_llm_error = f"model file not found: {os.path.basename(path) or 'unset'}"
        return None

    if srv._local_llm_failed:
        # Remember a failed load. Retrying per caption turned one broken install into a
        # storm of identical multi-second failures, each delaying the caption that then
        # fell back anyway. Cleared by unload_local_llm() so a config fix can retry.
        return None

    with srv._local_llm_lock:
        if srv._local_llm is not None:
            return srv._local_llm
        try:
            # Touch torch.cuda BEFORE importing llama_cpp. The CUDA build links against
            # the CUDA runtime, which torch ships in site-packages/nvidia/ and only puts
            # within reach once its CUDA support initialises. Importing llama_cpp first
            # fails with "libcudart.so.12: cannot open shared object file" even though
            # the library is present. The module-level `torch` is None until the lazy
            # importer has run, and nothing else in this process has necessarily run it.
            srv._lazy_import_ml_libraries()
            has_gpu = bool(srv.torch.cuda.is_available()
                           or (hasattr(srv.torch.backends, "mps") and srv.torch.backends.mps.is_available()))
            from llama_cpp import Llama
            n_gpu_layers = _llm_resolve_gpu_layers(llm_cfg.get("n_gpu_layers", "auto"), has_gpu)
            print(f"[LLM-LOCAL] loading {os.path.basename(path)} "
                  f"(n_gpu_layers={n_gpu_layers})...", flush=True)
            srv._local_llm = Llama(
                model_path=path,
                n_ctx=coerce_int(llm_cfg.get("n_ctx"), 2048, lo=srv._LLM_MIN_N_CTX, hi=32768),
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
            srv._local_llm_path = path
            srv._local_llm_error = ""
            print(f"[LLM-LOCAL] loaded {os.path.basename(path)}")
        except Exception as e:
            print(f"[LLM-LOCAL] load failed: {e}")
            srv._local_llm_failed = True
            srv._local_llm_error = f"{type(e).__name__}: {e}"
            if "libcudart" in str(e) or "cudart64" in str(e):
                # The CUDA build of llama-cpp-python links against the CUDA runtime,
                # which torch already ships in site-packages/nvidia/. Importing torch
                # first (as this module does long before any translation) normally
                # makes it resolvable; seeing this means it did not.
                print("[LLM-LOCAL] the CUDA runtime was not found. torch bundles it in "
                      "site-packages/nvidia/cuda_runtime/lib — add that to "
                      "LD_LIBRARY_PATH, or reinstall llama-cpp-python without CUDA "
                      "to run on CPU.")
            srv._local_llm = None
    return srv._local_llm


def _llm_device_label():
    """Where the in-process GGUF is running: 'metal', 'cuda', 'cpu', or None.

    Reported so a paired machine records the device that actually translated. An
    endpoint provider returns None — the device belongs to the other machine and
    guessing it here would assert something this box cannot know.
    """
    llm_cfg = srv.config.get("live_translation", {}).get("llm") or {}
    if (llm_cfg.get("provider") or "endpoint").strip().lower() != "local":
        return None
    if srv._local_llm is None:
        return None
    try:
        if _llm_resolve_gpu_layers(llm_cfg.get("n_gpu_layers", "auto"), True) == 0:
            return "cpu"
        srv._lazy_import_ml_libraries()
        if srv.torch.cuda.is_available():
            return "cuda"
        if hasattr(srv.torch.backends, "mps") and srv.torch.backends.mps.is_available():
            return "metal"
    except Exception:
        pass
    return "cpu"


def _local_llm_state():
    """What a support helper needs to see about the in-process LLM, with no caption in it."""
    llm_cfg = srv.config.get("live_translation", {}).get("llm") or {}
    local = (llm_cfg.get("provider") or "endpoint").strip().lower() == "local"
    if not local:
        return {}
    error = srv._local_llm_error
    if not error and not local_llm_available():
        error = "llama-cpp-python is not installed"
    return {
        "provider": "local",
        "model": llm_cfg.get("gguf_file") or os.path.basename(llm_cfg.get("gguf_path") or "") or None,
        "loaded": srv._local_llm is not None,
        "device": _llm_device_label(),
        "passthrough_captions": srv._llm_passthrough_captions,
        "error": error or None,
    }


def unload_local_llm():
    """Release the in-process model, and allow a later load to be retried."""
    with srv._local_llm_lock:
        srv._local_llm_failed = False
        srv._local_llm_error = ""
        srv._local_llm_path = ""
        if srv._local_llm is not None:
            srv._local_llm = None
            import gc
            gc.collect()
            print("[LLM-LOCAL] model unloaded")


def is_local_llm_loaded():
    """Whether the in-process GGUF currently holds weights.

    The counterpart to is_live_translation_model_loaded() for the other engine.
    Callers that free memory must ask both — asking only the NMT one is what let
    the GGUF survive every stop.
    """
    return srv._local_llm is not None


def _llm_token_counter():
    """The loaded model's own tokenizer as a callable, or None to use the estimate.

    Exact beats the heuristic wherever it can be had: the estimate is deliberately
    pessimistic and would shed context the model actually had room for. Only the local
    provider can offer this — an endpoint's vocabulary lives on another machine.
    """
    llm = srv._local_llm
    if llm is None:
        return None

    def _count(s):
        return len(llm.tokenize(s.encode("utf-8")))

    return _count


def _llm_budget_for(llm_cfg, system_prompt, max_tokens):
    """User-text token budget for the configured model, and the counter used for it."""
    counter = _llm_token_counter()
    n_ctx = coerce_int(llm_cfg.get("n_ctx"), 2048, lo=srv._LLM_MIN_N_CTX, hi=32768)
    return _llm_input_budget(n_ctx, max_tokens, system_prompt, counter=counter), counter


def _translate_via_local_llm(text, system_prompt, max_tokens, llm_cfg_override=None,
                             raw_prompt=None):
    """One caption through the in-process GGUF model. Returns raw text or None.

    ``raw_prompt`` bypasses the chat template with a prompt rendered by the caller —
    the TranslateGemma path, whose format the OpenAI-style message shape cannot
    express and whose model turn is primed so the reply is the translation alone.

    Timed into the same EMA the NMT paths feed: this is inference on this box, so
    the number means what it means for MADLAD, and the health dashboard would
    otherwise read "no local translations" on a machine doing nothing else. The
    endpoint provider is deliberately not folded in — its time is another
    machine's, and mixing the two would make the figure undiagnosable.
    """
    llm = get_local_llm(llm_cfg_override)
    if llm is None:
        return None
    _t0 = time.perf_counter()
    try:
        with srv._local_llm_gen_lock:
            if raw_prompt is not None:
                # Stopped on the turn marker as well as EOS: the primed model turn is an
                # unfinished line, and a model that decides to open a second turn would
                # otherwise put the marker itself into the caption.
                out = llm.create_completion(
                    prompt=raw_prompt,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    stop=["<end_of_turn>", "<eos>", "<start_of_turn>"],
                )
            else:
                out = llm.create_chat_completion(
                    messages=_llm_chat_messages(text, system_prompt),
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
        try:
            srv._record_local_translate_ms((time.perf_counter() - _t0) * 1000.0)
        except Exception:
            pass  # a metric must never break a caption
        return _llm_extract_text(out)
    except Exception as e:
        print(f"[LLM-LOCAL] generation failed ({type(e).__name__}: {e})")
        return None


def _llm_retry_enabled(llm_cfg):
    """Whether a rejected caption gets one corrective second attempt."""
    value = llm_cfg.get("retry_on_reject", True)
    return value if isinstance(value, bool) else str(value).strip().lower() not in ("0", "false", "no", "off")


def _llm_fallback_is_skip():
    """Whether a declined caption shows the source instead of loading the NMT model.

    Thin wrapper over stt.llm_translate.resolve_fallback so the caption path and the
    settings route resolve the value the same way — the vocabulary and its default live
    in one place, next to the prompt styles.
    """
    llm_cfg = srv.config.get("live_translation", {}).get("llm") or {}
    return _llm_resolve_fallback(llm_cfg.get("fallback")) == _LLM_FALLBACK_SKIP


def _warm_local_llm(target_lang=None):
    """Load and pin the translation LLM by translating one throwaway caption.

    Loading is lazy, so without this the cost lands on whoever speaks first. A
    6.8 GB GGUF takes ~15 s cold, and a measured service opened with six captions
    — 56 seconds — shown untranslated while it loaded, because nothing warmed it
    and the fallback is deliberately absent.

    Called at transcription start on the machine that translates: locally by
    start_transcription, and on an offload server by /api/translate/preload when
    its paired client starts. The operator's lead time before the service is when
    this should be paid, and it usually is.

    Deliberately does NOT warm the NMT fallback. Measured on a 10 GB card, holding
    Whisper (4202 MiB) and the NMT model (3558 MiB) left 1976 MiB, the LLM could
    not fit, and every caption timed out into the fallback — the LLM never ran.
    The fallback still loads lazily if it is ever needed.
    """
    lt = srv.config.get("live_translation", {})
    target = target_lang or lt.get("target_language", "en")
    warm_s = coerce_float((lt.get("llm") or {}).get("warmup_timeout_ms"), 180000,
                          lo=5000, hi=600000) / 1000.0
    try:
        if _translate_via_llm("Здравствуйте.", "ru", target,
                              timeout_override=warm_s) is not None:
            print("[WARM] LLM translation warmed and pinned")
            return True
        print("[WARM] LLM warm-up returned no usable text; captions will fall back")
    except Exception as e:
        print(f"[WARM] LLM warm-up failed: {e}")
    return False


def _translate_via_llm(text, source_lang, target_lang, timeout_override=None,
                       llm_cfg_override=None, return_raw=False):
    """Translate one caption with an LLM. Returns the caption, or None to fall back.

    None means "use the NMT model instead". An LLM can return its own reasoning, a
    refusal, the source language untouched, or — measured over a real service — a
    scripture reference followed by the recited passage. A wrong caption in front of a
    congregation is worse than a slower one, so anything that fails validation is
    declined here and the caller falls through to the NMT path.

    ``endpoint`` is the full chat URL so one code path serves any OpenAI-compatible
    server: Ollama (``/api/chat``), llama-server, LM Studio, vLLM or a hosted API
    (``/v1/chat/completions``). Nothing here is Ollama-specific.
    """
    if srv.DEMO:
        # An arbitrary URL, sent caption text and an Authorization header. None is the
        # documented "fall back to the NMT path" answer, so callers already handle it.
        return None
    llm_cfg = llm_cfg_override if llm_cfg_override is not None else (
        srv.config.get("live_translation", {}).get("llm") or {})
    is_local = (llm_cfg.get("provider") or "endpoint").strip().lower() == "local"
    # Which shape of model this is. A TranslateGemma takes four fields and no
    # instruction, so it has no system prompt, no terminology conventions and no
    # corrective retry; a chat model has all three. Everything below branches on this
    # one answer rather than re-deriving it, so the prompt, the token budget and the
    # retry cannot disagree about which model is being talked to.
    style = _llm_prompt_style(
        llm_cfg.get("prompt_style"),
        llm_cfg.get("gguf_repo") if is_local else llm_cfg.get("model"),
        llm_cfg.get("gguf_file") if is_local else None,
        llm_cfg.get("gguf_path") if is_local else None)
    # The configured target language must reach the prompt, not just the validator:
    # the wrong-script screen looks for Cyrillic, so an English answer to a Spanish
    # request passes it and the session captions the wrong language in silence.
    system_prompt = _llm_system_prompt(
        llm_cfg.get("system_prompt") or _DEFAULT_LLM_SYSTEM_PROMPT,
        target_lang, TRANSLATION_LANGUAGES) if _llm_uses_system_prompt(style) else ""
    max_tokens = coerce_int(llm_cfg.get("max_tokens"), 160, lo=16, hi=1024)
    # TranslateGemma names the source language explicitly, so "auto" — which every
    # other engine here treats as "let the model work it out" — has to be resolved to
    # a code first. Same resolution the live caption path already does, repeated here
    # because /api/translate and the batch paths reach this function with "auto"
    # still in hand.
    if style == _LLM_STYLE_TRANSLATEGEMMA and (source_lang or "auto") == "auto":
        source_lang = srv.config.get("audio", {}).get("language", "en")
        if source_lang == "auto":
            source_lang = ""

    def _retry_prompt_for(reason):
        """The corrective retry prompt, or None when this style cannot be nudged.

        A retry works by appending a note naming the broken rule to the system
        prompt. TranslateGemma has no system prompt to append to and does not read
        instructions, so a second identical call would spend a caption's latency to
        get the same answer: it declines to the NMT model on the first rejection.
        """
        if not (_llm_uses_system_prompt(style) and _llm_retry_enabled(llm_cfg)):
            return None
        return _llm_retry_prompt(system_prompt, reason)

    # provider "local" runs the model in-process from a GGUF: no server, no extra
    # installer, no port — which is what makes this workable on a fresh install that
    # has no inference runtime of its own.
    if is_local:
        # Too long for the context window is a decline, not an attempt. llama.cpp
        # raises once the prompt exceeds n_ctx, which reaches the caller as a generic
        # failure; measuring first turns that into the same orderly fallback every
        # other rejection takes. Only the local provider is checked — n_ctx sizes the
        # Llama() we construct here, and says nothing about an endpoint model's window.
        # Live captions never come near this (p99.9 is 40 words, and the run-on valve
        # caps a row well before context can stack); it is n_ctx set low, a batch
        # segment, or a paired machine's payload that gets here.
        _budget, _counter = _llm_budget_for(llm_cfg, system_prompt, max_tokens)
        if not _llm_input_fits(text, _budget, counter=_counter):
            print(f"[LLM-TRANSLATE] input exceeds the {_budget}-token context budget "
                  f"({len(text)} chars); using the NMT model")
            return (None, None, "input exceeds context budget") if return_raw else None
        raw_prompt = (_llm_tg_prompt(text, source_lang, target_lang)
                      if style == _LLM_STYLE_TRANSLATEGEMMA else None)
        raw = _translate_via_local_llm(text, system_prompt, max_tokens, llm_cfg_override,
                                       raw_prompt=raw_prompt)
        clean, reason = _llm_check(raw, text, target_lang)
        if clean is None:
            retry_prompt = _retry_prompt_for(reason)
            if retry_prompt is not None:
                print(f"[LLM-TRANSLATE] retrying once ({reason})")
                raw2 = _translate_via_local_llm(text, retry_prompt, max_tokens, llm_cfg_override)
                clean2, reason2 = _llm_check(raw2, text, target_lang)
                if clean2 is not None:
                    return (clean2, raw2, None) if return_raw else clean2
                print(f"[LLM-TRANSLATE] retry also rejected ({reason2}); using the NMT model")
        return (clean, raw, None) if return_raw else clean

    endpoint = (llm_cfg.get("endpoint") or "").strip()
    model = (llm_cfg.get("model") or "").strip()
    if not endpoint or not model:
        return (None, None, None) if return_raw else None

    payload = _llm_chat_payload(
        model, text, system_prompt,
        max_tokens=max_tokens,
        # keep_alive pins the model in the runtime. Not a nicety: an unpinned model
        # measured p90 4.89s against p50 0.29s purely from being unloaded between
        # captions. Servers that don't know the field ignore it.
        keep_alive=llm_cfg.get("keep_alive", -1),
    )
    if style == _LLM_STYLE_TRANSLATEGEMMA:
        # One user turn carrying the four fields, and no system turn: the server
        # applies the model's own chat template around it. Replacing the messages
        # after the fact keeps every other field of the payload — keep_alive,
        # temperature, the token cap — identical between the two styles.
        payload["messages"] = _llm_tg_messages(text, source_lang, target_lang)
    headers = {"Content-Type": "application/json"}
    if (llm_cfg.get("api_key") or "").strip():
        headers["Authorization"] = f"Bearer {llm_cfg['api_key'].strip()}"
    # A cold model load takes far longer than a caption's budget, so the warm-up call
    # passes its own timeout. Without that the warm-up times out, the NMT fallback
    # loads instead, and it then occupies the VRAM the LLM needed — after which the
    # LLM can never fit, and every caption falls back forever.
    timeout = (timeout_override if timeout_override is not None
               else coerce_float(llm_cfg.get("timeout_ms"), 8000, lo=500, hi=60000) / 1000.0)

    _started_at = time.time()
    try:
        import requests as _req
        resp = _req.post(endpoint, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[LLM-TRANSLATE] call failed ({type(e).__name__}: {e})")
        return (None, None, f"{type(e).__name__}: {e}") if return_raw else None

    raw = _llm_extract_text(data)
    clean, reason = _llm_check(raw, text, target_lang)
    if clean is None:
        # The retry is bounded by whatever the first call left of the caption's budget,
        # never a fresh timeout: a caption that already spent its time is late, and a
        # second full-length attempt would make it later than it is worth showing.
        # Nothing here retries a timeout or a transport error — those return above.
        remaining = timeout - (time.time() - _started_at)
        retry_prompt = _retry_prompt_for(reason)
        if retry_prompt is not None and remaining >= srv._LLM_RETRY_MIN_SECONDS:
            print(f"[LLM-TRANSLATE] retrying once ({reason}, {remaining:.1f}s left)")
            payload["messages"] = _llm_chat_messages(text, retry_prompt)
            try:
                resp = _req.post(endpoint, json=payload, headers=headers, timeout=remaining)
                resp.raise_for_status()
                data2 = resp.json()
            except Exception as e:
                print(f"[LLM-TRANSLATE] retry failed ({type(e).__name__}: {e})")
            else:
                raw2 = _llm_extract_text(data2)
                clean2, reason2 = _llm_check(raw2, text, target_lang)
                if clean2 is not None:
                    return (clean2, raw2, data2) if return_raw else clean2
                print(f"[LLM-TRANSLATE] retry also rejected ({reason2}); using the NMT model")
    return (clean, raw, data) if return_raw else clean
