"""Translating captions as they arrive and sending them out.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import functools
import os
import sqlite3
import time

from stt import caption_order as _caption_order_mod
from stt.coercion import coerce_float, coerce_int
from stt.llm_translate import (
    DEFAULT_SYSTEM_PROMPT_TEMPLATE as _DEFAULT_LLM_SYSTEM_PROMPT,
    build_system_prompt as _llm_system_prompt,
    effective_context_window as _effective_context_window,
    fit_context_prefix as _llm_fit_context,
    resolve_prompt_style as _llm_prompt_style,
    uses_local_llm as _uses_local_llm,
    uses_system_prompt as _llm_uses_system_prompt,
)
from stt.nllb_catalog import TRANSLATION_LANGUAGES
from stt.peer_load import (
    FAILURE_DOWN as _PEER_DOWN,
    FAILURE_TIMEOUT as _PEER_TIMEOUT,
    classify_failure as _classify_peer_failure,
    parse_load as _parse_peer_load,
    peer_is_working as _peer_is_working,
)
from stt.server_port import DEFAULT_PORT as _DEFAULT_PORT
from stt.session_meta import (
    MT_ENGINE_LLM,
    MT_ENGINE_NMT,
    MT_ENGINE_NONE,
    MT_ENGINE_REMOTE,
    mt_row_label as _session_mt_row_label,
    row_label_if_changed as _session_row_label_if_changed,
)
from stt.text_utils import count_sentence_units, extract_context_translation
from stt.translation_attempts import (
    BACKFILL_SUCCESS_SET as _MT_BACKFILL_SUCCESS_SET,
    LIVE_SUCCESS_SET as _MT_LIVE_SUCCESS_SET,
    persist_decision as _persist_decision,
    record_failed_attempt as _record_failed_attempt,
)
from stt.translation_backfill import select_backfill_ids

srv: Any = None


def _set_mt_baseline_label(label):
    """Set (or with "" clear) the session's translating model."""
    srv._mt_baseline_label["value"] = (label or "").strip()


def _record_mt_engine(engine, model="", peer=None):
    """Note the engine that produced the translation being returned.

    The engine is stored on every row: it genuinely varies caption to caption, since
    a rejected caption is translated by a different engine than the one beside it,
    and it costs nothing (three characters, absorbed by existing page slack). The
    model name is stored only when it differs from the session's baseline — the same
    string on every row measured 160 KB on one service, for something session_meta
    already holds.
    """
    srv._mt_provenance.engine = engine
    label = _session_mt_row_label(
        srv.config.get("live_translation", {}), engine,
        remote_status=_remote_effective_status(), model=model, peer=peer)
    # The full label, undeduplicated: what /api/translate reports to the peer it
    # translated for, whose own session has its own baseline.
    srv._mt_provenance.label = label
    srv._mt_provenance.model = _session_row_label_if_changed(label, srv._mt_baseline_label["value"])
    # First caption of the session establishes the baseline, so it is the one row
    # that carries the label and the rest are NULL against it.
    if label and not srv._mt_baseline_label["value"]:
        srv._mt_baseline_label["value"] = label
    return engine


def last_mt_provenance():
    """(engine, model) for this thread's most recent translation, or (None, None)."""
    return getattr(srv._mt_provenance, "engine", None), getattr(srv._mt_provenance, "model", None)


def last_mt_label():
    """(engine, full model label) for this thread's most recent translation."""
    return getattr(srv._mt_provenance, "engine", None), getattr(srv._mt_provenance, "label", None)


def _remote_effective_status():
    """What a paired machine last reported about the model it translates with."""
    model = srv._remote_effective.get("mt.remote.effective.model")
    return {"model": model} if model else None


def translate_live_text(text, source_lang, target_lang, return_extras=False, num_alternatives=0, generation_params=None, local_only=False):
    """Translate text for live display using the singleton model.

    local_only=True forces local translation and never offloads — used when
    SERVING a paired machine's /api/translate request, so a machine that is both
    an offload client and a translation server doesn't re-offload (chaining)."""
    # Get generation params: explicit param > config fallback
    gen_params = generation_params or srv.config.get("live_translation", {}).get("generation_params", {})

    # Route to remote translation server if configured. Offloading a machine's own
    # display output is honored whenever remote.enabled+endpoint are set, even if
    # this machine also hosts trusted clients — chaining is prevented at the server
    # endpoint (local_only) rather than by globally disabling offload here.
    remote_cfg = srv.config.get("live_translation", {}).get("remote", {})
    # How an offloaded call failed, for the caller deciding how long the caption waits
    # (see _peer_working_after_failure). Reset per call: a stale value would describe
    # an earlier caption's failure.
    srv._mt_provenance.remote_failure = None
    if not local_only and remote_cfg.get("enabled") and remote_cfg.get("endpoint"):
        remote_failed = False
        try:
            _remote_ep = srv._get_remote_endpoint()
        except srv._RemoteEndpointError as e:
            print(f"[REMOTE_TRANSLATE] Endpoint error: {e}")
            _remote_ep = None
            remote_failed = True
        _dbg = srv._translation_debug_enabled()
        if _remote_ep:
            if srv._check_remote_reachable(_remote_ep):
                _t0 = time.perf_counter()
                try:
                    _res = srv._translate_via_remote(text, source_lang, target_lang, _remote_ep,
                                                 return_extras=return_extras, num_alternatives=num_alternatives,
                                                 generation_params=gen_params, raise_on_error=True)
                    if _dbg:
                        # Round-trip only. Compare against the caption's end-to-end
                        # ts_ms -> translation_ts_ms delta to see how much of the
                        # lag is this call and how much is the emit loop around it.
                        print(f"[TRANS-DBG] remote result=ok rtt={(time.perf_counter() - _t0) * 1000:.0f}ms "
                              f"ep={_remote_ep} text='{text[:40]}'", flush=True)
                    # Which of the peer's engines answered, when it says. A peer that
                    # passed the source through is recorded as exactly that.
                    _peer = getattr(srv._mt_provenance, "peer", None)
                    if _peer and _peer.get("engine") == MT_ENGINE_NONE:
                        _record_mt_engine(MT_ENGINE_NONE)
                    else:
                        _record_mt_engine(MT_ENGINE_REMOTE, peer=_peer)
                    return _res
                except srv._RemoteTranslateError as e:
                    srv._mt_provenance.remote_failure = (_classify_peer_failure(e), _remote_ep)
                    print(f"[REMOTE_TRANSLATE] Call failed: {e}")
                    if _dbg:
                        print(f"[TRANS-DBG] remote result=fail rtt={(time.perf_counter() - _t0) * 1000:.0f}ms "
                              f"ep={_remote_ep} err={e} text='{text[:40]}'", flush=True)
                    remote_failed = True
            else:
                srv._mt_provenance.remote_failure = (_PEER_DOWN, _remote_ep)
                print(f"[REMOTE_TRANSLATE] {_remote_ep} unreachable")
                if _dbg:
                    print(f"[TRANS-DBG] remote result=unreachable ep={_remote_ep} text='{text[:40]}'", flush=True)
                remote_failed = True

        # Remote path failed — apply configured fallback ("skip" preserves the
        # untranslated text as-is; anything else falls through to local translation below)
        if remote_failed and remote_cfg.get("fallback", "skip") == "skip":
            if _dbg:
                print(f"[TRANS-DBG] remote result=fallback-skip (returning source) text='{text[:40]}'", flush=True)
            _record_mt_engine(MT_ENGINE_NONE)
            if return_extras:
                return {"text": text, "confidence": None, "alternatives": []}
            return text

    if not text or not text.strip():
        _record_mt_engine(MT_ENGINE_NONE)
        if return_extras:
            return {"text": "", "confidence": None, "alternatives": []}
        return ""

    # LLM path. Declining falls through to the NMT model below, so the fallback needs
    # no plumbing of its own — which also means translation_model must stay pointed at
    # a real NMT model even when translation_method is "llm", unless the operator has
    # set llm.fallback to "skip".
    if srv.config.get("live_translation", {}).get("translation_method") == "llm":
        _llm_text = srv._translate_via_llm(text, source_lang, target_lang)
        if _llm_text is not None:
            _record_mt_engine(MT_ENGINE_LLM)
            if return_extras:
                return {"text": _llm_text, "confidence": None, "alternatives": []}
            return _llm_text
        if srv._llm_fallback_is_skip():
            # No NMT model is ever loaded in this mode, which is the point: on a
            # memory-bound box the NMT weights are several GB held to serve about
            # one caption in a hundred, and that is the room a larger LLM needs.
            # The cost is that those captions show the source text untranslated.
            print(f"[LLM-TRANSLATE] declined; showing the source (llm.fallback=skip) for: '{text[:48]}'")
            _record_mt_engine(MT_ENGINE_NONE)
            if return_extras:
                return {"text": text, "confidence": None, "alternatives": []}
            return text
        print(f"[LLM-TRANSLATE] declined; using the NMT model for: '{text[:48]}'")

    try:
        trans_use_gpu = srv.config.get("live_translation", {}).get("use_gpu", True)
        trans_model_id = srv._resolve_live_translation_model_id(srv.config.get("live_translation", {}))
        model, tokenizer = srv.get_live_translation_model(trans_use_gpu, model_id=trans_model_id)
        if model is None:
            # The operator chose an option that cannot be honoured. Silence here
            # turns "fall back to local translation" into "skip translation"
            # without anyone being told, so the choice they made is not the
            # behaviour they get — and untranslated captions look identical
            # either way. Say which model was wanted; that is the fix.
            print(f"[LIVE-TRANSLATION] no local model available ({trans_model_id or 'unset'}) — "
                  f"caption left in the source language")
            _record_mt_engine(MT_ENGINE_NONE)
            if return_extras:
                return {"text": text, "confidence": None, "alternatives": []}
            return text

        result = srv.translate_text(
            text, source_lang, target_lang, model, tokenizer,
            return_confidence=return_extras,
            num_alternatives=num_alternatives if return_extras else 0,
            generation_params=gen_params,
        )
        _record_mt_engine(MT_ENGINE_NMT, model=trans_model_id)
        return result
    except Exception as e:
        print(f"[LIVE-TRANSLATION ERROR] {e}")
        _record_mt_engine(MT_ENGINE_NONE)
        if return_extras:
            return {"text": text, "confidence": None, "alternatives": []}
        return text  # Return original on error


def emit_translated_entries():
    """Background task that emits translated transcription updates"""
    update_interval = srv.config.get("web_server", {}).get("update_interval", 0.5)
    _translation_backlog_state = {"active": False}  # Log backlog transitions once, not per cycle
    _dual_config_warned = False  # One-shot warning for offload+trusted-client misconfig
    _dbg_pending_streak = {}  # seg_id -> consecutive cycles stuck in _pending_fresh (loop detector)

    while True:
        if srv._server_shutting_down.is_set():
            return
        trans_config = srv.config.get("live_translation", {})
        dbg = srv._translation_debug_enabled()
        _dbg_branches = []  # (seg_id, branch) collected this cycle when dbg on
        _cycle_t0 = time.perf_counter()  # cycle wall time, reported with the emit line when dbg on

        # Surface a machine that is BOTH an offload client and a trusted-client
        # host — a leftover trusted client used to silently disable offload and
        # loop the display. Offload now wins for own output, but the leftover is
        # still worth flagging so the operator can unpair it.
        if not _dual_config_warned:
            _rc = trans_config.get("remote", {})
            if _rc.get("enabled") and _rc.get("endpoint") and srv._trusted_translation_clients:
                print(f"[TRANSLATION] Note: offload is enabled and this machine also has trusted "
                      f"clients {sorted(srv._trusted_translation_clients)}. Own output offloads to "
                      f"{_rc.get('endpoint')}; unpair stale clients on the Translations page if unintended.", flush=True)
                _dual_config_warned = True
        if not trans_config.get("enabled", False):
            # Translation is off — emit a disabled marker so the translate view
            # can show "Translation disabled" instead of being stuck on "Waiting..."
            srv.socketio.emit("translation_update", {
                "segments": [],
                "in_progress": None,
                "target_language": trans_config.get("target_language", "en"),
                "source_language": trans_config.get("source_language", "auto"),
                "enabled": False,
                "is_running": srv._ts_get("running", False),
                "model_loaded": srv.is_live_translation_ready(),
                "model_loading": srv._live_translation_model_loading,
                "session_id": srv._ts_get("session_id"),
                "display_epoch": srv._current_display_epoch(),  # bumps on Clear all screens
            })
            # Sleep longer when translation is disabled
            srv.socketio.sleep(update_interval * 2)
            continue

        try:
            is_running = srv._ts_get("running", False)
            if not is_running:
                # Send empty data when stopped
                srv.socketio.emit("translation_update", {
                    "segments": [],
                    "in_progress": None,
                    "target_language": trans_config.get("target_language", "en"),
                    "source_language": trans_config.get("source_language", "auto"),
                    "enabled": True,
                    "is_running": False,
                    "model_loaded": srv.is_live_translation_ready(),
                    "model_loading": srv._live_translation_model_loading,
                    "session_id": srv._ts_get("session_id"),
                    "display_epoch": srv._current_display_epoch(),  # bumps on Clear all screens
                })
                srv.socketio.sleep(update_interval)
                continue

            target_lang = trans_config.get("target_language", "en")
            source_lang = trans_config.get("source_language", "auto")

            # Resolve "auto" source language to actual language
            if source_lang == "auto":
                source_lang = srv.config.get("audio", {}).get("language", "en")
                if source_lang == "auto":
                    source_lang = "en"  # Default fallback

            # Get finalized entries from database (use translation-specific limit)
            translation_limit = trans_config.get("max_entries_to_send")
            entries = srv.get_new_entries(limit_override=translation_limit)
            cache = srv.get_translation_cache()
            translated_segments = []

            # Check if Whisper-based translation is active (translations already cached by transcription loop)
            _translation_method = trans_config.get("translation_method", "nllb")
            _whisper_translation_active = _translation_method in ("whisper_translate", "whisper_forced_lang")

            # Check if corrections features are enabled for translation confidence
            corrections_cfg = srv.config.get("corrections", {})
            want_confidence = corrections_cfg.get("enabled", True) and corrections_cfg.get("confidence_highlighting", True)
            n_alternatives = corrections_cfg.get("n_best_alternatives", {}).get("translation_count", 3) if corrections_cfg.get("enabled", True) else 0

            # Max 5: beyond that the combined NLLB input approaches the 1024-token truncation
            # The LLM has its own setting (live_translation.llm.context_window, default 1);
            # see stt.llm_translate.effective_context_window.
            context_window = _effective_context_window(trans_config)

            # The LLM has its own, much smaller ceiling: n_ctx. Where NLLB silently
            # truncates a too-long input, llama.cpp raises and the caption drops to the
            # NMT model — losing the engine the operator chose over a prefix that is
            # only there to help. So the prefix is sized to fit and the oldest entries
            # shed, which costs context instead of costing the LLM. Computed once per
            # cycle: the budget is the same for every segment in it.
            _llm_ctx_budget = None
            _llm_ctx_counter = None
            # _uses_local_llm, not just the method: n_ctx belongs to the GGUF this box
            # constructs. An endpoint model's window is the other machine's business.
            if context_window > 1 and _uses_local_llm(trans_config):
                try:
                    _cw_llm_cfg = trans_config.get("llm") or {}
                    _cw_max_tokens = coerce_int(_cw_llm_cfg.get("max_tokens"), 160, lo=16, hi=1024)
                    # A style with no system prompt reserves nothing for one; sizing
                    # the prefix against a prompt that is never sent would shed
                    # context the window actually had room for.
                    _cw_style = _llm_prompt_style(
                        _cw_llm_cfg.get("prompt_style"), _cw_llm_cfg.get("gguf_repo"),
                        _cw_llm_cfg.get("gguf_file"), _cw_llm_cfg.get("gguf_path"))
                    _cw_prompt = _llm_system_prompt(
                        _cw_llm_cfg.get("system_prompt") or _DEFAULT_LLM_SYSTEM_PROMPT,
                        target_lang, TRANSLATION_LANGUAGES) if _llm_uses_system_prompt(_cw_style) else ""
                    _llm_ctx_budget, _llm_ctx_counter = srv._llm_budget_for(
                        _cw_llm_cfg, _cw_prompt, _cw_max_tokens)
                except Exception:
                    pass  # sizing is an optimisation; the backstop in _translate_via_llm still holds
            _llm_ctx_shrunk = False  # log a shrink once per cycle, not once per caption

            max_translations_per_cycle = 3  # Limit new translations per cycle so cached segments emit fast

            # Offloaded calls run beside this loop (stt.offload_jobs) so one slow call
            # holds up only its own caption. Only with fallback "skip": with "local" a
            # failed call falls through to this machine's own model, and those models
            # are only safe on one thread. Local translation stays inline as before.
            _rc_cycle = trans_config.get("remote", {}) or {}
            _offload_concurrent = bool(
                _rc_cycle.get("enabled") and _rc_cycle.get("endpoint")
                and _rc_cycle.get("fallback", "skip") == "skip"
                and not _whisper_translation_active and not srv.DEMO)
            _cycle_session = srv._ts_get("session_id")
            srv._offload_jobs.drop_other_sessions(_cycle_session)

            # Budget the cycle's fresh translations newest-first (with one slot
            # reserved for the oldest so the tail still clears). FIFO drain would
            # translate the segment a live consumer needs *last* during a backlog.
            _allowed_fresh = set()
            _backlogged = False
            _pending_fresh = []
            # A demo displays the translations the recording was captioned with and
            # never produces new ones: it has no model, and the alternatives are an
            # LLM endpoint or a paired machine. Left to the loop below, an operator's
            # drop-in session with any untranslated row would try all three.
            _now_cycle = time.time()
            if not _whisper_translation_active and not srv.DEMO:
                for _e in entries:
                    if _e[10]:
                        continue
                    if len(_e) > 7 and _e[7]:
                        continue  # translation already stored in DB
                    if cache.get(_e[0], _e[2], target_lang) or cache.get(_e[0], _e[2], target_lang, accept_stale_lang=True):
                        continue
                    if srv._offload_jobs.busy(_cycle_session, _e[0]):
                        continue  # already with the paired server, or its answer is waiting
                    if not srv._live_translate_attempts.should_attempt(_e[0], _now_cycle):
                        # Tried recently and nothing translated it. Retrying every 0.5s
                        # cycle would spend a 15s timeout per cycle per caption on a slow
                        # peer, which would stall the pump far worse than the fallback it
                        # is repairing. It stays out of the backlog count for the same
                        # reason: it is not waiting on the model, it is waiting on a clock.
                        continue
                    _pending_fresh.append(_e[0])
                if len(_pending_fresh) > max_translations_per_cycle:
                    _backlogged = True
                    _allowed_fresh = set(_pending_fresh[-(max_translations_per_cycle - 1):]) | {_pending_fresh[0]}
                else:
                    _allowed_fresh = set(_pending_fresh)
                if _offload_concurrent:
                    # Only as many as there are free slots: the rest wait their turn
                    # newest-first, as they would have inline.
                    _free = srv._offload_jobs.slots()
                    if len(_allowed_fresh) > _free:
                        _allowed_fresh = set(sorted(_allowed_fresh, reverse=True)[:_free])
                # Published for the sermon summariser, which shares the local model and
                # steps aside while captions are queued. Republished inside the loop below
                # as well: one publish per cycle goes stale during the very cycle it
                # matters, because a backlogged cycle spends 15s per caption in the remote
                # call and the summariser reads the age of this timestamp, not its count.
                srv._translation_pending["count"] = len(_pending_fresh)
                srv._translation_pending["at"] = time.time()
                if _backlogged != _translation_backlog_state["active"]:
                    _translation_backlog_state["active"] = _backlogged
                    if _backlogged:
                        print(f"[TRANSLATION] Backlog: {len(_pending_fresh)} segments pending — draining newest-first, extras paused", flush=True)
                    else:
                        print("[TRANSLATION] Backlog cleared", flush=True)

            if dbg:
                # Loop detector: track how many consecutive cycles each segment
                # stays "fresh-pending" (never persisting). A segment stuck here
                # is the repeating-phrase signature.
                _pf = set(_pending_fresh)
                for _sid in list(_dbg_pending_streak):
                    if _sid not in _pf:
                        del _dbg_pending_streak[_sid]
                for _sid in _pf:
                    _dbg_pending_streak[_sid] = _dbg_pending_streak.get(_sid, 0) + 1
                _rc = trans_config.get("remote", {})
                print(f"[TRANS-DBG] cycle entries={len(entries)} pending_fresh={_pending_fresh} "
                      f"allowed={sorted(_allowed_fresh)} backlog={_backlogged} "
                      f"remote_enabled={bool(_rc.get('enabled') and _rc.get('endpoint'))} "
                      f"ready={srv.is_live_translation_ready()} trusted={len(srv._trusted_translation_clients)} "
                      f"target={target_lang} whisper={_whisper_translation_active}", flush=True)
                for _sid, _k in _dbg_pending_streak.items():
                    if _k >= 3:
                        _txt = next((e[2] for e in entries if e[0] == _sid), "")
                        print(f"[TRANS-DBG] LOOP-SUSPECT seg {_sid} pending {_k} cycles — never persisting; text='{_txt[:60]}'", flush=True)

            # While backlogged, skip confidence/alternatives on fresh translations
            # to raise drain throughput (cached extras still display normally)
            _want_conf_cycle = want_confidence and not _backlogged
            _n_alt_cycle = 0 if _backlogged else n_alternatives
            # Captions still waiting for a translation this cycle; see stt/caption_order.py
            srv._caption_order.begin_cycle(_cycle_session)
            _order_pending = []
            for idx, entry in enumerate(e for e in entries if not e[10]):
                seg_id = entry[0]
                original_text = entry[2]
                _fresh = None  # this caption's (translation, extras, engine, model, peer) when one arrives
                # Re-stamp the backlog hint as the cycle goes. Published once at the top of
                # the cycle it is already a minute old by the end of a backlogged one, and
                # the summariser reads a stale hint as "the pump is idle" — which is how a
                # sermon chunk came to take the model in the middle of a service.
                if srv._translation_pending["count"]:
                    srv._translation_pending["at"] = time.time()

                # Whisper-based translation: translations saved to DB by subprocess
                # (subprocess cache is in separate memory, so read from DB instead)
                if _whisper_translation_active:
                    cached = cache.get(seg_id, "", target_lang)
                    if not cached:
                        cached = cache.get(seg_id, "", target_lang, accept_stale_lang=True)
                    if not cached and len(entry) > 7 and entry[7]:
                        # Read translation from DB (written by subprocess)
                        cached = entry[7]
                        cache.set(seg_id, "", cached, entry[8] or target_lang)
                    translated_text = cached if cached else original_text
                    extras = None
                    seg_data = {
                        "id": seg_id,
                        "timestamp": entry[1],
                        "original_text": original_text,
                        "translated_text": translated_text,
                        "start": entry[3],
                        "end": entry[4],
                        "completed": True,
                    }
                    if not srv.is_whisper_hallucination(translated_text):
                        translated_segments.append(seg_data)
                    continue

                # Check cache first (exact language match)
                cached = cache.get(seg_id, original_text, target_lang)
                if cached:
                    translated_text = cached
                    # Get cached extras (confidence, alternatives)
                    extras = cache.get_extras(seg_id) if want_confidence else None
                    if dbg:
                        _dbg_branches.append((seg_id, "cache"))
                else:
                    # After a hot language switch, keep old translations for already-translated segments
                    # instead of retranslating everything — only new segments get the new language
                    stale_cached = cache.get(seg_id, original_text, target_lang, accept_stale_lang=True)
                    if stale_cached:
                        translated_text = stale_cached
                        extras = cache.get_extras(seg_id) if want_confidence else None
                        seg_data = {
                            "id": seg_id,
                            "timestamp": entry[1],
                            "original_text": original_text,
                            "translated_text": translated_text,
                            "start": entry[3],
                            "end": entry[4],
                            "completed": True,
                        }
                        if extras:
                            seg_data["confidence"] = extras.get("confidence")
                            seg_data["alternatives"] = extras.get("alternatives", [])
                        if not srv.is_whisper_hallucination(translated_text):
                            translated_segments.append(seg_data)
                        if dbg:
                            _dbg_branches.append((seg_id, "stale"))
                        continue
                    # Cache cold (e.g. server restart): seed from DB if it has any translation
                    # and skip live retranslation, same as stale-lang cache hit.
                    if len(entry) > 7 and entry[7]:
                        db_translation = entry[7]
                        db_lang = entry[8] if len(entry) > 8 and entry[8] else target_lang
                        cache.set(seg_id, original_text, db_translation, db_lang)
                        if not srv.is_whisper_hallucination(db_translation):
                            translated_segments.append({
                                "id": seg_id,
                                "timestamp": entry[1],
                                "original_text": original_text,
                                "translated_text": db_translation,
                                "start": entry[3],
                                "end": entry[4],
                                "completed": True,
                            })
                        if dbg:
                            _dbg_branches.append((seg_id, "db_seed"))
                        continue
                    # An offloaded call that has finished since the last cycle: apply it
                    # below exactly as an inline one would be. One still running keeps
                    # its caption off the screen until it answers, as a slow inline call
                    # did, but without holding up anything else.
                    _found, _answer = srv._offload_jobs.take(_cycle_session, seg_id)
                    if _found:
                        if isinstance(_answer, Exception):
                            print(f"[TRANSLATION] offloaded call for segment {seg_id} failed: {_answer}", flush=True)
                            _answer = (original_text, None, MT_ENGINE_NONE, None, None)
                        _fresh = _answer
                        if dbg:
                            _dbg_branches.append((seg_id, "offload(answer)"))
                    elif srv._offload_jobs.busy(_cycle_session, seg_id):
                        if dbg:
                            _dbg_branches.append((seg_id, "offload(in-flight)"))
                        _order_pending.append(seg_id)
                        continue
                    # Over this cycle's translation budget — a later cycle picks it
                    # up (newest-first); skip emission until it's translated
                    elif seg_id not in _allowed_fresh:
                        if dbg:
                            _dbg_branches.append((seg_id, "over_budget"))
                        _order_pending.append(seg_id)
                        continue

                    if not _found:
                        # Build context from preceding segments if context_window > 1.
                        # The combined (context + target) text is translated in one call, then the
                        # target's portion is extracted by sentence-count alignment. If alignment
                        # fails (translator merged sentences), fall back to translating the target
                        # alone - never emit the combined translation.
                        text_to_translate = original_text
                        num_ctx_sentences = 0
                        ctx_char_ratio = None
                        if context_window > 1 and idx > 0:
                            ctx_start = max(0, idx - (context_window - 1))
                            context_texts = [entries[j][2] for j in range(ctx_start, idx)]
                            if context_texts and _llm_ctx_budget is not None:
                                _fitted = _llm_fit_context(
                                    context_texts, original_text, _llm_ctx_budget,
                                    counter=_llm_ctx_counter)
                                if len(_fitted) != len(context_texts):
                                    if not _llm_ctx_shrunk:
                                        print(f"[LLM-TRANSLATE] context trimmed to "
                                              f"{len(_fitted)}/{len(context_texts)} segments "
                                              f"to fit the {_llm_ctx_budget}-token budget")
                                        _llm_ctx_shrunk = True
                                    context_texts = _fitted
                            if context_texts:
                                context_prefix = " ".join(context_texts)
                                num_ctx_sentences = count_sentence_units(context_prefix)
                                text_to_translate = context_prefix + " " + original_text
                                # Context share of the source — guides the proportional
                                # split when the translator merges sentences
                                ctx_char_ratio = (len(context_prefix) + 1) / max(1, len(text_to_translate))

                        _call = functools.partial(
                            _translate_fresh_caption, text_to_translate, original_text,
                            num_ctx_sentences, ctx_char_ratio, _want_conf_cycle or _n_alt_cycle > 0,
                            _n_alt_cycle, source_lang, target_lang)
                        if _offload_concurrent:
                            # Off this thread, so a slow call holds up only its own caption.
                            # The answer is applied by the branch above on a later cycle.
                            srv._offload_jobs.submit(_cycle_session, seg_id, _call)
                            if dbg:
                                _dbg_branches.append((seg_id, "offload(submitted)"))
                            _order_pending.append(seg_id)
                            continue
                        _fresh = _call()

                if _fresh is not None:
                    translated_text, extras, _mt_engine, _mt_model, _peer_working = _fresh
                    # Two ways translate_live_text hands back the source text rather than a
                    # translation, and they need different answers:
                    #
                    #   the model is still loading — an echo, not an attempt. Show nothing,
                    #   store nothing; the row stays NULL and is picked up once it is up.
                    #
                    #   nothing translated it (remote timed out with fallback "skip", or the
                    #   LLM declined) — show the source, because the operator needs to see
                    #   the caption, but never store it. Storing it is what made 30 of 448
                    #   captions in one service permanently Russian in an English SRT: the
                    #   row stops matching translated_text IS NULL, so neither this loop nor
                    #   the backfill nor the replay can ever reach it again.
                    _show_it, _persist_it = _persist_decision(
                        _mt_engine, MT_ENGINE_NONE, srv.is_live_translation_ready())
                    if not _show_it:
                        if dbg:
                            _dbg_branches.append((seg_id, "warmup_skip"))
                        _order_pending.append(seg_id)
                        continue
                    if not _persist_it:
                        srv._live_translate_attempts.record_failure(
                            seg_id, translated_text, time.time(), peer_working=_peer_working)
                        _note_failed_translation(seg_id)
                        # Never shown live: a source-language stand-in would be replaced
                        # on screen later. The backfill still repairs the record.
                        srv._caption_order.skip(seg_id, f"translation failed ({_mt_engine})", time.time())
                        if dbg:
                            _dbg_branches.append((seg_id, "mt_none(skipped)"))
                        continue
                    elif extras is not None:
                        cache.set_with_extras(seg_id, original_text, translated_text, target_lang,
                                              confidence=extras.get("confidence"), alternatives=extras.get("alternatives", []))
                    else:
                        cache.set(seg_id, original_text, translated_text, target_lang)

                    # Save translation to database — only for a caption something actually
                    # translated; see the decision above.
                    if _persist_it:
                        srv._live_translate_attempts.record_success(seg_id)
                        try:
                            current_db = srv._ts_get("db_name")
                            if current_db and os.path.exists(current_db):
                                # timeout/busy_timeout match every other short-lived writer here
                                # (e.g. /api/transcription/correct). The transcription worker holds
                                # the session's long-lived connection, so a partial snapshot or a
                                # finalize batch can be mid-write when this lands; on the default
                                # 5s this raised "database is locked" instead of waiting, and a lost
                                # write leaves the row NULL to be retried every cycle thereafter.
                                with sqlite3.connect(current_db, timeout=30.0) as _tconn:
                                    _tconn.execute("PRAGMA busy_timeout=30000")
                                    _tconn.execute(
                                        "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                                        " translation_ts_ms = ?, mt_engine = ?, mt_model = ?, "
                                        + _MT_LIVE_SUCCESS_SET + " WHERE id = ?",
                                        (translated_text, target_lang, int(time.time() * 1000),
                                         _mt_engine, _mt_model, seg_id),
                                    )
                                    _tconn.commit()
                                    if dbg:
                                        _row = _tconn.execute("SELECT translated_text FROM transcriptions WHERE id = ?", (seg_id,)).fetchone()
                                        _reread = _row[0] if _row else "<no row>"
                                        _dbg_branches.append((seg_id, "fresh(persist=ok)"))
                                        if not _reread:
                                            print(f"[TRANS-DBG] seg {seg_id} committed but re-read translated_text={_reread!r} (persist not sticking)", flush=True)
                            elif dbg:
                                _dbg_branches.append((seg_id, "fresh(persist=no-db)"))
                        except Exception as e:
                            # Translation still shows from cache, but won't survive a
                            # page reload — surface the reason instead of hiding it
                            print(f"[TRANSLATION] DB save failed for segment {seg_id}: {e}", flush=True)
                            if dbg:
                                _dbg_branches.append((seg_id, f"fresh(persist=FAIL:{e})"))

                # Skip known Whisper hallucinations in translated text
                if srv.is_whisper_hallucination(translated_text):
                    print(f"[SKIP HALLUCINATION-TRANSLATION] '{translated_text[:40]}'", flush=True)
                    continue

                seg_data = {
                    "id": seg_id,
                    "timestamp": entry[1],
                    "original_text": original_text,
                    "translated_text": translated_text,
                    "start": entry[3],
                    "end": entry[4],
                    "completed": True,
                }
                if extras:
                    seg_data["confidence"] = extras.get("confidence")
                    seg_data["alternatives"] = extras.get("alternatives", [])
                translated_segments.append(seg_data)

            # Only ever grow the list at its end: a caption finished ahead of an
            # earlier one waits for it (bounded), so a reveal never sees a line
            # inserted above what it has shown. See stt/caption_order.py.
            translated_segments = srv._caption_order.order(
                translated_segments, _order_pending, time.time(),
                coerce_float(trans_config.get("in_order_hold_seconds"),
                             _caption_order_mod.DEFAULT_HOLD_SECONDS, lo=0.0, hi=120.0))
            for _event in srv._caption_order.drain_events():
                print(f"[CAPTION-ORDER] {_event}", flush=True)

            # Always send in-progress text; is_translated tells the frontend whether
            # it's in the target language (so it can suppress source-language flash).
            in_progress_translation = None
            in_progress = srv._ts_get("live_text", "")
            # Suppress on the SOURCE text — a source-language hallucination that
            # gets translated first would otherwise slip past a check on the
            # translated string. Also covers the music-detected gate.
            if not srv._live_preview_suppressed(in_progress):
                should_translate_ip = (trans_config.get("translate_in_progress", False)
                                       and not _whisper_translation_active and not srv.DEMO)
                if should_translate_ip:
                    translated_in_progress = translate_live_text(in_progress, source_lang, target_lang)
                else:
                    translated_in_progress = in_progress  # untranslated; frontend filters by is_translated
                if not srv.is_whisper_hallucination(translated_in_progress):
                    in_progress_translation = {
                        "original_text": in_progress,
                        "translated_text": translated_in_progress,
                        "is_translated": should_translate_ip,
                        "start": srv._ts_get("live_start", 0),
                        "end": srv._ts_get("live_end", 0),
                        "completed": False,
                        "segment_id": None,  # not yet persisted — no db row/segment_id
                    }

            # Tag denied state per segment (so the output can hide denied rows and the
            # corrections page can show them struck-through). Built from the DB rows above.
            _denied_by_id = {
                e[0]: (bool(e[10]) if len(e) > 10 and e[10] is not None else False)
                for e in entries
            }
            for _seg in translated_segments:
                _seg["denied"] = _denied_by_id.get(_seg["id"], False)
            srv._attach_segment_ids(translated_segments)

            if dbg:
                _brs = " ".join(f"{_sid}={_b}" for _sid, _b in _dbg_branches) or "(none)"
                print(f"[TRANS-DBG] branches: {_brs}", flush=True)
                # cycle_ms is the loop's own cost: everything from picking up the DB
                # rows through the translate calls. Subtracting the rtt= lines above
                # it attributes lag to the loop vs the remote model.
                print(f"[TRANS-DBG] emit ids={[s['id'] for s in translated_segments]} "
                      f"count={len(translated_segments)} in_progress={in_progress_translation is not None} "
                      f"cycle_ms={(time.perf_counter() - _cycle_t0) * 1000:.0f} "
                      f"interval_ms={update_interval * 1000:.0f}", flush=True)

            # Emit translation update
            srv.socketio.emit("translation_update", {
                "segments": translated_segments,
                "in_progress": in_progress_translation,
                "target_language": target_lang,
                "target_language_name": TRANSLATION_LANGUAGES.get(target_lang, target_lang),
                "source_language": source_lang,
                "enabled": True,
                "is_running": is_running,
                "model_loaded": srv.is_live_translation_ready(),
                "model_loading": srv._live_translation_model_loading,
                "session_id": srv._ts_get("session_id"),
                "display_epoch": srv._current_display_epoch(),  # bumps on Clear all screens
            })

            # Repair captions the live window can no longer reach. Done after the
            # emit so it never delays a live caption, and only while idle so it
            # never competes with one for the model.
            if not _backlogged and not _whisper_translation_active and srv.is_live_translation_ready():
                _run_translation_backfill(entries, source_lang, target_lang, dbg)

        except (BrokenPipeError, EOFError, ConnectionError):
            # Manager proxy gone — server restarting/shutting down. Exit quietly.
            srv._server_shutting_down.set()
            return
        except Exception as e:
            print(f"[LIVE-TRANSLATION EMIT ERROR] {e}")
            import traceback
            traceback.print_exc()

        srv.socketio.sleep(update_interval)


def _translate_fresh_caption(text_to_translate, original_text, num_ctx_sentences,
                             ctx_char_ratio, want_extras, n_alt, source_lang, target_lang):
    """One caption through translate_live_text, with any context cut back out.

    Returns (translated_text, extras, mt_engine, mt_model, peer_working). Reads only its
    arguments and this thread's own provenance, so it may run on the emit loop's thread
    or beside it (stt.offload_jobs). It changes no shared state: the caller applies the
    result.
    """
    if want_extras:
        result = translate_live_text(
            text_to_translate, source_lang, target_lang,
            return_extras=True, num_alternatives=n_alt,
        )
        if num_ctx_sentences:
            extracted = extract_context_translation(result.get("text", ""), num_ctx_sentences, ctx_char_ratio)
            if extracted:
                result["text"] = extracted
                result["alternatives"] = [
                    alt_extracted for alt_extracted in (
                        extract_context_translation(a, num_ctx_sentences, ctx_char_ratio)
                        for a in result.get("alternatives", [])
                    ) if alt_extracted
                ]
            else:
                # Alignment failed - retranslate without context
                result = translate_live_text(
                    original_text, source_lang, target_lang,
                    return_extras=True, num_alternatives=n_alt,
                )
        translated_text = result["text"]
        extras = {"confidence": result.get("confidence"), "alternatives": result.get("alternatives", [])}
    else:
        translated_text = translate_live_text(text_to_translate, source_lang, target_lang)
        if num_ctx_sentences and isinstance(translated_text, str):
            extracted = extract_context_translation(translated_text, num_ctx_sentences, ctx_char_ratio)
            translated_text = extracted if extracted else translate_live_text(original_text, source_lang, target_lang)
        extras = None
    # Read before anything else translates on this thread: the record is the last call's.
    mt_engine, mt_model = last_mt_provenance()
    # Asked only when nothing translated it, and here rather than by the caller because
    # how a paired server failed is this thread's record too.
    peer_working = _peer_working_after_failure() if mt_engine == MT_ENGINE_NONE else None
    return translated_text, extras, mt_engine, mt_model, peer_working


def _peer_working_after_failure():
    """Whether the paired server this thread's last caption failed on is still working.

    False when it could not be reached, True or False from its own report when the
    call timed out, None (the plain attempt cap) for anything else, including every
    failure that never involved a paired server. Must be called on the thread that
    translated, straight after.
    """
    failure = getattr(srv._mt_provenance, "remote_failure", None)
    if not failure:
        return None
    kind, endpoint = failure
    if kind == _PEER_DOWN:
        return False
    if kind != _PEER_TIMEOUT:
        return None
    try:
        resp = srv._peer_request(
            "POST", endpoint, "/api/translate/heartbeat",
            json={"port": coerce_int(srv.config.get("web_server", {}).get("port"),
                                     _DEFAULT_PORT, lo=1, hi=65535)},
            timeout=3)
        working = _peer_is_working(_parse_peer_load(resp.json()))
    except Exception as e:
        # Too busy to answer a heartbeat in 3s is not a server that is getting through
        # its queue.
        print(f"[REMOTE_TRANSLATE] {endpoint} did not answer a status check ({type(e).__name__})")
        return False
    print(f"[REMOTE_TRANSLATE] after a timeout {endpoint} reports "
          f"{'working' if working else 'not working' if working is False else 'nothing (older version)'}")
    return working


def _note_failed_translation(seg_id):
    """Count a try that came back untranslated in the session database (mt_attempts).

    Best-effort and never raised: losing one count costs a little trace, while an
    exception here would cost the caption loop.
    """
    try:
        current_db = srv._ts_get("db_name")
        if not current_db or not os.path.exists(current_db):
            return
        with sqlite3.connect(current_db, timeout=30.0) as _conn:
            _conn.execute("PRAGMA busy_timeout=30000")
            _record_failed_attempt(_conn, seg_id)
            _conn.commit()
    except Exception as e:
        print(f"[TRANSLATION] could not record a failed attempt for segment {seg_id}: {e}", flush=True)


def _run_translation_backfill(entries, source_lang, target_lang, dbg=False):
    """Translate one caption that has fallen behind the live translation window.

    The live loop only sees the newest ``max_entries_to_send`` visible rows and
    drains a backlog newest-first, so a long enough backlog can push an
    untranslated row out of the window for good — leaving a caption that was
    spoken permanently NULL in the session database and missing from the SRT and
    HTML exports.

    One row per cycle, idle cycles only, and the result is written to the
    database *without* being emitted: the point is to repair the archive, not to
    make an old caption reappear on a live display that has long moved past it.
    """
    try:
        current_db = srv._ts_get("db_name")
        if not current_db or not os.path.exists(current_db):
            return

        # Attempt counts belong to one session; a new session starts clean.
        _session = srv._ts_get("session_id")
        if srv._translation_backfill_session["id"] != _session:
            srv._translation_backfill_session["id"] = _session
            srv._translation_backfill.reset()

        if srv.DEMO:
            return  # this routine's whole job is to find untranslated rows and translate them

        visible_ids = [e[0] for e in entries]
        if not visible_ids:
            return  # nothing visible yet — the window hasn't moved past anything

        with sqlite3.connect(current_db, timeout=30.0) as _conn:
            _conn.execute("PRAGMA busy_timeout=30000")
            orphans = _conn.execute(
                """
                SELECT id, text FROM transcriptions
                WHERE COALESCE(is_final, 1) = 1
                  AND COALESCE(denied, 0) = 0
                  AND translated_text IS NULL
                  AND TRIM(text) != ''
                  AND id < ?
                ORDER BY id DESC
                LIMIT 50
                """,
                (min(visible_ids),),
            ).fetchall()
        if not orphans:
            return

        text_by_id = {row[0]: row[1] for row in orphans}
        eligible = srv._translation_backfill.eligible(text_by_id)
        picked = select_backfill_ids(eligible, visible_ids, limit=1)
        if not picked:
            return

        seg_id = picked[0]
        srv._translation_backfill.record(seg_id)
        translated = translate_live_text(text_by_id[seg_id], source_lang, target_lang)
        if not translated or not translated.strip():
            _note_failed_translation(seg_id)
            return  # counted as an attempt; gives up after DEFAULT_MAX_ATTEMPTS
        if srv.is_whisper_hallucination(translated):
            _note_failed_translation(seg_id)
            return

        _mt_engine, _mt_model = last_mt_provenance()
        # With remote fallback "skip", translate_live_text hands back the source
        # text unchanged. The live loop can afford to show that — the row is
        # retried next cycle — but persisting it here would permanently mark the
        # caption translated with its own source. Leave it NULL and retry.
        if _mt_engine == MT_ENGINE_NONE:
            _note_failed_translation(seg_id)
            return

        with sqlite3.connect(current_db, timeout=30.0) as _conn:
            _conn.execute("PRAGMA busy_timeout=30000")
            _conn.execute(
                "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                " translation_ts_ms = ?, mt_engine = ?, mt_model = ?, "
                + _MT_BACKFILL_SUCCESS_SET + " WHERE id = ?",
                (translated, target_lang, int(time.time() * 1000),
                 _mt_engine, _mt_model, seg_id),
            )
            _conn.commit()
        srv._translation_backfill.succeeded(seg_id)
        print(f"[TRANSLATION] Backfilled segment {seg_id} "
              f"({len(text_by_id)} behind the live window)", flush=True)
    except Exception as e:
        # Best-effort repair — never let it break the live emit loop
        if dbg:
            print(f"[TRANS-DBG] backfill failed: {e}", flush=True)
