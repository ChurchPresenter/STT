"""Summarising the sermon once a service has ended.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sqlite3
import threading
import time
from datetime import datetime
from queue import Empty
from time import sleep

from stt.coercion import coerce_int
from stt.llm_priority import (
    KIND_CAPTION as _ACT_CAPTION,
    KIND_HEARTBEAT as _ACT_HEARTBEAT,
    hold_poll_seconds as _hold_poll_seconds,
    quiet_window as _quiet_window,
    stale_window as _stale_window,
    summariser_wait_reason as _summariser_wait_reason,
)
from stt.llm_translate import (
    build_chat_payload as _llm_chat_payload,
    extract_chat_text as _llm_extract_text,
    input_fits as _llm_input_fits,
    local_model_path as _llm_local_model_path,
    uses_local_llm as _uses_local_llm,
)
from stt.nllb_catalog import TRANSLATION_LANGUAGES
from stt.phase_marks import resolve as _phase_marks_resolve
from stt.sermon_scheduling import (
    DEFAULT_PAUSE_CEILING_SECONDS as _SERMON_PAUSE_CEILING,
    defer_scan as _sermon_defer_scan,
    finalise_expired as _sermon_finalise_expired,
    hold_reason as _sermon_hold_reason,
    pause_fields as _sermon_pause_fields,
)
from stt.sermon_summary import (
    ACTION_NOTE as _SERMON_ACTION_NOTE,
    ACTION_SKIP as _SERMON_ACTION_SKIP,
    MAP_SYSTEM as _SERMON_MAP_SYSTEM,
    STATUS_DONE as _SERMON_DONE,
    STATUS_ERROR as _SERMON_ERROR,
    STATUS_PENDING as _SERMON_PENDING,
    STATUS_RUNNING as _SERMON_RUNNING,
    build_map_prompt as _sermon_map_prompt,
    build_reduce_prompt as _sermon_reduce_prompt,
    build_translate_prompt as _sermon_translate_prompt,
    chapter_range as _sermon_chapter_range,
    chunk_rows as _sermon_chunk_rows,
    covering_summary as _sermon_covering,
    delete_summary as _sermon_delete,
    dominant_source_language as _sermon_source_language,
    ensure_tables as _sermon_ensure_tables,
    fingerprint as _sermon_fingerprint,
    format_offset as _sermon_format_offset,
    load_summaries as _sermon_load_all,
    load_summary as _sermon_load,
    mark_error as _sermon_mark_error,
    note_range_change as _sermon_note_range_change,
    parse_chapters as _sermon_parse_chapters,
    parse_sections as _sermon_parse_sections,
    parse_translation as _sermon_parse_translation,
    progress_text as _sermon_progress_text,
    range_change as _sermon_range_change,
    read_sermon_rows as _sermon_read_rows,
    ready_sermons as _sermon_ready,
    row_signature as _sermon_row_signature,
    same_language as _sermon_same_language,
    save_summary as _sermon_save,
    scan_action as _sermon_scan_action,
    sermon_ranges as _sermon_ranges,
    set_progress as _sermon_set_progress,
    snap_chapters as _sermon_snap_chapters,
    supersede as _sermon_supersede,
    transcript_text as _sermon_transcript_text,
    unfinished as _sermon_unfinished,
    wait_while as _sermon_wait_while,
)
from stt.service_phase import (
    analyze as _service_phase_analyze,
    load_analysis as _service_phase_load,
    load_corrections as _service_phase_corrections,
    read_rows as _service_phase_rows,
    save_analysis as _service_phase_save,
)

srv: Any = None


def _sermon_summary_config():
    return srv.config.get("sermon_summary", {}) or {}


def _summarise_defer_reason():
    """Why the summariser must not generate right now, or None — see stt/llm_priority.py.

    Asked on whichever machine is about to run a generation, which is not necessarily the
    machine that knows: an offload server is not transcribing and its own pump never
    publishes, so its evidence is what the paired machine has sent it. All four inputs are
    gathered here and the rule itself lives in the module, so the route, the yield and the
    worker cannot answer this question differently.
    """
    cfg = _sermon_summary_config()
    state = srv._translation_pending
    return _summariser_wait_reason(
        now=time.time(),
        transcribing=bool(srv._ts_get("running", False)),
        last_heartbeat_at=srv._peer_activity.last_seen(_ACT_HEARTBEAT),
        last_caption_at=srv._peer_activity.last_seen(_ACT_CAPTION),
        local_pending_count=int(state.get("count") or 0),
        local_pending_at=float(state.get("at") or 0),
        quiet_seconds=_quiet_window(cfg.get("peer_quiet_seconds")),
        stale_after=_stale_window(cfg.get("pending_stale_seconds")),
        defer_while_live=cfg.get("defer_while_live", True),
        pause_on_backlog=cfg.get("pause_on_backlog", True),
    )


def _sermon_captions_waiting():
    """Whether live captions need the shared model right now.

    Kept as a name because it reads well at the call sites; what changed is that it is no
    longer answered from this machine's translation pump alone. On the machine that holds
    the model that pump is not even running, which is how this check came to always
    answer "no" while a service's captions were queueing behind a summary chunk.
    """
    return _summarise_defer_reason() is not None


def _sermon_yield():
    """Give live translation the shared model between chunks.

    The summariser holds the generation lock for one chunk at a time; this is the gap in
    between, and it widens while captions are actually queued. Without it a sermon's worth
    of back-to-back chunks would win the lock every time simply by asking first.

    The bound is deliberately long: with deferral on, "wait" can legitimately mean "until
    this service ends", and the caller re-checks and defers again rather than pushing past
    it. Nothing is lost by waiting — the sermon stays queued.
    """
    srv.socketio.sleep(0.5)
    waited = 0.0
    while waited < srv._SERMON_YIELD_MAX_SECONDS and not srv._server_shutting_down.is_set():
        reason = _summarise_defer_reason()
        if not reason:
            break
        interval, should_log = _hold_poll_seconds(waited)
        if should_log:
            print(f"[SERMON] holding the model: {reason}", flush=True)
        # Time parked here does not count against the end-of-session deadline either: this
        # is the same standing aside the worker does, just inside a run rather than before
        # one, and the session it is holding back is equally not being worked on.
        _sermon_note_pause(True)
        srv.socketio.sleep(interval)
        waited += interval
    _sermon_note_pause(False)


def _sermon_model_label(llm_cfg):
    """What produced a summary, for the stored provenance.

    A summary generated on the paired machine is recorded as such: months later, "which
    model wrote this" and "which machine ran it" are the same question.
    """
    kind, detail = _sermon_llm_target(llm_cfg)
    if kind == "local":
        return os.path.basename(detail) or "local"
    if kind == "peer":
        # Without the scheme: it is the machine that matters, and that is the form already
        # stored against every summary generated so far.
        return "peer:" + detail.split("://", 1)[-1]
    if kind == "endpoint":
        return llm_cfg.get("model") or "endpoint"
    return ""


def _sermon_peer_endpoint():
    """The paired machine to ask for inference, as a URL that can actually be called.

    Through _get_remote_endpoint_safe, which is what every other call to the peer uses: the
    endpoint is stored the way an operator types it ("192.168.2.52:8080"), and that helper is
    what adds the scheme and fills in a missing port. Reading remote["endpoint"] directly
    produced a string requests refuses outright — translation worked over the identical
    config only because it had never skipped this step.

    Offload is configured for captions, but the peer it names is the machine holding the
    model — so it is also the answer to "who can summarise for me" on a box that has no model
    of its own. That is what makes .62 work without configuring the same peer twice.
    """
    remote = (srv.config.get("live_translation", {}) or {}).get("remote", {}) or {}
    if not (remote.get("enabled") and (remote.get("endpoint") or "").strip()):
        return ""
    return srv._get_remote_endpoint_safe() or ""


def _sermon_llm_target(llm_cfg):
    """Where summarising would run: ('local'|'endpoint'|'peer', detail), or (None, reason).

    Explicit configuration wins and offload is the fallback, so a machine told to use a
    particular model keeps using it whether or not its captions go elsewhere. The single
    source of truth for the route, the worker and the provenance label alike, so none of
    them can disagree about whether a run is worth starting.
    """
    provider = (llm_cfg.get("provider") or "endpoint").strip().lower()
    if provider == "local":
        path = (llm_cfg.get("gguf_path") or "").strip()
        if not path:
            repo = (llm_cfg.get("gguf_repo") or "").strip()
            name = (llm_cfg.get("gguf_file") or "").strip()
            path = _llm_local_model_path(srv.MODELS_DIR, repo, name) if (repo and name) else ""
        if path and os.path.isfile(path):
            # Reported separately from "nothing configured": the operator picked a model and
            # the runtime for it is missing, which is a different thing to go and fix.
            if not srv.local_llm_available():
                return None, ("llama-cpp-python is not installed, so the configured local "
                              "model cannot run")
            return "local", path
    elif (llm_cfg.get("endpoint") or "").strip():
        return "endpoint", llm_cfg["endpoint"].strip()

    remote = (srv.config.get("live_translation", {}) or {}).get("remote", {}) or {}
    if remote.get("enabled") and (remote.get("endpoint") or "").strip():
        peer = _sermon_peer_endpoint()
        if peer:
            return "peer", peer
        # Configured but unresolvable is a different complaint from unconfigured, and
        # sends the operator to a different place.
        return None, (f"The paired machine at {remote['endpoint']} could not be reached. "
                      f"Check the offload endpoint in the translation settings.")
    return None, ("No LLM is configured. Set one in the translation settings "
                  "(a local GGUF, or an endpoint), or offload translation to a machine "
                  "that has one.")


def _sermon_llm_unavailable(llm_cfg):
    """Why this machine cannot summarise, or None if it can."""
    kind, detail = _sermon_llm_target(llm_cfg)
    return None if kind else detail


class _PeerBusy(Exception):
    """The paired machine is translating captions and declined the work for now."""


class _SermonUnavailable(Exception):
    """The call could not be made at all — as opposed to a model that replied with nothing.

    The distinction is the whole point. Returning None for both meant the worker could not
    tell a fatal condition from one weak chunk, so an unusable endpoint was reported as "the
    model returned nothing for any part" after grinding through thirty chunks that never had
    a chance.
    """


def _sermon_llm_generate(system_prompt, user_text, max_tokens, llm_cfg):
    """One summarisation call, wherever this machine's model actually lives.

    Deliberately not routed through _translate_via_llm: that path validates its output as a
    caption (length, expansion, script) and feeds _record_local_translate_ms. A summary
    fails every one of those checks by design, and folding its multi-second generations into
    the caption-latency EMA would make the health dashboard unreadable.

    Raises _PeerBusy when the peer declines; the caller retries that chunk rather than
    losing the sermon over it.
    """
    kind, detail = _sermon_llm_target(llm_cfg)
    if kind is None:
        # Backstop only: every caller checks first, so reaching this means configuration
        # changed mid-run. Deliberately silent — it used to log once per chunk.
        return None

    if kind == "local":
        llm = srv.get_local_llm(llm_cfg)
        if llm is None:
            return None
        try:
            with srv._local_llm_gen_lock:
                out = llm.create_chat_completion(
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": user_text}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
            return _llm_extract_text(out)
        except Exception as e:
            raise _SermonUnavailable(
                f"the local model failed: {type(e).__name__}: {e}") from e

    if kind == "peer":
        # Through _peer_request so the bearer token and the 403 self-heal come for free —
        # the same door every other call to the paired machine goes through.
        try:
            resp = srv._peer_request("POST", detail, "/api/llm/summarize", timeout=180, json={
                "system": system_prompt, "user": user_text, "max_tokens": max_tokens})
            try:
                data = resp.json()
            except Exception:
                data = {}
            # Busy only when the peer says so. Treating every 503 as busy meant a refusal it
            # could never recover from would be retried for ten minutes a part.
            if data.get("busy"):
                raise _PeerBusy()
            if resp.status_code >= 400 or not data.get("success"):
                # Its own words if it gave any: being answered and refused is not the same as
                # not being reached, and this is the only place that distinction survives.
                reason = data.get("error")
                raise _SermonUnavailable(
                    f"the paired machine at {detail} refused: {reason}" if reason else
                    f"the paired machine at {detail} answered {resp.status_code}")
            return data.get("text") or None
        except (_PeerBusy, _SermonUnavailable):
            raise
        except Exception as e:
            raise _SermonUnavailable(
                f"could not reach the paired machine at {detail}: "
                f"{type(e).__name__}: {e}") from e

    payload = _llm_chat_payload(llm_cfg.get("model") or "", user_text, system_prompt,
                               max_tokens=max_tokens, keep_alive=llm_cfg.get("keep_alive", -1))
    headers = {}
    if (llm_cfg.get("api_key") or "").strip():
        headers["Authorization"] = f"Bearer {llm_cfg['api_key'].strip()}"
    try:
        import requests as _req
        # A summary is not a caption: nobody is waiting on it in real time, so it gets a
        # generous timeout rather than the caption path's few seconds.
        resp = _req.post(detail, json=payload, headers=headers, timeout=120)
        resp.raise_for_status()
        return _llm_extract_text(resp.json())
    except Exception as e:
        raise _SermonUnavailable(
            f"could not reach the LLM endpoint at {detail}: "
            f"{type(e).__name__}: {e}") from e


def _sermon_budget(llm_cfg, system_prompt, reply_tokens):
    """(input token budget, counter) for one call, from the configured context window."""
    return srv._llm_budget_for(llm_cfg, system_prompt, reply_tokens)


def _sermon_fold(gists, llm_cfg, cfg, reduce_system, floor, ceiling):
    """Condense gists until the reduce prompt fits the context window.

    A long service can produce more part-summaries than the window holds. Folding adjacent
    pairs keeps the timeline ordered and simply makes the chapters coarser, which is the
    right thing to lose — the alternative is truncating the tail and summarising a sermon
    that stops halfway through.
    """
    reduce_tokens = coerce_int(cfg.get("reduce_max_tokens"), 700, lo=128, hi=4096)
    budget, counter = _sermon_budget(llm_cfg, reduce_system, reduce_tokens)
    map_tokens = coerce_int(cfg.get("map_max_tokens"), 220, lo=64, hi=1024)

    for _ in range(3):
        _, user = _sermon_reduce_prompt(gists, floor=floor, ceiling=ceiling)
        if len(gists) <= 1 or _llm_input_fits(user, budget, counter=counter):
            return gists
        folded = []
        for i in range(0, len(gists), 2):
            pair = gists[i:i + 2]
            if len(pair) == 1:
                folded.append(pair[0])
                continue
            span = f"[{pair[0][0].strip('[]').split('-')[0]}-{pair[1][0].strip('[]').split('-')[-1]}]"
            merged = "\n\n".join(t for _, t in pair)
            out = _sermon_llm_generate(srv._SERMON_FOLD_SYSTEM, merged, map_tokens, llm_cfg)
            folded.append((span, (out or merged).strip()))
            _sermon_yield()
        gists = folded
    return gists


def _sermon_generate_waiting(system_prompt, user_text, max_tokens, llm_cfg,
                             attempts=40, on_wait=None):
    """One call, waiting out a busy peer rather than losing the sermon over it.

    A peer says busy while a service is live on it, which during that service is all of the
    time and between services is never. Retrying is therefore the whole point: the work is
    not urgent and the captions it is waiting on are, so a chunk that waits out a service
    has cost nothing anyone was watching.

    The bound is wall clock rather than a count of attempts, and standing aside costs no
    attempt. A fixed count of retries is a bound on *how busy the peer was*, and under
    deferral it would expire mid-service and throw away a part of a sermon for the sole
    reason that the machine was doing exactly what it was told to do.
    """
    wait_seconds = coerce_int(_sermon_summary_config().get("peer_wait_seconds"),
                              15, lo=2, hi=300)
    deadline = time.time() + max(_sermon_pause_ceiling(), max(1, attempts) * wait_seconds)
    announced = False
    while not srv._server_shutting_down.is_set() and time.time() < deadline:
        hold = _summarise_defer_reason()
        if hold:
            if not announced:
                announced = True
                print(f"[SERMON] waiting to generate: {hold}", flush=True)
                if on_wait:
                    on_wait()
            _sermon_note_pause(True)
            srv.socketio.sleep(wait_seconds)
            continue
        _sermon_note_pause(False)
        try:
            return _sermon_llm_generate(system_prompt, user_text, max_tokens, llm_cfg)
        except _SermonUnavailable:
            raise  # fatal for the whole sermon, not just this part
        except _PeerBusy:
            if not announced:
                announced = True
                print("[SERMON] peer is busy with a service; waiting", flush=True)
                if on_wait:
                    on_wait()
            _sermon_note_pause(True)
            srv.socketio.sleep(wait_seconds)
    print("[SERMON] gave up waiting for the model on this part", flush=True)
    return None


def _sermon_summary_scan(blocks, db_path, ignore_settle=False, is_live=True,
                         corrections=(), manual=False):
    """Queue any sermon that has finished and settled and has no summary yet.

    Called from the phase tick, which already holds the freshly derived blocks. Identity is
    the transcript fingerprint: a block whose text has changed is new material and gets a
    new row, while an unchanged one is never queued twice.

    ``ignore_settle`` is the operator pressing the button: they can see the sermon is over,
    so the wait that exists to let a back-dated boundary settle is theirs to skip. It also
    bypasses the enabled flag, because asking for a summary is asking for one.

    ``manual`` is narrower and must not be inferred from it: the end-of-session catch-up
    also skips the settle window, and it is an automatic path. Only ``manual`` allows a
    sermon that already has a summary to be summarised again — see sermon_summary.scan_action.
    """
    cfg = _sermon_summary_config()
    if _sermon_defer_scan(enabled=cfg.get("enabled", False), ignore_settle=ignore_settle,
                          transcription_running=bool(srv._ts_get("running", False)),
                          defer_while_live=cfg.get("defer_while_live", True)):
        # Nothing is queued or even recorded while a service is running. It has to be the
        # whole scan rather than just the queue put: a stored "pending" row with nothing
        # queued behind it is indistinguishable from a queued one to the _sermon_load
        # check below, so the end-of-session catch-up would skip the very sermon it was
        # called to finish.
        # Nothing is lost — what a service owes is recomputed from its blocks at the stop.
        return 0
    # A phase the operator marked live is a correction like any other by the time it gets
    # here — the resolution is what turns "the sermon starts now" into the stretch it
    # turned out to be, using the detector for the end they did not mark.
    corrections = list(corrections) + _phase_marks_resolve(
        corrections, blocks, now_ms=int(time.time() * 1000))
    ready = _sermon_ready(
        _sermon_ranges(blocks, corrections,
                       min_minutes=coerce_int(cfg.get("min_minutes"), 8, lo=1, hi=240)),
        now_ms=int(time.time() * 1000),
        settle_seconds=0 if ignore_settle else coerce_int(cfg.get("settle_seconds"), 180, lo=0, hi=3600),
        include_ongoing=ignore_settle,
        min_minutes=coerce_int(cfg.get("min_minutes"), 8, lo=1, hi=240))
    if not ready:
        return 0
    queued = 0
    try:
        conn = sqlite3.connect(db_path, timeout=5)
    except sqlite3.Error:
        return 0
    seen = _sermon_scan_seen(db_path)
    try:
        _sermon_ensure_tables(conn)
        for block in ready:
            start_ms, end_ms = block.get("start_ms") or 0, block.get("end_ms") or 0
            # A sermon stays "ready" for the rest of the service, so without this the scan
            # re-reads and re-hashes a finished one every tick — in the loop that also
            # emits captions. The signature is three integers from an indexed aggregate;
            # unchanged means there is nothing here the last tick did not already decide.
            signature = _sermon_row_signature(conn, start_ms, end_ms)
            if seen.get((start_ms, end_ms)) == signature:
                continue
            rows = _sermon_read_rows(conn, start_ms, end_ms)
            if not rows:
                continue
            fp = _sermon_fingerprint(rows)
            label = block.get("label") or "Sermon"
            stored = _sermon_load_all(conn)
            action = _sermon_scan_action(stored, start_ms=start_ms, end_ms=end_ms,
                                         fingerprint=fp, manual=manual)
            if action == _SERMON_ACTION_SKIP:
                seen[(start_ms, end_ms)] = signature
                continue  # already summarised, running, or queued
            if action == _SERMON_ACTION_NOTE:
                # This preaching already has a summary and the block has moved under it.
                # Say so against the summary that exists rather than writing a second one:
                # a boundary nudge is not new material, and re-running it costs a full pass
                # over the model that live captions are sharing.
                covering = _sermon_covering(stored, start_ms=start_ms, end_ms=end_ms)
                change = _sermon_range_change(covering, start_ms=start_ms, end_ms=end_ms,
                                              label=label) if covering else None
                if change and covering.get("range_changed") != change:
                    _sermon_note_range_change(conn, covering.get("fingerprint") or "", change)
                    _sermon_emit(_sermon_load(conn, covering.get("fingerprint") or "") or {},
                                 os.path.basename(db_path))
                    print(f"[SERMON] {label}: range moved under an existing summary "
                          f"(start {change['start_delta_ms'] / 1000:+.0f}s, "
                          f"end {change['end_delta_ms'] / 1000:+.0f}s); "
                          f"not re-summarising — use Regenerate", flush=True)
                seen[(start_ms, end_ms)] = signature
                continue
            _sermon_save(conn, fingerprint=fp, label=label,
                         start_ms=start_ms, end_ms=end_ms, status=_SERMON_PENDING,
                         transcript=_sermon_transcript_text(rows))
            _sermon_supersede(conn, label=label,
                              start_ms=start_ms, end_ms=end_ms, keep=fp)
            srv._sermon_queue.put((db_path, fp, is_live))
            seen[(start_ms, end_ms)] = signature
            queued += 1
            print(f"[SERMON] queued {block.get('label')} "
                  f"({block.get('minutes')} min, {len(rows)} rows)", flush=True)
    except Exception as e:
        print(f"[SERMON] scan failed ({type(e).__name__}: {e})")
    finally:
        conn.close()
    return queued


def _sermon_scan_seen(db_path):
    """The signature cache for this session, cleared when the session rolls over."""
    if srv._sermon_seen_spans["db"] != db_path:
        srv._sermon_seen_spans["db"] = db_path
        srv._sermon_seen_spans["spans"] = {}
    return srv._sermon_seen_spans["spans"]


def _sermon_emit(entry, session_id):
    try:
        srv.socketio.emit("sermon_summary_update", {**entry, "session_id": session_id})
    except Exception:
        pass  # a broadcast must never break the worker


def _sermon_summarize_one(db_path, fingerprint_value, is_live=True):
    """Map-reduce one queued sermon and store the result.

    ``is_live`` decides whether the database's WAL may be retired afterwards: summarising a
    finished service writes to a file that may already have been delivered, and leaving
    sidecars beside it is what _archive_write_done exists to prevent.
    """
    cfg = _sermon_summary_config()
    llm_cfg = (srv.config.get("live_translation", {}) or {}).get("llm") or {}
    session_id = os.path.basename(db_path)
    try:
        conn = sqlite3.connect(db_path, timeout=15)
    except sqlite3.Error:
        return
    try:
        entry = _sermon_load(conn, fingerprint_value)
        if not entry or entry.get("status") == _SERMON_DONE:
            return
        start_ms, end_ms = entry["start_ms"], entry["end_ms"]
        rows = _sermon_read_rows(conn, start_ms, end_ms)
        if not rows or _sermon_fingerprint(rows) != fingerprint_value:
            # The block moved or was corrected while this sat in the queue. Drop the stale
            # row rather than summarising text that no longer describes that stretch; the
            # next tick re-queues whatever the range is now.
            _sermon_delete(conn, fingerprint_value)
            return

        def note(text):
            """Publish how far this run has got. Never worth failing a summary over."""
            try:
                _sermon_set_progress(conn, fingerprint_value, text)
                _sermon_emit({**(_sermon_load(conn, fingerprint_value) or {}),
                              "progress": text}, session_id)
            except Exception:
                pass

        def store(status, **kw):
            # save_summary is an upsert, so a run whose row was superseded while it was
            # queued would re-insert it on completion — which is how one real service ended
            # up holding two finished summaries of one sermon after supersede had deleted
            # one of them. If the row is gone, the decision to drop it has already been
            # taken; finishing the work does not reopen it.
            if not _sermon_load(conn, fingerprint_value):
                print(f"[SERMON] {entry['label']}: superseded while it ran; "
                      f"discarding the result", flush=True)
                return {}
            _sermon_save(conn, fingerprint=fingerprint_value, label=entry["label"],
                         start_ms=start_ms, end_ms=end_ms, status=status,
                         transcript=entry.get("transcript") or _sermon_transcript_text(rows),
                         model=_sermon_model_label(llm_cfg), **kw)
            stored = _sermon_load(conn, fingerprint_value) or {}
            _sermon_emit(stored, session_id)
            return stored

        # Once, here — not once per chunk inside the loop. A 27k-character sermon chunks
        # into ~30 calls, and asking a model that cannot run 30 times produced 30 identical
        # log lines, a sleep between each, and a stored error describing the symptom
        # ("returned nothing") rather than the cause.
        blocked = _sermon_llm_unavailable(llm_cfg)
        if blocked:
            store(_SERMON_ERROR, error=blocked)
            print(f"[SERMON] {entry['label']}: {blocked}", flush=True)
            return

        store(_SERMON_RUNNING)
        started = time.perf_counter()

        map_tokens = coerce_int(cfg.get("map_max_tokens"), 220, lo=64, hi=1024)
        # Derived from this sermon's own length, so a short homily is not asked for as many
        # movements as an hour of preaching.
        floor, ceiling = _sermon_chapter_range(
            round((end_ms - start_ms) / 60000.0),
            min_minutes_per_chapter=coerce_int(cfg.get("min_minutes_per_chapter"), 4, lo=1, hi=60),
            max_minutes_per_chapter=coerce_int(cfg.get("max_minutes_per_chapter"), 10, lo=1, hi=120),
            hard_max=coerce_int(cfg.get("max_chapters"), 12, lo=2, hi=30))
        budget, counter = _sermon_budget(llm_cfg, _SERMON_MAP_SYSTEM, map_tokens)
        chunk_tokens = min(coerce_int(cfg.get("chunk_tokens"), 900, lo=100, hi=8192), budget)
        chunks = _sermon_chunk_rows(rows, chunk_tokens, counter=counter)
        if not chunks:
            store(_SERMON_ERROR, error="no context budget — lower map_max_tokens or raise n_ctx")
            return

        gists = []
        for done, chunk in enumerate(chunks):
            if srv._server_shutting_down.is_set():
                return
            note(_sermon_progress_text(done, len(chunks)))
            system, user = _sermon_map_prompt(chunk, base_ms=start_ms)
            out = _sermon_generate_waiting(
                system, user, map_tokens, llm_cfg,
                on_wait=lambda d=done: note(_sermon_progress_text(d, len(chunks), waiting=True)))
            span = (f"[{_sermon_format_offset(chunk.start_ms, start_ms)}-"
                    f"{_sermon_format_offset(chunk.end_ms, start_ms)}]")
            if out:
                gists.append((span, out.strip()))
            _sermon_yield()

        if not gists:
            store(_SERMON_ERROR, error="the model returned nothing for any part")
            return

        reduce_tokens = coerce_int(cfg.get("reduce_max_tokens"), 700, lo=128, hi=4096)
        note(_sermon_progress_text(len(chunks), len(chunks), reducing=True))
        reduce_system, _ = _sermon_reduce_prompt([], floor=floor, ceiling=ceiling)
        gists = _sermon_fold(gists, llm_cfg, cfg, reduce_system, floor, ceiling)
        _, reduce_user = _sermon_reduce_prompt(gists, floor=floor, ceiling=ceiling)
        raw = _sermon_generate_waiting(reduce_system, reduce_user, reduce_tokens, llm_cfg)
        if not raw:
            store(_SERMON_ERROR, error="the model returned nothing for the final summary")
            return

        sections = _sermon_parse_sections(raw)
        summary = sections.get("summary") or sections.get("") or ""
        chapters = _sermon_snap_chapters(
            _sermon_parse_chapters(sections.get("chapters", "")), rows,
            start_ms=start_ms, max_chapters=ceiling)
        # The translated summary is what a media team publishes, so it is worth the one
        # extra call — and worth making after the timestamps are settled rather than asking
        # the reduce step for two chapter lists that could disagree about them.
        summary_translated, titles_translated = "", []
        lt_cfg = srv.config.get("live_translation", {}) or {}
        target = (lt_cfg.get("target_language") or "").strip()
        if chapters and cfg.get("translate", True) and target:
            # An English service with target_language "en" would otherwise spend a call
            # translating English into English. Asked of the rows rather than assumed, and
            # only a confident majority counts — an undetected language is still translated,
            # because a summary that never gets translated is the worse way to be wrong.
            if _sermon_same_language(_sermon_source_language(conn, start_ms, end_ms), target):
                print(f"[SERMON] {entry['label']}: already in {target}; no translation pass",
                      flush=True)
            else:
                note(_sermon_progress_text(len(chunks), len(chunks), translating=True))
                # The catalogue the Translations page already names languages from, so the
                # prompt says "Spanish" where the operator chose Spanish.
                language = TRANSLATION_LANGUAGES.get(target, target)
                t_sys, t_user = _sermon_translate_prompt(
                    summary.strip(), [c.title for c in chapters], language)
                t_raw = _sermon_generate_waiting(t_sys, t_user, reduce_tokens, llm_cfg)
                if t_raw:
                    summary_translated, titles_translated = _sermon_parse_translation(
                        t_raw, len(chapters))
                    if not titles_translated:
                        print(f"[SERMON] {entry['label']}: translation did not line up with "
                              f"the chapters; keeping the original only", flush=True)

        store(_SERMON_DONE, summary=summary.strip(), chapters=chapters,
              summary_translated=summary_translated, titles_translated=titles_translated,
              generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print(f"[SERMON] {entry['label']}: {len(chunks)} parts, {len(chapters)} chapters, "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    except _SermonUnavailable as e:
        # Fatal on the first part it hit, so it stops there rather than asking the remaining
        # thirty and reporting the weaker "returned nothing" at the end of it.
        print(f"[SERMON] {e}", flush=True)
        try:
            _sermon_mark_error(conn, fingerprint_value, str(e))
            _sermon_emit(_sermon_load(conn, fingerprint_value) or {}, session_id)
        except Exception:
            pass
    except Exception as e:
        print(f"[SERMON] summary failed ({type(e).__name__}: {e})")
        try:
            _sermon_mark_error(conn, fingerprint_value, f"{type(e).__name__}: {e}")
            _sermon_emit(_sermon_load(conn, fingerprint_value) or {}, session_id)
        except Exception:
            pass
    finally:
        conn.close()
        srv._archive_write_done(db_path, is_live)


def _sermon_release_models():
    """Free the translation models, and tell the paired machine it may too.

    Lifted verbatim out of stop_transcription so it can run either at the stop itself or
    after the end-of-session summaries — the models are exactly what those summaries need,
    and this is the line that takes them away.
    """
    if srv.is_live_translation_model_loaded():
        print("[STOP] Unloading Live Translation model...")
        srv.unload_live_translation_model()
        print("[STOP] Live Translation model unloaded")

    # The in-process GGUF is a separate engine with a separate releaser, and it holds as much
    # memory as the NMT model does. Freeing only the NMT one left it resident until the
    # process restarted.
    if _uses_local_llm(srv.config.get("live_translation", {})) and srv.is_local_llm_loaded():
        print("[STOP] Unloading local LLM translation model...")
        srv.unload_local_llm()

    remote_cfg = srv.config.get("live_translation", {}).get("remote", {})
    if remote_cfg.get("enabled") and remote_cfg.get("endpoint"):
        def _notify_remote_unload():
            try:
                ep = srv._get_remote_endpoint()
                if not ep:
                    return
                r = srv._peer_request("POST", ep, "/api/translate/unload", timeout=10)
                print(f"[STOP] Remote translation unload: {r.json()}")
            except Exception as e:
                print(f"[STOP] Remote translation unload failed: {e}")
        threading.Thread(target=_notify_remote_unload, daemon=True).start()


def _sermon_finalise_deadline():
    return coerce_int(_sermon_summary_config().get("finalise_max_seconds"), 1800, lo=30, hi=14400)


def _sermon_pause_ceiling():
    """Longest a finished session may be held in total, standing aside included."""
    return coerce_int(_sermon_summary_config().get("finalise_pause_max_seconds"),
                      int(_SERMON_PAUSE_CEILING), lo=300, hi=172800)


def _sermon_note_pause(pausing):
    """Start or stop the clock on time the summariser spends standing aside.

    Only time that is actually delaying a finished session counts. Safe to call from a poll
    loop: it writes only on a change of state.
    """
    pausing = bool(pausing)
    if srv._sermon_pause_state["paused"] == pausing:
        return
    srv._sermon_pause_state["paused"] = pausing
    try:
        paused_at, paused_total = _sermon_pause_fields(
            now=time.time(),
            paused_at=float(srv.transcription_state.get("finalising_paused_at") or 0),
            paused_total=float(srv.transcription_state.get("finalising_paused_total") or 0),
            pausing=pausing)
        srv.transcription_state["finalising_paused_at"] = paused_at
        srv.transcription_state["finalising_paused_total"] = paused_total
    except Exception:
        pass  # a shared-state write must never break the summary path


def sermon_finalising():
    """Whether an end-of-session summary run is still owed, honouring its deadline.

    The flag lives in the shared transcription_state because the two processes that care sit
    either side of it: the web process sets it, the worker process waits on it before handing
    the session to the file mover.

    A timestamp goes with it because a flag is a promise that something will clear it, and a
    crashed summariser makes a liar of it. Past the deadline the flag reads as clear, so the
    worst case is a late delivery rather than a machine that will not start again.

    The deadline measures *working* time, not wall clock. A run that stood aside for the
    next service has not been running for an hour, and counting that hour would expire the
    flag while the run was still parked — the session would be delivered and its local copy
    deleted, and the run would wake up and write a summary into a database nobody will ever
    open. A separate ceiling bounds the total hold, so "does not count" cannot mean
    "forever": past it the session ships without its summary, which is the safe direction.
    """
    try:
        if not srv.transcription_state.get("finalising"):
            return False
        since = float(srv.transcription_state.get("finalising_since") or 0)
        paused_at = float(srv.transcription_state.get("finalising_paused_at") or 0)
        paused_total = float(srv.transcription_state.get("finalising_paused_total") or 0)
    except Exception:
        return False
    if since and _sermon_finalise_expired(
            now=time.time(), since=since, paused_at=paused_at, paused_total=paused_total,
            deadline=_sermon_finalise_deadline(), max_total=_sermon_pause_ceiling()):
        return False
    return True


def _sermon_wait_for_finalise(tag):
    """Hold the caller until the end-of-session summary run is done. Bounded by its deadline.

    Three steps must not run while that run still has the session database open: closing it
    (which checkpoints), retiring its WAL sidecars, and handing its files to the file mover.
    The first is the one that bit: a checkpoint empties the WAL underneath a process that is
    holding the database, and from then on every open of that file in that process fails with
    "disk I/O error" until it is restarted — which is how a complete service came to be
    listed as no service at all.

    ``tag`` is the log prefix of whoever is waiting, so the log says which step is holding.
    """
    waited = 0
    if not sermon_finalising():
        return waited
    print(f"{tag} Waiting for end-of-session summaries...", flush=True)
    waited = _sermon_wait_while(sermon_finalising, _sermon_finalise_deadline(),
                                sleep, time.time)
    if waited:
        print(f"{tag} Waited {int(waited)}s for summaries", flush=True)
    return waited


def _sermon_set_finalising(active):
    try:
        srv.transcription_state["finalising"] = bool(active)
        srv.transcription_state["finalising_since"] = time.time() if active else 0
        # A new run starts with a clean pause ledger; a finished one leaves none behind.
        srv.transcription_state["finalising_paused_at"] = 0.0
        srv.transcription_state["finalising_paused_total"] = 0.0
        srv._sermon_pause_state["paused"] = False
    except Exception:
        pass  # a shared-state write must never break the stop path


def _service_phase_settled_blocks(conn, db_path):
    """This session's blocks as a finished service, without writing anything.

    A stopped session never closes its final block, so the stored timeline always ends in an
    ongoing one — and the last block is exactly where a spurious phase sits. Re-deriving with
    ``live=False`` is what lets a phase limit judge it. Falls back to the stored blocks if
    the transcript cannot be re-read, because a slightly stale timeline is a better answer
    than none.
    """
    try:
        cfg = srv._service_phase_config()
        result = _service_phase_analyze(
            _service_phase_rows(conn), cfg,
            first_sunday=srv._service_phase_first_sunday(db_path),
            rules=srv._service_phase_rules(), live=False)
        blocks = result.get("blocks") or []
        if blocks:
            return blocks
    except Exception as e:
        print(f"[SERVICE-PHASE] could not settle the timeline ({type(e).__name__}: {e})")
    return _service_phase_load(conn).get("blocks", [])


def _service_phase_settle(db_path):
    """Re-derive and save the timeline once more, as a service that is over.

    The tick runs while the service is running, so its last block is always ``ongoing`` —
    a stopped session never closes its final block. Anything that treats an ongoing block
    as still able to grow therefore never gets to judge that one, and the last block is
    exactly where a spurious phase sits: the service that prompted the phase limits ended
    with a fourteen-minute "Sermon 3" that was really the closing.

    So the stop does one last pass with ``live=False``. Nothing can grow now, every block is
    final, and the stored timeline the summariser and the review page read is the settled
    one rather than the last snapshot of a service in progress.
    """
    if not db_path or not os.path.exists(db_path):
        return
    try:
        cfg = srv._service_phase_config()
        if not cfg.get("enabled", True):
            return
        conn = sqlite3.connect(db_path, timeout=15)
        try:
            result = _service_phase_analyze(
                _service_phase_rows(conn), cfg,
                first_sunday=srv._service_phase_first_sunday(db_path),
                rules=srv._service_phase_rules(), live=False)
            _service_phase_save(conn, result)
        finally:
            conn.close()
        for note in result.get("notes") or []:
            print(f"[SERVICE-PHASE] {note}", flush=True)
    except Exception as e:
        # Best-effort, like every other diagnostic on the stop path: a session must be
        # deliverable even if its timeline could not be settled.
        print(f"[SERVICE-PHASE] final pass failed ({type(e).__name__}: {e})", flush=True)


def _sermon_begin_finalising(db_path):
    """Queue any sermon this session still owes. True if the models must stay loaded.

    Called from the stop path with the session that is ending. Returning False — the common
    case — means nothing is outstanding and the stop proceeds exactly as it always did.

    What a service owes is read off its blocks, and the stored ones still describe a service
    in progress — the tick that wrote them ran while it was. So the timeline is re-derived
    here as finished, in memory and read-only: the stop route calls this on its own thread
    while the worker is still tearing the session down and holding the database, which is no
    place to be writing. Persisting the settled timeline happens later, once the worker has
    let go (see _service_phase_settle).
    """
    cfg = _sermon_summary_config()
    if not cfg.get("enabled", False) or not db_path or not os.path.exists(db_path):
        return False
    try:
        with srv._archive_open_ro(db_path, is_live=True) as conn:
            blocks = _service_phase_settled_blocks(conn, db_path)
            corrections = _service_phase_corrections(conn)
            stored = _sermon_load_all(conn)
        min_minutes = coerce_int(cfg.get("min_minutes"), 8, lo=1, hi=240)
        # The same resolution the tick applies: a service that ends with a marked sermon
        # still owes a summary of the stretch the operator marked, not the detector's.
        corrections = list(corrections) + _phase_marks_resolve(
            corrections, blocks, now_ms=int(time.time() * 1000))
        owed = _sermon_unfinished(
            _sermon_ranges(blocks, corrections, min_minutes=min_minutes), stored,
            min_minutes=min_minutes)
        if not owed:
            return False
        if _sermon_llm_unavailable((srv.config.get("live_translation", {}) or {}).get("llm") or {}):
            return False  # nothing to keep loaded for
        _sermon_set_finalising(True)
        print(f"[SERMON] finishing {len(owed)} sermon(s) before the session is delivered",
              flush=True)
        srv.socketio.start_background_task(_sermon_finalise_session, db_path, owed)
        return True
    except Exception as e:
        print(f"[SERMON] could not start the end-of-session run ({type(e).__name__}: {e})")
        _sermon_set_finalising(False)
        return False


def _sermon_finalise_session(db_path, owed):
    """Summarise what the session still owes, then release the models.

    The models are released here rather than at the stop, so the order the whole feature
    depends on is in one place: summarise, then unload. The finally is not decoration — the
    flag holds up file delivery, so anything that escapes here would delay a session for the
    full deadline.
    """
    try:
        _sermon_summary_scan(owed, db_path, ignore_settle=True, is_live=True)  # already corrected
        while not srv._sermon_queue.empty() and sermon_finalising():
            srv.socketio.sleep(2)
        # The queue empties when the last item is *taken*, not when it finishes.
        while srv._sermon_busy.is_set() and sermon_finalising():
            srv.socketio.sleep(2)
    except Exception as e:
        print(f"[SERMON] end-of-session run failed ({type(e).__name__}: {e})")
    finally:
        _sermon_set_finalising(False)
        _sermon_release_models()
        print("[SERMON] end-of-session run complete; models released", flush=True)


def _sermon_summary_worker():
    """Background task draining the sermon queue, one sermon at a time.

    Single-threaded on purpose: two sermons summarising at once would double the contention
    for the shared model with nothing waiting on either of them.
    """
    waited = 0.0
    while not srv._server_shutting_down.is_set():
        # Checked before the get, not after: taking an item and then sitting on it would
        # hide the work from _sermon_finalise_session, which watches the queue and the busy
        # flag to know whether anything is still owed.
        hold = _sermon_hold_reason(
            transcription_running=bool(srv._ts_get("running", False)),
            transcription_starting=srv._ts_get("status") == "starting",
            defer_while_live=_sermon_summary_config().get("defer_while_live", True))
        if hold:
            if not srv._sermon_queue.empty():
                # Only account for a pause that is actually delaying something: an idle
                # worker during a service is not holding a session back.
                interval, should_log = _hold_poll_seconds(waited)
                if should_log:
                    print(f"[SERMON] {srv._sermon_queue.qsize()} sermon(s) waiting: {hold}",
                          flush=True)
                _sermon_note_pause(True)
                waited += interval
                srv.socketio.sleep(interval)
                continue
            srv.socketio.sleep(1.0)
            continue
        if waited:
            print("[SERMON] resuming; the machine is free", flush=True)
        _sermon_note_pause(False)
        waited = 0.0
        try:
            db_path, fp, is_live = srv._sermon_queue.get(timeout=1.0)
        except Empty:
            continue
        except Exception:
            srv.socketio.sleep(1.0)
            continue
        srv._sermon_busy.set()
        try:
            _sermon_summarize_one(db_path, fp, is_live)
        except Exception as e:
            print(f"[SERMON] worker error ({type(e).__name__}: {e})")
        finally:
            srv._sermon_busy.clear()
