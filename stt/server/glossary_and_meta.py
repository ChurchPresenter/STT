"""What a session records about how it was made: models, glossary and engine.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import socket
import threading

from stt.session_meta import (
    append_changes as _session_meta_append,
    append_new_changes as _session_meta_append_new,
    build_session_meta as _build_session_meta,
    glossary_provenance as _glossary_provenance,
    latest_values as _session_meta_latest,
    load_session_meta as _load_session_meta,
    remote_provenance as _remote_provenance,
    write_missing as _session_meta_write_missing,
)
from stt.translation_utils import apply_glossary as _apply_glossary_dict

srv: Any = None


def _apply_glossary(text, source_lang, target_lang):
    """Apply NLLB glossary post-processing replacements from custom dictionary."""
    try:
        dict_config = srv.config.get("custom_dictionary", {})
        override = srv._session_glossary_override
        if override is not None:
            # Offloaded session: honor the CLIENT's glossary-enabled flag when it
            # sent one, else fall back to this machine's own config.
            enabled = override.get("nllb_glossary_enabled")
            if enabled is None:
                enabled = dict_config.get("nllb_glossary_enabled", False)
            if not enabled:
                return text
            dictionary = override
        elif not dict_config.get("nllb_glossary_enabled", False):
            return text
        else:
            dict_file = dict_config.get("file", "custom_dictionary.json")
            if not os.path.isabs(dict_file):
                dict_file = os.path.join(srv.CONFIG_DIR, dict_file)

            if not os.path.exists(dict_file):
                return text

            import json as _json
            with open(dict_file, "r", encoding="utf-8") as f:
                dictionary = _json.load(f)

        return _apply_glossary_dict(text, source_lang, target_lang, dictionary)
    except Exception as e:
        print(f"[WARNING] Glossary application failed: {e}")
        return text


def _session_meta_enabled(session_config=None):
    """Whether provenance recording is on (config/config.default.json: session_meta)."""
    return bool((session_config or srv.config).get("session_meta", {}).get("enabled", True))


def _current_session_meta(session_config=None):
    """Provenance mapping for the running config, or {} when disabled.

    The ASR model loads at init step 3 and the database is created at step 4, so
    what actually loaded is already known here and belongs in the session-start
    values rather than in the change log. The translation model loads lazily
    (usually after the db exists), so its effective values are appended later by
    _record_session_meta_change().

    ``session_config`` describes a config other than this process's global one.
    The transcription worker outlives a Start/Stop cycle and is reused, so its
    module-level `config` dates from when the process spawned — it reloads a
    fresh copy into process_config at each session start (see thread1_function)
    and must pass it here. Reading the global instead recorded a session as
    translating locally with MADLAD while it was in fact offloading every caption
    to a paired remote, which is precisely the misattribution this table exists
    to prevent.
    """
    if not _session_meta_enabled(session_config):
        return {}
    meta = _build_session_meta(
        session_config or srv.config, srv.SERVER_VERSION, srv.SERVER_COMMIT, srv.SERVER_DESCRIBE,
        socket.gethostname(), srv.MADLAD_DEFAULT_MODEL,
    )
    try:
        if srv.transcription_state is not None:
            loaded = srv.transcription_state.get("loaded_model")
            if loaded:
                meta["asr.effective.model"] = str(loaded)
            device = srv.transcription_state.get("loaded_model_device")
            if device:
                meta["asr.effective.device"] = str(device)
    except Exception:
        pass  # provenance is best-effort; a missing state proxy is not an error
    try:
        # The glossary terms rewrite translated captions and live in a file, not in
        # config, so build_session_meta() cannot see them. Absent glossary.file
        # means this session applies no glossary at all (a local LLM session), and
        # there is nothing to describe. An override is a paired client's own table,
        # pushed for this session: the local file is then not what ran.
        if "glossary.file" in meta:
            override = srv._session_glossary_override
            meta.update(_glossary_provenance(
                override if override is not None else srv.load_custom_dictionary(),
                "paired-client" if override is not None else "local"))
    except Exception as e:
        print(f"[SESSION-META] WARNING: could not read glossary provenance: {e}")
    return meta


def _fetch_remote_provenance():
    """Ask the paired remote what it is translating with. {} if unreachable.

    On an offloaded session the remote's model does the work, so without this the
    database records nothing about what actually translated — and with a blank
    remote model ("use Machine B's own model") this box can't infer it either.
    """
    endpoint = srv._get_remote_endpoint_safe()
    if not endpoint:
        return {}
    try:
        r = srv._peer_request("GET", endpoint, "/api/translation/status", timeout=5)
        provenance = _remote_provenance(r.json())
    except Exception as e:
        print(f"[SESSION-META] Could not read remote translation provenance: {e}")
        return {}
    if provenance:
        srv._remote_effective.update(provenance)
    return provenance


def _record_remote_provenance_async(db_path):
    """Probe the paired remote off-thread and record it as a session-start fact.

    Off-thread because a 5s network timeout must not delay the start of
    transcription; recorded with write_missing so it lands as a base key rather
    than a timestamped change — nothing changed, we only just found out.
    """
    if not (db_path and _session_meta_enabled()):
        return

    def _probe():
        remote = _fetch_remote_provenance()
        if remote and _session_meta_write_missing(db_path, remote):
            print(f"[DB] OK: Recorded remote translation provenance ({remote.get('mt.remote.effective.model', '?')})")

    threading.Thread(target=_probe, daemon=True).start()


def _reprobe_remote_provenance_async():
    """Re-probe the remote after an offload change and append what differs.

    A change here means a different box (or a different model on the same box) is
    now translating, so this genuinely is a mid-session change and belongs in the
    timeline rather than as a base key.
    """
    if not _session_meta_enabled():
        return
    active_db = srv.transcription_state.get("db_name") if srv.transcription_state else None
    if not active_db:
        return

    def _probe():
        remote = _fetch_remote_provenance()
        if remote:
            # Guarded append: this fires on every offload-touching save, and the
            # remote usually answers with what it answered last time. It used to
            # diff against the raw table, whose base key still holds the
            # session-start value, so an unchanged remote was re-recorded under a
            # fresh timestamp on every save.
            _session_meta_append_new(active_db, remote)

    threading.Thread(target=_probe, daemon=True).start()


def _record_session_meta_change(**values):
    """Append a mid-session change to the active session db.

    For runtime facts that aren't in config — which model actually loaded, on
    which device. Config-driven settings are handled wholesale by
    _sync_session_meta_from_config() and must not be recorded here too.

    Append-only: the base key keeps meaning "at session start", so a session
    that began in one configuration and changed reads differently from one that
    started in the final configuration. Never raises — a failed provenance write
    must not break a live language switch.

    Records nothing when the value already stands: the translation model reloads
    for reasons other than a change of model (an unload to free VRAM, a settings
    save that rebuilds it), and each reload used to append another identical
    mt.effective.model row.
    """
    if not _session_meta_enabled():
        return
    active_db = srv.transcription_state.get("db_name") if srv.transcription_state else None
    if not active_db or not values:
        return
    _session_meta_append_new(
        active_db, {k: "" if v is None else str(v) for k, v in values.items()})


def _sync_session_meta_from_config():
    """Append any provenance-relevant setting that just changed in config.

    Hooked into save_config (and /api/config's direct write) rather than into
    each settings route. There are ~30 config writers, and hooking them one at a
    time is exactly how the transcription-language switch and the three
    hallucination-filter toggles went unrecorded — a session could flip the ASR
    language mid-service while asr.language still read as the starting value,
    contradicting the per-row source_language column. One choke point covers
    every present and future path by construction.

    Diffs against the latest recorded value (base key as superseded by any
    appended change), so a setting that already changed isn't re-appended on
    every subsequent save. Settings that appear for the first time become base
    keys — they were never anything else — while genuine changes append.
    """
    if not _session_meta_enabled():
        return
    active_db = srv.transcription_state.get("db_name") if srv.transcription_state else None
    if not active_db:
        return
    try:
        stored, read_error = _load_session_meta(active_db)
        if read_error or not stored:
            return  # no session provenance yet: nothing to diff against
        latest = _session_meta_latest(stored)
        current = _current_session_meta()
        changes, additions = {}, {}
        for key, value in current.items():
            if key in srv._SESSION_META_VOLATILE:
                continue
            if key not in latest:
                additions[key] = value
            elif latest[key] != value:
                changes[key] = value
        if additions:
            _session_meta_write_missing(active_db, additions)
        if changes:
            _session_meta_append(active_db, changes)
    except Exception as e:
        print(f"[SESSION-META] Could not sync settings change: {e}")
