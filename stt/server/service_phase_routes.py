"""The Service Phase page: past sessions, corrections, marks and learning.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import json
import os
import shutil
import sqlite3
import time
from datetime import datetime

from stt.coercion import coerce_int
from stt.control_auth import refuse_reason as _control_refuse_reason
from stt.db_maintenance import (
    _iter_databases as _db_iter_databases,
    checkpoint_and_release as _db_checkpoint_and_release,
    open_readonly as _db_open_readonly,
)
from stt.phase_learn import (
    apply_proposals as _phase_learn_apply,
    collect as _phase_learn_collect,
    group_by_service as _phase_learn_shapes,
    propose_all as _phase_learn_propose,
    read_marked_phases as _phase_learn_marks,
)
from stt.phase_marks import (
    END_LABEL as _MARK_END,
    describe as _phase_marks_describe,
    is_mark as _phase_is_mark,
    resolve as _phase_marks_resolve,
)
from stt.phase_profiles import (
    DEFAULT_PROFILE as _phase_default_profile,
    apply_to_profile as _phase_apply_to_profile,
    list_profiles as _phase_list_profiles,
    profile_path as _phase_profile_path,
    seed_missing as _phase_seed_profile,
    slugify_profile as _phase_slugify_profile,
)
from stt.sermon_summary import read_sermon_rows as _sermon_read_rows
from stt.service_phase import (
    analyze as _service_phase_analyze,
    delete_correction as _service_phase_delete_correction,
    delete_correction_by_id as _service_phase_delete_correction_by_id,
    load_analysis as _service_phase_load,
    load_corrections as _service_phase_corrections,
    read_rows as _service_phase_rows,
    save_analysis as _service_phase_save,
    save_correction as _service_phase_save_correction,
    save_group_correction as _service_phase_save_group,
)
from stt.session_index import (
    describe as _session_describe,
    index as _session_index,
    resolve_session as _session_resolve,
    unreadable as _session_unreadable,
)

srv: Any = None


def service_phase_page():
    """Render the service phase detection / review page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403

    return srv.render_template("service-phase.html")


def _service_phase_resolve_db():
    """(path, error_response) for the running session.

    Live only, deliberately. These routes take no path from the caller, so there is no
    path to confine and no way to reach a file outside the running session.
    """
    live = srv._service_phase_session_db()
    if not live or not os.path.exists(live):
        return None, (srv.jsonify({"success": False, "error": "No session is running"}), 404)
    return live, None


def get_service_phase():
    """Detected phases for a session — the running one, or ``?session=`` from the archive.

    ``?recompute=1`` re-runs the detector over the session's rows instead of reading the
    output the tick saved, without writing anything. That is what makes the logic
    improvable without waiting: change a threshold, reload, compare against what the
    operator is watching happen. POST /api/service-phase/rerun is the writing version.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    db_path, is_live, err = _archive_resolve_db(srv.request.args.get("session"))
    if err:
        return err

    cfg = srv._service_phase_config()
    recompute = srv.request.args.get("recompute") in ("1", "true", "yes")
    try:
        with _archive_open_ro(db_path, is_live) as conn:
            if recompute:
                result = _service_phase_analyze(
                    _service_phase_rows(conn), cfg,
                    first_sunday=srv._service_phase_first_sunday(db_path),
                    rules=srv._service_phase_rules(), live=is_live)
            else:
                result = _service_phase_load(conn)
            corrections = _service_phase_corrections(conn)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    # Resolved here rather than in the page: the rule for where a marked phase ends is the
    # one the summariser applies, and two implementations of it would eventually disagree
    # about which stretch a summary was written from.
    now_ms = int(time.time() * 1000)
    mark_spans = _phase_marks_resolve(corrections, result.get("blocks", []), now_ms=now_ms)

    return srv.jsonify({
        "success": True,
        "session_id": os.path.basename(db_path),
        "live": is_live,
        "recomputed": recompute,
        "enabled": bool(cfg.get("enabled", True)),
        # The page renumbers the songs itself when a correction moves the opening, so it
        # needs the same threshold the detector used to decide what counts as a song.
        "songs_min_minutes": int(cfg.get("songs_min_minutes", 3)),
        "first_sunday": srv._service_phase_first_sunday(db_path),
        "current": result.get("current"),
        "blocks": result.get("blocks", []),
        "bins": result.get("bins", []),
        "classes": result.get("classes", ""),
        "spans": result.get("spans", []),
        "corrections": corrections,
        "mark_spans": mark_spans,
        "marked": _phase_marks_describe(corrections, now_ms=now_ms),
    })


def _archive_session_paths(limit=None):
    """Every recorded session database, newest first.

    The same sweep _service_phase_learn_scan uses. It is also the whitelist: a caller names
    a session by basename and stt.session_index.resolve_session only ever compares that name
    against this enumeration, so no caller-supplied string is joined onto a directory and
    none of it reaches sqlite3.connect.
    """
    if limit is None:
        limit = coerce_int(srv._sermon_summary_config().get("archive_scan_limit"), 200, lo=1, hi=2000)
    return sorted(_db_iter_databases(srv._sidecar_sweep_dirs()), reverse=True)[:limit]


def _archive_resolve_db(session):
    """(path, is_live, error_response) for a named session, or the running one.

    ``is_live`` is what decides whether a write may retire the database's WAL afterwards —
    see _archive_write_done.

    The archive is swept only when the caller actually named a session. Sweeping it for the
    live case as well walked the whole backup tree on every poll, every correction and every
    re-run, to build an enumeration that resolve_session then never looks at — and on an
    archive of any size that walk was the request.
    """
    named = (session or "").strip()
    resolved = _session_resolve(_archive_session_paths() if named else (), session,
                               srv._service_phase_session_db())
    if resolved is None:
        if (session or "").strip():
            return None, False, (srv.jsonify({"success": False, "error": "Unknown session"}), 404)
        return None, False, (srv.jsonify({"success": False, "error": "No session is running"}), 404)
    return resolved[0], resolved[1], None


def _archive_open_ro(db_path, is_live=False):
    """A read-only connection to a session database.

    Thin wrapper over db_maintenance.open_readonly, which carries the reasoning: a session
    the process died during is still in WAL mode, and a plain ``mode=ro`` open cannot read
    it. Recovery is refused for the live session — its writer owns that WAL.
    """
    return _db_open_readonly(db_path, recover=not is_live)


def _archive_unreadable(db_path, error, stage="open"):
    """Record a session the sweep could not read, and say so in the log.

    Both halves matter. The listing carries it so the page can tell "nothing recorded" from
    "could not be read", and the log carries the exception text, which until now was
    discarded at the ``except`` and existed nowhere afterwards — a server that had stopped
    being able to open its own archive looked, from every side, like a server with an empty
    one. That is not hypothetical: a checkpoint that emptied a WAL underneath this process
    left every open of that session failing with "disk I/O error" for the rest of the
    process's life, while the same file read perfectly from anywhere else.

    The log line is printed when the failure is new or has changed, not on every listing:
    a page polling once a minute would otherwise turn one broken session into a thousand
    identical lines a day, which is its own way of hiding something.
    """
    entry = _session_unreadable(db_path, error, stage)
    key = f"{entry['stage']}: {entry['error']}"
    if srv._archive_unreadable_seen.get(entry["session_id"]) != key:
        srv._archive_unreadable_seen[entry["session_id"]] = key
        print(f"[ARCHIVE] {entry['session_id']}: cannot {stage} ({entry['error']})")
    return entry


def _archive_write_done(db_path, is_live):
    """Retire the sidecars after writing to a finished session. No-op on the live one.

    A finished session may already have been delivered to the NAS by stt/file_mover.py, and
    writing to it in WAL mode leaves -wal/-shm beside a file this process no longer owns —
    the litter sweep_db_sidecars exists to clean. checkpoint_and_release folds the WAL in and
    switches the database to journal_mode=DELETE, which is persistent, so a service that has
    been reviewed never grows sidecars again.

    The live session is excluded deliberately: its writer is another thread that owns that
    WAL, and retiring it from a web request would be reaching into a file still in use.
    sweep_db_sidecars takes the same stance.
    """
    if is_live or not db_path:
        return False
    try:
        return _db_checkpoint_and_release(db_path)
    except Exception as e:
        print(f"[ARCHIVE] could not retire sidecars for {os.path.basename(db_path)} "
              f"({type(e).__name__}: {e})")
        return False


def save_service_phase_settings():
    """Turn phase detection on or off.

    Until now this flag could only be changed by editing config.json on the machine, which
    for a detector an operator is meant to be reviewing and correcting is the wrong place to
    keep its only switch.

    Takes effect on the next tick — _service_phase_tick re-reads the config every run — so
    there is nothing to restart.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)
    if "service_phase" not in srv.config:
        srv.config["service_phase"] = {}

    raw = data.get("enabled")
    enabled = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
    srv.config["service_phase"]["enabled"] = enabled
    srv.save_config(srv.config)
    return srv.jsonify({"success": True, "enabled": enabled})


def list_service_phase_sessions():
    """Every recorded service, newest first — the picker behind both review pages.

    Databases are opened read-only and one at a time: the archive shares a disk with the
    session a service may be recording to, and a listing is never worth competing with the
    writer for it. One unreadable session is reported rather than failing the request, the
    same way _service_phase_learn_scan sweeps.

    A session that cannot be opened is named in ``unreadable`` instead of being dropped
    silently. An archive the server cannot *read* used to render exactly like an archive
    with nothing in it — the page said "No recorded service" over a complete service sitting
    on disk, and the reason (a sqlite error) existed nowhere at all. Listing continues past
    the failure: one bad database must not empty the picker.

    Sessions with no finalized rows are dropped by session_index.index — a start/stop leaves
    a database behind, and listing those buries the real services.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    live = srv._service_phase_session_db()
    described = []
    unreadable = []
    for path in _archive_session_paths():
        try:
            conn = _archive_open_ro(path, is_live=bool(live and os.path.basename(path) == os.path.basename(live)))
        except Exception as e:
            unreadable.append(_archive_unreadable(path, e, "open"))
            continue
        try:
            described.append((path, _session_describe(conn)))
        except Exception as e:
            unreadable.append(_archive_unreadable(path, e, "read"))
            continue
        finally:
            conn.close()

    sessions = _session_index(described, live_path=live)
    # A session that has just started has no rows yet, so the sweep drops it — but it is the
    # one an operator mid-service is looking for. Put it back at the top.
    if live and not any(x["live"] for x in sessions):
        sessions.insert(0, {"session_id": os.path.basename(live), "date": os.path.basename(live)[:10],
                            "live": True, "rows": 0, "start_ms": 0, "end_ms": 0, "minutes": 0,
                            "has_phase": False, "has_summaries": False})
    return srv.jsonify({"success": True, "sessions": sessions, "unreadable": unreadable,
                    "live_session_id": os.path.basename(live) if live else None})


def get_service_phase_transcript():
    """The captions under a stretch of a service, for the operator moving its edges.

    Deliberately the summariser's own query — read_sermon_rows, is_final and not denied — so
    the panel shows the material a summary would actually be written from. Anything close but
    different would let the page and the summary disagree about the same sermon, which is
    worse than showing nothing.

    ``start_ms``/``end_ms`` are the window to read, and the caller widens them past the phase
    on purpose: moving a start *earlier* means reading captions that are currently outside it.
    Deciding which rows are inside the phase is the caller's job; this returns what is there.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    db_path, is_live, err = _archive_resolve_db(srv.request.args.get("session"))
    if err:
        return err

    start_ms = coerce_int(srv.request.args.get("start_ms"), 0, lo=0, hi=2 ** 62)
    end_ms = coerce_int(srv.request.args.get("end_ms"), 0, lo=0, hi=2 ** 62)
    if end_ms <= start_ms:
        return srv.jsonify({"success": False, "error": "A window needs an end after its start"}), 400
    # A whole service is a few thousand captions; the cap is against a runaway range rather
    # than a real one, and the caller is told when it bit so it can say so.
    limit = coerce_int(srv.request.args.get("limit"), 1500, lo=1, hi=5000)

    try:
        with _archive_open_ro(db_path, is_live) as conn:
            rows = _sermon_read_rows(conn, start_ms, end_ms)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    return srv.jsonify({
        "success": True,
        "session_id": os.path.basename(db_path),
        "live": is_live,
        "truncated": len(rows) > limit,
        "rows": [{"id": r.id, "ts_ms": r.ts_ms, "text": r.text} for r in rows[:limit]],
    })


def rerun_service_phase():
    """Re-run the detector over a session and save the result.

    Deliberately a POST rather than a flag on GET ?recompute=1, which re-derives and writes
    nothing on purpose — that is what lets a threshold change be compared against what is
    stored. This is the other thing an operator wants: a past service whose phases were
    detected by older logic, brought up to date.

    Corrections are untouched; they live in their own table precisely so a re-run cannot
    destroy them.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    db_path, is_live, err = _archive_resolve_db(data.get("session"))
    if err:
        return err

    cfg = srv._service_phase_config()
    started = time.perf_counter()
    try:
        # Short timeout on the live session: the transcription worker owns that database and
        # the phase tick is already re-running the detector over it every interval, so a
        # re-run here has nothing to add and must not sit in a lock queue behind a service
        # that is recording. An archived session has no competing writer.
        conn = sqlite3.connect(db_path, timeout=3 if is_live else 15)
        try:
            result = _service_phase_analyze(
                _service_phase_rows(conn), cfg,
                first_sunday=srv._service_phase_first_sunday(db_path),
                rules=srv._service_phase_rules(), live=is_live)
            written = _service_phase_save(conn, result)
        finally:
            conn.close()
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    _archive_write_done(db_path, is_live)
    return srv.jsonify({"success": True, "session_id": os.path.basename(db_path),
                    "live": is_live, "written": written,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    "blocks": len(result.get("blocks", []))})


def save_service_phase_correction():
    """Record an operator correction. Never touched by the detector's own rewrites."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    db_path, is_live, err = _archive_resolve_db(data.get("session"))
    if err:
        return err

    block_index = data.get("block_index")
    block_index = None if block_index in (None, "", "null") else coerce_int(block_index, 0, lo=0, hi=10000)
    label = (data.get("label") or "").strip()[:120]
    kind = (data.get("kind") or "").strip()[:8]
    note = (data.get("note") or "").strip()[:500]
    if not label and not kind:
        return srv.jsonify({"success": False, "error": "A correction needs a label or a kind."}), 400

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            row_id = _service_phase_save_correction(
                conn, block_index, kind=kind or None, label=label or None,
                start_ms=coerce_int(data.get("start_ms"), 0, lo=0, hi=2 ** 62) or None,
                end_ms=coerce_int(data.get("end_ms"), 0, lo=0, hi=2 ** 62) or None,
                note=note, corrected_at=datetime.now().isoformat(timespec="seconds"))
            corrections = _service_phase_corrections(conn)
        finally:
            conn.close()
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    _archive_write_done(db_path, is_live)
    return srv.jsonify({"success": True, "id": row_id, "corrections": corrections})


def delete_service_phase_correction():
    """Withdraw an operator correction, handing the block back to the detector."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    db_path, is_live, err = _archive_resolve_db(data.get("session"))
    if err:
        return err

    # A group spans several blocks and so has no block_index; the page undoes it by the row
    # id it already holds. One or the other, never both.
    row_id = data.get("id")
    block_index = data.get("block_index")
    if row_id not in (None, "", "null"):
        row_id = coerce_int(row_id, 0, lo=1, hi=2 ** 62)
        block_index = None
    elif block_index not in (None, "", "null"):
        row_id = None
        block_index = coerce_int(block_index, 0, lo=0, hi=10000)
    else:
        return srv.jsonify({"success": False, "error": "An undo needs a block index or a row id."}), 400

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            if row_id is not None:
                removed = _service_phase_delete_correction_by_id(conn, row_id)
            else:
                removed = _service_phase_delete_correction(conn, block_index)
            corrections = _service_phase_corrections(conn)
        finally:
            conn.close()
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    _archive_write_done(db_path, is_live)
    return srv.jsonify({"success": True, "removed": removed, "corrections": corrections})


def mark_service_phase():
    """Record the moment the operator says a phase begins — or ends, or began earlier.

    The row is a correction with a start and no end, which is what makes it a mark: every
    consumer written before marks existed tests both edges, so it is invisible to them
    rather than half-understood. What it means is resolved in stt/phase_marks.

    Deliberately not a span. An operator in the room knows the exact moment and can name a
    stretch before it is over, which the detector cannot; an operator watching a service
    will also mark a start and never mark the end, which is why the end stays the
    detector's job unless they say otherwise.

    Adjusting the start of a phase that is still running arrives here too, as ``move_id``,
    for the same reason: writing a span with both edges would close a sermon that is still
    being preached, which is what moving its start used to do.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403
    return _phase_mark_apply(srv._control_params(keep_blank=True))


def control_phase_mark():
    """The same mark, reachable from a button that can only send a GET.

    Bitfocus Companion's simplest action is an HTTP GET, and every route that changes
    something here is POST-only, so that button gets a 405. Rather than relax the method on
    the route the browser uses — a GET that mutates is one image tag away from being fired
    by any page the operator's browser loads — this is a separate door that will not accept
    the ambient credentials a drive-by would ride on. The access token has to be in the URL,
    which a button has forever and a hostile page cannot know. See stt/control_auth.

    A mark outranks the detector everywhere downstream, so one press at the start of the
    preaching is worth more than any amount of tuning — and it is also evidence the learner
    reads back afterwards.
    """
    data = srv._control_params(keep_blank=True)
    refused = _control_refuse_reason(
        data, token=str(srv.config.get("web_server", {}).get("access_token") or ""),
        # A POST from someone already allowed in needs no key; from anyone else it is held to
        # the same rule as a link.
        method="POST" if srv.request.method == "POST" and srv.check_ip_whitelist() else "GET")
    if refused:
        return srv.jsonify({"success": False, "error": refused}), 403
    result = _phase_mark_apply(data)
    # A stream deck shows a line of text, not a JSON body.
    if isinstance(result, tuple):
        return result
    payload = result.get_json() if hasattr(result, "get_json") else result
    if isinstance(payload, dict) and payload.get("success"):
        payload = dict(payload)
        payload["text"] = _phase_mark_text(data, payload)
        return srv.jsonify(payload)
    return result


def _phase_mark_text(data, payload):
    """One line a control surface can display back to whoever pressed the button."""
    if str(data.get("undo") or "").lower() in ("1", "true", "yes"):
        return "Undid the last mark" if payload.get("removed") else "Nothing to undo"
    if str(data.get("end") or "").lower() in ("1", "true", "yes"):
        return "Marked the end"
    return "Marked %s" % ((data.get("label") or "").strip()[:120] or "a phase")


def _phase_mark_apply(data):
    """Record, move or undo a mark. Shared by the page's route and the control link."""
    db_path, is_live, err = _archive_resolve_db(data.get("session"))
    if err:
        return err

    undo = str(data.get("undo") or "").lower() in ("1", "true", "yes")
    ends = str(data.get("end") or "").lower() in ("1", "true", "yes")
    # Moving a start rather than adding one. A phase has one beginning however many times
    # the operator adjusts it, and an adjustment that left the old mark behind would open a
    # second phase of the same name ending where the first press was.
    move_id = coerce_int(data.get("move_id"), 0, lo=0, hi=2 ** 62)
    label = (data.get("label") or "").strip()[:120]
    kind = (data.get("kind") or "").strip()[:8]
    if ends:
        # The sentinel is the server's business, not the page's: "the operator said
        # something stopped" is one fact, and only one place should know how it is spelled.
        label, kind = _MARK_END, "_"

    # Its own moment, or the one the page pressed: a press travelling over a slow link
    # should land where the operator was, not where the server got to.
    at_ms = coerce_int(data.get("at_ms"), 0, lo=0, hi=2 ** 62) or int(time.time() * 1000)
    if not undo and not label:
        return srv.jsonify({"success": False, "error": "A mark needs a phase name."}), 400

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            removed = 0
            row_id = None
            if undo:
                # The newest mark only. Undo is for the press that just happened — a mark
                # from earlier in the service is corrected by marking again, where the
                # operator can see what they are changing.
                latest = [c for c in _service_phase_corrections(conn) if _phase_is_mark(c)]
                if latest:
                    removed = _service_phase_delete_correction_by_id(
                        conn, int(latest[-1].get("id") or 0))
            else:
                if move_id:
                    # Only a mark moves. A miss — an id undone from another tab, or a row
                    # that was never a mark — falls through to a plain insert rather than
                    # an error: the operator said where the phase starts, and mid-service is
                    # the worst moment to refuse that over bookkeeping.
                    prior = next((c for c in _service_phase_corrections(conn)
                                  if int(c.get("id") or 0) == move_id and _phase_is_mark(c)), None)
                    if prior is not None:
                        removed = _service_phase_delete_correction_by_id(conn, move_id)
                row_id = _service_phase_save_correction(
                    conn, None, kind=kind or None, label=label, start_ms=at_ms,
                    end_ms=None, note="live mark",
                    corrected_at=datetime.now().isoformat(timespec="seconds"))
            corrections = _service_phase_corrections(conn)
            blocks = _service_phase_load(conn).get("blocks", [])
        finally:
            conn.close()
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    _archive_write_done(db_path, is_live)
    now_ms = int(time.time() * 1000)
    return srv.jsonify({
        "success": True, "id": row_id, "removed": removed, "at_ms": at_ms,
        "corrections": corrections,
        "mark_spans": _phase_marks_resolve(corrections, blocks, now_ms=now_ms),
        "marked": _phase_marks_describe(corrections, now_ms=now_ms),
    })


def group_service_phase_blocks():
    """Record several detected blocks as one phase, spanning their whole time range."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    db_path, is_live, err = _archive_resolve_db(data.get("session"))
    if err:
        return err

    start_ms = coerce_int(data.get("start_ms"), 0, lo=0, hi=2 ** 62)
    end_ms = coerce_int(data.get("end_ms"), 0, lo=0, hi=2 ** 62)
    label = (data.get("label") or "").strip()[:120]
    kind = (data.get("kind") or "").strip()[:8]
    note = (data.get("note") or "").strip()[:500]
    if not label:
        return srv.jsonify({"success": False, "error": "A group needs a name."}), 400
    if not start_ms or end_ms <= start_ms:
        return srv.jsonify({"success": False, "error": "A group needs a time range."}), 400

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        try:
            row_id = _service_phase_save_group(
                conn, start_ms, end_ms, kind=kind or None, label=label,
                note=note, corrected_at=datetime.now().isoformat(timespec="seconds"))
            corrections = _service_phase_corrections(conn)
        finally:
            conn.close()
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    _archive_write_done(db_path, is_live)
    return srv.jsonify({"success": True, "id": row_id, "corrections": corrections})


def _service_phase_learn_scan(limit=200):
    """Corrected phases across the archive, newest sessions first.

    Read-only and opened one at a time: the archive is on the same disk a service may be
    recording to, and a learner is never worth competing with the writer for it.
    """
    paths = sorted(_db_iter_databases(srv._sidecar_sweep_dirs()), reverse=True)[:limit]
    phases = []
    profiles = {}
    for path in paths:
        try:
            # Same recovery as the review pages: a session the process died during is
            # still in WAL mode, and it is the corrections in exactly those that the
            # learner most wants.
            conn = _archive_open_ro(path)
        except Exception as e:
            _archive_unreadable(path, e, "open")
            continue
        try:
            name = os.path.basename(path)
            found = _phase_learn_collect([(name, conn)], with_text=True)
            # A live mark is the strongest boundary evidence there is, and it was being
            # discarded: it carries no end and no block index, so the corrections reader
            # rejects it. Only stretches nothing else already names are taken, so a mark the
            # operator later corrected does not count twice.
            claimed = [(p.start_ms, p.end_ms) for p in found]
            for marked in _phase_learn_marks(conn, name, resolve=_phase_marks_resolve):
                if any(marked.start_ms < e and s_ < marked.end_ms for s_, e in claimed):
                    continue
                found.append(marked)
            phases.extend(found)
            if found:
                profiles[name] = _session_profile_name(conn)
        except Exception as e:
            # One unreadable session must not stop the sweep — but a learner that read
            # nothing has to say why, or it reports "no corrections" for an archive it
            # never managed to open.
            _archive_unreadable(path, e, "read")
            continue
        finally:
            conn.close()
    return phases, profiles


def _session_profile_name(conn):
    """Which profile a recorded session was judged by, if it recorded one."""
    try:
        row = conn.execute("SELECT value FROM session_meta WHERE key = ?",
                           ("service_phase.profile",)).fetchone()
    except Exception:
        return None
    return str(row[0]) if row and row[0] else None


def _phase_learn_for_profile(baseline):
    """Proposals from the services of this kind, not from every service ever recorded.

    A Sunday morning prior learned from Wednesday evenings is worse than no prior: the two
    have different lengths and different shapes, which is the whole reason profiles exist.
    Sessions recorded before profiles existed carry no profile and count towards the default
    only; the reply says how many were set aside so an operator can see why the evidence is
    thinner than the archive.
    """
    phases, profiles = _service_phase_learn_scan()
    active = srv._service_phase_profile_name()
    mine = [p for p in phases if (profiles.get(p.session) or _phase_default_profile) == active]
    shapes = _phase_learn_shapes(mine, profiles)
    result = _phase_learn_propose(mine, srv._service_phase_config(), baseline,
                                  shapes=shapes, profile_name=active)
    result["set_aside"] = len({p.session for p in phases}) - len({p.session for p in mine})
    return result


def _phase_write_profile(name, proposals, keys):
    """Write accepted proposals into this profile's own file, atomically.

    Written through a temporary file and a rename, with the previous version kept beside it:
    this is the file the detector reads every twenty seconds, and a half-written one during a
    service would take the rules down with it.
    """
    path = _phase_profile_path(srv.CONFIG_DIR, name)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        with open(srv.PHASE_RULES_TEMPLATE_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    updated = _phase_apply_to_profile(raw, proposals, keys)
    os.makedirs(srv.CONFIG_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(updated, handle, ensure_ascii=False, indent=2)
    if os.path.exists(path):
        try:
            shutil.copyfile(path, path + ".backup")
        except OSError:
            pass  # a missing backup is not a reason to refuse the change
    os.replace(tmp, path)
    srv._service_phase_profile_state["profile"] = None   # re-read on the next tick
    return path


def list_service_phase_profiles():
    """The service types this installation has described, and which one is in force.

    ``source`` is the file that actually answered. An operator whose profile is missing gets
    the shipped rules instead, and without saying so the page would show a profile name over
    a timeline that had nothing to do with it.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    profile = srv._service_phase_profile()
    known = _phase_list_profiles(srv.CONFIG_DIR)
    active = srv._service_phase_profile_name()
    return srv.jsonify({
        "success": True,
        "active": active,
        "configured": active in known,
        "profiles": known,
        "schedule": (srv.config.get("service_phase", {}) or {}).get("profiles") or [],
        "source": getattr(profile, "source", ""),
        "service": getattr(profile, "service", {}) or {},
        "limits": getattr(profile, "limits", {}) or {},
        "labels": sorted({r.name for r in (getattr(profile, "rules", None) or [])}),
    })


def set_service_phase_profile():
    """Use a different profile for this session, and create it from the template if asked.

    Two separate things on purpose. Choosing a profile is a decision about this service and
    takes effect immediately; creating one writes a file, and that write never overwrites an
    existing profile — an operator's tuning must not be replaced by defaults.
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    data = srv._control_params()
    name = _phase_slugify_profile(str(data.get("profile") or ""))
    if not name:
        return srv.jsonify({"success": False, "error": "A profile name is required."}), 400
    created = None
    if str(data.get("create") or "").strip().lower() in ("1", "true", "yes", "on"):
        created = _phase_seed_profile(srv.CONFIG_DIR, name, srv.PHASE_RULES_TEMPLATE_FILE)
    srv._service_phase_profile_state["name"] = name
    srv._service_phase_profile_state["profile"] = None   # re-read under the new name
    profile = srv._service_phase_profile()
    return srv.jsonify({"success": True, "active": name, "created": created,
                    "source": getattr(profile, "source", "")})


def learn_service_phase_settings():
    """What this installation's own corrected services say the settings should be."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    try:
        with open(srv.CONFIG_TEMPLATE_FILE, "r", encoding="utf-8") as f:
            baseline = (json.load(f).get("service_phase") or {})
    except Exception:
        baseline = {}

    try:
        result = _phase_learn_for_profile(baseline)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    result["success"] = True
    return srv.jsonify(result)


def apply_service_phase_settings():
    """Take the proposals the operator ticked. Nothing is ever applied without this call."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    data = srv._control_params(keep_blank=True)
    keys = data.get("keys")
    if not isinstance(keys, list) or not keys:
        return srv.jsonify({"success": False, "error": "Nothing selected to apply."}), 400

    try:
        with open(srv.CONFIG_TEMPLATE_FILE, "r", encoding="utf-8") as f:
            baseline = (json.load(f).get("service_phase") or {})
    except Exception:
        baseline = {}

    try:
        # Re-derived here rather than taken from the request: a proposal is a claim about
        # the archive, and the archive is what should decide it, not a posted number.
        fresh = _phase_learn_for_profile(baseline)
        proposals = {p["key"]: p for p in fresh["proposals"]}
        # Each number goes where the detector will actually read it. A threshold belongs in
        # the rule that owns it and a cap in the profile's limits; only the cue phrases are
        # genuinely config, because the cue compiler is what reads them. Proposing a
        # threshold into the config block is how sermon_min_minutes came to be applied and
        # then ignored by everything.
        to_profile = [k for k in keys if (proposals.get(k) or {}).get("target") != "config"]
        to_config = [k for k in keys if (proposals.get(k) or {}).get("target") == "config"]
        written = None
        if to_profile:
            written = _phase_write_profile(srv._service_phase_profile_name(), proposals,
                                           to_profile)
        updated = srv.config.get("service_phase", {}) or {}
        if to_config:
            updated = _phase_learn_apply(updated, fresh["proposals"], to_config)
            srv.config["service_phase"] = updated
            srv.save_config(srv.config)
    except Exception as e:
        return srv.jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500

    return srv.jsonify({"success": True, "applied": keys, "profile_file": written,
                    "service_phase": updated})


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/service-phase")(service_phase_page)
    app.route("/api/service-phase")(get_service_phase)
    app.route("/api/service-phase/settings", methods=["POST"])(save_service_phase_settings)
    app.route("/api/service-phase/sessions")(list_service_phase_sessions)
    app.route("/api/service-phase/transcript")(get_service_phase_transcript)
    app.route("/api/service-phase/rerun", methods=["POST"])(rerun_service_phase)
    app.route("/api/service-phase/correct", methods=["POST"])(save_service_phase_correction)
    app.route("/api/service-phase/uncorrect", methods=["POST"])(delete_service_phase_correction)
    app.route("/api/service-phase/mark", methods=["POST"])(mark_service_phase)
    app.route("/api/control/phase-mark", methods=["GET", "POST"])(control_phase_mark)
    app.route("/api/service-phase/group", methods=["POST"])(group_service_phase_blocks)
    app.route("/api/service-phase/profiles")(list_service_phase_profiles)
    app.route("/api/service-phase/profile", methods=["POST"])(set_service_phase_profile)
    app.route("/api/service-phase/learn", methods=["POST"])(learn_service_phase_settings)
    app.route("/api/service-phase/learn/apply", methods=["POST"])(apply_service_phase_settings)
