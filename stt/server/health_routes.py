"""The health page, system information and the support report.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import shutil
import sys
import time
from datetime import datetime

from stt import (
    engine_install,
    speech_engines,
    diagnostics as _diagnostics,
    fd_limit as _fd_limit,
    metrics as _metrics,
    model_disk as _model_disk,
    model_files as _model_files,
)

srv: Any = None


def _selected_model_downloaded(cfg):
    """True when the *currently selected* transcription model is present on disk.

    Mirrors the resolution in ModelFactory._load_* so this is "downloaded AND
    set" — a different downloaded model does not satisfy it. The worker loads
    exactly this model when transcription starts, so it's the real precondition.
    """
    engine = speech_engines.selected(cfg)
    if engine is not None:
        return engine_install.status(srv.MODELS_DIR, engine).complete
    model_cfg = cfg.get("model", {})
    mtype = model_cfg.get("type", "whisper")
    if mtype == "whisper":
        name = (model_cfg.get("whisper", {}).get("model") or "").strip()
        if not name:
            return False  # nothing selected yet — a fresh install ships no model
        backend = model_cfg.get("backend", "whisper")
        if backend == "faster-whisper":
            # The same predicate the list endpoint and the loader use. A bare
            # isdir() here let the Start checklist pass for a directory the
            # dropdown would not even offer, and that the worker would then hang
            # trying to load.
            return _model_files.faster_whisper_status(
                os.path.join(srv.MODELS_DIR, f"faster-whisper-{name}")).complete
        # OpenAI whisper: new ./models location or legacy ~/.cache/whisper/{name}.pt
        if os.path.isdir(os.path.join(srv.MODELS_DIR, f"whisper-{name}")):
            return True
        return os.path.exists(os.path.expanduser(f"~/.cache/whisper/{name}.pt"))
    if mtype == "huggingface":
        model_id = (model_cfg.get("huggingface", {}).get("model_id") or "").strip()
        # Guarded, not just tidied: "" joined to MODELS_DIR is the models directory
        # itself, which exists — so an unset model reported as downloaded, and the
        # Start button was offered for a model that was never chosen.
        if not model_id:
            return False
        return os.path.isdir(os.path.join(srv.MODELS_DIR, model_id.replace("/", "--")))
    if mtype == "custom":
        return os.path.exists(model_cfg.get("custom", {}).get("model_path", ""))
    return False


def _mic_explicitly_selected(cfg):
    """True when an audio input is configured.

    The system default ('default') counts: on a single-mic machine it is the
    only option in the dropdown, so requiring an explicit non-default pick was a
    dead-end (you literally can't choose anything else). Only a truly empty
    value — or having none of the audio keys — reads as 'no mic configured'.
    """
    audio = cfg.get("audio", {})
    return bool(audio.get("default_microphone")) or \
        bool(audio.get("default_microphone_name")) or \
        bool(audio.get("microphone_selected"))


def _setup_status():
    """Readiness of the two prerequisites for Start (drives the checklist +
    the greyed-out Start button on the web UI and the watchdog GUI)."""
    # A demo has no weights on disk and never loads any, so the disk check is
    # always false and Start would be permanently greyed out — the same reason
    # start_transcription skips _model_refusal_reason under DEMO.
    if srv.DEMO:
        return srv._demo_api.setup_status()
    model_ready = _selected_model_downloaded(srv.config)
    mic_ready = _mic_explicitly_selected(srv.config)
    return {
        "model_ready": model_ready,
        "mic_ready": mic_ready,
        "ready": model_ready and mic_ready,
        "model_hint": "" if model_ready else "Download the selected model in the Model Manager.",
        "mic_hint": "" if mic_ready else "Select a microphone in Live Settings.",
    }


def _disk_usage_percent():
    """Disk-usage percent of the app volume for the live page's disk-full
    banner. Served on the *public* /api/transcription/status poll so any viewer
    (including non-whitelisted displays) gets the warning without calling the
    IP-gated /api/disk-space endpoint. Percent only — no paths/bytes, which stay
    behind auth. Returns None on any failure so the banner just stays hidden."""
    try:
        du = shutil.disk_usage(srv.APP_DIR)
        if du.total > 0:
            return round(du.used / du.total * 100, 2)
    except Exception:
        pass
    return None


def get_system_requirements():
    """Whether this machine can run the configured models (drives the header banner).

    Recomputed per request so the banner follows config changes; only the
    hardware probe is cached.
    """
    warns = srv._check_system_requirements()
    # Prepend first-run setup gaps so the header banner nudges users on every
    # page until transcription can actually start (model downloaded + mic chosen).
    setup = _setup_status()
    setup_warns = []
    if not setup["model_ready"]:
        setup_warns.append("No transcription model downloaded — open Model Manager to download the selected model.")
    if not setup["mic_ready"]:
        setup_warns.append("No microphone selected — choose one in Live Settings.")
    warns = setup_warns + warns
    # Runtime check, not a hardware estimate: the loaded NLLB model actually
    # landed on CPU despite use_gpu — translations run seconds-per-sentence and
    # nothing else surfaces it (field reports arrive as "translation got slow").
    trans_cfg = srv.config.get("live_translation", {})
    # Not a hardware shortfall either, but the same kind of "it is running and quietly not
    # doing its job" this banner exists to name.
    degraded = srv.llm_runtime_warning()
    if degraded:
        warns = [*warns, degraded]
    if (srv._live_translation_device == "cpu" and trans_cfg.get("use_gpu", True)
            and trans_cfg.get("translation_method", "nllb") == "nllb"):
        warns = [*warns, "Translation model is running on CPU (GPU requested but unavailable) — expect slow translations. Check GPU drivers / torch install."]
    details = {}
    try:
        hw = srv._probe_hardware()
        need = srv._estimate_memory_requirements(srv.config, gpu_available=bool(hw.get("has_cuda") or hw.get("apple_silicon")),
                                             unified=bool(hw.get("apple_silicon")))
        details = {
            "ram_gb_needed": round(need["ram_gb"], 1),
            "vram_gb_needed": round(need["vram_gb"], 1),
            "disk_gb_needed": round(need["disk_gb"], 1),
            "ram_gb_found": round((hw.get("ram_bytes") or 0) / 1024**3, 1),
            "vram_gb_found": round(hw["vram_bytes"] / 1024**3, 1) if hw.get("vram_bytes") else None,
            "apple_silicon": bool(hw.get("apple_silicon")),
            "has_cuda": bool(hw.get("has_cuda")),
        }
    except Exception:
        pass
    return srv.jsonify({
        "meets_requirements": not warns,
        "warnings": warns,
        "details": details,
    })


def get_server_time():
    """API endpoint to get server's current time for timezone comparison"""
    now = datetime.now()
    return srv.jsonify({
        "success": True,
        "timestamp": now.timestamp(),
        "formatted": now.strftime("%A, %B %d, %Y at %I:%M:%S %p"),
        "timezone": str(now.astimezone().tzinfo),
        "iso": now.isoformat(),
        "year": now.year,
        "month": now.month,
        "day": now.day,
        "hour": now.hour,
        "minute": now.minute,
        "uptime_seconds": round(time.time() - srv.SERVER_START_TIME),
        "version": srv.SERVER_VERSION,
        "commit": srv.SERVER_COMMIT,
        "describe": srv.SERVER_DESCRIBE,
        "display_version": srv.SERVER_DISPLAY_VERSION
    })


def _safe(getter, default=None):
    """Call a status getter and return a plain JSON-serializable value.

    Some "getters" are actually Flask route handlers that return a ``Response``
    (from ``jsonify``) or a ``(Response, status)`` tuple rather than a dict, so
    unwrap those to their JSON body — embedding a Response in the health payload
    would make the final ``jsonify`` fail. Any error is swallowed so one bad
    section never fails the whole /api/health aggregation."""
    try:
        result = getter()
    except Exception:
        return default
    try:
        if isinstance(result, tuple):
            result = result[0]
        if hasattr(result, "get_json"):
            return result.get_json(silent=True) or default
        return result
    except Exception:
        return default


def health_page():
    """Render the health / metrics dashboard page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("health.html")


def get_health():
    """Aggregate live health/metrics from the existing status getters plus the
    new performance and system-resource instrumentation into one payload the
    dashboard polls. Each numeric metric carries a server-computed status so the
    client only paints colours."""
    # A paired translation peer (Machine A) may read this box's health so it can
    # show it as "Machine B" — the same trust the /api/translate endpoints use.
    if not (srv.check_ip_whitelist() or srv._paired_client_ok()):
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        ts = srv._ts_snapshot()
        hw = _safe(srv._probe_hardware, {}) or {}
        sysres = _safe(_metrics.sample_system_resources, {}) or {}

        # --- transcription ---
        # Live-perf metrics (RTF, inference, throughput, queue) are only
        # meaningful while transcribing. When stopped, report them as null /
        # unknown instead of the last session's stale EMA, so the dots don't
        # stay green on an idle box.
        running = ts.get("running", False)
        rtf = ts.get("rtf_ema") if running else None
        _start = ts.get("start_time") or 0
        _session_seconds = round(time.time() - _start) if (running and _start) else None
        transcription = {
            "session_id": ts.get("session_id"),
            "db_name": ts.get("db_name"),
            "session_seconds": _session_seconds,
            "session_display": _metrics.format_uptime(_session_seconds) if _session_seconds is not None else None,
            "rows_saved": ts.get("rows_saved", 0),
            "running": running,
            "status": ts.get("status", "stopped"),
            "message": ts.get("message", ""),
            "loaded_model": ts.get("loaded_model") or None,
            "loaded_model_device": ts.get("loaded_model_device"),
            "model_load_ms": ts.get("model_load_ms"),
            "audio_level": ts.get("audio_level", 0) if running else 0,
            "audio_db": ts.get("audio_db"),
            "audio_stalled": ts.get("audio_stalled", False) if running else False,
            "audio_lost": ts.get("audio_lost", False) if running or ts.get("status") == "starting" else False,
            "audio_silent": ts.get("audio_silent", False) if running else False,
            "audio_type": ts.get("audio_type") if running else None,
            "detection_mode": ts.get("detection_mode") if running else None,
            "audio_tag": ts.get("audio_tag") if running else None,      # PANNs top CNN14 class
            "music_prob": ts.get("music_prob") if running else None,    # 0-1 music score
            "rtf_ema": rtf,
            "rtf_status": _metrics.rtf_status(rtf) if running else "unknown",
            "infer_ms_ema": ts.get("infer_ms_ema") if running else None,
            "segments_total": ts.get("segments_total", 0),
            "segments_per_min": ts.get("segments_per_min") if running else None,
            "queue_depth": ts.get("queue_depth") if running else None,
        }

        # --- system resources (live used vs. static totals) ---
        ram_used = sysres.get("ram_used_bytes")
        ram_total = sysres.get("ram_total_bytes") or hw.get("ram_bytes")
        vram_used = sysres.get("vram_used_bytes")
        vram_total = hw.get("vram_bytes")
        cpu_pct = sysres.get("cpu_pct")
        # Disk: total/used/free so the UI can show GB + percent with a status colour.
        _disk_total = _disk_used = _disk_free = None
        try:
            import shutil as _shutil
            _du = _shutil.disk_usage(srv.APP_DIR)
            _disk_total, _disk_used, _disk_free = _du.total, _du.used, _du.free
        except Exception:
            _disk_free = hw.get("disk_free_bytes")
        system = {
            "cpu_pct": cpu_pct,
            "cpu_cores": hw.get("cpu_cores"),
            "cpu_status": _metrics.fraction_status(cpu_pct, 100.0),
            "ram_used_bytes": ram_used,
            "ram_total_bytes": ram_total,
            "ram_status": _metrics.fraction_status(ram_used, ram_total),
            "gpu_util_pct": sysres.get("gpu_util_pct"),
            "gpu_kind": sysres.get("gpu_kind"),  # "cuda" | "mps" | None
            "has_cuda": hw.get("has_cuda", False),
            "vram_used_bytes": vram_used,
            "vram_total_bytes": vram_total,
            "vram_status": _metrics.fraction_status(vram_used, vram_total),
            "disk_free_bytes": _disk_free,
            "disk_used_bytes": _disk_used,
            "disk_total_bytes": _disk_total,
            "disk_percent": round(100 * _disk_used / _disk_total, 1) if (_disk_used and _disk_total) else None,
            "disk_status": _metrics.fraction_status(_disk_used, _disk_total),
            "swap_used_bytes": sysres.get("swap_used_bytes"),
            "swap_total_bytes": sysres.get("swap_total_bytes"),
            "swap_status": _metrics.fraction_status(
                sysres.get("swap_used_bytes"), sysres.get("swap_total_bytes"),
                degraded_above=0.25, error_above=0.6),
            "proc_rss_bytes": sysres.get("proc_rss_bytes"),
            "proc_open_fds": _fd_limit.open_fd_count(),
            "proc_fd_limit": _fd_limit.current_nofile_limit(),
            "apple_silicon": hw.get("apple_silicon", False),
        }

        # --- requests (access log) ---
        requests_stats = None
        if srv._access_log_enabled() and srv.request_logger is not None:
            requests_stats = _safe(lambda: srv.request_logger.stats(300))
            if requests_stats is not None:
                # Status reflects server faults (5xx) only — 4xx are client/auth
                # errors and don't mean the server is unhealthy. Any 5xx in the
                # window is worth amber; a sustained rate goes red.
                requests_stats["error_status"] = _metrics.fraction_status(
                    requests_stats.get("server_error_count"),
                    max(1, requests_stats.get("requests", 0)),
                    degraded_above=0.0, error_above=0.05,
                )

        # --- audio detectors (music/speech tagging + VAD) ---
        _panns = _safe(srv.app.view_functions["panns_status"], {}) or {}
        _vad = _safe(srv.app.view_functions["silero_vad_status"], {}) or {}
        detectors = {
            "detection_mode": ts.get("detection_mode"),
            "panns_available": _panns.get("downloaded"),
            "panns_message": _panns.get("message"),
            "vad_available": _vad.get("downloaded"),
            "vad_message": _vad.get("message"),
        }

        health = {
            "server": {
                "uptime_seconds": round(time.time() - srv.SERVER_START_TIME),
                "uptime_display": _metrics.format_uptime(time.time() - srv.SERVER_START_TIME),
                "version": srv.SERVER_VERSION,
                "commit": srv.SERVER_COMMIT,
                "display_version": srv.SERVER_DISPLAY_VERSION,
            },
            "transcription": transcription,
            "detectors": detectors,
            "translation": _safe(srv.get_translation_status, {}),
            "tts": _safe(srv.get_tts_status, {}),
            "file_mover": _safe(srv.get_file_mover_runtime, {}),
            "system": system,
            "requests": requests_stats,
        }
        return srv.jsonify({"success": True, "health": health})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_health_remote():
    """Proxy the remote translation machine's ("Machine B") /api/health so the
    local dashboard can show its metrics too. Kept separate from /api/health so
    a slow or unreachable remote never stalls the local poll. Authenticated like
    every other peer call: B refuses a paired address that holds a token unless
    the token is presented, so an unauthenticated poll here reads as "Machine B
    is down" while the machine is perfectly healthy."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    endpoint = _safe(srv._get_remote_endpoint_safe)
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured",
                        "configured": False}), 200
    try:
        r = srv._peer_request("GET", endpoint, "/api/health", timeout=3)
        try:
            data = r.json()
        except ValueError:
            return srv.jsonify({"success": False, "configured": True, "endpoint": endpoint,
                            "error": "Invalid response from remote"}), 200
        # Tag the endpoint on so the UI can label the section.
        if isinstance(data, dict):
            data["endpoint"] = endpoint
            data["configured"] = True
        return srv.jsonify(data), 200
    except Exception as e:
        return srv.jsonify({"success": False, "configured": True, "endpoint": endpoint,
                        "reachable": False, "error": str(e)}), 200


def get_disk_space():
    """API endpoint to get disk space information (cross-platform)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        # Get the current working directory path
        current_path = srv.APP_DIR

        # Get disk usage statistics using shutil (works on both Windows and Linux)
        disk_usage = shutil.disk_usage(current_path)

        # Calculate values in bytes
        total_bytes = disk_usage.total
        used_bytes = disk_usage.used
        free_bytes = disk_usage.free

        # Calculate percentage used
        percent_used = (used_bytes / total_bytes * 100) if total_bytes > 0 else 0

        # Helper function to format bytes to human-readable format
        def format_bytes(bytes_value):
            """Convert bytes to human-readable format"""
            for unit in ["B", "KB", "MB", "GB", "TB"]:
                if bytes_value < 1024.0:
                    return f"{bytes_value:.2f} {unit}"
                bytes_value /= 1024.0
            return f"{bytes_value:.2f} PB"

        return srv.jsonify(
            {
                "success": True,
                "disk_space": {
                    "total": total_bytes,
                    "used": used_bytes,
                    "free": free_bytes,
                    "percent_used": round(percent_used, 2),
                    "total_formatted": format_bytes(total_bytes),
                    "used_formatted": format_bytes(used_bytes),
                    "free_formatted": format_bytes(free_bytes),
                    "path": current_path,
                },
            }
        )
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_api_endpoints():
    """API endpoint to list all available API endpoints (auto-generated from Flask routes)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access denied"}), 403

    try:
        endpoints = []
        for rule in srv.app.url_map.iter_rules():
            # Skip static files and internal endpoints
            if rule.endpoint == "static" or rule.rule.startswith("/static"):
                continue
            # Get methods, excluding HEAD and OPTIONS
            methods = list(rule.methods - {"HEAD", "OPTIONS"})
            if methods:  # Only include if there are actual methods
                # Get description and examples from docstring
                description = ""
                examples = []
                view_func = srv.app.view_functions.get(rule.endpoint)
                auth_required = False
                if view_func and view_func.__doc__:
                    doc_lines = view_func.__doc__.strip().split('\n')
                    # First line is description
                    description = doc_lines[0].strip()
                    # Lines starting with "Example:" are examples
                    for line in doc_lines[1:]:
                        line = line.strip()
                        if line.startswith("Example:"):
                            examples.append(line[8:].strip())
                if view_func:
                    try:
                        import inspect
                        src = inspect.getsource(view_func)
                        auth_required = "check_ip_whitelist()" in src
                    except Exception:
                        pass

                endpoints.append({
                    "path": rule.rule,
                    "methods": sorted(methods),
                    "description": description,
                    "examples": examples,
                    "auth_required": auth_required,
                })

        # Sort by path for consistent ordering
        endpoints.sort(key=lambda x: x["path"])

        return srv.jsonify({"success": True, "endpoints": endpoints})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def _diagnostic_model_health():
    """Judge every model directory on disk. Never raises: a report that dies
    because one folder is unreadable is worse than one with a gap in it."""
    healths = []
    try:
        names = sorted(os.listdir(srv.MODELS_DIR))
    except OSError:
        return healths
    for name in names:
        path = os.path.join(srv.MODELS_DIR, name)
        if not os.path.isdir(path):
            continue
        entries = []
        try:
            for entry in os.listdir(path):
                full = os.path.join(path, entry)
                if os.path.isfile(full):
                    entries.append((entry, os.path.getsize(full)))
        except OSError:
            continue
        # None means "not a model directory" (a cache, or a per-backend parent
        # whose children are the real models) — skipped rather than condemned.
        family = _diagnostics.infer_family(name, [e for e, _ in entries])
        if family is None:
            continue
        # The disk-aware verdict, which reads the download manifest and so knows
        # the size each file was meant to be. Passing it in keeps this report and
        # the Model Manager from disagreeing about the same directory.
        status = _model_files.dir_status(path, family)
        # A converted model keeps its weights in a "-ct2-" sibling, and the
        # original directory is often stripped afterwards to reclaim the space —
        # a workflow the app endorses (see model_disk.ModelPresence). Without
        # this the healthy pair reads as two broken models.
        sibling = bool(_model_disk.ct2_variant_names(names, name))
        healths.append(_diagnostics.check_model_dir(
            name, entries, family=family, status=status,
            sibling_weights=sibling))
    return healths


def _diagnostic_log_tail(max_bytes=400_000):
    """The end of stt.log, filtered to operational lines.

    Only the tail is read: the file rotates at 10 MB and the interesting part is
    always the most recent start attempt.
    """
    path = os.path.join(srv.APP_DIR, "logs", "stt.log")
    try:
        size = os.path.getsize(path)
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
                handle.readline()  # discard the partial line the seek landed in
            raw = handle.readlines()
    except OSError:
        return []
    return _diagnostics.filter_log_lines(raw)


def _diagnostic_audio_devices():
    """Device names as the UI sees them, or a note saying why we have none."""
    try:
        from stt.audio_capture import list_audio_devices

        markers = (srv.config.get("audio", {}) or {}).get("deprioritize_markers") or None
        return [d.get("name", "?") for d in list_audio_devices(deprioritize_markers=markers)]
    except Exception as e:
        return [f"(device enumeration failed: {e})"]


def get_diagnostic_report():
    """A support report the operator can read, then attach to an issue.

    Exists because issue #8 cost a multi-day round trip collecting facts a
    machine already knew: which model is selected, whether its files are
    actually complete, how much RAM the box has, and where startup stopped.

    Nothing here is uploaded. The report is built on request and handed back;
    what happens to it is the operator's decision. What it may contain is
    decided by allowlist in stt/diagnostics.py — captions and secrets cannot
    reach it even as the monolith grows new log tags and settings.

    Example: curl http://localhost:8080/api/diagnostics/report?format=text
    """
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    hw = srv._probe_hardware()
    ram_bytes = hw.get("ram_bytes") or 0
    vram_bytes = hw.get("vram_bytes") or 0
    report = _diagnostics.build_report(
        local_llm=srv._local_llm_state(),
        versions={
            "app": srv.SERVER_DISPLAY_VERSION,
            "commit": srv.SERVER_COMMIT or "(installer build)",
            "python": sys.version.split()[0],
        },
        platform={
            "os": sys.platform,
            "os_version": srv.SERVER_OS_VERSION,
            "arch": srv.SERVER_ARCH,
        },
        hardware={
            "ram_gb": round(ram_bytes / (1024 ** 3), 1) if ram_bytes else "unknown",
            "cpu_cores": hw.get("cpu_cores") or "unknown",
            "gpu": hw.get("gpu_name") or "none detected",
            "vram_gb": round(vram_bytes / (1024 ** 3), 1) if vram_bytes else 0,
            "has_cuda": bool(hw.get("has_cuda")),
            "open_fds": _fd_limit.open_fd_count(),
            "fd_limit": _fd_limit.current_nofile_limit(),
        },
        config=srv.load_config(),
        models=_diagnostic_model_health(),
        audio_devices=_diagnostic_audio_devices(),
        transcription_state=srv._ts_snapshot(),
        log_lines=_diagnostic_log_tail(),
    )

    if (srv.request.args.get("format") or "").lower() == "json":
        return srv.jsonify({"success": True, "report": report})

    text = _diagnostics.format_report_text(report)
    filename = _diagnostics.report_filename(
        datetime.now(srv.configured_timezone).strftime("%Y-%m-%d-%H%M%S"))
    return srv.Response(
        text,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/system/requirements", methods=["GET"])(get_system_requirements)
    app.route("/api/server/time", methods=["GET"])(get_server_time)
    app.route("/health")(health_page)
    app.route("/api/health", methods=["GET"])(get_health)
    app.route("/api/health/remote", methods=["GET"])(get_health_remote)
    app.route("/api/disk-space", methods=["GET"])(get_disk_space)
    app.route("/api/endpoints", methods=["GET"])(get_api_endpoints)
    app.route("/api/diagnostics/report", methods=["GET"])(get_diagnostic_report)
