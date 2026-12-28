"""The streaming speech models' routes: what is offered, download, choose and remove.

``Host`` names what these routes use of the server. Flask is imported only when used, so
``stt`` still imports with the standard library alone. A model is always named by its id in
``speech_engines.ENGINES``: nothing from the request reaches a path, an address or a command.
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from stt import engine_install, speech_engines
from stt.downloads import (
    active_downloads,
    active_downloads_lock,
    cancelled_downloads,
    download_url_to_file,
    finish_download,
    network_error_message,
    start_download_monitor,
    try_register_download,
)
from stt.model_files import describe_bytes
from stt.speech_engines import SpeechEngine


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    models_dir: str
    config: Callable[[], Dict[str, Any]]
    save_config: Callable[[Dict[str, Any]], Any]
    state_get: Callable[..., Any]
    check_ip_whitelist: Callable[[], bool]
    models_not_writable_response: Callable[[], Any]
    find_uv: Callable[[], str]
    #: (whether PyTorch can use the graphics card, its memory in MB)
    gpu: Callable[[], Tuple[bool, int]]


def _key(engine: SpeechEngine) -> str:
    """Its name among the downloads in progress."""
    return engine.id


def _is_downloading(engine: SpeechEngine) -> bool:
    with active_downloads_lock:
        return (active_downloads.get(_key(engine)) or {}).get("status") == "downloading"


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    def free_bytes() -> int:
        path = host.models_dir
        while not os.path.isdir(path):
            path = os.path.dirname(path)
        return shutil.disk_usage(path).free

    def machine_problem(engine: SpeechEngine) -> str:
        cuda, memory_mb = host.gpu()
        return speech_engines.machine_problem(engine, python=sys.version_info[:2], cuda=cuda, gpu_memory_mb=memory_mb)

    def space_problem(engine: SpeechEngine) -> str:
        return speech_engines.space_problem(
            engine, free_bytes=free_bytes(), have_bytes=engine_install.bytes_present(host.models_dir, engine))

    def describe(engine: SpeechEngine) -> Dict[str, Any]:
        status = engine_install.status(host.models_dir, engine)
        have = engine_install.bytes_present(host.models_dir, engine)
        return {
            "id": engine.id, "label": engine.label, "note": engine.note, "languages": list(engine.languages),
            "state": status.state, "download_text": describe_bytes(engine.download_bytes),
            "have_text": describe_bytes(have), "gpu_memory_mb": engine.gpu_memory_mb,
            "machine_problem": machine_problem(engine),
            "space_problem": "" if status.complete else space_problem(engine),
            "downloading": _is_downloading(engine),
        }

    def refused(message: str, code: int) -> Any:
        return jsonify({"success": False, "error": message}), code

    def asked_for() -> Tuple[Optional[SpeechEngine], Any]:
        """(the model in the request, None) or (None, the refusal to send)."""
        if not host.check_ip_whitelist():
            return None, refused("Access Denied", 403)
        data = request.get_json(silent=True)
        engine = speech_engines.ENGINES.get(str(data.get("id"))) if isinstance(data, dict) else None
        return engine, None if engine else refused("Unknown model", 400)

    def choose(engine_id: str) -> None:
        config = host.config()
        model = config.get("model")
        config["model"] = {**(model if isinstance(model, dict) else {}), "engine": engine_id}
        host.save_config(config)

    @app.route("/api/models/engines", methods=["GET"])
    def list_engines() -> Any:
        """The streaming models, what each needs, and which one is chosen"""
        if not host.check_ip_whitelist():
            return refused("Access Denied", 403)
        chosen = speech_engines.selected(host.config())
        return jsonify({
            "success": True, "selected": chosen.id if chosen else speech_engines.WHISPER,
            "free_text": describe_bytes(free_bytes()),
            "engines": [describe(e) for e in speech_engines.ENGINES.values()],
        })

    @app.route("/api/models/engines/download", methods=["POST"])
    def download_engine() -> Any:
        """Download a model and its libraries, or carry on with a part-finished one
        Example: POST /api/models/engines/download {"id": "gigaam-v4"}"""
        engine, refusal = asked_for()
        if engine is None:
            return refusal
        not_writable = host.models_not_writable_response()
        if not_writable:
            return not_writable
        if host.state_get("running", False):
            return refused("Stop transcription before downloading models.", 409)
        problem = machine_problem(engine) or space_problem(engine)
        if problem:
            return refused(problem, 409)
        uv = host.find_uv()
        if not uv:
            return refused("uv was not found, and it is needed to install the model's libraries.", 500)
        if not try_register_download(_key(engine), total=engine.download_bytes):
            return refused("Download already in progress", 409)
        start_download_monitor(_key(engine), engine_install.engine_dir(host.models_dir, engine), total=engine.download_bytes)
        try:
            outcome = engine_install.install(
                host.models_dir, engine, uv=uv, download=download_url_to_file,
                cancelled=lambda: _key(engine) in cancelled_downloads)
        except Exception as e:
            finish_download(_key(engine), error=e)
            print(f"[ENGINE] {engine.label} was not downloaded: {type(e).__name__}: {e}")
            return refused(network_error_message(e) or str(e), 500)
        finish_download(_key(engine), cancelled=outcome == "cancelled")
        if outcome == "cancelled":
            return jsonify({"success": False, "cancelled": True, "error": "Download cancelled"})
        return jsonify({"success": True, "message": f"{engine.label} is ready"})

    @app.route("/api/models/engines/select", methods=["POST"])
    def select_engine() -> Any:
        """Choose what listens to the live audio: a streaming model's id, or "whisper"
        Example: POST /api/models/engines/select {"id": "whisper"}"""
        if not host.check_ip_whitelist():
            return refused("Access Denied", 403)
        data = request.get_json(silent=True)
        wanted = data.get("id") if isinstance(data, dict) else None
        if wanted != speech_engines.WHISPER:
            engine, refusal = asked_for()
            if engine is None:
                return refusal
            language = (host.config().get("audio") or {}).get("language") or "auto"
            problem = machine_problem(engine)
            if not problem and not engine_install.status(host.models_dir, engine).complete:
                problem = f"Download {engine.label} first."
            problem = (problem or speech_engines.language_problem(engine, language)
                       or speech_engines.translation_problem(engine, host.config()))
            if problem:
                return refused(problem, 409)
        choose(str(wanted))
        running = bool(host.state_get("running", False))
        return jsonify({"success": True, "selected": wanted, "takes_effect_next_start": running})

    @app.route("/api/models/engines/remove", methods=["POST"])
    def remove_engine() -> Any:
        """Delete a model together with its libraries
        Example: POST /api/models/engines/remove {"id": "gigaam-v4"}"""
        engine, refusal = asked_for()
        if engine is None:
            return refusal
        if _is_downloading(engine):
            return refused("Cancel the download first.", 409)
        if host.state_get("running", False) or host.state_get("status") == "starting":
            return refused("Stop transcription before removing models.", 409)
        chosen = speech_engines.selected(host.config())
        if chosen is engine:
            choose(speech_engines.WHISPER)
        try:
            freed = engine_install.remove(host.models_dir, engine)
        except OSError as e:
            return refused(f"Could not remove {engine.label}: {e}", 500)
        return jsonify({"success": True, "message": f"Removed {engine.label}, {describe_bytes(freed)} freed",
                        "now_using_whisper": chosen is engine})
