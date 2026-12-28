"""The working parts of the server, by subject.

speech_to_text.py keeps the shared state (settings, sessions, queues, loaded models) and starts
everything. Each module here is given that file as ``srv`` and reads and writes the state through
it: ``srv.config`` is always the settings in use now, and ``srv.config = x`` replaces them for
everyone. Never copy such a value to module level, or into a default argument: it would go stale.

The transcription worker is a separate process that runs speech_to_text.py again, so it gets its
own ``srv``, as it always had its own globals.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

# Written out, not discovered, so the packaged builds can see what to include.
from stt.server import (
    access_control,
    access_log,
    app_settings,
    audio_streams,
    caption_settings_routes,
    data_files,
    file_transcription,
    glossary_and_meta,
    health_routes,
    lazy_libraries,
    live_audio,
    live_captions,
    live_commands,
    live_engine,
    live_finish,
    live_setup,
    live_translation,
    live_worker,
    local_llm,
    machine_info,
    music_detection,
    pages,
    peer_link,
    process_control,
    recognisers,
    sermon_summaries,
    sermon_summary_routes,
    server_control,
    service_phase_routes,
    service_phases,
    session_database,
    settings_routes,
    startup,
    transcription_routes,
    translate_for_peer_routes,
    translation_engine,
    translation_routes,
    tts_engine,
    tts_routes,
    tunnel,
    viewer_events,
)

PARTS: Tuple[Any, ...] = (
    access_control,
    access_log,
    app_settings,
    audio_streams,
    caption_settings_routes,
    data_files,
    file_transcription,
    glossary_and_meta,
    health_routes,
    lazy_libraries,
    live_audio,
    live_captions,
    live_commands,
    live_engine,
    live_finish,
    live_setup,
    live_translation,
    live_worker,
    local_llm,
    machine_info,
    music_detection,
    pages,
    peer_link,
    process_control,
    recognisers,
    sermon_summaries,
    sermon_summary_routes,
    server_control,
    service_phase_routes,
    service_phases,
    session_database,
    settings_routes,
    startup,
    transcription_routes,
    translate_for_peer_routes,
    translation_engine,
    translation_routes,
    tts_engine,
    tts_routes,
    tunnel,
    viewer_events,
)


class _Names:
    """``globals()`` as attributes, for when the running file is not the module it says it is."""

    def __init__(self, names: Dict[str, Any]) -> None:
        self.__dict__ = names


def bind(module: Any, names: Dict[str, Any]) -> None:
    """Give every part the server's own names, and the server every part's functions.

    ``names`` is the caller's ``globals()``. So a part reaches a function in another part the
    way it reaches the settings: ``srv.save_config()``.
    """
    srv = module if vars(module) is names else _Names(names)
    for part in PARTS:
        part.srv = srv
        for name, value in list(vars(part).items()):
            if getattr(value, "__module__", None) == part.__name__ and name != "register":
                names[name] = value


def register(app: Any, socketio: Any) -> None:
    """Attach every part's routes and event handlers."""
    for part in PARTS:
        if hasattr(part, "register"):
            part.register(app, socketio)
