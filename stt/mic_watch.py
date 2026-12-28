"""A microphone that is unplugged while a session runs: notice it, look for it, carry on.

ffmpeg quits when its device disappears, and the capture thread ends with it. Nothing
noticed: the page looked live and the captions had simply stopped, for good, because
plugging the device back in started nothing.

``MicWatch`` belongs to one session and the caption loop asks it once a pass. While the
microphone is gone it looks for it on a thread of its own, since listing and opening
devices takes seconds, and the loop is given silence for the time that passes. That
closes the sentence being spoken, and keeps the times of later captions right.

Only the same microphone is opened again. ``plughw:N,0`` numbers move when a device
comes back, and another input in its place would caption the wrong sound.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

#: How long the microphone is looked for before the session is ended.
SEARCH_SECONDS = 60.0
#: Between two looks.
RETRY_SECONDS = 1.0

#: What ``poll`` answers.
OK, LOST, BACK, GAVE_UP = "ok", "lost", "back", "gave up"


def lost_message(name: str, seconds: float = SEARCH_SECONDS) -> str:
    return (f"{name or 'The microphone'} is disconnected, so there are no captions. Plug it back in: "
            f"STT looks for it for {seconds:.0f} seconds and then carries on by itself.")


def gave_up_message(name: str, seconds: float = SEARCH_SECONDS) -> str:
    return (f"Transcription stopped: {name or 'the microphone'} was disconnected and did not come back "
            f"within {seconds:.0f} seconds. Plug it in and press Start.")


def same_device(device: Dict[str, Any], devices: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """``device`` in a new listing, by what it is called and never by its number."""
    def name(d: Dict[str, Any]) -> Any:
        return d.get("alt_name") or None, d.get("card_id") or None, d.get("display_name") or None

    return next((d for d in devices if name(d) == name(device)), None)


class MicWatch:
    """``source`` is the capture (stt/audio_capture.py). ``device`` is its entry in the device
    list, or None when it is not known, and then the same address is tried again."""

    def __init__(self, source: Any, device: Optional[Dict[str, Any]],
                 list_devices: Callable[[], List[Dict[str, Any]]], *,
                 search_seconds: float = SEARCH_SECONDS, retry_seconds: float = RETRY_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._source = source
        self._device = device
        self._list_devices = list_devices
        self._search_seconds = search_seconds
        self._retry_seconds = retry_seconds
        self._clock = clock
        self._since: Optional[float] = None
        self._silence_given = 0
        self._closed = threading.Event()
        self._back = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def name(self) -> str:
        # Linux lists it as "Audio - Steinberg UR22mkII", the first part being the driver's.
        return str((self._device or {}).get("display_name") or "").split(" - ")[-1]

    def poll(self) -> str:
        """OK; LOST while it is looked for; BACK once, when it is recording again; or GAVE_UP."""
        if self._since is None:
            if not self._gone():
                return OK
            self._since = self._clock()
            self._silence_given = 0
            self._back.clear()
            self._thread = threading.Thread(target=self._look, name="mic-watch", daemon=True)
            self._thread.start()
            return LOST
        if not self._back.is_set():
            if self._clock() - self._since < self._search_seconds:
                return LOST
            self.close()
            if not self._back.is_set():  # it may have come back at the last moment
                return GAVE_UP
            self._closed.clear()
        self._since = None
        return BACK

    def silence(self) -> bytes:
        """The silence for the time gone by since the last call, in whole pieces of sound."""
        if self._since is None:
            return b""
        piece = self._source.chunk_size * self._source.SAMPLE_WIDTH
        due = int((self._clock() - self._since) * self._source.SAMPLE_RATE / self._source.chunk_size)
        pieces, self._silence_given = max(0, due - self._silence_given), max(due, self._silence_given)
        return b"\x00" * (piece * pieces)

    def close(self) -> None:
        """Stop looking. A device being opened right now is closed again by the thread itself."""
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=self._source.open_timeout + 5)

    def _gone(self) -> bool:
        """Its thread ended without being told to. A played file ends that way too, and says so."""
        thread = self._source.thread
        return bool(self._source.running and thread is not None and not thread.is_alive()
                    and not self._source.playback_finished.is_set())

    def _look(self) -> None:
        while not self._closed.is_set():
            try:
                if self._open_again():
                    self._back.set()
                    return
            except Exception as e:  # not there yet, or not ready
                print(f"[AUDIO] The microphone is not back yet: {e}", flush=True)
            self._closed.wait(self._retry_seconds)

    def _open_again(self) -> bool:
        address = self._source.device_name
        if self._device is not None:
            found = same_device(self._device, self._list_devices())
            if found is None:
                return False
            address = found["name"]
        if self._closed.is_set():
            return False
        self._source.stop()
        self._source.device_name = address
        self._source.start()
        # start() also returns when a device opened and sent nothing. That is not back.
        if self._source.last_data_at is None or self._closed.is_set():
            self._source.stop()
            return False
        return True
