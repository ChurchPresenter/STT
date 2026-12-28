"""Owns the streaming recogniser's process: start it, feed it, restart it, give up on it.

The process is ``stt/speech_sidecar.py`` run by another interpreter. Nothing here blocks
the capture loop: audio goes through a bounded queue to a writer thread, words come back
through a callback on a reader thread, and a recogniser that cannot keep up is restarted
from the present rather than left to fall further behind.

Stdlib-only so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from typing import Callable, List, Optional, Sequence

from stt.streaming_asr import StreamWord, parse_words

SIDECAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "speech_sidecar.py")
_BACKLOG_CHUNKS = 600
#: A process that ran this long was working: its end does not count toward giving up.
_FORGIVE_SECONDS = 600.0


class StreamingEngine:
    """One recogniser process and the threads around it."""

    def __init__(self, command: Callable[[str], Sequence[str]], on_words: Callable[[List[StreamWord]], None],
                 clock: Callable[[], float], *, language: str = "auto",
                 max_restarts: int = 3, log: Callable[[str], None] = print) -> None:
        self._command = command
        self._on_words = on_words
        self._clock = clock  # seconds of audio heard this session
        self.language = language
        self._max_restarts = max_restarts
        self._log = log
        self._proc: "Optional[subprocess.Popen[bytes]]" = None
        self._audio: "queue.Queue[Optional[bytes]]" = queue.Queue(_BACKLOG_CHUNKS)
        self._ready = threading.Event()
        self._overrun = False
        self.restarts = 0
        self._launched = 0.0
        self._reader: Optional[threading.Thread] = None

    def start(self, timeout: float = 180.0, should_stop: Callable[[], bool] = lambda: False) -> bool:
        """Launch and wait until the model is loaded. False if it died, stalled or was stopped."""
        self._launch()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not should_stop():
            if self._ready.wait(0.1):
                return True
            if not self.alive():
                break
        self.stop(grace=0)
        return False

    def _launch(self) -> None:
        # A downloaded model never needs the network, and must not wait on it.
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        self._audio = queue.Queue(_BACKLOG_CHUNKS)
        self._ready = threading.Event()
        self._overrun = False
        proc = subprocess.Popen(list(self._command(self.language)), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._proc = proc
        self._launched = time.monotonic()
        offset = self._clock()
        threading.Thread(target=self._write, args=(proc, self._audio), daemon=True, name="StreamAsrWrite").start()
        self._reader = threading.Thread(target=self._read, args=(proc, self._ready, offset), daemon=True,
                                        name="StreamAsrRead")
        self._reader.start()

    @staticmethod
    def _write(proc: "subprocess.Popen[bytes]", audio: "queue.Queue[Optional[bytes]]") -> None:
        assert proc.stdin is not None
        try:
            while True:
                data = audio.get()
                if data is None:
                    break
                proc.stdin.write(data)
                proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass

    def _read(self, proc: "subprocess.Popen[bytes]", ready: threading.Event, offset: float) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if message.get("ready"):
                ready.set()
            words = parse_words(message, offset)
            if words:
                self._on_words(words)
        proc.stdout.close()

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ready(self) -> bool:
        """Running with its model loaded."""
        return self._ready.is_set() and self.alive()

    def feed(self, audio: bytes) -> None:
        try:
            self._audio.put_nowait(audio)
        except queue.Full:
            self._overrun = True

    def ensure_running(self, language: Optional[str] = None) -> bool:
        """Called every pass. Restarts a dead, overrun or wrong-language process; False once
        it has failed too often, which is the caller's cue to say so and wait."""
        wanted = language or self.language
        changed = wanted != self.language
        if self.alive() and not self._overrun and not changed:
            return True
        if not changed:
            if time.monotonic() - self._launched >= _FORGIVE_SECONDS:
                self.restarts = 0
            if self.restarts >= self._max_restarts:
                self.stop(grace=0)
                return False
            self.restarts += 1
            self._log(f"[ENGINE] {'cannot keep up' if self.alive() else 'stopped unexpectedly'}; "
                      f"restart {self.restarts} of {self._max_restarts}")
        self.stop(grace=0)
        self.language = wanted
        self._launch()
        return True

    def stop(self, grace: float = 5.0) -> None:
        """End the process. ``grace`` lets it finish the last words it was given."""
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            self._audio.put_nowait(None)
        except queue.Full:
            grace = 0
        try:
            if grace > 0:
                proc.wait(grace)
        except subprocess.TimeoutExpired:
            pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if grace > 0 and self._reader is not None:
            self._reader.join(2)  # the last words may still be on their way in
