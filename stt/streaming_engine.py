"""Owns the streaming recogniser's process: start it, feed it, restart it, give up on it.

The process is ``stt/streaming_sidecar.py`` run by another interpreter. Nothing here blocks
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
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Optional, Sequence

from stt.coercion import coerce_float, coerce_int
from stt.streaming_asr import StreamWord, parse_words

DEFAULT_MEMORY_MB = 6500
SIDECAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streaming_sidecar.py")
_BACKLOG_CHUNKS = 600


@dataclass(frozen=True)
class StreamingSettings:
    enabled: bool = False
    python: str = ""
    repo: str = ""
    model: str = ""
    chunk_seconds: float = 1.2
    frame_threshold: int = 25
    memory_mb: int = DEFAULT_MEMORY_MB


def read_settings(config: Mapping[str, Any]) -> StreamingSettings:
    raw = (config.get("transcription") or {}).get("streaming") or {}

    def path(key: str) -> str:
        return os.path.expanduser(str(raw.get(key) or "").strip())

    return StreamingSettings(
        enabled=raw.get("enabled") is True,
        python=path("python"), repo=path("repo"), model=path("model"),
        chunk_seconds=coerce_float(raw.get("chunk_seconds"), 1.2, lo=0.4, hi=5.0),
        frame_threshold=coerce_int(raw.get("frame_threshold"), 25, lo=5, hi=100),
        memory_mb=coerce_int(raw.get("memory_mb"), DEFAULT_MEMORY_MB, lo=0, hi=100000),
    )


def strip_launch_paths(update: Any) -> None:
    """Remove from a settings update, in place, what decides which program is launched.

    The settings page is reachable over the network and through the support tunnel; naming
    an executable belongs to whoever can edit the config file on the machine.
    """
    node = update.get("transcription") if isinstance(update, dict) else None
    if not isinstance(node, dict) or "streaming" not in node:
        return
    if not isinstance(node["streaming"], dict):
        del node["streaming"]
        return
    for key in ("python", "repo", "model"):
        node["streaming"].pop(key, None)


def missing_parts(settings: StreamingSettings) -> List[str]:
    """What has to be installed or corrected before streaming can start."""
    problems = []
    if not os.path.isfile(settings.python):
        problems.append(f"python not found: {settings.python or 'unset'}")
    if not os.path.isfile(os.path.join(settings.repo, "simulstreaming_whisper.py")):
        problems.append(f"SimulStreaming not found: {settings.repo or 'unset'}")
    if not os.path.isfile(settings.model):
        problems.append(f"model not found: {settings.model or 'unset'}")
    return problems


def build_command(settings: StreamingSettings, language: str) -> List[str]:
    return [settings.python, "-u", SIDECAR, "--repo", settings.repo, "--model", settings.model,
            "--language", language or "auto", "--chunk-seconds", str(settings.chunk_seconds),
            "--frame-threshold", str(settings.frame_threshold), "--memory-mb", str(settings.memory_mb)]


class StreamingEngine:
    """One recogniser process and the threads around it."""

    def __init__(self, command: Callable[[str], Sequence[str]], on_words: Callable[[List[StreamWord]], None],
                 clock: Callable[[], float], *, language: str = "auto", cache_dir: str = "",
                 max_restarts: int = 3, log: Callable[[str], None] = print) -> None:
        self._command = command
        self._on_words = on_words
        self._clock = clock  # seconds of audio heard this session
        self.language = language
        self._cache_dir = cache_dir
        self._max_restarts = max_restarts
        self._log = log
        self._proc: "Optional[subprocess.Popen[bytes]]" = None
        self._audio: "queue.Queue[Optional[bytes]]" = queue.Queue(_BACKLOG_CHUNKS)
        self._ready = threading.Event()
        self._overrun = False
        self.restarts = 0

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
        env = dict(os.environ)
        if self._cache_dir:
            env["TRITON_CACHE_DIR"] = self._cache_dir
        self._audio = queue.Queue(_BACKLOG_CHUNKS)
        self._ready = threading.Event()
        self._overrun = False
        proc = subprocess.Popen(list(self._command(self.language)), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, env=env)
        self._proc = proc
        offset = self._clock()
        threading.Thread(target=self._write, args=(proc, self._audio), daemon=True, name="StreamAsrWrite").start()
        threading.Thread(target=self._read, args=(proc, self._ready, offset), daemon=True,
                         name="StreamAsrRead").start()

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

    def feed(self, audio: bytes) -> None:
        try:
            self._audio.put_nowait(audio)
        except queue.Full:
            self._overrun = True

    def ensure_running(self, language: Optional[str] = None) -> bool:
        """Called every pass. Restarts a dead, overrun or wrong-language process; False once
        it has failed too often, which is the caller's cue to go back to the ordinary model."""
        wanted = language or self.language
        changed = wanted != self.language
        if self.alive() and not self._overrun and not changed:
            return True
        if not changed:
            if self.restarts >= self._max_restarts:
                self.stop(grace=0)
                return False
            self.restarts += 1
            self._log(f"[STREAM-ASR] {'cannot keep up' if self.alive() else 'stopped unexpectedly'}; "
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
