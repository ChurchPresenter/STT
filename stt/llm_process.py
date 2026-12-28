"""The translation LLM, running in a process of its own.

``LlmProcess`` stands where the loaded model object used to: it answers the same calls, but the
model lives in ``stt/llm_sidecar.py``. A crash in the native library then costs one caption and a
restart, where it used to take the whole server down, captions included.

Stdlib-only so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

SIDECAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_sidecar.py")
#: What a model takes on the card beyond its file: context, buffers and the CUDA runtime.
#: Measured with Gemma 4 12B at a 2,048-token context: 820 MB.
OVERHEAD_MB = 900
#: A process that ran this long before it stopped is started again at once.
SETTLED_SECONDS = 60.0
#: Otherwise this long is left between attempts, so a model that cannot run is not started per caption.
RETRY_SECONDS = 30.0
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LlmStopped(RuntimeError):
    """The process ended, or was not answering and has been ended."""


def free_gpu_mb() -> Optional[int]:
    """Free memory over all NVIDIA cards, or None when there is no way to tell."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=15, creationflags=_CREATE_NO_WINDOW, check=False)
        return sum(int(line) for line in r.stdout.split()) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def memory_problem(model_bytes: int, free_mb: Optional[int], gpu_layers: Any = "auto") -> str:
    """Why the whole model does not fit on the card, or ''. Unknown is not a problem."""
    if free_mb is None or str(gpu_layers).strip().lower() not in ("auto", "", "-1", "none"):
        return ""
    need = model_bytes / 2**20 + OVERHEAD_MB
    if free_mb >= need:
        return ""
    return (f"it needs {need / 1024:.1f} GB of free graphics card memory and {free_mb / 1024:.1f} GB is free. "
            "Choose a smaller model, or set GPU layers to 0 to use the processor")


def retry_delay(ran_seconds: float) -> float:
    """How long to wait before starting a process that stopped after ``ran_seconds``."""
    return 0.0 if ran_seconds >= SETTLED_SECONDS else RETRY_SECONDS


def command(python: str, model_path: str, n_ctx: int, gpu_layers: Any) -> List[str]:
    return [python, SIDECAR, "--model", model_path, "--n-ctx", str(int(n_ctx)), "--gpu-layers", str(gpu_layers)]


class LlmProcess:
    """One model process. Calls may come from several threads; the process answers in turn."""

    def __init__(self, argv: Sequence[str], *, load_timeout: float = 600.0, call_timeout: float = 180.0) -> None:
        self._argv = list(argv)
        self._load_timeout = load_timeout
        self._call_timeout = call_timeout
        self._proc: "Optional[subprocess.Popen[str]]" = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._waiting: Dict[int, "_Reply"] = {}
        self._ready = _Reply()
        self.device: Optional[str] = None
        self.started = 0.0

    def start(self) -> "LlmProcess":
        """Load the model. Raises LlmStopped with the reason when it cannot run."""
        self._proc = subprocess.Popen(self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      encoding="utf-8", creationflags=_CREATE_NO_WINDOW)
        self.started = time.monotonic()
        threading.Thread(target=self._read, args=(self._proc,), daemon=True, name="LlmRead").start()
        answer = self._ready.wait(self._load_timeout)
        if answer is None or "error" in answer:
            self.close()
            raise LlmStopped((answer or {}).get("error") or f"no answer after {self._load_timeout:.0f} s")
        self.device = str(answer.get("device") or "cpu")
        return self

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _read(self, proc: "subprocess.Popen[str]") -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get("id") is None:
                    self._ready.set(message)
                    continue
                with self._lock:
                    reply = self._waiting.pop(int(message["id"]), None)
                if reply is not None:
                    reply.set(message)
        except (OSError, ValueError):
            pass
        proc.wait()
        ended = {"error": f"the model's process stopped (exit code {proc.returncode})", "stopped": True}
        self._ready.set(ended)
        with self._lock:
            waiting, self._waiting = self._waiting, {}
        for reply in waiting.values():
            reply.set(ended)

    def _call(self, op: str, **fields: Any) -> Dict[str, Any]:
        reply = _Reply()
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise LlmStopped("the model's process is not running")
            self._next_id += 1
            number = self._next_id
            self._waiting[number] = reply
            try:
                proc.stdin.write(json.dumps({"id": number, "op": op, **fields}) + "\n")
                proc.stdin.flush()
            except (OSError, ValueError) as e:
                self._waiting.pop(number, None)
                raise LlmStopped("the model's process stopped") from e
        answer = reply.wait(self._call_timeout)
        if answer is None:
            self.close()  # stuck in native code: nothing but ending it gets captions going again
            raise LlmStopped(f"no answer after {self._call_timeout:.0f} s")
        if answer.get("stopped"):
            raise LlmStopped(str(answer["error"]))
        if "error" in answer:
            raise RuntimeError(str(answer["error"]))
        return answer

    def create_chat_completion(self, *, messages: Sequence[Dict[str, str]], temperature: float = 0.0,
                               max_tokens: int = 160) -> Any:
        return self._call("chat", messages=list(messages), temperature=temperature, max_tokens=max_tokens)["result"]

    def create_completion(self, *, prompt: str, temperature: float = 0.0, max_tokens: int = 160,
                          stop: Sequence[str] = ()) -> Any:
        return self._call("complete", prompt=prompt, temperature=temperature, max_tokens=max_tokens,
                          stop=list(stop))["result"]

    def count_tokens(self, text: str) -> int:
        """Answered beside a running generation, so sizing a caption never waits for one."""
        return int(self._call("count", text=text)["result"])

    def close(self) -> None:
        """End the process and give back its memory. Safe to call twice."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class _Reply:
    """One answer, waited for by one thread. Only the first is kept."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._message: Optional[Dict[str, Any]] = None

    def set(self, message: Dict[str, Any]) -> None:
        if not self._event.is_set():
            self._message = message
            self._event.set()

    def wait(self, timeout: float) -> Optional[Dict[str, Any]]:
        return self._message if self._event.wait(timeout) else None
