"""Putting a chosen speech model on the disk, checking it, and taking it off again.

Everything one model needs lives in one folder under the models directory, its extra
libraries included, so removing the folder removes all of it. The server's own libraries
are used for the rest and are never changed.

Stdlib-only so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import Any, Callable, List, Sequence, Tuple

from stt import owner_exec
from stt.model_files import DirStatus, file_sha256, verify_file
from stt.speech_engines import SpeechEngine

LIBRARIES = "libraries"
_MARKER = "installed.json"
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def engine_dir(models_dir: str, engine: SpeechEngine) -> str:
    return os.path.join(models_dir, "engines", engine.id)


def _tag(engine: SpeechEngine) -> dict:
    """What the libraries were installed for: a new Python or a new pin means again."""
    return {"python": list(sys.version_info[:2]), "packages": list(engine.packages)}


def _libraries_ready(folder: str, engine: SpeechEngine) -> bool:
    try:
        with open(os.path.join(folder, LIBRARIES, _MARKER), encoding="utf-8") as f:
            return bool(json.load(f) == _tag(engine))
    except (OSError, ValueError):
        return False


def status(models_dir: str, engine: SpeechEngine) -> DirStatus:
    """Whether the model can be started. Sizes only: hashing gigabytes is for the installer."""
    folder = engine_dir(models_dir, engine)
    if not os.path.isdir(folder):
        return DirStatus("absent", list(engine.files))
    missing = [name for name, want in engine.files.items() if not verify_file(os.path.join(folder, name), want.size)]
    if not _libraries_ready(folder, engine):
        missing.append(LIBRARIES)
    return DirStatus("incomplete" if missing else "complete", missing)


def code_problem(models_dir: str, engine: SpeechEngine) -> str:
    """Checked before every start: program code that is not the code we pinned is never run."""
    folder = engine_dir(models_dir, engine)
    for name, want in engine.files.items():
        if name.endswith(".py"):
            try:
                same = file_sha256(os.path.join(folder, name)) == want.sha256
            except OSError:
                same = False
            if not same:
                return f"{name} is not the file {engine.label} was tested with. Download the model again."
    return ""


def bytes_present(models_dir: str, engine: SpeechEngine) -> int:
    """How much of the download is already here, counting an interrupted one."""
    folder = engine_dir(models_dir, engine)
    total = engine.library_bytes if _libraries_ready(folder, engine) else 0
    for name, want in engine.files.items():
        for path in (os.path.join(folder, name), os.path.join(folder, name + ".part")):
            try:
                total += min(os.path.getsize(path), want.size or 0)
                break
            except OSError:
                continue
    return total


def library_command(uv: str, engine: SpeechEngine, target: str, python: str = sys.executable) -> List[str]:
    """``--no-deps`` is the point: a dependency pulled in here would be a second PyTorch."""
    return [uv, "pip", "install", "--python", python, "--no-deps", "--target", target, *engine.packages]


def _install_libraries(engine: SpeechEngine, folder: str, uv: str, run: Callable[..., Any]) -> None:
    final = os.path.join(folder, LIBRARIES)
    staged = final + ".installing"
    shutil.rmtree(staged, ignore_errors=True)
    done = run(library_command(uv, engine, staged), owned_by=folder, capture_output=True, text=True,
               timeout=900, check=False, creationflags=_CREATE_NO_WINDOW)
    if done.returncode != 0:
        shutil.rmtree(staged, ignore_errors=True)
        lines = (done.stderr or done.stdout or "").strip().splitlines()
        raise RuntimeError(f"Could not install {engine.label}'s libraries: {lines[-1] if lines else 'unknown error'}")
    with open(os.path.join(staged, _MARKER), "w", encoding="utf-8") as f:
        json.dump(_tag(engine), f)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(staged, final)


def install(models_dir: str, engine: SpeechEngine, *, uv: str, download: Callable[..., str],
            cancelled: Callable[[], bool] = lambda: False, run: Callable[..., Any] = owner_exec.run,
            log: Callable[[str], Any] = print) -> str:
    """Fetch whatever is missing. "ok" or "cancelled"; raises when it cannot be finished.

    ``download`` is stt.downloads.download_url_to_file. Repeating an interrupted install
    carries on from what is there.
    """
    folder = engine_dir(models_dir, engine)
    os.makedirs(folder, exist_ok=True)
    if not _libraries_ready(folder, engine):
        log(f"[ENGINE] Installing the libraries for {engine.label}")
        _install_libraries(engine, folder, uv, run)
    for name, want in engine.files.items():
        if cancelled():
            return "cancelled"
        path = os.path.join(folder, name)
        if verify_file(path, want.size, want.sha256):
            continue
        url = f"https://huggingface.co/{engine.repo}/resolve/{engine.revision}/{name}"
        log(f"[ENGINE] Downloading {name} for {engine.label}")
        if download(url, path, cancel_check=cancelled, expected_size=want.size, expected_sha256=want.sha256) == "cancelled":
            return "cancelled"
    return "ok"


def remove(models_dir: str, engine: SpeechEngine) -> int:
    """Delete the model and its libraries. Returns the bytes given back."""
    folder = engine_dir(models_dir, engine)
    freed = sum(os.path.getsize(os.path.join(root, name))
                for root, _dirs, names in os.walk(folder) for name in names
                if not os.path.islink(os.path.join(root, name)))
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    return freed


def probe_gpu(python: str = sys.executable, run: Callable[..., Any] = subprocess.run) -> Tuple[bool, int]:
    """Whether the server's own PyTorch can use the graphics card, and its memory in MB.

    Asked in a process of its own: only computing something on the card proves that it works,
    and a server that did so would keep hundreds of MB of the card for as long as it runs.
    """
    code = ("import torch\nassert torch.cuda.is_available()\nassert (torch.ones(8, device='cuda') * 2).sum().item() == 16\n"
            "print(torch.cuda.get_device_properties(0).total_memory // 2**20)")
    try:
        done = run([python, "-c", code], capture_output=True, text=True, timeout=120, check=False,
                   creationflags=_CREATE_NO_WINDOW)
        return (True, int(done.stdout.split()[-1])) if done.returncode == 0 else (False, 0)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return False, 0


def sidecar_command(models_dir: str, engine: SpeechEngine, language: str, script: str,
                    python: str = sys.executable, extra: Sequence[str] = ()) -> List[str]:
    folder = engine_dir(models_dir, engine)
    return [python, "-u", "-B", script, "--engine", engine.id, "--model", folder,
            "--libraries", os.path.join(folder, LIBRARIES), "--language", language or "auto",
            "--gpu-memory-mb", str(engine.gpu_memory_mb), *extra]
