import json
import os
import subprocess
import sys

import pytest

from stt import engine_install, speech_engines
from stt.model_files import FileExpectation
from stt.speech_engines import ENGINES, GIGAAM, NEMOTRON, RESERVE_BYTES, SpeechEngine


@pytest.fixture
def small():
    import hashlib

    def want(data):
        return FileExpectation(len(data), hashlib.sha256(data).hexdigest())

    return SpeechEngine(id="small", label="Small", note="", repo="who/what", revision="abc", languages=("en",),
                        files={"model.bin": want(b"weights"), "code.py": want(b"x = 1")}, packages=("one==1",),
                        library_bytes=10, gpu_memory_mb=1, min_python=(3, 10))


CONTENT = {"model.bin": b"weights", "code.py": b"x = 1"}


def fetch(url, path, **_kw):
    with open(path, "wb") as f:
        f.write(CONTENT[url.rsplit("/", 1)[1]])
    return "ok"


def pip(returncode=0):
    def run(cmd, **_kw):
        os.makedirs(cmd[cmd.index("--target") + 1])
        return subprocess.CompletedProcess(cmd, returncode, "", "no such version")
    return run


def test_every_engine_is_pinned():
    for e in ENGINES.values():
        assert len(e.revision) == 40
        assert all(f.size and f.sha256 and len(f.sha256) == 64 for f in e.files.values())
        assert all("==" in p for p in e.packages)
        assert not any(p.startswith("torch") for p in e.packages)


def test_whisper_is_what_an_unknown_or_missing_choice_means():
    for config in ({}, {"model": None}, {"model": {}}, {"model": {"engine": "whisper"}}, {"model": {"engine": "../x"}}):
        assert speech_engines.selected(config) is None
    assert speech_engines.selected({"model": {"engine": "gigaam-v4"}}) is GIGAAM


def test_languages():
    for ok in ("ru", "en-US", "auto", ""):
        assert speech_engines.language_problem(GIGAAM, ok) == ""
    assert "uk" in speech_engines.language_problem(GIGAAM, "uk")
    assert speech_engines.language_problem(NEMOTRON, "uk") == ""


def test_machine():
    assert speech_engines.machine_problem(GIGAAM, python=(3, 11), cuda=True) == ""
    assert "NVIDIA" in speech_engines.machine_problem(GIGAAM, python=(3, 11), cuda=False)
    assert "3.10" in speech_engines.machine_problem(GIGAAM, python=(3, 9), cuda=True)


def test_space_keeps_room_for_recordings_and_counts_what_is_already_there():
    need = GIGAAM.download_bytes
    assert speech_engines.space_problem(GIGAAM, free_bytes=need + RESERVE_BYTES) == ""
    assert "Not enough" in speech_engines.space_problem(GIGAAM, free_bytes=need + RESERVE_BYTES - 1)
    assert speech_engines.space_problem(GIGAAM, free_bytes=RESERVE_BYTES, have_bytes=need) == ""


def test_install_then_remove(tmp_path, small):
    models = str(tmp_path)
    assert engine_install.status(models, small).state == "absent"
    assert engine_install.install(models, small, uv="uv", download=fetch, run=pip(), log=lambda s: None) == "ok"
    assert engine_install.status(models, small).complete
    assert engine_install.code_problem(models, small) == ""
    assert engine_install.bytes_present(models, small) == small.download_bytes
    assert engine_install.remove(models, small) > 0
    assert engine_install.status(models, small).state == "absent"
    assert engine_install.remove(models, small) == 0


def test_a_repeated_install_fetches_only_what_is_wrong(tmp_path, small):
    models, asked = str(tmp_path), []
    engine_install.install(models, small, uv="uv", download=fetch, run=pip(), log=lambda s: None)
    with open(os.path.join(engine_install.engine_dir(models, small), "model.bin"), "wb") as f:
        f.write(b"short")
    assert engine_install.status(models, small).missing == ["model.bin"]

    def counting(url, path, **kw):
        asked.append(url)
        return fetch(url, path, **kw)

    engine_install.install(models, small, uv="uv", download=counting, run=None, log=lambda s: None)
    assert asked == ["https://huggingface.co/who/what/resolve/abc/model.bin"]


def test_failed_libraries_leave_nothing_that_looks_installed(tmp_path, small):
    models = str(tmp_path)
    with pytest.raises(RuntimeError, match="no such version"):
        engine_install.install(models, small, uv="uv", download=fetch, run=pip(1), log=lambda s: None)
    assert os.listdir(engine_install.engine_dir(models, small)) == []


def test_cancelled(tmp_path, small):
    args = {"uv": "uv", "run": pip(), "log": lambda s: None}
    assert engine_install.install(str(tmp_path), small, download=fetch, cancelled=lambda: True, **args) == "cancelled"
    assert engine_install.install(str(tmp_path), small, download=lambda *a, **k: "cancelled", **args) == "cancelled"


def test_an_interrupted_download_counts_toward_the_space_needed(tmp_path, small):
    folder = engine_install.engine_dir(str(tmp_path), small)
    os.makedirs(folder)
    with open(os.path.join(folder, "model.bin.part"), "wb") as f:
        f.write(b"wei")
    assert engine_install.bytes_present(str(tmp_path), small) == 3


def test_changed_code_is_refused_and_a_new_python_reinstalls(tmp_path, small):
    models = str(tmp_path)
    engine_install.install(models, small, uv="uv", download=fetch, run=pip(), log=lambda s: None)
    folder = engine_install.engine_dir(models, small)
    with open(os.path.join(folder, "code.py"), "wb") as f:
        f.write(b"x = 2")
    assert "code.py" in engine_install.code_problem(models, small)
    os.unlink(os.path.join(folder, "code.py"))
    assert "code.py" in engine_install.code_problem(models, small)
    with open(os.path.join(folder, "libraries", "installed.json"), "w") as f:
        json.dump({"python": [3, 1], "packages": list(small.packages)}, f)
    assert "libraries" in engine_install.status(models, small).missing


def test_commands(small):
    cmd = engine_install.library_command("uv", small, "/t")
    assert "--no-deps" in cmd and cmd[-1] == "one==1" and sys.executable in cmd
    cmd = engine_install.sidecar_command("/m", small, "", "s.py")
    assert cmd[cmd.index("--language") + 1] == "auto"
    assert cmd[cmd.index("--libraries") + 1].endswith(os.path.join("small", "libraries"))


def test_translation_that_only_whisper_can_do():
    def config(enabled, method):
        return {"live_translation": {"enabled": enabled, "translation_method": method}}

    assert "cannot translate" in speech_engines.translation_problem(GIGAAM, config(True, "whisper_translate"))
    for fine in (config(False, "whisper_translate"), config(True, "nllb"), {}):
        assert speech_engines.translation_problem(GIGAAM, fine) == ""


def test_a_session_records_the_model_that_ran():
    from stt.session_meta import asr_row_label

    model = {"type": "whisper", "backend": "faster-whisper", "whisper": {"model": "large-v3"}}
    assert asr_row_label({"model": {**model, "engine": "gigaam-v4"}}) == "streaming/gigaam-v4"
    assert asr_row_label({"model": {**model, "engine": "whisper"}}) == "faster-whisper/large-v3"


def test_a_card_with_too_little_memory():
    assert "memory" in speech_engines.machine_problem(GIGAAM, python=(3, 11), cuda=True, gpu_memory_mb=1000)
    assert speech_engines.machine_problem(GIGAAM, python=(3, 11), cuda=True, gpu_memory_mb=10240) == ""


def test_the_graphics_card_is_judged_by_using_it():
    def answers(code, out):
        return lambda cmd, **_kw: subprocess.CompletedProcess(cmd, code, out, "")

    def cannot(cmd, **_kw):
        raise OSError("no python")

    assert engine_install.probe_gpu(run=answers(0, "a warning\n10239\n")) == (True, 10239)
    assert engine_install.probe_gpu(run=answers(1, "")) == (False, 0)
    assert engine_install.probe_gpu(run=answers(0, "nonsense")) == (False, 0)
    assert engine_install.probe_gpu(run=cannot) == (False, 0)
