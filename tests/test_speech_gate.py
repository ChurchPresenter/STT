"""The voice detector must not remember the whole service (stt/speech_gate.py)."""
import ast
from contextlib import contextmanager
from pathlib import Path

import pytest

from stt.speech_gate import without_history

MONOLITH = Path(__file__).resolve().parent.parent / "speech_to_text.py"


def test_every_call_runs_with_history_off_and_restores_it():
    state = {"off": False}
    seen = []

    @contextmanager
    def no_grad():
        state["off"] = True
        try:
            yield
        finally:
            state["off"] = False

    def model(chunk, rate, scale=1):
        seen.append(state["off"])
        if chunk is None:
            raise ValueError("bad audio")
        return chunk * scale + rate

    listen = without_history(model, no_grad)
    assert listen(2, 10, scale=3) == 16
    assert listen(1, 1) == 2
    with pytest.raises(ValueError):
        listen(None, 1)
    assert seen == [True, True, True]
    assert state["off"] is False


def test_the_server_never_uses_the_detector_bare():
    tree = ast.parse(MONOLITH.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    name = lambda n: getattr(n.func, "attr", getattr(n.func, "id", ""))  # noqa: E731
    loads = {id(n) for n in calls if name(n) == "load_silero_vad"}
    wrapped = {id(a) for n in calls if name(n) == "without_history" for a in n.args}
    assert loads, "load_silero_vad is no longer called; update this test"
    assert loads <= wrapped


def test_the_real_detector_keeps_no_history():
    torch = pytest.importorskip("torch")
    silero = pytest.importorskip("silero_vad")
    model = silero.load_silero_vad()
    listen = without_history(model, torch.no_grad)
    quiet = torch.zeros(512)
    for _ in range(3):
        assert listen(quiet, 16000).grad_fn is None
