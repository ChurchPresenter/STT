"""The translation LLM in its own process: answers, crashes, and what fits on the card."""
import io
import json
import sys
import threading
import time

import pytest

from stt import llm_process, llm_sidecar
from stt.llm_process import LlmProcess, LlmStopped

FAKE = r"""
import json, os, sys, time
mode = sys.argv[1]
if mode == "fails": print(json.dumps({"error": "RuntimeError: no room"}), flush=True); sys.exit(1)
if mode == "dies": os._exit(7)
print("library chatter", flush=True)
print(json.dumps({"device": "cuda"}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r["op"] == "count": out = len(r["text"].split())
    elif r["op"] == "complete": out = {"choices": [{"text": r["prompt"][::-1]}]}
    else:
        said = r["messages"][-1]["content"]
        if said == "crash": os._exit(9)
        if said == "hang": time.sleep(60)
        if said == "bad": print(json.dumps({"id": r["id"], "error": "ValueError: too long"}), flush=True); continue
        out = {"choices": [{"message": {"content": said.upper()}}]}
    print(json.dumps({"id": r["id"], "result": out}), flush=True)
"""


@pytest.fixture
def start(tmp_path):
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    running = []

    def launch(mode="works", **options):
        running.append(LlmProcess([sys.executable, str(script), mode], **options))
        return running[-1].start()

    yield launch
    for llm in running:
        llm.close()


def say(llm, text):
    return llm.create_chat_completion(messages=[{"role": "user", "content": text}])["choices"][0]["message"]["content"]


def test_it_answers_like_the_model_did(start):
    llm = start()
    assert llm.device == "cuda" and llm.alive()
    assert say(llm, "мир вам") == "МИР ВАМ"
    assert llm.create_completion(prompt="abc", stop=["x"])["choices"][0]["text"] == "cba"
    assert llm.count_tokens("one two three") == 3


def test_answers_reach_the_thread_that_asked(start):
    llm, got = start(), {}
    threads = [threading.Thread(target=lambda n=n: got.__setitem__(n, say(llm, f"caption {n}"))) for n in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert got == {n: f"CAPTION {n}" for n in range(12)}


def test_a_crash_ends_the_call_and_not_the_server(start):
    llm = start()
    with pytest.raises(LlmStopped, match="exit code 9"):
        say(llm, "crash")
    assert not llm.alive()
    with pytest.raises(LlmStopped):
        say(llm, "after")


def test_a_refused_request_leaves_it_running(start):
    llm = start()
    with pytest.raises(RuntimeError, match="too long"):
        say(llm, "bad")
    assert say(llm, "next") == "NEXT"


def test_one_that_stops_answering_is_ended(start):
    llm = start(call_timeout=0.5)
    with pytest.raises(LlmStopped, match="no answer"):
        say(llm, "hang")
    assert not llm.alive()


@pytest.mark.parametrize("mode,why", [("fails", "no room"), ("dies", "exit code 7")])
def test_a_model_that_cannot_load_says_why(start, mode, why):
    with pytest.raises(LlmStopped, match=why):
        start(mode)


def test_closing_gives_the_memory_back_and_can_be_repeated(start):
    llm = start()
    llm.close()
    llm.close()
    assert not llm.alive()


def test_whether_it_fits_on_the_card():
    gemma = 7_121_861_440
    assert llm_process.memory_problem(gemma, 9000) == ""
    assert "7.5 GB" in llm_process.memory_problem(gemma, 3000) and "2.9 GB is free" in llm_process.memory_problem(gemma, 3000)
    assert llm_process.memory_problem(gemma, None) == ""       # no NVIDIA card to ask
    assert llm_process.memory_problem(gemma, 3000, 0) == ""    # on the processor
    assert llm_process.memory_problem(gemma, 3000, "20") == ""  # the user split it by hand


def test_free_memory_is_unknown_without_the_nvidia_tool(monkeypatch):
    monkeypatch.setattr(llm_process.shutil, "which", lambda name: None)
    assert llm_process.free_gpu_mb() is None


def test_a_model_that_keeps_stopping_is_not_started_for_every_caption():
    assert llm_process.retry_delay(3600) == 0
    assert llm_process.retry_delay(2) == llm_process.RETRY_SECONDS


class Model:
    def __init__(self):
        self.busy, self.release = threading.Event(), threading.Event()

    def tokenize(self, data):
        return data.split()

    def create_chat_completion(self, messages, temperature, max_tokens):
        self.busy.set()
        assert self.release.wait(10)
        return {"said": messages[0]["content"], "max": max_tokens}

    def create_completion(self, prompt, stop, temperature, max_tokens):
        return {"prompt": prompt, "stop": stop}


def test_counting_does_not_wait_for_a_generation():
    model, sent = Model(), []

    class Lines:
        def __iter__(self):
            yield json.dumps({"id": 1, "op": "chat", "messages": [{"content": "a"}], "max_tokens": 5})
            assert model.busy.wait(10)
            yield json.dumps({"id": 2, "op": "count", "text": "x y"})
            model.release.set()
            deadline = time.monotonic() + 10
            while len(sent) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)

    llm_sidecar.serve(model, Lines(), sent.append)
    assert sent == [{"id": 2, "result": 2}, {"id": 1, "result": {"said": "a", "max": 5}}]


def test_a_request_it_cannot_do_is_answered_with_the_reason():
    sent = []
    llm_sidecar.serve(Model(), io.StringIO('{"id": 4, "op": "sing", "max_tokens": 1}\n'), sent.append)
    assert sent == [{"id": 4, "error": "ValueError: unknown request 'sing'"}]


def test_where_the_layers_go():
    assert [llm_sidecar.gpu_layers("auto", True), llm_sidecar.gpu_layers("auto", False),
            llm_sidecar.gpu_layers("12", True), llm_sidecar.gpu_layers("0", True)] == [-1, 0, 12, 0]


def test_an_older_library_is_not_given_options_it_does_not_know():
    def older(self, model_path, flash_attn=False):
        pass
    assert llm_sidecar.supported({"flash_attn": True, "swa_full": False}, older) == {"flash_attn": True}


def test_the_command_names_this_model():
    argv = llm_process.command("python", "/m/x.gguf", 2048, "auto")
    assert argv[0] == "python" and argv[1].endswith("llm_sidecar.py")
    assert argv[2:] == ["--model", "/m/x.gguf", "--n-ctx", "2048", "--gpu-layers", "auto"]
