"""At Start the chosen microphone is waited for, and nothing else is recorded in its place."""
import types

import pytest
from conftest import extract_definitions

from stt import mic_watch
from stt.audio_capture import name_to_save

DESK = {"name": "plughw:1,0", "card_id": "DESK", "display_name": "Audio - Desk"}
MOVED = {**DESK, "name": "plughw:2,0"}
GPU = {"name": "plughw:0,0", "card_id": "NVidia", "display_name": "HDA NVidia"}


class TestInputsToTry:
    def test_a_named_microphone_is_found_under_its_new_number(self):
        assert mic_watch.inputs_to_try("plughw:1,0", "DESK", [GPU, MOVED]) == ["plughw:2,0"]

    @pytest.mark.parametrize("devices", [[], [GPU], [{**GPU, "name": "plughw:1,0"}]])
    def test_nothing_stands_in_for_a_missing_one(self, devices):
        """The last case is another card that now has the saved number."""
        assert mic_watch.inputs_to_try("plughw:1,0", "DESK", devices) == []

    def test_on_windows_a_similar_name_is_another_microphone(self):
        first, second = "Microphone (USB Audio Device)", "Microphone (USB Audio Device) #2"
        listed = [{"name": first, "card_id": first, "display_name": first}]
        assert mic_watch.inputs_to_try(second, second, listed) == []
        assert mic_watch.inputs_to_try(first, first, listed) == [first]
        assert mic_watch.inputs_to_try(first, first, []) == [first], "no list at all: opening it says why"

    def test_an_input_without_a_name_is_the_only_one_tried(self):
        assert mic_watch.inputs_to_try("plughw:1,0", "", [GPU]) == ["plughw:1,0"]

    @pytest.mark.parametrize("chosen", ["", "default", "list"])
    def test_the_default_is_used_when_nobody_chose(self, chosen):
        assert mic_watch.inputs_to_try(chosen, "", [GPU]) == ["default", "plughw:0,0"]


class TestNameToSave:
    def test_the_name_that_finds_it_again(self):
        assert name_to_save("plughw:1,0", [GPU, DESK]) == "DESK"
        assert name_to_save("1", [{"name": "1", "display_name": "Desk Mic"}]) == "Desk Mic", "a Mac has no card id"

    def test_choosing_the_default_forgets_the_old_one(self):
        assert name_to_save("default", [DESK]) == ""

    def test_an_input_that_is_not_listed_changes_nothing(self):
        assert name_to_save("plughw:7,0", [DESK]) is None


@pytest.fixture
def start(monkeypatch):
    """open_live_audio with a room whose devices change with every look."""
    looks, opened, state, stages = [], [], {}, []
    clock = [0.0]
    parts = extract_definitions("stt/server/live_setup.py", ["open_live_audio", "_try_microphone", "_close_input"])
    worker = types.SimpleNamespace(is_running=True, source=None, end_reason=None)
    failing = {}

    def list_devices(**_):
        return looks.pop(0) if len(looks) > 1 else looks[0]

    def open_input(worker, run, device):
        opened.append(device)
        worker.source = types.SimpleNamespace(device_name=device, stop=lambda: None)
        if failing.get(device):
            raise RuntimeError(failing.pop(device))

    def show(lost, message):
        state.update(lost=lost, message=message)
        state.setdefault("shown", []).append(message)

    def commands(worker, run):
        if state.get("stop_when_waiting"):
            worker.is_running = False

    monkeypatch.setattr("stt.audio_capture.list_audio_devices", list_devices)
    parts.update(
        srv=types.SimpleNamespace(_worker_stage=stages.append, handle_live_commands=commands),
        time=types.SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)),
        show_microphone=show, _open_input=open_input, inputs_to_try=mic_watch.inputs_to_try,
        waiting_message=mic_watch.waiting_message, START_RETRY_SECONDS=mic_watch.START_RETRY_SECONDS)

    def go(rooms, chosen="plughw:1,0", name="DESK", **more):
        looks[:] = rooms
        failing.update(more.get("failing", {}))
        run = types.SimpleNamespace(args=types.SimpleNamespace(default_microphone=chosen),
                                    audio_config={"default_microphone_name": name})
        return types.SimpleNamespace(ok=parts["open_live_audio"](worker, run), opened=opened, state=state,
                                     stages=stages, worker=worker)

    go.state = state
    return go


def test_a_microphone_that_is_there_opens_without_a_word(start):
    got = start([[GPU, DESK]])
    assert got.ok and got.opened == ["plughw:1,0"] and got.state == {}


def test_it_waits_until_the_microphone_appears(start):
    got = start([[GPU], [GPU], [GPU, MOVED]])
    assert got.ok and got.opened == ["plughw:2,0"], "the other input was never touched"
    assert len(got.state["shown"]) == 2 and "DESK is not connected" in got.state["shown"][0]
    assert got.state["lost"] is False and got.state["message"] is None
    assert len(got.stages) == 3, "every look tells the stuck-start check that it is alive"


def test_one_that_cannot_be_opened_is_tried_again_and_says_why(start):
    got = start([[DESK]], failing={"plughw:1,0": "Device or resource busy"})
    assert got.ok and got.opened == ["plughw:1,0"] * 2
    assert "could not be opened (Device or resource busy)" in got.state["shown"][0]


def test_stop_ends_the_waiting(start):
    start.state["stop_when_waiting"] = True
    got = start([[GPU]])
    assert not got.ok and got.opened == [] and got.worker.end_reason is None


def test_a_file_that_cannot_be_opened_ends_the_start(start, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    got = start([[DESK]], chosen=str(clip), name="", failing={str(clip): "no sound in it"})
    assert not got.ok and got.opened == [str(clip)]
    assert "no sound in it" in got.worker.end_reason and got.worker.is_running is False
