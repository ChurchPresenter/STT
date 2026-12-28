"""A microphone unplugged during a session, and plugged back in."""
import threading
import time

import pytest

from stt import mic_watch as mw

MIC = {"name": "plughw:1,0", "display_name": "Audio - Desk", "card_id": "DESK"}
OTHER = {"name": "plughw:0,0", "display_name": "HDA NVidia", "card_id": "NVidia"}


class Source:
    """The parts of FFmpegAudioCapture that MicWatch uses. ``present`` is the cable."""

    SAMPLE_WIDTH, SAMPLE_RATE, chunk_size, open_timeout = 2, 16000, 1600, 1.0

    def __init__(self):
        self.device_name, self.present, self.sends_sound = "plughw:1,0", True, True
        self.playback_finished = threading.Event()
        self.opened, self.last_data_at, self.running, self.thread = [], None, False, None
        self.start()

    def start(self):
        self.opened.append(self.device_name)
        self.running = True
        if not self.present:
            self.running = False
            raise RuntimeError("No such device")
        self._end = threading.Event()
        self.thread = threading.Thread(target=self._end.wait, daemon=True)
        self.thread.start()
        self.last_data_at = 1.0 if self.sends_sound else None

    def stop(self):
        self.running = False
        self._end.set()

    def unplug(self):
        self.present = False
        self._end.set()
        self.thread.join(5)


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def until(answer, watch, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        got = watch.poll()
        if got == answer:
            return got
        assert got == mw.LOST
        time.sleep(0.005)
    raise AssertionError(f"never {answer}")


@pytest.fixture
def desk():
    source, clock, devices = Source(), Clock(), [OTHER, MIC]
    watch = mw.MicWatch(source, MIC, lambda: list(devices), retry_seconds=0.005, clock=clock)
    yield source, clock, devices, watch
    watch.close()
    source.stop()


def test_a_working_microphone_is_left_alone(desk):
    source, _clock, _devices, watch = desk
    assert [watch.poll() for _ in range(3)] == [mw.OK] * 3
    assert source.opened == ["plughw:1,0"] and watch.silence() == b""


def test_it_carries_on_when_the_same_microphone_returns_under_another_number(desk):
    source, _clock, devices, watch = desk
    devices[:] = [OTHER]
    source.unplug()
    assert watch.poll() == mw.LOST
    source.present = True
    devices.append({**MIC, "name": "plughw:2,0"})
    assert until(mw.BACK, watch) == mw.BACK
    assert watch.poll() == mw.OK and source.device_name == "plughw:2,0" and source.running
    source.unplug()   # and a second time in the same session
    assert watch.poll() == mw.LOST
    source.present = True
    until(mw.BACK, watch)


def test_another_device_is_never_opened_in_its_place(desk):
    source, clock, devices, watch = desk
    devices[:] = [OTHER, {**OTHER, "name": "plughw:1,0"}]   # its old number, someone else's card
    source.unplug()
    source.present = True
    assert watch.poll() == mw.LOST
    clock.now += mw.SEARCH_SECONDS
    assert watch.poll() == mw.GAVE_UP
    assert source.opened == ["plughw:1,0"]


def test_a_microphone_that_opens_but_sends_nothing_is_not_back(desk):
    source, clock, _devices, watch = desk
    source.unplug()
    source.present, source.sends_sound = True, False
    assert watch.poll() == mw.LOST
    deadline = time.monotonic() + 10
    while len(source.opened) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(source.opened) >= 3 and watch.poll() == mw.LOST
    clock.now += mw.SEARCH_SECONDS
    assert watch.poll() == mw.GAVE_UP and not source.running


def test_a_device_with_no_known_name_is_tried_at_its_address():
    source = Source()
    watch = mw.MicWatch(source, None, lambda: pytest.fail("no need to list"), retry_seconds=0.005)
    source.unplug()
    assert watch.poll() == mw.LOST
    source.present = True
    until(mw.BACK, watch)
    assert set(source.opened) == {"plughw:1,0"} and watch.name == ""
    source.stop()


def test_the_silence_is_as_long_as_the_time_that_passed(desk):
    source, clock, devices, watch = desk
    devices[:] = [OTHER]
    source.unplug()
    watch.poll()
    assert watch.silence() == b""
    clock.now += 0.25
    assert len(watch.silence()) == 2 * 3200   # two whole pieces of 0.1 s
    clock.now += 0.1
    assert len(watch.silence()) == 3200
    assert watch.silence() == b""


def test_the_end_of_a_played_file_is_not_a_lost_microphone(desk):
    source, _clock, _devices, watch = desk
    source.playback_finished.set()
    source.unplug()
    assert watch.poll() == mw.OK


def test_stop_is_not_a_lost_microphone(desk):
    source, _clock, _devices, watch = desk
    source.stop()
    source.thread.join(5)
    assert watch.poll() == mw.OK


def test_closing_while_it_is_being_opened_leaves_nothing_recording(desk):
    source, _clock, _devices, watch = desk
    opening, go_on, start = threading.Event(), threading.Event(), source.start

    def slow_start():
        opening.set()
        go_on.wait(10)
        start()

    source.unplug()
    source.present, source.start = True, slow_start
    watch.poll()
    assert opening.wait(10)
    threading.Timer(0.05, go_on.set).start()
    watch.close()
    assert not source.running


def test_the_messages_name_the_microphone_and_what_to_do():
    assert "Desk" in mw.lost_message("Desk") and "60 seconds" in mw.lost_message("Desk")
    assert mw.MicWatch(None, MIC, list).name == "Desk"
    assert "press Start" in mw.gave_up_message("") and "the microphone" in mw.gave_up_message("")
