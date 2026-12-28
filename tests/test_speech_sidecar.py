import json
import threading

import pytest

from stt import speech_engines, speech_sidecar
from stt.speech_sidecar import AudioFeed, TextToWords, message, stretch_over
from stt.streaming_asr import parse_words


def feed_of(*chunks):
    left = [*chunks, b""]
    return AudioFeed(lambda: left.pop(0))


def test_every_engine_offered_can_be_run():
    assert set(speech_sidecar.RUNNERS) == set(speech_engines.ENGINES)


def test_audio_comes_out_in_exact_pieces_and_ends_short():
    feed = feed_of(b"ab", b"cdefg", b"h")
    assert [feed.take(3), feed.take(3), feed.take(3)] == [b"abcdef", b"gh", b""]


def test_half_a_sample_at_the_end_is_dropped():
    assert feed_of(b"abc").take(5) == b"ab"


def test_audio_put_back_is_heard_again():
    feed = feed_of(b"abcd")
    first = feed.take(2)
    feed.put_back(first[2:])
    assert feed.take(5) == b"cd"


def test_take_waits_for_audio():
    gate, sent = threading.Event(), [b"ab", b""]

    def read():
        gate.wait(5)
        return sent.pop(0)

    feed = AudioFeed(read)
    gate.set()
    assert feed.take(1) == b"ab"


@pytest.mark.parametrize("heard,last,over", [
    (30, 28, False), (30, 27, True), (200, 199, False), (200, 198.3, True),
    (700, 699, True), (700, 699.5, False), (59, None, False), (60, None, True),
])
def test_the_model_starts_afresh_at_pauses_sooner_once_it_has_run_long(heard, last, over):
    assert stretch_over(heard, last) is over


def test_only_whole_words_leave_until_the_end():
    t = TextToWords()
    assert t.add(" one tw", 10.0) == [(" one", pytest.approx(9.7), 10.0)]
    assert [w[0] for w in t.add("o three", 11.0)] == [" two"]
    assert [w[0] for w in t.add("", 12.0, last=True)] == [" three"]


def test_a_full_stop_after_the_word_was_let_go_belongs_to_it():
    t = TextToWords()
    assert [w[0] for w in t.add(" the end", 1.0, last=True)] == [" the", " end"]
    assert [w[0] for w in t.add(". And", 2.0)] == ["."]
    assert [w[0] for w in t.add(" so", 3.0, last=True)] == [" And", " so"]
    assert [w[0] for w in t.add(" on", 4.0, last=True)] == [" on"]


@pytest.mark.parametrize("now,ending,over", [
    (" the end", "", False), (" the end.", ".", False), (" the end. And", ".", True), (" the end And", "", True),
    (" the ending", "ing", False), ("something else", "", True),
])
def test_what_was_added_to_a_word_already_let_go(now, ending, over):
    assert speech_sidecar.late_ending(" the end", now) == (ending, over)


def test_words_keep_their_order():
    words = TextToWords().add("one two three ", 9.0)
    assert [w[1] for w in words] == sorted(w[1] for w in words) and words[-1][2] == 9.0


def test_messages_are_what_the_server_reads():
    line = json.dumps(message([(" one", -0.2, 0.4), (" ", 0, 1), (" two", 0.5, 0.9), (".", 0.9, 0.9)], 10.0, 11.0))
    assert [(w.text, w.start, w.end) for w in parse_words(json.loads(line), 5.0)] == [(" one", 15.0, 15.4), (" two", 15.5, 15.9), (".", 15.9, 15.9)]


def test_memory_can_be_read():
    assert speech_sidecar.ram_mb() >= 0
