from stt.streaming_asr import SentenceAssembler, StreamingLiveTranscriber, StreamWord, join_words, parse_words


def words(*texts, start=0.0):
    return [StreamWord(t, start + i, start + i + 0.5) for i, t in enumerate(texts)]


def texts(done):
    return [join_words(d) for d in done]


def test_sentence_closes_at_its_full_stop():
    a = SentenceAssembler()
    assert texts(a.add(words(" Good", " day", ".", " Next"))) == ["Good day."]
    assert join_words(a.current) == "Next"
    assert texts(a.add(words(" one", "?"))) == ["Next one?"]
    assert a.current == []


def test_number_before_the_stop_waits_for_the_next_piece():
    a = SentenceAssembler()
    assert a.add(words(" Psalm", " 3", ".")) == []
    assert a.add(words("5", " is")) == []
    assert join_words(a.current) == "Psalm 3.5 is"
    a = SentenceAssembler()
    a.add(words(" Psalm", " 3", "."))
    assert texts(a.add(words(" Then"))) == ["Psalm 3."]


def test_stray_punctuation_does_not_start_a_sentence():
    a = SentenceAssembler()
    a.add(words(" Well", "."))
    assert a.add(words(".", ".", " so")) == []
    assert join_words(a.current) == "so"


def test_decimals_and_ellipses_do_not_end_a_sentence():
    a = SentenceAssembler()
    assert a.add(words(" It", " is", " 3", ".", "5", " now", ".", ".", ".", " and", " on")) == []
    assert join_words(a.current) == "It is 3.5 now... and on"


def test_run_on_breaks_at_a_clause_and_loses_nothing():
    a = SentenceAssembler(max_words=6)
    done = a.add(words(" one", " two", " three", " four", ",", " five", " six", " seven"))
    assert texts(done) == ["one two three four,"]
    assert join_words(a.current) == "five six seven"


def test_run_on_without_a_clause_breaks_between_words():
    a = SentenceAssembler(max_words=5)
    done = a.add(words(" a", " b", " c", " d", " e", " long", "er"))
    assert texts(done) == ["a b c d e"]
    assert join_words(a.current) == "longer"


def test_parse_words_offsets_and_drops_malformed():
    got = parse_words({"words": [{"text": " a", "start": 1, "end": 2}, {"text": "b"}, {"text": "", "start": 0, "end": 1},
                                 {"text": " c", "start": 5, "end": 4}]}, offset=10)
    assert got == [StreamWord(" a", 11, 12), StreamWord(" c", 15, 15)]
    assert parse_words({"is_final": True}) == []


def test_transcriber_reports_finished_and_unfinished_text():
    t = StreamingLiveTranscriber()
    t.add_frames(b"\0\0" * 32000)
    assert t.audio_end_time() == 2.0
    t.feed(words(" Good", " day", ".", " And", start=0.0))
    assert t.has_pending()
    r = t.update_segments()
    assert [s["text"] for s in r["completed_segments"]] == ["Good day."]
    assert (r["completed_segments"][0]["start"], r["completed_segments"][0]["end"]) == (0.0, 2.5)
    assert r["current_text"] == "And" and t.timestamp_offset == 3.0
    assert not t.has_pending()


def test_force_finalize_closes_the_last_sentence_once():
    t = StreamingLiveTranscriber()
    t.feed(words(" So", " then", start=4.0))
    t.update_segments()
    assert t.force_finalize()["text"] == "So then"
    assert t.force_finalize() is None
    assert t.update_segments()["current_text"] == ""


def test_reset_starts_the_clock_again():
    t = StreamingLiveTranscriber()
    t.add_frames(b"\0\0" * 16000)
    t.feed(words(" x"))
    t.update_segments()
    t.reset()
    assert t.audio_end_time() == 0 and t.timestamp_offset == 0
    assert t.force_finalize() is None
