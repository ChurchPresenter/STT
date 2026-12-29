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


def spoken(text, start=0.0, pace=0.4, pauses=()):
    """Words at a speaking pace; ``pauses`` maps a word's number to the silence before it."""
    out, now = [], start
    for i, t in enumerate(text.split()):
        now += dict(pauses).get(i, 0)
        out.append(StreamWord(" " + t, now, now + pace))
        now += pace
    return out


LONG = "we came here today from very many different towns and small villages all across the wide green land, and we sing"


def test_the_end_of_a_word_already_closed_is_dropped():
    a = SentenceAssembler()
    a.add(words(" Go", " home"))
    a.flush()
    assert a.add(words(".", " Then")) == [] and join_words(a.current) == "Then"


def test_a_long_sentence_is_closed_at_its_comma():
    a = SentenceAssembler()
    assert texts(a.add(spoken(LONG))) == ["we came here today from very many different towns and small villages all across the wide green land,"]
    assert join_words(a.current) == "and we sing"


def test_a_long_sentence_is_closed_at_a_pause():
    a = SentenceAssembler()
    assert texts(a.add(spoken(LONG.replace(",", ""), pauses={19: 1.1}))) == [
        "we came here today from very many different towns and small villages all across the wide green land and"]


def test_slow_speech_counts_by_time():
    a = SentenceAssembler()
    assert texts(a.add(spoken("and so we came up to the hill, then rested", pace=1.5))) == ["and so we came up to the hill,"]


def test_a_dash_stays_with_the_words_before_it():
    a = SentenceAssembler()
    done = texts(a.add(spoken(LONG.replace("land, and", "land, \u2014 and"))))
    assert done[0].endswith("land, \u2014") and join_words(a.current) == "and we sing"


def test_a_short_sentence_keeps_its_commas_and_pauses():
    a = SentenceAssembler()
    assert a.add(spoken("yes, brothers, and sisters, come", pauses={3: 5.0})) == []


def test_a_caption_closed_early_is_marked():
    t = StreamingLiveTranscriber()
    t.feed(spoken(LONG))
    assert [s["closed"] for s in t.update_segments()["completed_segments"]] == [True]
    assert "closed" not in t.force_finalize()


def test_it_says_where_the_last_word_of_the_live_and_the_finished_text_ended():
    t = StreamingLiveTranscriber()
    t.feed(words(" Good", " day", ".", " Next"))
    t.update_segments()
    assert (t.last_spoken_end, t.live_spoken_end) == (2.5, 3.5)
    t.feed(words(" one", ".", start=4.0))
    t.update_segments()
    assert (t.last_spoken_end, t.live_spoken_end) == (5.5, None)


def test_words_left_open_do_not_wait_for_a_song_to_end():
    """Music after the words is sound too, so the pause that closes a sentence never comes."""
    t = StreamingLiveTranscriber()
    t.add_frames(b"\0\0" * 16000 * 10)
    t.feed([StreamWord(" and", 8.0, 8.3), StreamWord(" now", 8.4, 8.8)])
    assert t.update_segments()["completed_segments"] == []
    t.add_frames(b"\0\0" * 16000 * 4)
    got = t.update_segments()
    assert [s["text"] for s in got["completed_segments"]] == ["and now"] and got["current_text"] == ""
    assert t.last_spoken_end == 8.8


def test_a_word_said_much_later_starts_a_new_caption():
    t = StreamingLiveTranscriber()
    t.add_frames(b"\0\0" * 16000 * 9)
    t.feed([StreamWord(" and", 8.0, 8.3)])
    t.update_segments()
    t.feed([StreamWord(" later", 60.0, 60.4)])
    got = t.update_segments()
    assert [s["text"] for s in got["completed_segments"]] == ["and"] and got["current_text"] == "later"
