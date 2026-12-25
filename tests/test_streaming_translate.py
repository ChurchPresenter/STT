from stt.streaming_translate import StreamingTranslation, agreed_prefix, keeps_prefix


def step(s, live, answer):
    asked = s.due(live)
    assert asked is not None
    s.record(asked, answer)
    return s.line()


def test_agreement_holds_back_the_newest_word():
    assert agreed_prefix("", "", "The Lord is") == ""
    assert agreed_prefix("", "The Lord is", "The Lord is") == "The Lord"
    assert agreed_prefix("The Lord", "The Lord is good", "The Lord was good to") == "The Lord"
    assert agreed_prefix("The Lord", "x", "A Lord is") == "The Lord"


def test_shown_text_only_ever_grows():
    s, seen = StreamingTranslation(), [""]
    for live, answer in (("a b c", "One two three"), ("a b c d e f", "One two four five"),
                         ("a b c d e f g h i", "One two four five six"), ("a b c d e f g h i j k l", "Changed entirely")):
        seen.append(step(s, live, answer))
    assert seen[-1] == "One two four five"
    assert all(keeps_prefix(a, b) for a, b in zip(seen, seen[1:]))


def test_waits_for_enough_new_words():
    s = StreamingTranslation()
    assert s.due("a b") is None
    step(s, "a b c", "One")
    assert s.due("a b c d") is None
    assert s.due("a b c d e f") is not None


def test_failed_attempt_waits_for_more_words_and_keeps_the_screen():
    s = StreamingTranslation()
    step(s, "a b c", "One two three")
    step(s, "a b c d e f", "One two three")
    assert step(s, "a b c d e f g h i", None) == "One two"
    assert s.due("a b c d e f g h i") is None


def test_finished_sentence_stays_on_screen_until_its_translation_lands():
    s = StreamingTranslation()
    step(s, "a b c", "One two three")
    step(s, "a b c d e f", "One two three")
    s.observe("next words")
    assert s.line() == "One two"
    assert s.shown_for("a b c d e f g.") == "One two"
    step(s, "next words here", "Four five six")
    step(s, "next words here and now too", "Four five six")
    assert s.line() == "One two"
    s.finished("a b c d e f g.")
    assert s.line() == "Four five"


def test_sentence_claimed_before_the_live_line_moves_on():
    s = StreamingTranslation()
    step(s, "a b c", "One two three")
    step(s, "a b c d e f", "One two three")
    assert s.shown_for("a b c d e f g.") == "One two"
    assert s.shown_for("something else") == ""


def test_answer_for_a_sentence_that_moved_on_is_dropped():
    s = StreamingTranslation()
    asked = s.due("a b c")
    s.observe("x y z")
    step(s, "x y z", "Other words here")
    s.record(asked, "One two three")
    assert s.line() == ""


def test_reset_clears_everything():
    s = StreamingTranslation()
    step(s, "a b c", "One two three")
    step(s, "a b c d e f", "One two three")
    s.observe("")
    s.reset()
    assert s.line() == "" and s.shown_for("a b c d e f") == ""


def test_denied_sentence_does_not_stay_on_screen():
    now = [0.0]
    s = StreamingTranslation(clock=lambda: now[0])
    step(s, "a b c", "One two three")
    step(s, "a b c d e f", "One two three")
    s.observe("")
    now[0] = 5.0
    assert s.line() == "One two"
    now[0] = 7.0
    assert s.line() == ""
