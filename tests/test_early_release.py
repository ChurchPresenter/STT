import pytest

from stt.early_release import is_complete_sentence, live_line_is_stale, repeats_needed
from stt.text_utils import remove_overlapping_prefix


@pytest.mark.parametrize("text", ["It is done.", "Is it done?", "Done!", "Done.  "])
def test_complete_sentences(text):
    assert is_complete_sentence(text)


@pytest.mark.parametrize("text", ["", "and then", "and then,", "and then...", "and then..", "and then…"])
def test_unfinished_text(text):
    assert not is_complete_sentence(text)


def test_complete_sentence_is_released_early():
    assert repeats_needed("It is done.", 7, 2) == 2


def test_unfinished_text_waits_the_full_threshold():
    assert repeats_needed("It is", 7, 2) == 7


@pytest.mark.parametrize("passes", [0, -1])
def test_off_keeps_the_full_threshold(passes):
    assert repeats_needed("It is done.", 7, passes) == 7


def test_never_waits_longer_than_the_threshold():
    assert repeats_needed("It is done.", 3, 5) == 3


def test_live_line_is_stale_after_a_save_with_nothing_new():
    assert live_line_is_stale("", True)


def test_live_line_with_new_text_is_replaced_not_cleared():
    assert not live_line_is_stale("And now", True)


def test_live_line_is_kept_when_nothing_was_saved():
    assert not live_line_is_stale("", False)


def test_overlap_removal_can_be_quiet(capsys):
    assert remove_overlapping_prefix("one two three four", "one two three", log=False) == "four"
    assert remove_overlapping_prefix("one two three", "one two three", log=False) == ""
    assert capsys.readouterr().out == ""
