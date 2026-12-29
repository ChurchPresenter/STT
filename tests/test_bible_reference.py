"""A Bible reference is written much shorter than it is said, and must not be lost for that."""
import pytest

from stt.bible_reference import _said, same_reference
from stt.llm_translate import REJECT_NUMBERS, REJECT_TOO_SHORT, _number_words, check_translation

SAID = "Второе послание Петра, третья глава, с пятого по девятые стихи."


@pytest.mark.parametrize("answer", [
    "2 Peter 3:5-9", "2 Peter 3:5-9.", "2 Peter, chapter 3, verses 5 through 9.", "Second Peter 3:5-9",
    "Second Peter chapter three, verses five to nine",
])
def test_the_reference_is_accepted_however_short(answer):
    assert check_translation(answer, SAID, "en") == (answer, None)


@pytest.mark.parametrize("answer", ["2 Peter 3:5", "2 Peter 3:5-8", "1 Peter 3:5-9", "Peter 3:5-9", "3:5-9 2", "2 Peter"])
def test_a_wrong_or_missing_figure_is_still_rejected(answer):
    assert check_translation(answer, SAID, "en")[0] is None


def test_a_figure_written_as_digits_is_still_checked_first():
    assert check_translation("2 Peter 3:5", "Второе послание Петра, глава третья, с пятого по 9-й стихи.", "en")[1] == REJECT_NUMBERS


def test_a_sentence_around_the_reference_must_be_translated():
    said = "Брат сегодня напомнил нам эти важные слова, Второе послание Петра, третья глава, пятый стих."
    assert check_translation("2 Peter 3:5", said, "en") == (None, REJECT_TOO_SHORT)


def test_a_short_answer_to_anything_else_is_still_rejected():
    said = "Мы были там два раза, и каждый раз нас встречали три человека."
    assert check_translation("2, 3 people", said, "en") == (None, REJECT_TOO_SHORT)


@pytest.mark.parametrize("words, numbers", [
    ("двадцать третий стих", [23]), ("сто девятнадцатый псалом", [119]), ("сто двадцать первый", [121]),
    ("восемнадцатый, двадцатый стихи", [18, 20]), ("с третьего по четвёртый", [3, 4]),
    ("глава 12, 23-й стих", [12, 23]), ("пятьдесят, глава", [50]), ("двадцать, тридцать", [20, 30]),
    ("двадцать двенадцатый", [20, 12]), ("сороковая глава", [40]), ("пятно и шесток", []),
])
def test_spoken_numbers(words, numbers):
    assert _said(words)[0] == numbers


def test_figures_said_as_words_are_not_invented_but_others_are():
    said = "Откроем Второе послание Петра, третья глава, с пятого по девятые стихи, и прочитаем его вместе."
    good = "Let us open 2 Peter 3:5-9 and read it together."
    assert check_translation(good, said, "en") == (good, None)
    assert check_translation("Let us open 2 Peter 3:5, 6, 7, 8, 10, 11 and read it.", said, "en") == (None, REJECT_NUMBERS)


def test_a_target_language_without_number_words_compares_digits():
    assert _number_words("de") == {} and same_reference(SAID, "2. Petrus 3,5-9", _number_words("de"))
