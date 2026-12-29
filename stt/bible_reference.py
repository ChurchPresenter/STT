"""Is a caption nothing but a Bible reference, and is it the same one in the translation?

A reference shrinks when it is translated: "Первое послание Петра, пятая глава, с первого по
четвёртые стихи" is ten words, and "1 Peter 5:1-4" is one. The rule that a translation far shorter
than its source has dropped something threw such an answer away, and the reference never reached
the screen. Here the figures decide instead: every one that was said, and no other.

Standard library only. Spoken numbers are read in Russian; in any other language the figures have
to be written as digits, and a caption this cannot read is simply judged by its length as before.
"""
import re
from typing import Dict, List, Mapping, Optional, Tuple

#: Words that may be left over besides the reference itself: the book ("Откровение Иоанна
#: Богослова"), or a word or two around it. More than this is a sentence, whose words must be there.
MOST_OTHER_WORDS = 3

_TOKEN = re.compile(r"\d+|[^\W\d_]+")
_PLACE = re.compile(r"^(глав|стих)(а|у|е|ы|и|ой|ом|ам|ах|ами|ов)?$")
_AROUND = re.compile(r"^(послани|евангели|книг|апостол)\w{0,3}$|^(от|к|ко|с|со|по|до|и|в|во|из|на)$")
_ENDING = r"(ый|ий|ой|ая|ое|ого|ому|ым|ом|ую|ые|ых|ыми)$"

_CARDINALS: Dict[str, int] = {}
for _value, _words in enumerate((
        "один одна одно одного одной", "два две двух", "три трех", "четыре четырех", "пять пяти",
        "шесть шести", "семь семи", "восемь восьми", "девять девяти", "десять десяти"), 1):
    _CARDINALS.update(dict.fromkeys(_words.split(), _value))
_ORDINALS: Dict[str, int] = {
    "перв": 1, "втор": 2, "четверт": 4, "пят": 5, "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10,
    "сороков": 40, "пятидесят": 50, "шестидесят": 60, "семидесят": 70, "восьмидесят": 80, "девяност": 90, "сот": 100}
for _value, _stem in enumerate(("одиннадцат", "двенадцат", "тринадцат", "четырнадцат", "пятнадцат",
                                "шестнадцат", "семнадцат", "восемнадцат", "девятнадцат"), 11):
    _ORDINALS[_stem] = _value
    _CARDINALS.update({_stem + "ь": _value, _stem + "и": _value})
_ORDINALS.update({"двадцат": 20, "тридцат": 30})
#: Said before another number, these add up with it: "двадцать третий" is 23, "сто девятнадцатый" 119.
_LEADING: Dict[str, int] = {
    "двадцать": 20, "двадцати": 20, "тридцать": 30, "тридцати": 30, "сорок": 40, "сорока": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100}
_THIRD = re.compile(r"^трет(ий|ья|ье|ьего|ьему|ьей|ьем|ью|ьи|ьих|ьим)$")


def _russian_number(word: str) -> Optional[int]:
    if word in _CARDINALS:
        return _CARDINALS[word]
    if _THIRD.match(word):
        return 3
    ending = re.search(_ENDING, word)
    return _ORDINALS.get(word[:ending.start()]) if ending else None


def _said(source: str) -> Tuple[List[int], int, int]:
    """The figures in the source, how many chapter or verse words, and how many other words."""
    text = re.sub(r"(\d)-?(го|й|я|е|ое|ый|ая|му|м|ю|х)\b", r"\1", source.lower().replace("ё", "е"))
    numbers: List[int] = []
    places = others = open_sum = 0
    for word in _TOKEN.findall(text):
        value = int(word) if word.isdigit() else _russian_number(word)
        if value is not None:
            fits = open_sum and not word.isdigit() and value < (100 if open_sum % 100 == 0 else 10)
            numbers.append(value + (open_sum if fits else 0))
            if open_sum and not fits:
                numbers.insert(-1, open_sum)
            open_sum = 0
            continue
        if word in _LEADING:
            joins = open_sum and open_sum % 100 == 0 and _LEADING[word] < 100
            if open_sum and not joins:
                numbers.append(open_sum)
            open_sum = _LEADING[word] + (open_sum if joins else 0)
            continue
        if open_sum:
            numbers.append(open_sum)
            open_sum = 0
        if _PLACE.match(word):
            places += 1
        elif not _AROUND.match(word):
            others += 1
    return numbers + ([open_sum] if open_sum else []), places, others


#: Chapter, verse and psalm in the languages services are held in, and "3:16".
_REFERENCE = re.compile(
    r"\b(глав|стих|псал|розділ|вірш|chapter|verse|psalm|kapitel|vers\b|verset|versícul|versicul|capítul|capitol|"
    r"chapitre|psaum|salm|rozdzia|werset|wiersz)|\d\s?:\s?\d", re.IGNORECASE)


def names_a_reference(source: str) -> bool:
    """Whether the sentence gives a chapter, a verse or a psalm, whatever else it says."""
    return bool(_REFERENCE.search(source))


def spoken_numbers(source: str) -> List[int]:
    """Every figure in the source, whether it was written as digits or said as a word."""
    return _said(source)[0]


def same_reference(source: str, text: str, spelled: Mapping[str, int]) -> bool:
    """Whether ``source`` is only a reference and ``text`` gives exactly the same one.

    ``spelled`` is the target language's number words, for "First Peter, chapter five".
    """
    said, places, others = _said(source)
    if not places or len(said) < 2 or not 1 <= others <= MOST_OTHER_WORDS:
        return False
    low = text.lower()
    if spelled:
        words = "|".join(re.escape(w) for w in sorted(spelled, key=len, reverse=True))
        low = re.sub(rf"(?<!\w)({words})(?!\w)", lambda m: f" {spelled[m.group(1)]} ", low)
    tokens = _TOKEN.findall(low)
    given = [int(t) for t in tokens if t.isdigit()]
    return sorted(given) == sorted(said) and len(given) < len(tokens)  # and a book is named
