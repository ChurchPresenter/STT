"""Pure text helpers from the live transcription pipeline (stt/text_utils.py)."""

from stt.text_utils import (
    DEFAULT_WHISPER_HALLUCINATIONS,
    apply_profanity_filter,
    classify_partial_row,
    count_sentence_units,
    distribute_whisper_translation,
    extract_context_translation,
    filter_hallucinated_text,
    get_hallucination_phrases,
    is_fuzzy_duplicate,
    is_whisper_hallucination,
    normalize_for_hallucination_check,
    strip_hallucinations,
    remove_overlapping_prefix,
    scope_whisper_translation,
    split_into_sentences,
)


class TestSplitIntoSentences:
    def test_complete_and_remainder(self):
        sentences, remainder = split_into_sentences("Hello world. How are you? I am")
        assert sentences == ["Hello world.", "How are you?"]
        assert remainder == "I am"

    def test_empty(self):
        assert split_into_sentences("") == ([], "")

    def test_only_remainder(self):
        sentences, remainder = split_into_sentences("no punctuation here")
        assert sentences == []
        assert remainder == "no punctuation here"

    def test_multi_punctuation(self):
        sentences, remainder = split_into_sentences("Really?! Yes... ok")
        assert sentences == ["Really?!", "Yes..."]
        assert remainder == "ok"


class TestCountSentenceUnits:
    def test_complete_sentences(self):
        assert count_sentence_units("One. Two!") == 2

    def test_trailing_fragment_counts_as_one(self):
        assert count_sentence_units("One. Two! and a bit") == 3

    def test_empty(self):
        assert count_sentence_units("") == 0

    def test_fragment_only(self):
        assert count_sentence_units("just a fragment") == 1


class TestFuzzyDuplicate:
    def test_exact_duplicate(self):
        assert is_fuzzy_duplicate("Hello world.", ["Hello world."])

    def test_near_duplicate(self):
        assert is_fuzzy_duplicate("Hello world!", ["Hello world."])

    def test_different_sentence(self):
        assert not is_fuzzy_duplicate(
            "The weather is nice today.", ["Hello world."]
        )

    def test_empty_history(self):
        assert not is_fuzzy_duplicate("Hello world.", [])


class TestRemoveOverlappingPrefix:
    def test_strips_repeated_prefix(self):
        prev = "and then we went to the store"
        new = "went to the store and bought milk"
        out = remove_overlapping_prefix(new, prev)
        assert out.strip() == "and bought milk"

    def test_no_overlap_untouched(self):
        out = remove_overlapping_prefix("completely new text here", "previous sentence words")
        assert out == "completely new text here"

    def test_full_overlap_returns_empty(self):
        prev = "we walked along the river bank"
        new = "along the river bank"
        assert remove_overlapping_prefix(new, prev) == ""

    def test_short_texts_untouched(self):
        assert remove_overlapping_prefix("too short", "also short") == "too short"


class TestFilterHallucinatedText:
    def test_strips_cjk_runs(self):
        assert filter_hallucinated_text("hello 你好世界 world") == "hello world"

    def test_plain_text_untouched(self):
        assert filter_hallucinated_text("hello world") == "hello world"

    def test_empty_passthrough(self):
        assert filter_hallucinated_text("") == ""
        assert filter_hallucinated_text(None) is None

    def test_hangul_and_kana(self):
        assert filter_hallucinated_text("okay 안녕하세요 then こんにちは done") == "okay then done"


class TestNormalizeForHallucinationCheck:
    def test_lowercase_and_punctuation(self):
        assert normalize_for_hallucination_check("Thank You, For Watching!") == "thank you for watching"

    def test_apostrophes_removed(self):
        assert normalize_for_hallucination_check("Don't stop") == "dont stop"
        assert normalize_for_hallucination_check("Don’t stop") == "dont stop"

    def test_whitespace_collapsed(self):
        assert normalize_for_hallucination_check("  a   b  ") == "a b"

    def test_empty(self):
        assert normalize_for_hallucination_check("") == ""
        assert normalize_for_hallucination_check(None) == ""


class TestGetHallucinationPhrases:
    def test_defaults_when_unconfigured(self):
        assert get_hallucination_phrases({}) == DEFAULT_WHISPER_HALLUCINATIONS

    def test_disabled_returns_empty(self):
        assert get_hallucination_phrases({"enabled": False, "phrases": ["x"]}) == []

    def test_custom_phrases_win(self):
        assert get_hallucination_phrases({"phrases": ["my phrase"]}) == ["my phrase"]


class TestIsWhisperHallucination:
    PHRASES = DEFAULT_WHISPER_HALLUCINATIONS

    def test_substring_match_case_insensitive(self):
        assert is_whisper_hallucination("Thanks for watching!", self.PHRASES)
        assert is_whisper_hallucination("THANK YOU FOR WATCHING.", self.PHRASES)

    def test_punctuation_insensitive(self):
        assert is_whisper_hallucination("Don’t forget to subscribe...", self.PHRASES)

    def test_normal_speech_passes(self):
        assert not is_whisper_hallucination("And now we turn to the reading.", self.PHRASES)

    def test_empty_inputs(self):
        assert not is_whisper_hallucination("", self.PHRASES)
        assert not is_whisper_hallucination("anything", [])


# Every distinct subtitle-credit hallucination Whisper produced in one
# recorded service. One of these — "Редактор субтитров
# А.Семкин" — escaped the filter of the day and was translated and displayed as
# "Subtitle Editor A.Semkin"; its second occurrence was stopped only by duplicate
# detection. Kept verbatim so the shipped phrase list can never silently regress
# on real observed data.
OBSERVED_HALLUCINATIONS = [
    "Субтитры создавал DimaTorzok",
    "Субтитры сделал DimaTorzok",
    "Субтитры делал DimaTorzok",
    "Субтитры подогнал «Симон»",
    "Редактор субтитров А.Семкин",
    "Субтитры подготовлены Данилу Куликову",
    "Субтитры подогнал Игорь Негода.",
    # Doubled in one line, as the rolling window produced them
    "Субтитры создавал DimaTorzok Субтитры создавал DimaTorzok",
    "Субтитры сделал DimaTorzok Субтитры создавал DimaTorzok",
    "Субтитры подогнал «Симон» Субтитры создавал DimaTorzok",
    # Glued onto real hymn text — the case a whole-line phrase can never match
    "Слова песни продолжаются здесь, Субтитры подогнал «Симон»",
    "Строка песни, и ещё одна строка песни, Субтитры подогнал «Симон»",
    "а а а а а а а а а а а а а Субтитры подогнал «Симон»",
    "Субтитры подогнал «Симон» слова песни, ещё слова песни, и снова слова песни,",
    "Субтитры создавал DimaTorzok Продолжение следует...",
    # A verb no stem names, reaching the live preview as a partial on .62 — only the
    # invented name catches it.
    "Субтитры добавил DimaTorzok",
]

# Ordinary speech from the same recording. These must survive: an over-broad stem that
# catches the credits but also silences the sermon is a worse bug than the one
# being fixed.
LEGITIMATE_SPEECH = [
    "Доброе утро, братья и сестры!",
    "Помолимся вместе.",
    "Книга Псалмов, 23 глава, 1 стих.",
    "Итак, если мы говорим об этом, то и поступать нам следует точно так же.",
    "Первое, мы понимаем, что этот пример оставлен здесь для всех нас.",
    "И далее написано, какие именно действия нам следует предпринимать.",
    "Вопросы для размышления.",
    "Продолжение будет позже на неделе.",  # contains "Продолжение" but not the stem
]


class TestObservedHallucinationsAreCaught:
    """Regression guard against observed service data."""

    def test_code_default_catches_every_observed_variant(self):
        missed = [t for t in OBSERVED_HALLUCINATIONS
                  if not is_whisper_hallucination(t, DEFAULT_WHISPER_HALLUCINATIONS)]
        assert not missed, f"these would reach the audience: {missed}"

    def test_the_one_that_escaped_is_caught(self):
        # The specific line that was published as "Subtitle Editor A.Semkin".
        assert is_whisper_hallucination("Редактор субтитров А.Семкин",
                                       DEFAULT_WHISPER_HALLUCINATIONS)

    def test_translated_credits_are_caught_too(self):
        # This filter also runs on translated output, so the English form of a
        # credit that slipped through in the source must not be publishable.
        for text in ("Subtitle Editor A.Semkin", "Subtitles by Some Name",
                     "Subtitles created by someone"):
            assert is_whisper_hallucination(text, DEFAULT_WHISPER_HALLUCINATIONS), text

    def test_unseen_name_variants_are_caught_by_the_stems(self):
        # The whole point of stems: a name nobody has observed yet still matches.
        for text in ("Субтитры сделал КтоТоНовый",
                     "Редактор субтитров В.Иванов",
                     "Корректор субтитров кто-то",
                     "Субтитры подогнал НовоеИмя"):
            assert is_whisper_hallucination(text, DEFAULT_WHISPER_HALLUCINATIONS), text

    def test_legitimate_speech_survives(self):
        caught = [t for t in LEGITIMATE_SPEECH
                  if is_whisper_hallucination(t, DEFAULT_WHISPER_HALLUCINATIONS)]
        assert not caught, f"real speech would be silenced: {caught}"

    def test_shipped_config_default_matches_the_code_default(self):
        """config.default.json is what installs actually use — it must agree."""
        import json
        import os
        cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "config", "config.default.json")
        with open(cfg_path, encoding="utf-8") as f:
            phrases = json.load(f)["hallucination_filter"]["phrases"]
        missed = [t for t in OBSERVED_HALLUCINATIONS if not is_whisper_hallucination(t, phrases)]
        assert not missed, f"shipped config would let these through: {missed}"
        caught = [t for t in LEGITIMATE_SPEECH if is_whisper_hallucination(t, phrases)]
        assert not caught, f"shipped config would silence real speech: {caught}"
        # Behaviour on samples cannot see a stem that only one list has, which is how the
        # shipped list lost "DimaTorzok" while the code kept it.
        assert phrases == DEFAULT_WHISPER_HALLUCINATIONS


class TestApplyProfanityFilter:
    CFG = {"enabled": True, "words": ["darn", "heck"], "replacement": "****"}

    def test_replaces_whole_words_case_insensitive(self):
        assert apply_profanity_filter("What the Darn is that", self.CFG) == "What the **** is that"

    def test_word_boundary_respected(self):
        # "darning" contains "darn" but is not a whole-word match
        assert apply_profanity_filter("she was darning socks", self.CFG) == "she was darning socks"

    def test_disabled_passthrough(self):
        cfg = dict(self.CFG, enabled=False)
        assert apply_profanity_filter("what the darn", cfg) == "what the darn"

    def test_no_words_passthrough(self):
        assert apply_profanity_filter("what the darn", {"enabled": True, "words": []}) == "what the darn"

    def test_custom_replacement(self):
        cfg = dict(self.CFG, replacement="[bleep]")
        assert apply_profanity_filter("oh heck", cfg) == "oh [bleep]"

    def test_empty_text(self):
        assert apply_profanity_filter("", self.CFG) == ""


class TestExtractContextTranslation:
    def test_no_context_returns_all(self):
        assert extract_context_translation("Todo el texto.", 0) == "Todo el texto."

    def test_empty_translation_fails(self):
        assert extract_context_translation("", 2) is None

    def test_exact_sentence_alignment(self):
        combined = "Contexto uno. Contexto dos. La meta."
        assert extract_context_translation(combined, 2) == "La meta."

    def test_remainder_counts_as_unit(self):
        combined = "Contexto uno. la meta sin punto"
        assert extract_context_translation(combined, 1) == "la meta sin punto"

    def test_merged_sentences_proportional_fallback(self):
        # Translator merged 2 context sentences into 1 output sentence; the
        # char-ratio fallback should split at the boundary nearest the ratio.
        combined = "Contexto fusionado largo aqui. La meta corta."
        ratio = 30 / 45  # context is ~2/3 of the source chars
        assert extract_context_translation(combined, 2, ratio) == "La meta corta."

    def test_no_split_possible_returns_none(self):
        # One output unit, context expected, no ratio -> caller must retranslate
        assert extract_context_translation("Solo una frase.", 2) is None


class TestDistributeWhisperTranslation:
    def test_empty_rows(self):
        assert distribute_whisper_translation("text", []) == []

    def test_single_row_gets_everything(self):
        assert distribute_whisper_translation("all of it", ["src"]) == ["all of it"]

    def test_sentence_count_alignment(self):
        out = distribute_whisper_translation("First one. Second one.", ["a b", "c d"])
        assert out == ["First one.", "Second one."]

    def test_proportional_word_split(self):
        # 3 sentences vs 2 rows -> proportional split; every word kept, in order
        text = "uno dos tres cuatro. cinco seis! siete ocho"
        out = distribute_whisper_translation(text, ["one two three four five six", "seven eight"])
        assert len(out) == 2
        assert " ".join(out).split() == text.split()
        assert all(part for part in out)

    def test_too_few_words_kept_on_first_row(self):
        out = distribute_whisper_translation("solo", ["a", "b", "c"])
        assert out == ["solo", "", ""]


class TestScopeWhisperTranslation:
    TIMED = [(0.0, 2.0, "first part"), (2.0, 4.0, "second part"), (10.0, 14.0, "future tail")]

    def test_drops_segments_past_span(self):
        assert scope_whisper_translation(self.TIMED, 4.0) == "first part second part"

    def test_margin_includes_borderline(self):
        # midpoint 12.0 vs span_end 11.6 + default margin 0.5 -> excluded;
        # with a large margin it is included
        assert scope_whisper_translation(self.TIMED, 11.6, margin=1.0) == "first part second part future tail"

    def test_empty_or_no_span_returns_none(self):
        assert scope_whisper_translation([], 4.0) is None
        assert scope_whisper_translation(self.TIMED, None) is None

    def test_nothing_in_span_returns_none(self):
        assert scope_whisper_translation([(10.0, 14.0, "tail")], 2.0) is None


class TestContextPromptTruncation:
    """Mirrors the context-prompt tail truncation in the live loop:
    right-truncate, drop the leading partial word, discard if no space."""

    @staticmethod
    def truncate(prompt_tail, ctx_max_chars):
        if len(prompt_tail) > ctx_max_chars:
            prompt_tail = prompt_tail[-ctx_max_chars:]
            _cut = prompt_tail.find(" ")
            if _cut > 0:
                prompt_tail = prompt_tail[_cut + 1:]
            elif _cut < 0:
                prompt_tail = ""
        return prompt_tail

    def test_short_tail_untouched(self):
        assert self.truncate("short tail", 200) == "short tail"

    def test_partial_word_dropped(self):
        out = self.truncate("abcdefghij klm nop", 10)  # last 10 chars: "ij klm nop"
        assert out == "klm nop"

    def test_unbroken_run_discarded(self):
        assert self.truncate("a" * 300, 200) == ""


class TestClassifyPartialRow:
    """How a partial (is_final=0) snapshot row should be stored.

    Partials were written with denied=0 unconditionally, so Whisper's stock
    silence credits were archived as clean text even though the live preview
    hid them and the finalized rows denied them.
    """

    def test_clean_speech_is_kept(self):
        assert classify_partial_row(
            "Доброе утро, братья и сестры!", DEFAULT_WHISPER_HALLUCINATIONS) == (0, None)

    def test_hallucination_is_flagged_with_a_reason(self):
        assert classify_partial_row(
            "Продолжение следует...", DEFAULT_WHISPER_HALLUCINATIONS) == (1, "hallucination")

    def test_every_observed_variant_is_flagged(self):
        missed = [t for t in OBSERVED_HALLUCINATIONS
                  if classify_partial_row(t, DEFAULT_WHISPER_HALLUCINATIONS)[0] != 1]
        assert not missed, f"these would be archived as clean speech: {missed}"

    def test_legitimate_speech_is_never_flagged(self):
        wrongly = [t for t in LEGITIMATE_SPEECH
                   if classify_partial_row(t, DEFAULT_WHISPER_HALLUCINATIONS)[0] != 0]
        assert not wrongly, f"real speech would be marked denied: {wrongly}"

    def test_credit_glued_onto_real_speech_is_flagged(self):
        # The rolling window regularly emits a partial that is half hymn line,
        # half invented credit; a whole-line match would miss it.
        assert classify_partial_row(
            "Строка песни, и ещё одна строка песни, Субтитры подогнал «Симон»",
            DEFAULT_WHISPER_HALLUCINATIONS)[0] == 1

    def test_empty_text_is_kept(self):
        assert classify_partial_row("", DEFAULT_WHISPER_HALLUCINATIONS) == (0, None)
        assert classify_partial_row(None, DEFAULT_WHISPER_HALLUCINATIONS) == (0, None)

    def test_disabled_filter_flags_nothing(self):
        assert classify_partial_row("Продолжение следует...", []) == (0, None)


PHRASES = ["DimaTorzok", "Субтитры создавал", "Субтитры подогнал", "Продолжение следует", "Thank you for watching"]


class TestStripHallucinations:
    def test_credit_glued_before_speech_keeps_speech(self):
        # Whisper's credit prefixed to the first words of a service
        text = "Субтитры создавал DimaTorzok Мир вам, дорогая церковь!"
        assert strip_hallucinations(text, PHRASES) == "Мир вам, дорогая церковь!"

    def test_credit_glued_after_speech_keeps_speech(self):
        text = "Все мои источники к Тебе, Ты моя опора, Субтитры подогнал"
        assert strip_hallucinations(text, PHRASES) == "Все мои источники к Тебе, Ты моя опора"

    def test_trailing_capitalised_name_is_removed(self):
        text = "Радостью полны Субтитры подогнал Игорь Негода."
        assert strip_hallucinations(text, PHRASES) == "Радостью полны"

    def test_lone_capitalised_word_after_credit_is_speech(self):
        assert strip_hallucinations("Субтитры создавал DimaTorzok Аминь.", PHRASES) == "Аминь."

    def test_only_hallucination_returns_empty(self):
        assert strip_hallucinations("Субтитры создавал DimaTorzok", PHRASES) == ""
        assert strip_hallucinations("Субтитры создавал DimaTorzok Субтитры создавал DimaTorzok", PHRASES) == ""
        assert strip_hallucinations("Продолжение следует...", PHRASES) == ""

    def test_repeated_credit_between_speech(self):
        text = "Слава Богу Субтитры создавал DimaTorzok аминь Продолжение следует"
        assert strip_hallucinations(text, PHRASES) == "Слава Богу аминь"

    def test_clean_text_is_untouched(self):
        assert strip_hallucinations("Господи, благодарим Тебя", PHRASES) == "Господи, благодарим Тебя"

    def test_case_and_punctuation_insensitive(self):
        assert strip_hallucinations("thank YOU, for watching! Amen", PHRASES) == "Amen"

    def test_no_phrases_or_empty(self):
        assert strip_hallucinations("hello", []) == "hello"
        assert strip_hallucinations("", PHRASES) == ""
        assert strip_hallucinations(None, PHRASES) == ""


class TestLoneCreditWord:
    def test_bare_lead_in_is_a_hallucination(self):
        assert is_whisper_hallucination("Субтитры", ["Субтитры создавал"])
        assert is_whisper_hallucination("  субтитры. ", ["Субтитры создавал"])
        assert is_whisper_hallucination("Subtitles", ["Subtitles by"])

    def test_the_word_inside_a_sentence_is_speech(self):
        assert not is_whisper_hallucination("Включите субтитры для всех", ["Субтитры создавал"])

    def test_filter_disabled_means_no_phrases_and_no_match(self):
        assert not is_whisper_hallucination("Субтитры", [])


def test_clauses_closed_on_purpose_stay_apart():
    from stt.text_utils import split_closed_parts
    assert split_closed_parts(["a long clause,", "and the rest. Next."]) == (["a long clause,", "and the rest.", "Next."], "")
    assert split_closed_parts(["it went on,"], "Held back and") == (["Held back and it went on,"], "")
