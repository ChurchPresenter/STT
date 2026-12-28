"""Pure text-processing helpers for the transcription/translation pipeline.

Extracted from speech_to_text.py so they can be imported (and unit-tested)
without the monolith's import-time side effects. Functions here must stay
stdlib-only and free of module-level state other than diagnostics counters;
anything that needs runtime config takes it as an explicit parameter, with
thin wrappers in speech_to_text.py supplying the live config.
"""

import re
from difflib import SequenceMatcher
from typing import List, Optional, Sequence, Tuple


def filter_hallucinated_text(text: Optional[str], language: str = "auto") -> Optional[str]:
    """
    Filter out hallucinated foreign characters when transcribing specific languages.
    Whisper sometimes hallucinates random Chinese/Japanese/Korean characters
    in the middle of English transcriptions.

    Args:
        text: The transcribed text
        language: The target language code (e.g., "en", "auto")

    Returns:
        Filtered text with foreign characters removed if language is specific
    """
    if not text:
        return text

    # Remove CJK (Chinese, Japanese, Korean) characters
    # Unicode ranges:
    # - CJK Unified Ideographs: \u4e00-\u9fff
    # - Hiragana: \u3040-\u309f
    # - Katakana: \u30a0-\u30ff
    # - Hangul: \uac00-\ud7af
    cjk_pattern = r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]+'

    filtered = re.sub(cjk_pattern, '', text)

    # Clean up any double spaces left behind
    filtered = re.sub(r'\s+', ' ', filtered).strip()

    if filtered != text:
        print(f"[FILTER] Removed hallucinated characters: '{text}' -> '{filtered}'")

    return filtered


# Default Whisper hallucinations - phantom subtitle credits from training data
# These are common phrases Whisper hallucinates from YouTube videos in its training set
# Matching is substring-based (phrase anywhere in the sentence, case/punctuation insensitive),
# so one entry catches all surface variants (e.g. "DimaTorzok" catches all 3 Russian credit lines).
# User can override/extend this list via config.json hallucination_filter.phrases
# Fallback when hallucination_filter.phrases is absent from config. Kept in step
# with config/config.default.json, which is what a real install actually uses.
#
# Every entry is a STEM, matched as a substring: Whisper credits a different
# invented name each time ("Субтитры сделал DimaTorzok", "Субтитры подогнал
# «Симон»", "Редактор субтитров А.Семкин", "Субтитры подготовлены Данилу
# Куликову"), so a whole observed line only ever catches the one instance someone
# noticed. Stems must stay long enough not to appear in genuine speech — hence
# "Субтитры подогнал" rather than bare "Субтитры".
DEFAULT_WHISPER_HALLUCINATIONS = [
    "DimaTorzok",           # any "Субтитры <verb> DimaTorzok" phrasing
    "Редактор субтитров",
    "Корректор субтитров",
    "Субтитры подогнал",
    "Субтитры создавал",
    "Субтитры сделал",
    "Субтитры делал",
    "Субтитры подготовил",
    "Субтитры подготовлены",
    "Продолжение следует",
    # English too: this filter also runs on translated output, so a credit that
    # slipped through in the source can't be published in translation either.
    "Subtitle Editor",
    "Subtitles by",
    "Subtitles created by",
    # Whole phrases, not a "for watching" stem: that would also silence a translated
    # "thank you, Lord, for watching over us".
    "Thank you for watching",
    "Thanks for watching",
    "Please subscribe",
    "Like and subscribe",
    "Don't forget to subscribe",
]


def get_hallucination_phrases(hallucination_config: dict) -> List[str]:
    """Get hallucination phrases from the hallucination_filter config section, falling back to defaults."""
    if not hallucination_config.get("enabled", True):
        return []  # Filter disabled
    return hallucination_config.get("phrases", DEFAULT_WHISPER_HALLUCINATIONS)


def normalize_for_hallucination_check(text: Optional[str]) -> str:
    """Normalize text for hallucination comparison: lowercase, remove apostrophes and punctuation."""
    if not text:
        return ""
    # Lowercase and strip
    normalized = text.strip().lower()
    # Remove apostrophes (both straight and curly)
    normalized = normalized.replace("'", "").replace("’", "").replace("‘", "")
    # Remove punctuation but keep spaces and alphanumeric
    normalized = re.sub(r'[^\w\s]', '', normalized)
    # Normalize whitespace
    normalized = ' '.join(normalized.split())
    return normalized


def apply_profanity_filter(text: str, cfg: dict) -> str:
    """Replace broadcast-forbidden words with **** (or configured replacement).

    cfg is the profanity_filter config section.
    """
    if not text:
        return text
    if not cfg.get("enabled", False):
        return text
    words = cfg.get("words", [])
    if not words:
        return text
    replacement = cfg.get("replacement", "****")
    pattern = r'\b(' + '|'.join(re.escape(w) for w in words) + r')\b'
    return re.sub(pattern, replacement, text, flags=re.IGNORECASE)


#: A credit's lead-in word on its own. Whisper writes a credit one word at a time, so the live
#: preview and a pending fragment show just "Субтитры" before the rest arrives; the stems in
#: the phrase list are two words and never match it. Whole-text only: the word inside a
#: sentence is speech.
LONE_CREDIT_WORDS = frozenset({"субтитры", "subtitles"})


def is_whisper_hallucination(text: Optional[str], phrases: Sequence[str]) -> bool:
    """Whether text contains a known Whisper hallucination.

    Each phrase is matched as a **substring** of the text, after normalising both
    for case and punctuation — not as an exact equality. That is what lets a short
    stem do the work: Whisper credits a different invented name every time
    (a "Субтитры сделал ..." or "Редактор субтитров ..." followed by whatever name
    it invents), and it glues the credit onto real speech, so a whole-line phrase
    only ever catches the one instance someone happened to observe.

    Configure stems accordingly (see hallucination_filter._phrases_comment), and
    keep them long enough that they cannot appear in genuine speech.
    """
    if not text:
        return False

    if not phrases:
        return False  # Filter disabled or empty

    text_normalized = normalize_for_hallucination_check(text)
    if text_normalized in LONE_CREDIT_WORDS:
        return True
    for hallucination in phrases:
        if normalize_for_hallucination_check(hallucination) in text_normalized:
            return True
    return False


# A credit's invented name: CamelCase or digit-bearing handle, or a quoted name.
_CREDIT_NAME = re.compile(r'\s*(?:«[^»]*»|"[^"]*"|\S*[a-zа-яё][A-ZА-ЯЁ]\S*|\S*\d\S*)')
_CAPITALISED = re.compile(r'^\W*[A-ZА-ЯЁ]\w*\W*$')


def _phrase_pattern(phrase: str) -> Optional["re.Pattern[str]"]:
    words = normalize_for_hallucination_check(phrase).split()
    if not words:
        return None
    # Apostrophes were dropped by the normaliser, so let them sit between any letters.
    spelled = [r"['’‘]?".join(re.escape(ch) for ch in w) for w in words]
    return re.compile(r'(?<!\w)' + r'[^\w]+'.join(spelled) + r'(?!\w)', re.IGNORECASE)


def strip_hallucinations(text: Optional[str], phrases: Sequence[str]) -> str:
    """``text`` with every known hallucination removed and the rest left alone.

    Whisper glues its stock credit onto real speech ("Субтитры создавал DimaTorzok
    Мир вам, дорогая церковь!"). Denying the whole sentence, which is what
    ``is_whisper_hallucination`` supports, throws the speech away with it. This
    cuts out only the matched phrase, the invented name that trails it when that
    name is recognisable (CamelCase, digits, quotes) and a trailing run of two or
    three capitalised words ("Игорь Негода"). A name that cannot be told from
    speech is left in: a stray name is a smaller fault than a lost sentence.
    Returns "" when nothing but the hallucination was there.
    """
    if not text or not phrases:
        return text or ""
    patterns = [p for p in (_phrase_pattern(ph) for ph in phrases) if p]
    out = text
    while True:
        hits = [m for m in (p.search(out) for p in patterns) if m]
        if not hits:
            break
        m = min(hits, key=lambda x: x.start())
        end = m.end()
        while True:
            n = _CREDIT_NAME.match(out, end)
            if not n or n.end() == end:
                break
            end = n.end()
        tail = out[end:].split()
        if 2 <= len(tail) <= 3 and all(_CAPITALISED.match(t) for t in tail):
            end = len(out)
        out = out[:m.start()] + " " + out[end:]
    out = ' '.join(out.split()).lstrip(" ,;:!?.-–—").rstrip(" ,;:-–—")
    return out if re.search(r'\w', out) else ""


def classify_partial_row(text: Optional[str], phrases: Sequence[str]) -> Tuple[int, Optional[str]]:
    """The ``(denied, denied_reason)`` a partial (is_final=0) row should be stored with.

    Partial snapshots used to be written with ``denied=0`` unconditionally, so
    Whisper's stock silence credits ("Продолжение следует…", the
    "Субтитры сделал …" family) were archived as if they were real speech even
    though the live display and the finalized rows both filter them out. The row
    is flagged rather than dropped: the partial timeline still shows what the ASR
    actually emitted, and replay tooling can tell suppressed text from kept text.
    """
    if is_whisper_hallucination(text, phrases):
        return 1, "hallucination"
    return 0, None


def split_into_sentences(text: str) -> Tuple[List[str], str]:
    """
    Split text into complete sentences and remainder.

    Returns:
        tuple: (list of complete sentences, remaining incomplete text)
    """
    if not text:
        return [], ""

    sentences = []
    remainder = text.strip()

    # Pattern: sentence ending with . ! ? followed by space or end
    # Also handles multiple punctuation like "..." or "!?"
    pattern = r'^(.*?[.!?]+)(?:\s+|$)'

    while remainder:
        match = re.match(pattern, remainder)
        if match:
            sentence = match.group(1).strip()
            if sentence:  # Only add non-empty sentences
                sentences.append(sentence)
            remainder = remainder[match.end():].strip()
        else:
            break  # No more complete sentences

    return sentences, remainder


def split_closed_parts(parts: Sequence[str], held: str = "") -> Tuple[List[str], str]:
    """Sentences from parts that were each closed on purpose, a long sentence's clauses included.

    ``held`` is an unfinished fragment from before, which the first part continues. Nothing is
    left over: joining the parts first would glue a clause back onto the one after it.
    """
    sentences: List[str] = []
    for i, part in enumerate(parts):
        done, rest = split_into_sentences(f"{held} {part}" if held and i == 0 else part)
        sentences += [*done, rest] if rest else done
    return sentences, ""


def count_sentence_units(text: str) -> int:
    """Count sentence units in text (a trailing incomplete fragment counts as one)."""
    sentences, remainder = split_into_sentences(text)
    return len(sentences) + (1 if remainder else 0)


_ctx_align_stats = {"exact": 0, "proportional": 0, "failed": 0}


def extract_context_translation(combined_translated: str, num_context_sentences: int, source_char_ratio: Optional[float] = None) -> Optional[str]:
    """
    Extract the target portion from a translation of (context + target) text.

    Splits the combined translation into sentences and drops the first
    num_context_sentences. When the translator merged sentences (fewer output
    units than context units) and source_char_ratio is given (context chars /
    total source chars), falls back to splitting at the sentence boundary whose
    cumulative character share is closest to that ratio — sentence boundaries
    stay intact, and the context benefit isn't discarded. Returns None only
    when no sensible split exists, so the caller can retranslate the target
    in isolation.
    """
    if num_context_sentences <= 0:
        return combined_translated
    if not combined_translated:
        return None
    out_sentences, out_remainder = split_into_sentences(combined_translated)
    if out_remainder:
        out_sentences = [*out_sentences, out_remainder]
    if len(out_sentences) > num_context_sentences:
        _ctx_align_stats["exact"] += 1
        _log_ctx_align_stats()
        return " ".join(out_sentences[num_context_sentences:]).strip() or None
    if source_char_ratio is not None and len(out_sentences) >= 2:
        total_len = max(1, len(combined_translated))
        best_k, best_diff = 1, None
        cum = 0
        for k in range(1, len(out_sentences)):
            cum += len(out_sentences[k - 1]) + 1
            diff = abs(cum / total_len - source_char_ratio)
            if best_diff is None or diff < best_diff:
                best_k, best_diff = k, diff
        _ctx_align_stats["proportional"] += 1
        _log_ctx_align_stats()
        return " ".join(out_sentences[best_k:]).strip() or None
    _ctx_align_stats["failed"] += 1
    _log_ctx_align_stats()
    return None


def _log_ctx_align_stats() -> None:
    """Log alignment mix every 50 extractions so the mismatch rate is measurable."""
    total = sum(_ctx_align_stats.values())
    if total and total % 50 == 0:
        print(f"[CTX-ALIGN] exact={_ctx_align_stats['exact']} proportional={_ctx_align_stats['proportional']} failed={_ctx_align_stats['failed']}", flush=True)


def distribute_whisper_translation(translated_text: str, row_texts: Sequence[str]) -> List[str]:
    """
    Split a whole-chunk Whisper translation across the rows saved from that chunk.

    Pass 2 of whisper_translate translates the entire audio chunk in one call,
    but that chunk may have produced several DB rows. Sentence-count alignment
    is used when it matches; otherwise the translation is split into word spans
    proportional to each source row's length. Callers first narrow the text to
    the batch's time span via scope_whisper_translation; the split here is
    still approximate when sentence counts don't match.

    Returns a list of len(row_texts) strings.
    """
    n = len(row_texts)
    if n == 0:
        return []
    if n == 1:
        return [translated_text]

    units, rem = split_into_sentences(translated_text)
    if rem.strip():
        units.append(rem.strip())
    if len(units) == n:
        return units

    words = translated_text.split()
    if len(words) < n:
        # Too little text to split meaningfully; keep it on the first row
        return [translated_text] + [""] * (n - 1)

    src_counts = [max(1, len(t.split())) for t in row_texts]
    total = sum(src_counts)
    parts = []
    start = 0
    for i, count in enumerate(src_counts):
        if i == n - 1:
            end = len(words)
        else:
            end = start + max(1, round(len(words) * count / total))
            # Leave at least one word for every remaining row
            end = min(end, len(words) - (n - 1 - i))
            end = max(end, start + 1)
        parts.append(" ".join(words[start:end]))
        start = end
    return parts


def scope_whisper_translation(pass2_timed: Sequence[Tuple[float, float, str]], span_end: Optional[float], margin: float = 0.5) -> Optional[str]:
    """
    Keep only pass-2 translation segments that fall within the finalized span.

    Pass 2 of whisper_translate covers the whole unfinalized buffer, including
    the still-in-progress tail; that tail's translation belongs to future rows,
    not this batch. Dropping segments whose midpoint lies past span_end keeps
    the distributed translation aligned with the rows actually being saved.

    pass2_timed: list of (session_start, session_end, text).
    Returns the joined in-span text, or None if nothing/nothing usable remains
    (caller falls back to the full pass-2 text).
    """
    if not pass2_timed or span_end is None:
        return None
    parts = [t for (s, e, t) in pass2_timed if (s + e) / 2 <= span_end + margin]
    return " ".join(parts).strip() or None


def is_fuzzy_duplicate(new_sentence: str, saved_sentences: Sequence[str], threshold: float = 0.85) -> bool:
    """
    Check if new_sentence is a fuzzy duplicate of any saved sentence.

    Uses difflib.SequenceMatcher for similarity comparison.

    Args:
        new_sentence: The sentence to check
        saved_sentences: List of already-saved sentences
        threshold: Minimum similarity ratio (0.0-1.0) to consider duplicate

    Returns:
        True if new_sentence is a fuzzy duplicate of any saved sentence
    """
    if not new_sentence or not saved_sentences:
        return False

    new_lower = new_sentence.lower().strip()

    for saved in saved_sentences:
        saved_lower = saved.lower().strip()
        ratio = SequenceMatcher(None, new_lower, saved_lower).ratio()
        if ratio >= threshold:
            return True

    return False


def remove_overlapping_prefix(new_text: str, previous_text: str, min_overlap_words: int = 3, log: bool = True) -> str:
    """
    Remove overlapping prefix from new_text if it matches the end of previous_text.

    This handles the case where Whisper's rolling buffer transcription produces
    text that starts with the end of the previous finalized text.

    Example:
        previous: "I hope you are doing well from your food comas"
        new: "from your food comas that you experienced"
        result: "that you experienced"

    Args:
        new_text: The new text to check
        previous_text: The previously saved text
        min_overlap_words: Minimum words to consider as overlap (default 3)
        log: Print what was removed; off for the live line, which is re-checked every pass

    Returns:
        new_text with overlapping prefix removed, or original if no overlap
    """
    if not new_text or not previous_text:
        return new_text

    new_words = new_text.split()
    prev_words = previous_text.split()

    if len(new_words) < min_overlap_words or len(prev_words) < min_overlap_words:
        return new_text

    # Check if new_text starts with the end of previous_text
    # Start with longest possible overlap and work down
    max_overlap = min(len(new_words), len(prev_words))
    for overlap_len in range(max_overlap, min_overlap_words - 1, -1):
        # Get last N words of previous and first N words of new
        prev_suffix = ' '.join(prev_words[-overlap_len:]).lower()
        new_prefix = ' '.join(new_words[:overlap_len]).lower()

        # Use fuzzy match to handle minor transcription differences
        if SequenceMatcher(None, prev_suffix, new_prefix).ratio() > 0.85:
            # Found overlap - return text after the overlap
            remaining = ' '.join(new_words[overlap_len:])
            if remaining.strip():
                if log:
                    print(f"[OVERLAP] Removed {overlap_len} words: '{new_prefix[:40]}...'", flush=True)
                return remaining
            else:
                # Entire new text was overlap - return empty
                if log:
                    print("[OVERLAP] Entire text was overlap, skipping", flush=True)
                return ""

    return new_text
