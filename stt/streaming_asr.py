"""Turning a stream of recognised words into captions.

The rolling-buffer transcriber decodes the same audio again and again and saves a line
once it stops changing. A streaming recogniser emits each word once and never revises it,
so there is nothing to wait for except the end of the sentence. :class:`StreamingLiveTranscriber`
offers the capture loop the same surface as the monolith's ``WhisperLiveTranscriber``,
which is what lets saving, filtering and display stay exactly as they are.

Pure/stdlib so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from stt.early_release import is_complete_sentence

DEFAULT_MAX_WORDS = 28
#: Translation starts when a caption closes. From this many words, or seconds, a sentence that is
#: still going is closed at the next comma or pause, which leaves the translator a whole clause.
LONG_WORDS = 18
LONG_SECONDS = 10.0
#: Silence between two words that counts as a pause, and the fewest words worth a caption.
PAUSE_SECONDS = 1.0
MIN_CLAUSE_WORDS = 6
#: Without a new word for this long, whatever is open is closed. The pause that normally closes it
#: never comes when music starts right after the words: they were held for the whole song.
STALE_SECONDS = 5.0
_CLAUSE_ENDS = (",", ";", ":", "\u2014")


@dataclass(frozen=True)
class StreamWord:
    """One recognised piece. ``text`` keeps its leading space; punctuation has none."""

    text: str
    start: float
    end: float


def parse_words(message: Mapping[str, Any], offset: float = 0.0) -> List[StreamWord]:
    """The words of one recogniser message, on the session clock. Malformed ones are dropped."""
    out: List[StreamWord] = []
    for raw in message.get("words") or []:
        try:
            text = str(raw["text"])
            start, end = float(raw["start"]) + offset, float(raw["end"]) + offset
        except (KeyError, TypeError, ValueError):
            continue
        if text:
            out.append(StreamWord(text, start, max(start, end)))
    return out


def join_words(words: Sequence[StreamWord]) -> str:
    return " ".join("".join(w.text for w in words).split())


class SentenceAssembler:
    """Splits an append-only word stream into sentences.

    A sentence is closed as soon as a batch of words ends with its full stop, not when the
    next word arrives: that wait was a second or more of every caption's delay. A digit
    before the stop is the exception ("3" "." "5" come as separate pieces), and the end
    of a word whose sentence is already closed is dropped rather than starting one.
    ``flush`` closes whatever is left when the speaker stops.
    """

    def __init__(self, max_words: int = DEFAULT_MAX_WORDS) -> None:
        self.max_words = max(5, int(max_words))
        self._words: List[StreamWord] = []

    @property
    def current(self) -> List[StreamWord]:
        return list(self._words)

    def add(self, words: Sequence[StreamWord]) -> List[List[StreamWord]]:
        done: List[List[StreamWord]] = []
        for word in words:
            if word.text[:1].isspace() and is_complete_sentence(join_words(self._words)):
                done.append(self._words)
                self._words = []
            if not self._words and not (word.text[:1].isspace() and any(c.isalnum() for c in word.text)):
                continue
            if self._clause_is_over(word):
                done.append(self._words)
                self._words = []
            self._words.append(word)
            if len(join_words(self._words).split()) > self.max_words:
                cut = self._run_on_cut()
                done.append(self._words[:cut])
                self._words = self._words[cut:]
        text = join_words(self._words)
        if is_complete_sentence(text) and not text[-2:-1].isdigit():
            done.append(self._words)
            self._words = []
        return done

    def _clause_is_over(self, word: StreamWord) -> bool:
        """Whether a long sentence can be closed before ``word``."""
        if not self._words or not word.text[:1].isspace() or not any(c.isalnum() for c in word.text):
            return False
        said = join_words(self._words)
        count = len(said.split())
        if count < MIN_CLAUSE_WORDS or (count < LONG_WORDS and word.start - self._words[0].start < LONG_SECONDS):
            return False
        return said.endswith(_CLAUSE_ENDS) or word.start - self._words[-1].end >= PAUSE_SECONDS

    def _run_on_cut(self) -> int:
        """Where to break a sentence that will not end: its last clause, else a word."""
        half = len(self._words) // 2
        for i in range(len(self._words) - 1, half, -1):
            if self._words[i - 1].text.rstrip().endswith(_CLAUSE_ENDS) and self._words[i].text[:1].isspace():
                return i
        for i in range(len(self._words) - 1, 0, -1):
            if self._words[i].text[:1].isspace():
                return i
        return len(self._words)

    def flush(self) -> List[StreamWord]:
        words, self._words = self._words, []
        return words


def _segment(words: Sequence[StreamWord]) -> Dict[str, Any]:
    return {
        "start": words[0].start,
        "end": max(words[-1].end, words[0].start + 0.01),
        "text": join_words(words),
        "completed": True,
    }


class StreamingLiveTranscriber:
    """The capture loop's transcriber when a streaming recogniser is doing the work.

    ``feed`` is called from the recogniser's reader thread; everything else from the loop.
    """

    streaming = True

    def __init__(self, sample_rate: int = 16000, max_words: int = DEFAULT_MAX_WORDS) -> None:
        self.RATE = sample_rate
        # Read and written by the settings-reload path; neither applies to a stream.
        self.same_output_threshold = 0
        self.early_release_passes = 0
        self.timestamp_offset = 0.0
        self.last_spoken_end: Optional[float] = None
        self.live_spoken_end: Optional[float] = None  # the same for the text still being spoken
        self._last_seg_confidence: Dict[str, Any] = {}
        self._samples = 0
        self._incoming: List[StreamWord] = []
        self._assembler = SentenceAssembler(max_words)
        self._lock = threading.Lock()

    def add_frames(self, audio_bytes: bytes, sample_width: int = 2) -> None:
        """Advance the clock. The audio itself goes to the recogniser."""
        with self._lock:
            self._samples += len(audio_bytes) // max(1, sample_width)

    def feed(self, words: Sequence[StreamWord]) -> None:
        with self._lock:
            self._incoming.extend(words)

    def has_pending(self) -> bool:
        with self._lock:
            return bool(self._incoming)

    def audio_end_time(self) -> float:
        with self._lock:
            return self._samples / float(self.RATE)

    def get_audio_chunk_for_processing(self) -> Tuple[None, float]:
        return None, max(0.0, self.audio_end_time() - self.timestamp_offset)

    def update_segments(self, segments: Any = None, duration: float = 0.0) -> Dict[str, Any]:
        """Captions finished since the last call, and the sentence still being spoken."""
        with self._lock:
            incoming, self._incoming = self._incoming, []
            heard = self._samples / float(self.RATE)
        # The words already open first: the new ones may belong to something said much later.
        finished = [self._close_stale(incoming[0].start if incoming else heard), *self._assembler.add(incoming)]
        done = [{**_segment(words), "closed": True} for words in finished if join_words(words)]
        if done:
            self.last_spoken_end = done[-1]["end"]
        current = self._assembler.current
        self.live_spoken_end = current[-1].end if current else None
        if current:
            self.timestamp_offset = current[0].start
        elif done:
            self.timestamp_offset = done[-1]["end"]
        return {"completed_segments": done, "current_text": join_words(current), "is_finalized": bool(done)}

    def _close_stale(self, now: float) -> List[StreamWord]:
        current = self._assembler.current
        return self._assembler.flush() if current and now - current[-1].end >= STALE_SECONDS else []

    def force_finalize(self) -> Optional[Dict[str, Any]]:
        """Close the unfinished sentence because the speaker stopped."""
        words = self._assembler.flush()
        if not join_words(words):
            return None
        segment = _segment(words)
        self.timestamp_offset = self.last_spoken_end = segment["end"]
        return segment

    def reset(self) -> None:
        with self._lock:
            self._samples = 0
            self._incoming = []
        self._assembler.flush()
        self.timestamp_offset = 0.0
