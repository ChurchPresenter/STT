"""Translating a sentence while it is still being spoken, without rewriting the screen.

Each time a few more source words arrive the model is asked to *continue* the English
already shown. Words are shown once two consecutive attempts agree on them (LocalAgreement-2),
and the newest agreed word is always held back, since it is the one most likely to change.
What has been shown is then the forced beginning of every later attempt, the final one
included, so a caption only ever grows.

Pure/stdlib so it can be imported and unit-tested without the monolith; the caller supplies
the model.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

DEFAULT_MIN_NEW_WORDS = 3
# A finished sentence the filters denied never gets a translation; its beginning goes then.
HOLD_SECONDS = 6.0
_MAX_WAITING = 8


def agreed_prefix(committed: str, previous: str, latest: str) -> str:
    """``committed`` extended by what two consecutive attempts agree on."""
    shown, before, now = committed.split(), previous.split(), latest.split()
    if now[:len(shown)] != shown:
        return committed
    k = 0
    while k < min(len(before), len(now)) and before[k] == now[k]:
        k += 1
    k = min(k, len(now) - 1)
    return " ".join(now[:k]) if k > len(shown) else committed


def keeps_prefix(committed: str, text: str) -> bool:
    shown = committed.split()
    return text.split()[:len(shown)] == shown


@dataclass
class Draft:
    """One sentence in progress: how much was heard, and what has been shown for it."""

    source: str = ""
    committed: str = ""
    previous: str = ""


class StreamingTranslation:
    """Drives one live line. The caller makes the model call between :meth:`due` and
    :meth:`record`, and holds a lock around each method but not around that call."""

    def __init__(self, min_new_words: int = DEFAULT_MIN_NEW_WORDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.min_new_words = max(1, int(min_new_words))
        self._clock = clock
        self._draft = Draft()
        # Finished sentences whose full translation has not come back: source -> (shown, since).
        self._waiting: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()

    def observe(self, live_text: str) -> None:
        """Tell it what the unfinished line reads now."""
        text = " ".join((live_text or "").split())
        if text and not self._continues(text):
            self._retire()
            self._draft = Draft()
        elif not text:
            self._retire()
            self._draft = Draft()

    def _continues(self, text: str) -> bool:
        return text.startswith(self._draft.source)

    def _retire(self) -> None:
        if self._draft.committed:
            self._waiting[self._draft.source] = (self._draft.committed, self._clock())
            while len(self._waiting) > _MAX_WAITING:
                self._waiting.popitem(last=False)

    def due(self, live_text: str) -> Optional[Draft]:
        """The attempt to make now, or None while too few new words have arrived."""
        text = " ".join((live_text or "").split())
        self.observe(text)
        words, seen = len(text.split()), len(self._draft.source.split())
        if words < 3 or words - seen < self.min_new_words:
            return None
        return Draft(text, self._draft.committed, self._draft.previous)

    def record(self, asked: Draft, answer: Optional[str]) -> None:
        """File an attempt's answer. One for a sentence that has moved on is dropped."""
        if not asked.source.startswith(self._draft.source) or asked.committed != self._draft.committed:
            return
        self._draft.source = asked.source
        if not answer or not keeps_prefix(asked.committed, answer):
            return
        self._draft.committed = agreed_prefix(asked.committed, asked.previous, answer)
        self._draft.previous = answer

    def shown_for(self, sentence: str) -> str:
        """English already on screen for a finished sentence, or "" when there is none."""
        text = " ".join((sentence or "").split())
        if self._draft.committed and text.startswith(self._draft.source):
            self._retire()
            self._draft = Draft()
        for source in self._waiting:
            if text.startswith(source):
                return self._waiting[source][0]
        return ""

    def finished(self, sentence: str) -> None:
        """The full translation is on screen, so its beginning no longer needs holding."""
        text = " ".join((sentence or "").split())
        for source in [s for s in self._waiting if text.startswith(s)]:
            del self._waiting[source]

    def line(self) -> str:
        """What the live line should read. The next sentence waits for the one before it:
        shown side by side, the first would grow in the middle and push the second along."""
        cutoff = self._clock() - HOLD_SECONDS
        for source in [s for s, (_, since) in self._waiting.items() if since < cutoff]:
            del self._waiting[source]
        for shown, _ in self._waiting.values():
            return shown
        return self._draft.committed

    def reset(self) -> None:
        self._draft = Draft()
        self._waiting.clear()
