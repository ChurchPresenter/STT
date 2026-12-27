"""Calling the voice detector without keeping everything it has ever heard.

Silero carries state from one 32 ms slice of audio to the next. With gradients on, which is
torch's default, that state also carries the history of how it was computed, so each slice
holds on to every slice before it: about 22 KB each, never released. A three hour service
filled a 16 GB machine and froze it.
"""
from __future__ import annotations

from typing import Any, Callable, ContextManager


def without_history(model: Callable[..., Any], no_grad: Callable[[], ContextManager[Any]]) -> Callable[..., Any]:
    """``model``, with every call made under ``no_grad`` (``torch.no_grad``).

    Per call rather than once at load: torch keeps the setting per thread.
    """
    def listen(*args: Any, **kwargs: Any) -> Any:
        with no_grad():
            return model(*args, **kwargs)
    return listen
