"""Telling an expected lost Manager connection from a real fault.

The shared transcription state lives in a ``multiprocessing.Manager`` process, and
every request thread opens its own connection to it. While the server restarts or
stops, that process is gone before the last requests are, and they fail from
inside ``multiprocessing/managers.py``: a missing socket file on macOS, "all pipe
instances are busy" on Windows. Neither is a bug to report. The same failure
while the server is meant to be running is.
"""

from __future__ import annotations

import traceback

# Every way a dead or unreachable proxy can fail. OSError covers broken pipes,
# refused connections, a vanished socket file and the Windows pipe errors;
# AttributeError/TypeError cover a proxy that is itself None.
PROXY_ERRORS = (OSError, EOFError, AttributeError, TypeError)

# ERROR_SEM_TIMEOUT and ERROR_PIPE_BUSY: the Manager did not accept in time.
_BUSY_WINERRORS = (121, 231)


def is_busy(exc: BaseException) -> bool:
    """The Manager did not answer in time, which does not mean it is gone."""
    return getattr(exc, "winerror", None) in _BUSY_WINERRORS


def from_proxy(exc: BaseException) -> bool:
    """Whether ``exc`` was raised by a call through a Manager proxy."""
    return any(frame.filename.replace("\\", "/").endswith("multiprocessing/managers.py")
               for frame in traceback.extract_tb(exc.__traceback__))


def is_expected(exc: BaseException, shutting_down: bool) -> bool:
    """A proxy failure a request can answer with "try again" and not report."""
    return from_proxy(exc) and (shutting_down or is_busy(exc))
