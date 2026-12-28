"""The working parts of the watchdog, by subject.

stt/watchdog.py keeps what they share (paths, versions, locks) and starts everything. Each module
is given that file as ``wd`` and reads and writes through it, including the functions of its own
module, so replacing one in stt/watchdog.py replaces it everywhere.

Standard library only: an installed copy runs these before anything else has been installed.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

# Written out, not discovered, so the packaged builds can see what to include.
from stt.watchdog_parts import (
    crash_reports,
    environment,
    files,
    handover,
    processes,
    provisioner,
    setup_window,
    updater,
    window,
)

PARTS: Tuple[Any, ...] = (
    crash_reports,
    environment,
    files,
    handover,
    processes,
    provisioner,
    setup_window,
    updater,
    window,
)


class _Names:
    """``globals()`` as attributes, for when the running file is not the module it says it is."""

    def __init__(self, names: Dict[str, Any]) -> None:
        self.__dict__ = names


def bind(module: Any, names: Dict[str, Any]) -> None:
    """Give every part the watchdog's own names, and the watchdog every part's functions."""
    wd = module if module is not None and vars(module) is names else _Names(names)
    for part in PARTS:
        part.wd = wd
        for name, value in list(vars(part).items()):
            if getattr(value, "__module__", None) == part.__name__:
                names[name] = value
