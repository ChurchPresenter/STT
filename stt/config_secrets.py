"""Keeping stored passwords out of what the settings API sends back.

The pages need to know that a password is set, never what it is. A secret leaves the server
as ``MASK``; a page that saves its form sends ``MASK`` back, which means "unchanged". Secrets
are recognised by name, so a setting added later is hidden without anyone remembering to.
"""
from __future__ import annotations

import re
from typing import Any, Optional

MASK = "\u2022" * 8

_SECRET = re.compile(r"(^|_)(password|passwd|passphrase|secret|token|api_key|private_key)$")
# Shown on purpose: the operator copies it from Server Settings into a display's URL.
_VISIBLE = frozenset({"access_token"})

# A known default on purpose (see config.default.json): from the local network it only leads to
# choosing a password of one's own, and through the public tunnel it does nothing.
SHIPPED_PASSWORD = "admin"
MIN_PASSWORD_LENGTH = 8


def is_secret(key: Any) -> bool:
    name = str(key).lower()
    return not name.startswith("_") and name not in _VISIBLE and bool(_SECRET.search(name))


def masked(value: Any) -> Any:
    """A copy of ``value`` with every stored secret replaced; an empty one stays empty."""
    if isinstance(value, dict):
        return {k: (MASK if v else v) if is_secret(k) and not isinstance(v, (dict, list)) else masked(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [masked(v) for v in value]
    return value


def drop_unchanged(update: Any) -> Any:
    """Remove, in place, the secrets a page sent back without changing. Returns ``update``."""
    if isinstance(update, dict):
        for key in [k for k, v in update.items() if is_secret(k) and v == MASK]:
            del update[key]
        for v in update.values():
            drop_unchanged(v)
    elif isinstance(update, list):
        for v in update:
            drop_unchanged(v)
    return update


def _server(path: Any) -> str:
    parts = [p for p in str(path or "").strip().replace("\\", "/").split("/") if p]
    if parts and parts[0].lower() == "smb:":
        parts = parts[1:]
    return parts[0].rsplit("@", 1)[-1].lower() if parts else ""


def share_password(sent: Any, stored: Any, sent_path: Any, stored_path: Any) -> str:
    """The network-share password to use for a request.

    An unchanged one stands for the stored password, but only at the server it was saved
    for: otherwise testing a connection to any address would hand it over.
    """
    if sent != MASK:
        return str(sent or "")
    if _server(sent_path) != _server(stored_path):
        raise ValueError("This is a different server, so type its password again.")
    return str(stored or "")


def is_shipped_password(password: Any) -> bool:
    return str(password or "").strip().lower() == SHIPPED_PASSWORD


def new_password_problem(password: str) -> Optional[str]:
    """Why this cannot be the server's new password, or None when it can."""
    if is_shipped_password(password):
        return "Choose a password other than the original one."
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Use at least {MIN_PASSWORD_LENGTH} characters."
    if password == MASK:
        return "Choose another password."
    return None
