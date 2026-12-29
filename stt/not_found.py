"""What an address that does not exist gets for an answer."""
from __future__ import annotations


def is_for_a_program(path: str) -> bool:
    """True for an address no person types: an API call or a file a page loads.

    Those are told "not found". Sending them to a page instead answers 200 with HTML, which hides
    a mistyped address from the program that called it.
    """
    return path.lower().startswith(("/api/", "/static/", "/socket.io/")) or path.lower() == "/api"
