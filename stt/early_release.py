"""When the newest, still-unsaved sentence is ready to be released.

Whisper's last segment is normally held until the same output has come back
``same_output_threshold`` times. Text that already ends like a finished sentence
can be released sooner, which is most of the wait between a sentence being said
and it appearing on screen. Also decides when the unfinished (live) line on
screen is out of date.

Pure/stdlib so it can be imported and unit-tested without the monolith.
"""

def is_complete_sentence(text: str) -> bool:
    """Ends in . ? or ! and is not trailing off ("..." / "…")."""
    stripped = (text or "").rstrip()
    return stripped.endswith((".", "?", "!")) and not stripped.endswith("..")


def repeats_needed(text: str, same_output_threshold: int, early_release_passes: int) -> int:
    """How many unchanged repeats ``text`` needs before it is saved.

    ``early_release_passes`` of 0 (or less) turns early release off. It can only
    shorten the wait, never lengthen it.
    """
    if early_release_passes > 0 and is_complete_sentence(text):
        return min(same_output_threshold, early_release_passes)
    return same_output_threshold


def live_line_is_stale(current_text: str, shown_is_saved: bool) -> bool:
    """True when the live line on screen is now saved text with nothing to replace it.

    ``shown_is_saved``: this pass saved something, or all the new live words were
    ones already saved. Without clearing, the screen keeps showing the old live
    line beside the same words as a finished line until a later pass.
    """
    return shown_is_saved and not current_text
