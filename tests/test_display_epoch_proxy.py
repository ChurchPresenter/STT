"""The caption emit thread must survive a Manager that has gone away (STT-3A)."""

import pytest

from conftest import extract_definitions


def epoch_for(read, cached_db="session.db", cached_epoch=4):
    ns = extract_definitions(
        "speech_to_text.py", ["_current_display_epoch"],
        extra_globals={
            "_display_epoch_state": {"db": cached_db, "epoch": cached_epoch},
            "_ts_get": read,
        })
    return ns["_current_display_epoch"]()


def test_an_unreadable_manager_keeps_the_last_epoch():
    assert epoch_for(lambda key, default=None: default) == 4


def test_a_new_session_does_not_inherit_the_old_epoch():
    assert epoch_for(lambda key, default=None: "next.db") == 0


@pytest.mark.parametrize("name", ["emit_new_entries", "get_new_entries", "_current_display_epoch"])
def test_the_emit_thread_never_reads_the_proxy_unguarded(name):
    ns = extract_definitions("speech_to_text.py", [name])
    assert "transcription_state" not in ns[name].__code__.co_names
