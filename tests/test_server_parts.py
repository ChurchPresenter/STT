"""The parts of the server and the watchdog reach shared state as ``srv.name`` and ``wd.name``,
which no linter can check.

A misspelt one would only fail when that line runs, which may be in the middle of a service.
So every name is checked here against what speech_to_text.py (or stt/watchdog.py)
and the parts define.
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MAIN = REPO / "speech_to_text.py"
PARTS = sorted(p for p in (REPO / "stt" / "server").glob("*.py") if p.name != "__init__.py")
WATCHDOG = REPO / "stt" / "watchdog.py"
WATCHDOG_PARTS = sorted(p for p in (REPO / "stt" / "watchdog_parts").glob("*.py") if p.name != "__init__.py")


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _shared(tree, *kinds):
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, kinds)
            and isinstance(n.value, ast.Name) and n.value.id in ("srv", "wd")}


def _defined(tree):
    """The functions and classes at the top of a file."""
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def _bound(tree):
    """Every name a file's top level gives a value, including inside its if and try blocks."""
    names, todo = {"__file__"}, list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif not isinstance(node, ast.Lambda):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            todo += ast.iter_child_nodes(node)
    return names


FUNCTIONS = {name: path.stem for path in PARTS for name in _defined(_tree(path)) if name != "register"}
MAIN_NAMES = _bound(_tree(MAIN))
ASSIGNED = set().union(*(_shared(_tree(p), ast.Store) for p in PARTS))


@pytest.mark.parametrize("path", PARTS, ids=lambda p: p.stem)
def test_every_shared_name_exists(path):
    unknown = _shared(_tree(path), ast.Load) - set(FUNCTIONS) - MAIN_NAMES - ASSIGNED
    assert not unknown, f"{path.name} uses names nothing defines: {sorted(unknown)}"


def test_no_two_parts_define_the_same_function():
    names = [name for p in PARTS for name in _defined(_tree(p)) if name != "register"]
    assert sorted({n for n in names if names.count(n) > 1}) == []


def test_nothing_replaces_a_parts_function():
    """They call each other by the server's names, so a clash would redirect every caller."""
    assert not ASSIGNED & set(FUNCTIONS)
    imported = {a.name for n in _tree(MAIN).body if isinstance(n, ast.ImportFrom)
                and (n.module or "").startswith("stt.server.") for a in n.names}
    assert (MAIN_NAMES & set(FUNCTIONS)) <= imported


@pytest.mark.parametrize("path", WATCHDOG_PARTS, ids=lambda p: p.stem)
def test_every_shared_watchdog_name_exists(path):
    known = _bound(_tree(WATCHDOG)).union(*(_defined(_tree(p)) for p in WATCHDOG_PARTS))
    unknown = _shared(_tree(path), ast.Load) - known
    assert not unknown, f"{path.name} uses names nothing defines: {sorted(unknown)}"


@pytest.mark.parametrize("path", PARTS + WATCHDOG_PARTS, ids=lambda p: p.stem)
def test_nothing_shared_is_read_while_importing(path):
    """``srv`` is None until bind() runs, so a default argument or a constant cannot use it."""
    early = []
    for node in _tree(path).body:
        parts = [node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parts = [*node.args.defaults, *node.args.kw_defaults, *node.decorator_list]
        elif isinstance(node, ast.ClassDef):
            parts = [*node.bases, *node.decorator_list,
                     *(n for n in node.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))]
        early += [n for part in parts if part is not None for n in _shared(part, ast.Load)]
    assert not early


def test_every_part_is_listed():
    for path in PARTS + WATCHDOG_PARTS:
        listed = path.with_name("__init__.py").read_text(encoding="utf-8")
        assert listed.count(f"    {path.stem},\n") == 2, f"{path.stem} is missing from its __init__.py"


@pytest.mark.parametrize("holder", ["run", "worker"])
def test_every_live_session_value_is_set_somewhere(holder):
    """The live loop's stages share values as ``run.x`` and ``worker.x``; a typo would be a new one."""
    read, written = set(), set()
    for path in PARTS:
        if not path.stem.startswith("live_"):
            continue
        for n in ast.walk(_tree(path)):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == holder:
                (written if isinstance(n.ctx, ast.Store) else read).add(n.attr)
    assert read and read <= written, sorted(read - written)


def test_a_live_value_that_was_never_set_is_a_name_error():
    """Closing a session that failed to start catches NameError, as it did when these were variables."""
    from stt.server.live_worker import LiveValues
    with pytest.raises(NameError):
        _ = LiveValues().pending_remainder
