"""The parts of the server reach shared state as ``srv.name``, which no linter can check.

A misspelt one would only fail when that line runs, which may be in the middle of a service.
So every name is checked here against what speech_to_text.py and the parts define.
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MAIN = REPO / "speech_to_text.py"
PARTS = sorted(p for p in (REPO / "stt" / "server").glob("*.py") if p.name != "__init__.py")


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _shared(tree, *kinds):
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, kinds)
            and isinstance(n.value, ast.Name) and n.value.id == "srv"}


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


@pytest.mark.parametrize("path", PARTS, ids=lambda p: p.stem)
def test_nothing_shared_is_read_while_importing(path):
    """``srv`` is None until bind() runs, so a default argument or a constant cannot use it."""
    early = []
    for node in _tree(path).body:
        parts = [node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parts = [*node.args.defaults, *node.args.kw_defaults, *node.decorator_list]
        elif isinstance(node, ast.ClassDef):
            parts = [*node.bases, *node.decorator_list]
        early += [n for part in parts if part is not None for n in _shared(part, ast.Load)]
    assert not early


def test_every_part_is_listed():
    text = (REPO / "stt" / "server" / "__init__.py").read_text(encoding="utf-8")
    for path in PARTS:
        assert text.count(f"    {path.stem},\n") == 2, f"{path.stem} is missing from stt/server/__init__.py"
