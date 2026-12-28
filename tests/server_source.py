"""The whole server as one source text, for tests that read it rather than import it.

speech_to_text.py cannot be imported by a test, and its working parts in stt/server take their
shared state from it through ``srv`` (see stt/server/__init__.py). This puts the parts back:
``srv.x`` becomes ``x`` (and so do the live loop's ``run.x`` and ``worker.x``), with the ``global`` line that assigning it needs, and each route gets
its decorator again. So a test can extract a function, or look for a line, wherever it lives.
"""
import ast
import functools
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _registered(tree):
    """``{function: [decorator, ...]}``, outermost first, from a part's ``register``."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "register":
            for line in node.body:
                call = getattr(line, "value", None)
                if isinstance(call, ast.Call) and len(call.args) == 1 and isinstance(call.args[0], ast.Name):
                    found.setdefault(call.args[0].id, []).insert(0, call.func)
    return found


def _assigning(node):
    """The functions, nested ones included, that assign a shared name themselves."""
    for child in ast.walk(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = {id(n) for sub in ast.walk(child) if sub is not child
                     and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(sub)}
            own = sorted({n.attr for n in ast.walk(child) if id(n) not in inner and isinstance(n, ast.Attribute)
                          and isinstance(n.ctx, (ast.Store, ast.Del))
                          and isinstance(n.value, ast.Name) and n.value.id == "srv"})
            if own:
                yield child, own


def part_source(path):
    """One stt/server module, written as it would read inside speech_to_text.py."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.split("\n")
    before = {}
    for node, names in _assigning(tree):
        body = node.body
        first = body[1] if len(body) > 1 and isinstance(body[0], ast.Expr) and isinstance(
            body[0].value, ast.Constant) else body[0]
        if ast.unparse(first).startswith("if srv.DEMO:") and first is not body[-1]:
            first = body[body.index(first) + 1]  # The demo's guard stays first; see stt/demo_guard.py.
        at = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
        before[at] = " " * first.col_offset + "global " + ", ".join(names)
    for name, decorators in _registered(tree).items():
        node = next(n for n in tree.body if getattr(n, "name", None) == name)
        at = min([node.lineno] + [d.lineno for d in node.decorator_list])
        before[at] = "\n".join("@" + re.sub(r"\n    ", "\n", ast.get_source_segment(text, d)) for d in decorators)
    out = []
    for number, line in enumerate(lines, 1):
        if number in before:
            out.append(before[number])
        out.append(line)
    shared = r"\b(?:srv|run|worker)\.(?=[A-Za-z_])" if path.name.startswith("live_") else r"\bsrv\.(?=[A-Za-z_])"
    return re.sub(shared, "", "\n".join(out).replace("vars(srv)", "globals()"))


@functools.lru_cache(maxsize=None)
def server_source():
    parts = sorted((REPO / "stt" / "server").glob("*.py"))
    return "\n\n".join([(REPO / "speech_to_text.py").read_text(encoding="utf-8")]
                       + [part_source(p) for p in parts if p.name != "__init__.py"])
