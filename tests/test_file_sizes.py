"""No source file grows past 1,000 lines of code, the limit ChurchPresenter uses for a class.

Comments and blank lines do not count, so nobody saves space by explaining less.
"""
import io
import tokenize
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LIMIT = 1000
# Lists of data rather than code: one entry per language, and recorded replies for the demo.
DATA = {"stt/nllb_catalog.py", "stt/demo_fixtures.py"}
SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
PYTHON = [REPO / "speech_to_text.py", *sorted((REPO / "stt").rglob("*.py"))]
PAGES = sorted(p for p in (REPO / "templates").rglob("*") if p.is_file())


def code_lines(text):
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type not in SKIP:
            lines.update(range(token.start[0], token.end[0] + 1))
    return len(lines)


def test_only_code_is_counted():
    assert code_lines("# why\n\nx = 1\ny = (\n    2)\n") == 3


@pytest.mark.parametrize("path", PYTHON, ids=lambda p: p.relative_to(REPO).as_posix())
def test_a_python_file_stays_under_the_limit(path):
    if path.relative_to(REPO).as_posix() not in DATA:
        assert code_lines(path.read_text(encoding="utf-8")) <= LIMIT, "split it by subject; see AGENTS.md"


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.relative_to(REPO).as_posix())
def test_a_template_file_stays_under_the_limit(path):
    assert len(path.read_text(encoding="utf-8").splitlines()) <= LIMIT, "move a part to templates/parts"
