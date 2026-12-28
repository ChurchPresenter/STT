"""The long pages are outlines that include their parts from templates/parts."""
import re

import pytest
from template_source import PART, TEMPLATES, page_source

PAGES = sorted(TEMPLATES.glob("*.html"))
PARTS = sorted(p for p in (TEMPLATES / "parts").rglob("*") if p.is_file())


def test_every_part_is_used_exactly_once():
    used = [name for page in PAGES for name in PART.findall(page.read_text(encoding="utf-8"))]
    assert sorted(used) == sorted(p.relative_to(TEMPLATES).as_posix() for p in PARTS)


@pytest.mark.parametrize("path", PARTS, ids=lambda p: p.relative_to(TEMPLATES / "parts").as_posix())
def test_a_part_has_no_block_of_its_own(path):
    """A page cannot fill in a block that sits inside an included file; it would silently stay empty."""
    assert not re.search(r"\{%-?\s*(block|extends)\b", path.read_text(encoding="utf-8"))


def test_a_page_is_read_whole():
    source = page_source(TEMPLATES / "model-manager.html")
    assert "parts/" not in source and "function loadModelManager" in source

