"""A page's template with its parts put back in, for tests that read the source."""
import re
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
PART = re.compile(r'^\{% include "(parts/[^"]+)" %\}$', re.M)


def page_source(path):
    return PART.sub(lambda m: (TEMPLATES / m.group(1)).read_text(encoding="utf-8").rstrip("\n"),
                    path.read_text(encoding="utf-8"))
