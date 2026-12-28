"""Links for the saved display profiles (URL builder).

A profile's page is served at its short link, ``/`` or ``/profile/<name>``, with
the settings inside the page (``for_page``). ``rev`` identifies them, so a screen
that is already open can notice a later change (static/follow-profile.js).

Short links used to redirect to a spelled-out ``/?...&follow=<link>&rev=<rev>``
address, and screens still have those saved: ``saved_link`` leads them back.
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlencode

_SHORT_LINK = re.compile(r"/(profile/[A-Za-z0-9_\-]+)?")


def revision(params: Mapping[str, Any]) -> str:
    """A short fingerprint of a profile's settings, independent of key order."""
    canonical = json.dumps(dict(params), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def find(profiles: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """The profile called ``name``, ignoring case and surrounding space."""
    target = (name or "").strip().lower()
    return next((p for p in profiles if p["name"].strip().lower() == target), None)


def for_page(params: Mapping[str, Any], follow: str) -> Dict[str, str]:
    """What the page at the short link ``follow`` is given: its settings and their revision."""
    query = urlencode({k: v for k, v in params.items() if v is not None}, doseq=True)
    return {"follow": follow, "rev": revision(params), "query": query}


def saved_link(args: Mapping[str, str]) -> Optional[str]:
    """The short link a spelled-out address came from, or None when it is somebody's own.

    One whose settings were changed by hand no longer matches its ``rev`` and is left alone.
    """
    params = dict(args)
    follow, rev = params.pop("follow", ""), params.pop("rev", "")
    if not rev or not _SHORT_LINK.fullmatch(follow) or revision(params) != rev:
        return None
    return follow
