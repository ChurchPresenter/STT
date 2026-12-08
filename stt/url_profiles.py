"""Links for the saved display profiles (URL builder).

A profile link redirects to a spelled-out ``/?...`` URL. Two extra parameters
let a screen that is already open notice a later change: ``follow`` is the short
link it came from and ``rev`` identifies the settings it was given
(static/follow-profile.js compares them).
"""

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional


def revision(params: Mapping[str, Any]) -> str:
    """A short fingerprint of a profile's settings, independent of key order."""
    canonical = json.dumps(dict(params), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def find(profiles: List[Dict[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """The profile called ``name``, ignoring case and surrounding space."""
    target = (name or "").strip().lower()
    return next((p for p in profiles if p["name"].strip().lower() == target), None)


def link_params(params: Mapping[str, Any], follow: str) -> Dict[str, Any]:
    """The query parameters a redirect to ``follow``'s settings should carry."""
    return {**params, "follow": follow, "rev": revision(params)}
