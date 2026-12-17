"""A time-limited remote-support session, granted by the operator and revocable at any time.

The Cloudflare tunnel publishes the whole site behind the admin password, which is the
wrong thing to hand a helper: the password stays valid afterwards, and it unlocks every
setting. A support session replaces that for the one purpose of getting help:

* The operator starts it, choosing how much to share (``LEVEL_READ`` or ``LEVEL_FULL``)
  and for how long. That produces a one-time code to pass to whoever is helping.
* The helper presents the code, which only creates a *pending request*. Nothing is
  granted until the operator accepts it in the web UI, so a leaked code alone gets nobody
  in. One connection at a time.
* The grant is a random token bound to the helper's address, limited by level, and dead
  at the deadline or the moment the operator stops the session.

``LEVEL_READ`` reaches only a fixed list of GET routes, none of which carries caption
text or credentials. ``LEVEL_FULL`` is everything the admin password reaches, minus the
controls over support itself and the tunnel, so a helper can never extend or re-open their
own access.

Stdlib-only and clock-injectable. The code is stored only as a hash.
"""

from __future__ import annotations

import hashlib
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

LEVEL_READ = "read"
LEVEL_FULL = "full"
LEVELS = (LEVEL_READ, LEVEL_FULL)

#: What a read-only helper may fetch. Status and the diagnostic report only: the report
#: is allowlist-built and never quotes captions (stt/diagnostics.py).
READ_PATHS = frozenset({
    "/api/diagnostics/report",
    "/api/transcription/status",
    "/api/translation/status",
    "/api/health",
    "/api/support/ping",
})

#: A full-access helper may not touch these: they decide whether the helper is still here.
FULL_DENIED_PREFIXES = ("/api/support/", "/api/tunnel/")
FULL_ALLOWED_EXCEPTIONS = frozenset({"/api/support/ping"})

MAX_MINUTES = 240
DEFAULT_MINUTES = 60
PENDING_SECONDS = 300          # an unanswered request lapses
MAX_PENDING = 5
FAIL_LIMIT = 5                 # wrong codes from one address before it is locked out
LOCKOUT_SECONDS = 600

# No 0/O/1/I/L: the code is read aloud or typed from a screenshot.
_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
_CODE_LEN = 8


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_code(raw: str) -> str:
    """Upper-case and drop separators, so ``abcd-2345`` and ``ABCD 2345`` are the same code."""
    return "".join(ch for ch in str(raw or "").upper() if ch.isalnum())


def format_code(code: str) -> str:
    return f"{code[:4]}-{code[4:]}"


class SupportSessions:
    """At most one active session. All methods are thread-safe."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._reset()
        self._fails: Dict[str, Tuple[int, float]] = {}

    # -- state -------------------------------------------------------------

    def _reset(self) -> None:
        self._level: Optional[str] = None
        self._expires = 0.0
        self._code_hash = ""
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._token_hash = ""
        self._token_ip = ""
        self._token_delivered = False
        self._connected_at = 0.0
        self._connected_ip = ""
        self._granted_id = ""

    def _active(self, now: float) -> bool:
        if self._level is None:
            return False
        if now >= self._expires:
            self._reset()
            return False
        return True

    def _prune_pending(self, now: float) -> None:
        for rid in [r for r, p in self._pending.items()
                    if p["state"] == "pending" and now - p["created"] > PENDING_SECONDS]:
            self._pending[rid]["state"] = "expired"

    # -- operator side -----------------------------------------------------

    def start(self, level: str, minutes: float = DEFAULT_MINUTES) -> Tuple[str, float]:
        """Begin a session, replacing any earlier one. Returns (display code, expiry epoch)."""
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        minutes = max(1.0, min(float(minutes), float(MAX_MINUTES)))
        code = "".join(secrets.choice(_ALPHABET) for _ in range(_CODE_LEN))
        with self._lock:
            self._reset()
            self._level = level
            self._expires = self._clock() + minutes * 60.0
            self._code_hash = _hash(code)
            return format_code(code), self._expires

    def stop(self) -> bool:
        """End the session now and revoke every token. True if one was active."""
        with self._lock:
            was = self._active(self._clock())
            self._reset()
            return was

    def decide(self, request_id: str, accept: bool) -> bool:
        """Accept or deny a pending request. Accepting also ends any earlier grant."""
        with self._lock:
            now = self._clock()
            if not self._active(now):
                return False
            self._prune_pending(now)
            req = self._pending.get(request_id)
            if req is None or req["state"] != "pending":
                return False
            if not accept:
                req["state"] = "denied"
                return True
            token = secrets.token_urlsafe(32)
            req["state"] = "accepted"
            req["token"] = token
            self._token_hash = _hash(token)
            self._token_ip = req["ip"]
            self._token_delivered = False
            self._connected_at = now
            self._connected_ip = req["ip"]
            self._granted_id = request_id
            return True

    def status(self) -> Dict[str, Any]:
        """What the operator's page shows. Never contains the code or a token."""
        with self._lock:
            now = self._clock()
            if not self._active(now):
                return {"active": False}
            self._prune_pending(now)
            pending: List[Dict[str, Any]] = [
                {"id": rid, "ip": p["ip"], "age_seconds": int(now - p["created"])}
                for rid, p in self._pending.items() if p["state"] == "pending"]
            return {
                "active": True,
                "level": self._level,
                "expires_at": self._expires,
                "seconds_left": int(self._expires - now),
                "connected": bool(self._token_hash),
                "connected_ip": self._connected_ip if self._token_hash else "",
                "connected_since": self._connected_at if self._token_hash else 0,
                "pending": pending,
            }

    # -- helper side -------------------------------------------------------

    def request_access(self, raw_code: str, client_ip: str) -> Tuple[str, Any]:
        """Present the code. Returns ``(outcome, value)``.

        ``("ok", request_id)`` — a pending request now waits for the operator.
        ``("locked", seconds)`` — too many wrong codes from this address.
        ``("busy", None)`` — someone is already connected or too many are waiting.
        ``("invalid", None)`` — no session or a wrong code; deliberately not told apart.
        """
        with self._lock:
            now = self._clock()
            count, until = self._fails.get(client_ip, (0, 0.0))
            if until > now:
                return "locked", int(until - now) + 1
            code = normalize_code(raw_code)
            if (not self._active(now) or len(code) != _CODE_LEN
                    or not secrets.compare_digest(_hash(code), self._code_hash)):
                count += 1
                self._fails[client_ip] = ((0, now + LOCKOUT_SECONDS) if count >= FAIL_LIMIT
                                          else (count, 0.0))
                return "invalid", None
            self._fails.pop(client_ip, None)
            self._prune_pending(now)
            waiting = [p for p in self._pending.values() if p["state"] == "pending"]
            if self._token_hash or len(waiting) >= MAX_PENDING:
                return "busy", None
            rid = secrets.token_hex(8)
            self._pending[rid] = {"ip": client_ip, "created": now, "state": "pending", "token": ""}
            return "ok", rid

    def poll(self, request_id: str, client_ip: str) -> Dict[str, Any]:
        """The helper's view of its request. The token is handed over once, on acceptance."""
        with self._lock:
            now = self._clock()
            if not self._active(now):
                return {"state": "expired"}
            self._prune_pending(now)
            req = self._pending.get(request_id)
            if req is None or req["ip"] != client_ip:
                return {"state": "unknown"}
            if req["state"] == "accepted" and request_id == self._granted_id:
                if not self._token_delivered:
                    self._token_delivered = True
                    return {"state": "accepted", "token": req["token"],
                            "level": self._level, "expires_at": self._expires}
                return {"state": "connected"}
            return {"state": "denied" if req["state"] == "accepted" else req["state"]}

    def authorize(self, token: str, client_ip: str, method: str, path: str) -> bool:
        """Whether this request may go through on the strength of a support token."""
        if not token:
            return False
        with self._lock:
            now = self._clock()
            if not self._active(now) or not self._token_hash:
                return False
            if not secrets.compare_digest(_hash(token), self._token_hash):
                return False
            if client_ip != self._token_ip:
                return False
            if self._level == LEVEL_READ:
                return method.upper() in ("GET", "HEAD") and path in READ_PATHS
            if path in FULL_ALLOWED_EXCEPTIONS:
                return True
            return not path.startswith(FULL_DENIED_PREFIXES)
