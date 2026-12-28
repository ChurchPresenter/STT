"""Who may do what: sign-in sessions, paired machines and the check every request passes.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import secrets
import time
from datetime import datetime, timedelta

from stt import (
    pair_tokens as _pair_tokens_mod,
    repeat_filter as _repeat_filter,
    request_log as _request_log,
    request_origin,
)
from stt.coercion import coerce_int
from stt.http_params import merge_request_params, parse_json_body as _parse_json_body

srv: Any = None


def _is_trusted_translation_client(ip):
    """Whether ``ip`` is on the paired list. Address only — see _paired_client_ok."""
    return ip in srv._trusted_translation_clients


def _pair_token_grace_ips():
    """Addresses still inside the re-claim window, dropping the expired ones."""
    now = time.time()
    with srv._pair_token_grace_lock:
        for ip in [ip for ip, expiry in srv._pair_token_grace.items() if expiry <= now]:
            del srv._pair_token_grace[ip]
        return set(srv._pair_token_grace)


def _pair_tokens():
    """Fingerprint -> address, for the tokens this machine has handed out."""
    stored = srv.config.get("live_translation", {}).get("trusted_client_tokens")
    return dict(stored) if isinstance(stored, dict) else {}


def _save_pair_tokens(tokens):
    """Persist the token store."""
    srv.config.setdefault("live_translation", {})["trusted_client_tokens"] = dict(tokens)
    srv.save_config(srv.config)


def _paired_client_ok(ip=None):
    """Whether the request in hand may act as the paired Machine A.

    The bearer token pairing handed out is the real answer; a machine that has
    not been given one yet is still recognised by address, which is what lets an
    older build keep working until it updates (see stt/pair_tokens). A token
    arriving from a new address moves the pairing to that address, so a machine
    that changed IP does not have to be paired again.
    """
    client_ip = srv.request.remote_addr if ip is None else ip
    tokens = _pair_tokens()
    decision = _pair_tokens_mod.authorize(
        tokens, srv._trusted_translation_clients, client_ip,
        _pair_tokens_mod.parse_bearer(srv.request.headers.get("Authorization")) if ip is None else None,
    )
    if decision.authorized and decision.rebind_from:
        _rebind_trusted_client(decision.rebind_from, client_ip)
    if not decision.authorized:
        _log_pair_refusal(client_ip, decision.reason)
    return decision.authorized


def _log_pair_refusal(client_ip, reason):
    """Say out loud why a would-be paired machine was turned away.

    The reason never goes back over HTTP — telling an unauthenticated caller
    which half of the check it failed is a gift to whoever is guessing. But
    discarding it entirely meant B could refuse its own paired A on every call
    and no log anywhere said so: the machine looked simply unreachable, and
    finding the truth took a packet-level diagnosis across both boxes. So it is
    written here, where only the operator can read it, and thinned through the
    same suppressor as refused HTTP so a peer that retries cannot flood the log.
    """
    try:
        if srv._pair_refusal_log_filter.decide((client_ip, reason)).log:
            print(f"[PAIR] Refused {client_ip}: {reason}")
    except Exception:
        pass  # a diagnostic must never be the thing that breaks a request


def _rebind_trusted_client(old_ip, new_ip):
    """Follow a paired machine to a new address, keeping what we knew about it."""
    if not new_ip or old_ip == new_ip:
        return
    srv._trusted_translation_clients.discard(old_ip)
    srv._trusted_translation_clients.add(new_ip)
    live = srv.config.setdefault("live_translation", {})
    trusted = live.setdefault("trusted_clients", [])
    if old_ip in trusted:
        trusted.remove(old_ip)
    if new_ip not in trusted:
        trusted.append(new_ip)
    port = srv._translation_client_ports.get(old_ip)
    _forget_client_port(old_ip)
    if port:
        _remember_client_port(new_ip, port, persist=False)
    live["trusted_client_tokens"] = _pair_tokens_mod.rebind(_pair_tokens(), old_ip, new_ip)
    srv.save_config(srv.config)
    print(f"[PAIR] Paired machine moved from {old_ip} to {new_ip}")


def _add_trusted_client(ip, port=None):
    srv._trusted_translation_clients.add(ip)
    if "live_translation" not in srv.config:
        srv.config["live_translation"] = {}
    trusted = srv.config["live_translation"].setdefault("trusted_clients", [])
    if ip not in trusted:
        trusted.append(ip)
    if port:
        _remember_client_port(ip, port, persist=False)
    srv.save_config(srv.config)


def _forget_client_port(ip):
    """Drop a client's stored UI port when it is unpaired."""
    srv._translation_client_ports.pop(ip, None)
    stored = srv.config.get("live_translation", {}).get("trusted_client_ports")
    if isinstance(stored, dict) and stored.pop(ip, None) is not None:
        srv.save_config(srv.config)


def _remember_client_port(ip, port, persist=True):
    """Record where a paired client's own UI lives, so we can link back to it.

    Learned at pairing and refreshed by the heartbeat. Stored in its own config
    map rather than folded into trusted_clients, which is a plain list of IPs
    that older configs and _is_trusted_translation_client both rely on.
    """
    port = coerce_int(port, 0, lo=1, hi=65535)
    if not port:
        return
    srv._translation_client_ports[ip] = port
    stored = srv.config.setdefault("live_translation", {}).setdefault("trusted_client_ports", {})
    if stored.get(ip) != port:
        stored[ip] = port
        if persist:
            srv.save_config(srv.config)


def _register_translation_client(ip, port=None):
    with srv._translation_clients_lock:
        srv._translation_clients[ip] = time.time()
        if port:
            srv._translation_client_ports[ip] = port


def _ensure_server_password():
    """Give an install with password login and no password a random one, and say what it is."""
    auth = srv.config.get("web_server", {}).get("password_auth", {})
    if not auth.get("enabled", False) or auth.get("password", ""):
        return
    import secrets
    import string
    alphabet = string.ascii_letters + string.digits
    auth["password"] = "".join(secrets.choice(alphabet) for _ in range(12))
    srv.save_config(srv.config)

    print("=" * 80)
    print("[AUTH] Password authentication enabled with auto-generated password:")
    print(f"[AUTH] Password: {auth['password']}")
    print("[AUTH] Save this password to access settings from non-whitelisted IPs.")
    print("[AUTH] You can change it on the Server Settings page.")
    print("=" * 80)


def generate_session_token():
    """Generate a secure random session token"""
    import secrets
    return secrets.token_urlsafe(32)


def cleanup_expired_sessions():
    """Remove expired sessions from the auth_sessions dict"""
    now = datetime.now()
    with srv.auth_sessions_lock:
        expired = [token for token, data in srv.auth_sessions.items() if data["expires"] < now]
        for token in expired:
            del srv.auth_sessions[token]
        if expired:
            print(f"[AUTH] Cleaned up {len(expired)} expired sessions")


def _control_params(keep_blank=False):
    """Request parameters for an endpoint, from wherever the client sent them.

    Thin wrapper over stt.http_params.merge_request_params: a show-control system
    may send a JSON body, a form body, or a query string, and rejecting two of the
    three looks to the operator like a button that did nothing. Precedence is
    JSON > form > query.

    ``keep_blank=False`` (switch endpoints) treats a blank value as "not sent", so
    a surface posting a fixed field set on every press can't blank a live setting.
    ``keep_blank=True`` (settings endpoints) keeps blanks, because an empty string
    is how those clear a field.

    Do NOT use this on a route that merges the body wholesale into config — it
    unions the query string in, and a URL can carry ?key=<access_token>, which
    would be persisted as a config key. /api/config reads its JSON directly for
    exactly that reason.
    """
    body = srv.request.get_json(silent=True)
    if body is None and not srv.request.form:
        # Well-formed JSON under the wrong Content-Type: Flask's get_json returns
        # None and request.form stays empty (it only parses form content types),
        # so the body is invisible and the route would 400 as though nothing was
        # sent. Read it off the raw bytes as a last resort.
        try:
            body = _parse_json_body(srv.request.get_data(as_text=True))
        except Exception:
            body = None
    return merge_request_params(body, srv.request.form, srv.request.args, keep_blank=keep_blank)


def _support_token():
    """The support token this request carries, from its header or cookie."""
    return srv.request.headers.get("X-Support-Token") or srv.request.cookies.get("support_session") or ""


def _request_origin():
    """Where this request came from (local / lan / tunnel) and its real client IP.

    Cached per request: check_ip_whitelist, the access log and the after_request
    hook all want it, and re-reading headers three times invites them to drift.
    """
    origin = getattr(srv.g, "_request_origin", None)
    if origin is None:
        origin = request_origin.classify(srv.request.remote_addr, srv.request.headers)
        try:
            srv.g._request_origin = origin
        except Exception:  # pragma: no cover - outside an app context
            pass
    return origin


def check_ip_whitelist():
    """Check if the client IP is in the whitelist or has a valid password session"""
    # A demo binds to loopback and holds no real data — every page is meant to be
    # walked through. Granting here also covers Socket.IO, which authorises through
    # this same function.
    if srv.DEMO:
        return True

    import ipaddress

    # A support session's token grants what its level allows, and only while the operator
    # has the session open. Checked first so a helper never needs the admin password.
    try:
        _tok = _support_token()
        if _tok and srv._support_sessions.authorize(
                _tok, _request_origin().client_ip, srv.request.method, srv.request.path):
            return True
    except RuntimeError:
        pass  # no request context (a background caller): nothing to authorise

    # First check if password authentication is enabled
    password_auth_config = srv.config.get("web_server", {}).get("password_auth", {})
    password_auth_enabled = password_auth_config.get("enabled", False)
    access_token = str(srv.config.get("web_server", {}).get("access_token", "") or "")

    # A tunnelled request reaches us from our own loopback, so neither the
    # localhost shortcut nor an empty whitelist may speak for it. Only a password
    # session does. See stt/request_origin for why the CF headers can be believed.
    origin = _request_origin()
    transport_trusted = request_origin.is_trusted_transport(origin)

    # A request carrying ?key=<access_token> is granted directly, so a
    # non-whitelisted device (or an OBS/display source that can't use the login
    # page) can embed auth in the URL. _mint_access_token_cookie (after_request)
    # then sets a session cookie so the rest of that browser session works
    # without re-passing the key. Empty token = disabled.
    #
    # Not honoured over the tunnel: a URL key would travel in links, browser
    # history and screenshots, and the public surface is exactly where that
    # leaks. Password login only from there.
    if access_token and transport_trusted:
        provided_key = srv.request.args.get("key", "")
        if provided_key and secrets.compare_digest(provided_key, access_token):
            return True

    # Check for a valid session token (from password login OR a minted
    # access-token session) via cookie or Authorization header. A tunnelled
    # caller must get here — it is the only door left open to it.
    if password_auth_enabled or access_token or origin.is_tunnelled:
        # Check cookie first
        session_token = srv.request.cookies.get("auth_session")

        # Fallback to Authorization header
        if not session_token:
            auth_header = srv.request.headers.get("Authorization")
            if auth_header and auth_header.startswith("Bearer "):
                session_token = auth_header[7:]  # Remove "Bearer " prefix

        # Validate session token
        if session_token:
            cleanup_expired_sessions()  # Clean up expired sessions
            with srv.auth_sessions_lock:
                session_data = srv.auth_sessions.get(session_token)
                if session_data:
                    # Check if session is still valid
                    if session_data["expires"] > datetime.now():
                        # Check if IP matches (prevent session hijacking).
                        # origin.client_ip, not remote_addr: every tunnelled
                        # session would otherwise bind to 127.0.0.1, which is
                        # the same value for every visitor — no protection at all.
                        if session_data["ip"] == origin.client_ip:
                            return True
                        else:
                            print(f"[AUTH WARNING] Session token used from different IP: {origin.client_ip} != {session_data['ip']}")
                    else:
                        # Session expired, remove it
                        del srv.auth_sessions[session_token]

    # Past this point access is granted on the caller's address alone, which a
    # tunnelled request must never get: its address is our loopback.
    if not transport_trusted:
        return False

    whitelist = srv.config.get("web_server", {}).get("settings_ip_whitelist", [])

    # If whitelist is empty, allow all
    if not whitelist:
        return True

    client_ip = srv.request.remote_addr

    # Always allow localhost variations
    localhost_ips = ["127.0.0.1", "::1", "localhost"]
    if client_ip in localhost_ips:
        return True

    # Check whitelist (supports both exact IPs and CIDR ranges)
    try:
        client_ip_obj = ipaddress.ip_address(client_ip)

        for entry in whitelist:
            entry = entry.strip()
            if not entry or entry.startswith("#"):  # Skip comments
                continue

            try:
                # Check if entry is a CIDR range (contains /)
                if "/" in entry:
                    network = ipaddress.ip_network(entry, strict=False)
                    if client_ip_obj in network:
                        return True
                else:
                    # Exact IP match
                    if client_ip == entry:
                        return True
            except ValueError:
                # Invalid entry, skip it
                print(f"[WARNING] Invalid IP whitelist entry: {entry}")
                continue

        return False
    except ValueError:
        # Invalid client IP format
        print(f"[WARNING] Invalid client IP format: {client_ip}")
        return False


def _access_log_start_timer():
    """Stamp a monotonic start time so the after_request hook can report the
    request duration. Best-effort — never breaks a request."""
    try:
        srv.g._access_log_t0 = time.perf_counter()
    except Exception:
        pass


def _note_access_detail(detail):
    """Attach a short summary to this request's access-log row.

    Routes opt in and pass only a curated description of what they did — never the
    raw parameter map, which can contain ?key=<access_token> picked up from the
    query string. That is the same reason the hook below drops query strings.

    Exists so a control-surface press is self-explaining afterwards: the row alone
    shows whether the request arrived, what it asked for, and whether anything
    actually changed. Best-effort — never breaks a request."""
    try:
        srv.g._access_log_detail = str(detail)[:300]
    except Exception:
        pass


def _refusal_log_verdict(path, status, ip):
    """Whether to write this row, given how often the same client has seen it.

    A page open on a machine that is not whitelisted is refused every time it
    polls, forever — 60 rows an hour, each one displacing a real request inside
    the log's row cap. The first few are kept, then one per cooldown carrying the
    count of what it stands for, so the flood is still visible in a line rather
    than in six hundred.
    """
    if status not in srv._REFUSAL_STATUSES:
        return _repeat_filter.Verdict(True)
    return srv._refusal_log_filter.decide((ip, srv.request.method, path, status))


def _access_log_record(response):
    """Log the request (tagged web vs api). Skips static assets and socket.io
    transport frames — WebSocket traffic is logged via the socket handlers.
    Best-effort — never breaks a response.

    The query string is deliberately dropped: it can carry ?key=<access_token>,
    which must not be written to the log. Routes that want context in the row
    call _note_access_detail() with a curated summary instead.

    A refusal repeated by the same client is thinned to a heartbeat row — see
    _refusal_log_verdict."""
    try:
        if srv.request_logger is not None and srv._access_log_enabled():
            path = srv.request.path or ""
            if not (path.startswith("/static/") or path.startswith("/socket.io/")
                    or (srv._access_log_skip_polling() and path in srv.POLLING_LOG_PATHS)):
                origin = _request_origin()
                # Thin repeats per real visitor: over the tunnel every caller
                # shares remote_addr 127.0.0.1, so one noisy client would
                # suppress everyone else's rows.
                verdict = _refusal_log_verdict(path, response.status_code, origin.client_ip)
                if not verdict.log:
                    return response
                t0 = getattr(srv.g, "_access_log_t0", None)
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2) if t0 is not None else None
                detail = getattr(srv.g, "_access_log_detail", None)
                if verdict.suppressed:
                    repeats = f"+{verdict.suppressed} identical since the last row"
                    detail = f"{detail} ({repeats})" if detail else repeats
                if origin.ray_id:
                    # Cloudflare's own request id — what makes a row traceable
                    # back to their logs if something needs chasing.
                    detail = f"{detail}; ray={origin.ray_id}" if detail else f"ray={origin.ray_id}"
                srv.request_logger.log(
                    source=_request_log.classify_source(path),
                    kind=_request_log.KIND_HTTP,
                    method=srv.request.method,
                    path=path,
                    status=response.status_code,
                    ip=origin.client_ip,
                    origin=origin.kind,
                    user_agent=srv.request.headers.get("User-Agent"),
                    duration_ms=duration_ms,
                    detail=detail,
                )
    except Exception:
        pass  # request logging must never break a response
    return response


def _mint_access_token_cookie(response):
    """Turn a valid ?key=<access_token> request into a browser session.

    A display/OBS source (or any device) can embed ?key=<token> in the URL to
    get in; this mints an IP-bound auth_session cookie on that response so the
    page's subsequent requests (assets, socket.io, navigation) authenticate
    without re-passing the key. Best-effort — never breaks a response."""
    try:
        access_token = str(srv.config.get("web_server", {}).get("access_token", "") or "")
        if not access_token or srv.request.cookies.get("auth_session"):
            return response
        # check_ip_whitelist refuses ?key= over the tunnel, so minting a session
        # from one here would reopen exactly the door it closes.
        if not request_origin.is_trusted_transport(_request_origin()):
            return response
        provided_key = srv.request.args.get("key", "")
        if not (provided_key and secrets.compare_digest(provided_key, access_token)):
            return response
        timeout_minutes = int(srv.config.get("web_server", {}).get("password_auth", {})
                              .get("session_timeout_minutes", 60) or 60)
        token = generate_session_token()
        with srv.auth_sessions_lock:
            srv.auth_sessions[token] = {
                "ip": _request_origin().client_ip,
                "expires": datetime.now() + timedelta(minutes=timeout_minutes),
                "created": datetime.now(),
            }
        response.set_cookie("auth_session", token, max_age=timeout_minutes * 60,
                            httponly=True, samesite="Strict")
    except Exception:
        pass  # auth-cookie minting must never break a response
    return response


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.before_request(_access_log_start_timer)
    app.after_request(_access_log_record)
    app.after_request(_mint_access_token_cookie)
