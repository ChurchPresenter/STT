"""The login, tunnel and remote-support routes.

Moved out of speech_to_text.py unchanged. Who may do what is still decided in one place
there, ``check_ip_whitelist``; the login sessions, the support session and the tunnel
process also stay with the server, which uses all three outside these routes.

``Host`` names what these routes use of the server. Flask is imported when they are
registered, so ``stt`` still imports with the standard library alone.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Optional

from stt import config_secrets as _config_secrets
from stt import support_session as _support_session
from stt import tunnel as tunnel_mod
from stt.coercion import coerce_bool, coerce_int
from stt.server_port import DEFAULT_PORT as _DEFAULT_PORT


@dataclass(frozen=True)
class Host:
    """What the routes use of the server they run in."""

    config: Callable[[], Dict[str, Any]]
    save_config: Callable[[Dict[str, Any]], Any]
    state_get: Callable[..., Any]
    check_ip_whitelist: Callable[[], bool]
    control_params: Callable[..., Dict[str, Any]]
    request_origin: Callable[[], Any]
    note_access_detail: Callable[[str], Any]
    #: Login sessions, shared with the access check. The server never replaces the dict.
    auth_sessions: Dict[str, Dict[str, Any]]
    auth_sessions_lock: Any
    generate_session_token: Callable[[], str]
    support_sessions: _support_session.SupportSessions
    get_tunnel: Callable[[], Any]
    tunnel_config: Callable[[], Dict[str, Any]]
    tunnel_bin_dir: Callable[[], str]
    resolve_cloudflared: Callable[[str], Optional[str]]
    download: Callable[..., str]
    #: When transcription last stopped, for the auto-stop countdown.
    idle_since: Callable[[], Optional[float]]


def register(app: Any, host: Host) -> None:
    """Add the routes to ``app``."""
    from flask import jsonify, request

    save_config = host.save_config
    _ts_get = host.state_get
    check_ip_whitelist = host.check_ip_whitelist
    _control_params = host.control_params
    _request_origin = host.request_origin
    _note_access_detail = host.note_access_detail
    auth_sessions = host.auth_sessions
    auth_sessions_lock = host.auth_sessions_lock
    generate_session_token = host.generate_session_token
    _support_sessions = host.support_sessions
    _get_tunnel = host.get_tunnel
    _tunnel_config = host.tunnel_config
    _tunnel_bin_dir = host.tunnel_bin_dir
    _resolve_cloudflared = host.resolve_cloudflared
    download_url_to_file = host.download

    # Per-IP login throttle: after LOGIN_MAX_FAILURES wrong passwords, that IP is
    # locked out for LOGIN_LOCKOUT_SECONDS. Bounds online brute-forcing of the
    # configured password. Format: {ip: {"failures": int, "locked_until": datetime}}
    _login_attempts: Dict[str, Dict[str, Any]] = {}
    _login_attempts_lock = threading.Lock()
    LOGIN_MAX_FAILURES = 5
    LOGIN_LOCKOUT_SECONDS = 30
    _first_password_lock = threading.Lock()

    def _replace_shipped_password(auth: Dict[str, Any], chosen: Any) -> Any:
        """The first login from another device sets the server's own password.

        Returns the refusal to send, or None when ``chosen`` is now the password.
        """
        chosen = str(chosen or "").strip()  # as the login page sends it afterwards
        problem = _config_secrets.new_password_problem(chosen) if chosen else (
            "This server still has its original password. Choose a new one to continue.")
        with _first_password_lock:
            if not _config_secrets.is_shipped_password(auth.get("password")):
                return jsonify({"success": False, "error": "Somebody has just set a new password. Log in with that one."}), 409
            if problem:
                return jsonify({"success": False, "needs_new_password": True, "error": problem}), 403
            before, auth["password"] = auth["password"], chosen
            if save_config(host.config()) is False:
                auth["password"] = before  # or it would be gone at the next start
                return jsonify({"success": False, "error": "The new password could not be saved on the server."}), 500
        with auth_sessions_lock:
            auth_sessions.clear()  # nobody who came in on the old password stays
        return None

    @app.route("/api/auth/login", methods=["POST"])
    def password_login() -> Any:
        """Authenticate with password and create a temporary session"""
        try:
            password_auth_config = host.config().get("web_server", {}).get("password_auth", {})

            # Check if password auth is enabled
            if not password_auth_config.get("enabled", False):
                return jsonify({"success": False, "error": "Password authentication is disabled"}), 403

            # Reject early if this IP is currently locked out
            client_ip = _request_origin().client_ip
            with _login_attempts_lock:
                entry = _login_attempts.get(client_ip)
                if entry and entry.get("locked_until") and entry["locked_until"] > datetime.now():
                    retry_after = int((entry["locked_until"] - datetime.now()).total_seconds()) + 1
                    return jsonify({
                        "success": False,
                        "error": "Too many failed attempts. Try again later.",
                    }), 429, {"Retry-After": str(retry_after)}

            # Get password from request
            data = request.get_json()
            provided_password = data.get("password", "")

            if not provided_password:
                return jsonify({"success": False, "error": "Password required"}), 400

            # Get configured password
            configured_password = password_auth_config.get("password", "")

            # If no password configured, reject
            if not configured_password:
                return jsonify({"success": False, "error": "No password configured on server"}), 500

            # Everyone knows the password we used to ship, so from the internet it is no password.
            if _request_origin().is_tunnelled and _config_secrets.is_shipped_password(configured_password):
                return jsonify({"success": False, "error": "This server still has its original password. "
                                "Change it on the Server Settings page, from the server's own network, first."}), 403

            # Verify password (constant-time to avoid leaking length/prefix via timing)
            if not secrets.compare_digest(str(provided_password), str(configured_password)):
                print(f"[AUTH] Failed login attempt from {client_ip}")
                with _login_attempts_lock:
                    rec = _login_attempts.setdefault(client_ip, {"failures": 0, "locked_until": None})
                    rec["failures"] += 1
                    if rec["failures"] >= LOGIN_MAX_FAILURES:
                        rec["locked_until"] = datetime.now() + timedelta(seconds=LOGIN_LOCKOUT_SECONDS)
                        rec["failures"] = 0
                return jsonify({"success": False, "error": "Invalid password"}), 401

            # Password correct — clear any failure record for this IP
            with _login_attempts_lock:
                _login_attempts.pop(client_ip, None)

            # On the local network the shipped password only leads to choosing another
            if _config_secrets.is_shipped_password(configured_password):
                refusal = _replace_shipped_password(password_auth_config, data.get("new_password"))
                if refusal is not None:
                    return refusal
                print(f"[AUTH] Server password set at the first login, from {client_ip}")

            # Password correct - create session
            session_token = generate_session_token()
            timeout_minutes = password_auth_config.get("session_timeout_minutes", 60)
            expires = datetime.now() + timedelta(minutes=timeout_minutes)

            with auth_sessions_lock:
                auth_sessions[session_token] = {
                    "ip": client_ip,
                    "expires": expires,
                    "created": datetime.now()
                }

            print(f"[AUTH] Successful login from {client_ip} ({_request_origin().kind}), session expires in {timeout_minutes} minutes")

            # Return session token
            response = jsonify({
                "success": True,
                "session_token": session_token,
                "expires": expires.isoformat(),
                "timeout_minutes": timeout_minutes
            })

            # Set cookie for browser-based access
            response.set_cookie(
                "auth_session",
                session_token,
                max_age=timeout_minutes * 60,  # in seconds
                httponly=True,  # Prevent JavaScript access
                samesite="Strict"  # CSRF protection
            )

            return response

        except Exception as e:
            print(f"[AUTH ERROR] {e}")
            import traceback
            traceback.print_exc()
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/auth/logout", methods=["POST"])
    def password_logout() -> Any:
        """Logout and invalidate the current session"""
        try:
            # Get session token
            session_token = request.cookies.get("auth_session")
            if not session_token:
                auth_header = request.headers.get("Authorization")
                if auth_header and auth_header.startswith("Bearer "):
                    session_token = auth_header[7:]

            if session_token:
                with auth_sessions_lock:
                    if session_token in auth_sessions:
                        del auth_sessions[session_token]
                        print(f"[AUTH] Logged out session from {request.remote_addr}")

            response = jsonify({"success": True, "message": "Logged out successfully"})

            # Clear cookie
            response.set_cookie("auth_session", "", max_age=0)

            return response

        except Exception as e:
            print(f"[AUTH ERROR] {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    @app.route("/api/auth/status", methods=["GET"])
    def auth_status() -> Any:
        """Check if the current session is authenticated"""
        try:
            is_authenticated = check_ip_whitelist()

            # Get session info if authenticated via password
            session_info = None
            if is_authenticated:
                session_token = request.cookies.get("auth_session")
                if not session_token:
                    auth_header = request.headers.get("Authorization")
                    if auth_header and auth_header.startswith("Bearer "):
                        session_token = auth_header[7:]

                if session_token:
                    with auth_sessions_lock:
                        session_data = auth_sessions.get(session_token)
                        if session_data:
                            session_info = {
                                "authenticated_via": "password",
                                "expires": session_data["expires"].isoformat(),
                                "created": session_data["created"].isoformat()
                            }

            if not session_info and is_authenticated:
                session_info = {
                    "authenticated_via": "ip_whitelist"
                }

            # Determine redirect URL based on authentication
            redirect_url = "/live-settings" if is_authenticated else "/url-builder"

            origin = _request_origin()
            return jsonify({
                "success": True,
                "authenticated": is_authenticated,
                "session": session_info,
                # The real caller, so a tunnel visitor doesn't see our loopback.
                "ip": origin.client_ip,
                "origin": origin.kind,
                "redirect_url": redirect_url
            })

        except Exception as e:
            print(f"[AUTH ERROR] {e}")
            return jsonify({"success": False, "error": str(e)}), 500

    def _install_cloudflared() -> Any:
        """Fetch the official cloudflared build for this platform. Returns its path.

        cloudflared is a system binary, so the dependency sync (pip only) can never
        deliver it; without this every box needs a manual apt/brew step before the
        Start button works. Reuses the app's retrying downloader."""
        def _fetch(url: str, dest: str) -> None:
            outcome = download_url_to_file(url, dest, log=lambda m: print(f"[TUNNEL] {m}"))
            if outcome != "ok":
                raise RuntimeError(f"download {outcome}")

        print("[TUNNEL] cloudflared not installed - fetching the official build...")
        path = tunnel_mod.install_cloudflared(_tunnel_bin_dir(), _fetch)
        print(f"[TUNNEL] Installed cloudflared at {path}")
        return path

    def _tunnel_status_payload() -> Any:
        """Status plus the context the settings page needs to render the card."""
        status = _get_tunnel().status()
        status["success"] = True
        status["auto_stop_seconds"] = coerce_int(
            _tunnel_config().get("auto_stop_seconds"), tunnel_mod.DEFAULT_AUTO_STOP_SECONDS, lo=0
        )
        status["binary"] = _tunnel_config().get("binary", "cloudflared")
        status["protocol"] = _tunnel_config().get("protocol", tunnel_mod.PROTOCOL_AUTO)
        status["auto_stop_enabled"] = bool(_tunnel_config().get("auto_stop_enabled", True))
        # Without password auth nobody can authenticate over the tunnel, so it would
        # serve only the open caption display — worth saying before they press Start.
        status["password_auth_enabled"] = bool(
            host.config().get("web_server", {}).get("password_auth", {}).get("enabled", False)
        )
        # Seconds until the auto-stop fires, so the UI can count down instead of
        # the tunnel vanishing unannounced. None when nothing is pending.
        idle_since = host.idle_since()
        if (
            status["auto_stop_enabled"]
            and status["status"] == tunnel_mod.STATUS_RUNNING
            and idle_since is not None
            and not _ts_get("running", False)
        ):
            remaining = status["auto_stop_seconds"] - (time.time() - idle_since)
            status["auto_stop_in"] = max(0, round(remaining))
        else:
            status["auto_stop_in"] = None
        return status

    @app.route("/api/tunnel/status", methods=["GET"])
    def tunnel_status() -> Any:
        """Current tunnel state, URL and pending auto-stop."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        return jsonify(_tunnel_status_payload())

    @app.route("/api/tunnel/settings", methods=["POST"])
    def tunnel_settings() -> Any:
        """Update tunnel settings (auto-stop on/off, delay, cloudflared path).

        Saved immediately rather than with the main settings form: the tunnel
        controls live outside it, and the operator flipping auto-stop is usually
        doing so about a tunnel that is already up."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        data = _control_params(keep_blank=True)

        section = host.config().setdefault("web_server", {}).setdefault("cloudflare_tunnel", {})
        changed = []

        if "auto_stop_enabled" in data:
            section["auto_stop_enabled"] = coerce_bool(data["auto_stop_enabled"])
            changed.append(f"auto_stop={'on' if section['auto_stop_enabled'] else 'off'}")
        if "auto_stop_seconds" in data:
            section["auto_stop_seconds"] = coerce_int(
                data["auto_stop_seconds"], tunnel_mod.DEFAULT_AUTO_STOP_SECONDS, lo=0, hi=86400
            )
            changed.append(f"delay={section['auto_stop_seconds']}s")
        if "binary" in data:
            section["binary"] = str(data["binary"]).strip() or "cloudflared"
            changed.append(f"binary={section['binary']}")
        if "protocol" in data:
            section["protocol"] = str(data["protocol"]).strip().lower() or tunnel_mod.PROTOCOL_AUTO
            changed.append(f"protocol={section['protocol']}")

        save_config(host.config())
        _note_access_detail("tunnel settings " + (", ".join(changed) if changed else "unchanged"))
        return jsonify(_tunnel_status_payload())

    @app.route("/api/tunnel/start", methods=["POST"])
    def tunnel_start() -> Any:
        """Open a Cloudflare quick tunnel to this server and return its URL.

        Blocks briefly waiting for cloudflared to report the address, so the caller
        gets a usable URL rather than having to poll."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        port = coerce_int(host.config().get("web_server", {}).get("port"), _DEFAULT_PORT, lo=1, hi=65535)
        tunnel = _get_tunnel()

        if tunnel.is_running():
            _note_access_detail("tunnel already running")
            return jsonify(_tunnel_status_payload())

        # Fetch cloudflared on first use rather than making every box do a manual
        # apt/brew step. Blocking: ~40MB, so the first press takes noticeably longer
        # than later ones, which the settings page warns about.
        if _resolve_cloudflared(_tunnel_config().get("binary", "cloudflared")) is None:
            if not coerce_bool(_tunnel_config().get("auto_download", True), default=True):
                payload = _tunnel_status_payload()
                payload["error"] = (
                    "cloudflared is not installed and auto-download is off. Install it, or set "
                    "web_server.cloudflare_tunnel.auto_download to true."
                )
                return jsonify(payload), 502
            try:
                _install_cloudflared()
            except Exception as e:
                print(f"[TUNNEL] Install failed: {e}")
                payload = _tunnel_status_payload()
                payload["error"] = str(e)
                _note_access_detail(f"tunnel install failed: {e}")
                return jsonify(payload), 502

        protocol = str(_tunnel_config().get("protocol", tunnel_mod.PROTOCOL_AUTO) or tunnel_mod.PROTOCOL_AUTO)
        print(f"[TUNNEL] Starting Cloudflare quick tunnel to 127.0.0.1:{port} (protocol={protocol})")
        tunnel.start(port, protocol=protocol)
        tunnel.wait_for_url(timeout=30)

        payload = _tunnel_status_payload()
        if payload.get("url"):
            print(f"[TUNNEL] Public URL: {payload['url']}")
            _note_access_detail(f"tunnel started: {payload['url']}")
        else:
            _note_access_detail(f"tunnel start failed: {payload.get('error') or 'no URL'}")
            if payload["status"] != tunnel_mod.STATUS_ERROR:
                payload["error"] = payload["error"] or "Timed out waiting for cloudflared to report a URL"
            return jsonify(payload), 502
        return jsonify(payload)

    @app.route("/api/tunnel/stop", methods=["POST"])
    def tunnel_stop() -> Any:
        """Close the tunnel."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403

        was_running = _get_tunnel().is_running()
        _get_tunnel().stop(reason="stopped from the API")
        if was_running:
            print("[TUNNEL] Stopped")
        _note_access_detail("tunnel stopped" if was_running else "tunnel already stopped")
        return jsonify(_tunnel_status_payload())

    _support_started_tunnel = False
    _support_expiry_timer: Optional[threading.Timer] = None

    def _support_close_if_over() -> Any:
        """Close the tunnel this session opened once the session has ended.

        Called on the deadline and by Stop. A tunnel the operator had open for their own
        reasons is never closed here: only one that support itself started.
        """
        nonlocal _support_started_tunnel
        if _support_sessions.status().get("active"):
            return
        if _support_started_tunnel:
            _support_started_tunnel = False
            _get_tunnel().stop(reason="support session ended")
            print("[SUPPORT] Session ended; tunnel closed")

    @app.route("/api/support/start", methods=["POST"])
    def support_start() -> Any:
        """Open a support session: start the tunnel and return a one-time code.

        The code is returned here and never again; status() cannot reproduce it.
        """
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        nonlocal _support_started_tunnel, _support_expiry_timer
        data = _control_params()
        level = str(data.get("level") or _support_session.LEVEL_READ).lower()
        if level not in _support_session.LEVELS:
            return jsonify({"success": False, "error": "level must be 'read' or 'full'"}), 400
        minutes = coerce_int(data.get("minutes"), _support_session.DEFAULT_MINUTES,
                             lo=1, hi=_support_session.MAX_MINUTES)

        tunnel_was_running = _get_tunnel().is_running()
        resp = tunnel_start()
        status_code = resp[1] if isinstance(resp, tuple) else resp.status_code
        if status_code >= 400:
            return resp
        url = (_tunnel_status_payload() or {}).get("url")
        if not url:
            return jsonify({"success": False, "error": "The tunnel did not report a URL"}), 502

        code, expires = _support_sessions.start(level, minutes)
        _support_started_tunnel = _support_started_tunnel or not tunnel_was_running
        if _support_expiry_timer is not None:
            _support_expiry_timer.cancel()
        _support_expiry_timer = threading.Timer(minutes * 60 + 2, _support_close_if_over)
        _support_expiry_timer.daemon = True
        _support_expiry_timer.start()
        print(f"[SUPPORT] Session opened: level={level}, {minutes} min")
        _note_access_detail(f"support session started: {level}, {minutes} min")
        return jsonify({"success": True, "url": url, "code": code, "level": level,
                        "minutes": minutes, "expires_at": expires})

    @app.route("/api/support/status", methods=["GET"])
    def support_status() -> Any:
        """The operator's view: level, time left, who is waiting and who is connected."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        return jsonify({"success": True, **_support_sessions.status()})

    @app.route("/api/support/requests/<request_id>/<decision>", methods=["POST"])
    def support_decide(request_id: str, decision: str) -> Any:
        """Accept or deny a helper waiting to connect."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        if decision not in ("accept", "deny"):
            return jsonify({"success": False, "error": "unknown decision"}), 404
        ok = _support_sessions.decide(request_id, decision == "accept")
        if ok:
            print(f"[SUPPORT] Request {decision}ed")
            _note_access_detail(f"support request {decision}ed")
        return jsonify({"success": ok}), (200 if ok else 404)

    @app.route("/api/support/stop", methods=["POST"])
    def support_stop() -> Any:
        """End the session now, revoke the helper's token, and close the tunnel if support opened it."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        was = _support_sessions.stop()
        _support_close_if_over()
        if was:
            print("[SUPPORT] Session stopped by the operator")
        _note_access_detail("support session stopped" if was else "no support session was open")
        return jsonify({"success": True, "was_active": was})

    @app.route("/api/support/connect", methods=["POST"])
    def support_connect() -> Any:
        """A helper presents the code. This only creates a pending request; the operator accepts it.

        Deliberately open (the helper has nothing yet) and so the one place that needs its own
        rate limit, which SupportSessions applies per address.
        """
        data = request.get_json(silent=True) or {}
        outcome, value = _support_sessions.request_access(
            str(data.get("code") or ""), _request_origin().client_ip)
        if outcome == "ok":
            _note_access_detail("support request received")
            print("[SUPPORT] A helper is asking to connect")
            return jsonify({"success": True, "request_id": value})
        if outcome == "locked":
            return jsonify({"success": False, "error": "Too many wrong codes. Try again later."}), \
                429, {"Retry-After": str(value)}
        if outcome == "busy":
            return jsonify({"success": False, "error": "Someone is already connected or waiting."}), 409
        return jsonify({"success": False, "error": "Invalid or expired code."}), 403

    @app.route("/api/support/connect/<request_id>", methods=["GET"])
    def support_connect_poll(request_id: str) -> Any:
        """The helper polls until the operator decides; the token arrives once, on acceptance."""
        result = _support_sessions.poll(request_id, _request_origin().client_ip)
        response = jsonify({"success": True, **result})
        token = result.get("token")
        if token:
            remaining = max(60, int(result.get("expires_at", 0) - time.time()))
            response.set_cookie("support_session", token, max_age=remaining,
                                httponly=True, samesite="Strict")
        return response

    @app.route("/api/support/ping", methods=["GET"])
    def support_ping() -> Any:
        """What a helper's token currently allows. Also the read-only level's heartbeat."""
        if not check_ip_whitelist():
            return jsonify({"success": False, "error": "Access Denied"}), 403
        st = _support_sessions.status()
        return jsonify({"success": True, "active": st.get("active", False),
                        "level": st.get("level"), "seconds_left": st.get("seconds_left", 0)})
