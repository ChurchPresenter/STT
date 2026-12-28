"""Talking to the paired machine that translates for this one.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import threading
import time

from stt import demo_guard as _demo_guard
from stt.coercion import coerce_int
from stt.server_port import DEFAULT_PORT as _DEFAULT_PORT

srv: Any = None


def _dictionary_sync_payload():
    """Payload for /api/translate/sync-dictionary: the custom dictionary plus the
    glossary-enabled flag (top-level, so old receivers that only read
    ``dictionary.glossary`` ignore it) — so the remote applies both."""
    return {
        "dictionary": srv.load_custom_dictionary(),
        "nllb_glossary_enabled": bool(srv.config.get("custom_dictionary", {}).get("nllb_glossary_enabled", False)),
    }


def _propagate_dictionary_to_remote():
    """Push the custom dictionary (+ glossary-enabled flag) to a paired remote so
    a mid-session glossary edit takes effect there too. Best-effort, off-thread;
    no-op when offload isn't enabled or ``sync_dictionary_on_edit`` is off."""
    remote_cfg = srv.config.get("live_translation", {}).get("remote", {})
    if not (remote_cfg.get("enabled") and remote_cfg.get("endpoint")):
        return
    if not remote_cfg.get("sync_dictionary_on_edit", True):
        return
    payload = _dictionary_sync_payload()  # build on this thread (config is stable)

    def _push():
        try:
            ep = _get_remote_endpoint_safe()
            if not ep:
                return
            _peer_request("POST", ep, "/api/translate/sync-dictionary",
                          json=payload, timeout=5)
        except Exception as e:
            print(f"[REMOTE] Could not propagate dictionary to remote: {e}")

    threading.Thread(target=_push, daemon=True).start()


def _remote_pair_token():
    """The bearer token this machine holds for its paired Machine B, if any."""
    remote = srv.config.get("live_translation", {}).get("remote", {}) or {}
    token = remote.get("token")
    return token if isinstance(token, str) and token else None


def _remote_auth_headers():
    """Authorization header for every call to the paired Machine B.

    Empty until this machine has claimed a token, which is what keeps a pairing
    with an older B working: B falls back to recognising us by address until it
    has handed one out."""
    token = _remote_pair_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _claim_remote_pair_token(endpoint, force=False):
    """Ask the paired Machine B for a bearer token and store it.

    Called when this machine is paired but holds no token — after pairing, and
    once per heartbeat pass as a catch-up for a pairing that predates tokens
    (or one whose B has only just updated). A B that is too old to know the
    endpoint answers 404 and we simply keep using the address path.

    Returns True when a token was stored.
    """
    if not endpoint or (_remote_pair_token() and not force):
        return False
    try:
        r = _get_remote_http_session().post(
            endpoint.rstrip("/") + "/api/translate/pair/token",
            headers=_remote_auth_headers(), timeout=5)
        if r.status_code != 200:
            return False
        token = (r.json() or {}).get("token")
        if not isinstance(token, str) or not token:
            return False
    except Exception:
        return False
    srv.config.setdefault("live_translation", {}).setdefault("remote", {})["token"] = token
    srv.save_config(srv.config)
    print("[REMOTE] Claimed a pairing token from the remote translation server")
    return True


def _forget_remote_pair_token():
    """Drop our token — after unpairing, so a later re-pair starts clean."""
    remote = srv.config.get("live_translation", {}).get("remote", {})
    if isinstance(remote, dict) and remote.pop("token", None) is not None:
        srv.save_config(srv.config)


def _store_remote_pair_token(token):
    """Put a token back after a re-claim attempt failed, so a refusal that had
    nothing to do with pairing does not cost us the one we already had."""
    if not token:
        return
    srv.config.setdefault("live_translation", {}).setdefault("remote", {})["token"] = token
    srv.save_config(srv.config)


def _peer_reclaim_allowed():
    """Whether enough time has passed to try re-claiming a token again."""
    now = time.time()
    with srv._peer_reclaim_lock:
        if now - srv._peer_reclaim_last < srv._PEER_RECLAIM_MIN_INTERVAL:
            return False
        srv._peer_reclaim_last = now
        return True


def _peer_request(method, endpoint, path, self_heal=True, **kwargs):
    """Every call this machine makes to its paired Machine B.

    One door, for two reasons. It attaches the bearer token, so no call site can
    forget it — two of them had, and B refuses a paired address that holds a
    token unless the token is presented (see stt/pair_tokens.authorize), so the
    calls that forgot were refused while the ones beside them worked.

    And it heals the deadlock. If B has forgotten our token — its config
    restored from a backup, hand-edited, the machine re-imaged — then what we
    hold is an *unknown* token, which authorize() refuses outright and never
    downgrades to the address path. B would happily issue a new one, but we
    never asked for it, because we only claim when holding none. That left a
    pairing that no longer worked and could only be repaired by an operator at
    B's keyboard, mid-service. So a 403 makes us drop the token and claim a
    fresh one, once, before retrying.

    ``self_heal=False`` for the pairing handshake itself, which runs before any
    token exists and must not recurse into claiming one.
    """
    if srv.DEMO:
        # Every call to a paired machine passes through here, including the whole
        # /api/remote-translation proxy family. A demo has no peer, and must not be
        # usable as a client against a host somebody else names.
        raise RuntimeError(_demo_guard.blocked_message("a paired translation server"))
    url = endpoint.rstrip("/") + path
    caller_headers = dict(kwargs.pop("headers", None) or {})
    session = _get_remote_http_session()

    def _send():
        headers = dict(caller_headers)
        headers.update(_remote_auth_headers())
        return session.request(method, url, headers=headers, **kwargs)

    response = _send()
    if response.status_code != 403 or not self_heal:
        return response

    # Only the token can be at fault here, and only re-claiming can fix it.
    previous = _remote_pair_token()
    if not _peer_reclaim_allowed():
        return response
    _forget_remote_pair_token()  # B rejects it while we present it, so ask unauthenticated
    if not _claim_remote_pair_token(endpoint, force=True):
        _store_remote_pair_token(previous)
        return response
    print(f"[PAIR] Remote refused {path}; re-claimed a pairing token and retried")
    return _send()


def _remote_heartbeat_loop():
    """On a machine that offloads translation, ping the paired remote server
    every ~20s while transcription is running, so the server knows this machine
    is live even during silent stretches with no translate traffic. Self-gates
    on offload config, so it's a cheap no-op on non-offloading machines."""
    while True:
        try:
            time.sleep(20)
            if not srv._ts_get("running", False):
                continue
            remote_cfg = srv.config.get("live_translation", {}).get("remote", {})
            if not (remote_cfg.get("enabled") and remote_cfg.get("endpoint")):
                continue
            ep = _get_remote_endpoint_safe()
            if not ep:
                continue
            # Catch-up for a pairing made before tokens existed: claim one the
            # first time we reach a B that offers them, then authenticate with it.
            _claim_remote_pair_token(ep)
            # Tell B which port this machine's own UI is on. B sees only our IP
            # (request.remote_addr), so without this it cannot offer a link back
            # to us and would have to guess port 80.
            _peer_request("POST", ep, "/api/translate/heartbeat",
                          json={"port": coerce_int(srv.config.get("web_server", {}).get("port"),
                                                   _DEFAULT_PORT, lo=1, hi=65535)},
                          timeout=5)
        except Exception:
            pass  # best-effort; never let the heartbeat crash


class _RemoteEndpointError(Exception):
    pass


class _RemoteTranslateError(Exception):
    pass


def _probe_remote_port(base_url):
    """Try common ports to find which one the STT app is listening on."""
    if srv.DEMO:
        return None  # five requests to a caller-supplied host is a port scan
    from urllib.parse import urlparse
    import requests as _req
    parsed = urlparse(base_url)
    hostname = parsed.hostname
    for port in [80, 8080, 443, 5000, 8000]:
        scheme = "https" if port == 443 else "http"
        try:
            r = _req.get(f"{scheme}://{hostname}:{port}/api/translation/status", timeout=2)
            if r.status_code == 200:
                return f"{scheme}://{hostname}:{port}"
        except Exception:
            continue
    return None


def _get_remote_http_session():
    """Shared pooled requests.Session for the offload path (reachability GET +
    translate POST), so connections are kept alive/reused instead of a fresh
    TCP handshake per request. requests.Session is safe for concurrent use; the
    lock only guards one-time construction. max_retries=0 keeps fail-fast so the
    existing fallback logic fires immediately on a dead peer."""
    if srv._remote_http_session is None:
        with srv._remote_http_session_lock:
            if srv._remote_http_session is None:
                import requests
                from requests.adapters import HTTPAdapter
                s = requests.Session()
                adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                srv._remote_http_session = s
    return srv._remote_http_session


def _check_remote_reachable(endpoint, timeout=1.5, ttl=5.0):
    """Cheap, cached liveness check for a paired remote translation endpoint."""
    if not endpoint:
        return False
    now = time.time()
    with srv._remote_reachable_cache_lock:
        cached = srv._remote_reachable_cache.get(endpoint)
        if cached and (now - cached[1]) < ttl:
            return cached[0]
    try:
        r = _peer_request("GET", endpoint, "/api/translation/status", timeout=timeout)
        reachable = r.status_code == 200
    except Exception:
        reachable = False
    with srv._remote_reachable_cache_lock:
        srv._remote_reachable_cache[endpoint] = (reachable, now)
    return reachable


def _get_remote_endpoint():
    from urllib.parse import urlparse
    remote_cfg = srv.config.get("live_translation", {}).get("remote", {})
    if not (remote_cfg.get("enabled") and remote_cfg.get("endpoint")):
        return None
    ep = remote_cfg["endpoint"].strip().rstrip("/")
    if not ep:
        return None
    if "://" not in ep:
        ep = "http://" + ep
    # If no port specified, probe for it and save the result
    if not urlparse(ep).port:
        found = _probe_remote_port(ep)
        if found:
            remote_cfg["endpoint"] = found
            srv.save_config(srv.config)
            ep = found
        else:
            host = urlparse(ep).hostname
            raise _RemoteEndpointError(
                f"Could not find STT server on {host} — try specifying the port manually (e.g. {host}:8080)"
            )
    return ep


def _get_remote_endpoint_safe():
    """Return the remote endpoint URL, or None if not configured or unreachable."""
    try:
        return _get_remote_endpoint()
    except _RemoteEndpointError:
        return None


def proxy_remote_translation_status():
    """Proxy: fetch Machine B's translation status for display on Machine A's UI."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        r = _peer_request("GET", endpoint, "/api/translation/status", timeout=5)
        try:
            data = r.json()
        except ValueError:
            data = {"success": False, "error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502


def proxy_pair_request():
    """Proxy: send pairing request from Machine A's server to Machine B (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        # self_heal=False: pairing runs before any token exists, so a refusal
        # here means "not paired yet", not "our token went stale".
        r = _peer_request("POST", endpoint, "/api/translate/pair/request", self_heal=False,
                          json={"port": coerce_int(srv.config.get("web_server", {}).get("port"),
                                                   _DEFAULT_PORT, lo=1, hi=65535)}, timeout=10)
        try:
            data = r.json()
        except ValueError:
            data = {"error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"error": str(e)}), 502


def proxy_pair_confirm():
    """Proxy: send pairing confirmation from Machine A's server to Machine B (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        # Tell B where this machine's own UI lives while we have its attention:
        # after this exchange B only ever sees our IP, and a durable port means it
        # can link back to us without waiting for a session to start.
        _body = dict(srv.request.get_json() or {})
        _body.setdefault("port", coerce_int(srv.config.get("web_server", {}).get("port"),
                                            _DEFAULT_PORT, lo=1, hi=65535))
        r = _peer_request("POST", endpoint, "/api/translate/pair/confirm", self_heal=False,
                          json=_body, timeout=10)
        try:
            data = r.json()
        except ValueError:
            data = {"error": "Invalid JSON from remote"}
        if r.status_code == 200 and (data or {}).get("status") == "paired":
            # A fresh pairing supersedes any token we held for the old one.
            _forget_remote_pair_token()
            _claim_remote_pair_token(endpoint)
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"error": str(e)}), 502


def proxy_pair_status():
    """Proxy: check if Machine A is paired with Machine B (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"paired": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"paired": False}), 200
    try:
        r = _peer_request("GET", endpoint, "/api/translate/pair/status", self_heal=False,
                          timeout=5)
        try:
            data = r.json()
        except ValueError:
            data = {"paired": False, "error": "Invalid JSON from remote"}
        if (data or {}).get("paired"):
            # Covers the Allow-button flow, which never calls confirm, and any
            # pairing made before tokens existed.
            _claim_remote_pair_token(endpoint)
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"paired": False, "error": str(e)}), 200


def proxy_translate_unload():
    """Proxy: tell Machine B to unload its translation model (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        r = _peer_request("POST", endpoint, "/api/translate/unload", timeout=10)
        try:
            data = r.json()
        except ValueError:
            data = {"success": False, "error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502


def proxy_translate_preload():
    """Proxy: tell Machine B to preload its translation model (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        r = _peer_request("POST", endpoint, "/api/translate/preload", timeout=10)
        try:
            data = r.json()
        except ValueError:
            data = {"success": False, "error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502


def proxy_sync_dictionary():
    """Proxy: push this machine's custom dictionary to the paired Machine B
    for the current session (avoids CORS)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        r = _peer_request("POST", endpoint, "/api/translate/sync-dictionary",
                          json=_dictionary_sync_payload(), timeout=10)
        try:
            data = r.json()
        except ValueError:
            data = {"success": False, "error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502


def proxy_translate_unpair():
    """Proxy: tell Machine B to remove this machine from its trusted list."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        endpoint = _get_remote_endpoint()
    except _RemoteEndpointError as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502
    if not endpoint:
        return srv.jsonify({"success": False, "error": "No remote endpoint configured"}), 400
    try:
        # self_heal=False: we are asking B to forget us, so a refusal must not
        # send us round the loop of claiming a fresh token to say goodbye with.
        r = _peer_request("POST", endpoint, "/api/translate/pair/unpair-me", self_heal=False,
                          timeout=10)
        _forget_remote_pair_token()
        try:
            data = r.json()
        except ValueError:
            data = {"success": False, "error": "Invalid JSON from remote"}
        return srv.jsonify(data), r.status_code
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 502


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/remote-translation/status", methods=["GET"])(proxy_remote_translation_status)
    app.route("/api/remote-translation/pair/request", methods=["POST"])(proxy_pair_request)
    app.route("/api/remote-translation/pair/confirm", methods=["POST"])(proxy_pair_confirm)
    app.route("/api/remote-translation/pair/status", methods=["GET"])(proxy_pair_status)
    app.route("/api/remote-translation/unload", methods=["POST"])(proxy_translate_unload)
    app.route("/api/remote-translation/preload", methods=["POST"])(proxy_translate_preload)
    app.route("/api/remote-translation/sync-dictionary", methods=["POST"])(proxy_sync_dictionary)
    app.route("/api/remote-translation/unpair", methods=["POST"])(proxy_translate_unpair)
