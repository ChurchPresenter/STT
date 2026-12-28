"""The login, tunnel and remote-support routes, through a real Flask app."""
import threading
from types import SimpleNamespace

import pytest

from stt import access_routes, request_origin
from stt.support_session import SupportSessions

flask = pytest.importorskip("flask")
HELPER = {"CF-Connecting-IP": "203.0.113.9", "CF-Ray": "x", "Cdn-Loop": "cloudflare"}


class Tunnel:
    """cloudflared, without the process."""

    def __init__(self):
        self.running = False
        self.reports_url = True

    def is_running(self):
        return self.running

    def start(self, port, protocol):
        self.running = True

    def wait_for_url(self, timeout):
        return None

    def stop(self, reason):
        self.running = False

    def status(self):
        up = self.running and self.reports_url
        return {"status": "running" if self.running else "stopped", "error": None,
                "url": "https://x.trycloudflare.com" if up else None}


@pytest.fixture
def server(monkeypatch):
    timers = []

    class Timer(threading.Timer):
        def start(self):
            timers.append(self)

    monkeypatch.setattr(access_routes.threading, "Timer", Timer)
    box = SimpleNamespace(
        config={"web_server": {"password_auth": {"enabled": True, "password": "right"}}},
        allowed=True, tunnel=Tunnel(), sessions={}, support=SupportSessions(), timers=timers, saved=[])
    app = flask.Flask(__name__)
    access_routes.register(app, access_routes.Host(
        config=lambda: box.config, save_config=box.saved.append, state_get=lambda key, default=None: default,
        check_ip_whitelist=lambda: box.allowed,
        control_params=lambda keep_blank=False: flask.request.get_json(silent=True) or {},
        request_origin=lambda: request_origin.classify(flask.request.remote_addr, flask.request.headers),
        note_access_detail=lambda detail: None, auth_sessions=box.sessions, auth_sessions_lock=threading.Lock(),
        generate_session_token=lambda: "token", support_sessions=box.support, get_tunnel=lambda: box.tunnel,
        tunnel_config=lambda: box.config["web_server"].get("cloudflare_tunnel", {}),
        tunnel_bin_dir=lambda: "", resolve_cloudflared=lambda configured: "cloudflared",
        download=lambda *a, **k: "ok", idle_since=lambda: None))
    box.app, box.http = app, app.test_client()
    return box


def login(server, password, headers=None):
    return server.http.post("/api/auth/login", json={"password": password}, headers=headers)


def test_only_these_routes_answer_a_device_that_is_not_allowed(server):
    """Each has a reason: you log in before you are allowed, and a helper starts with only a code."""
    server.allowed = False
    open_routes = set()
    rules = [r for r in server.app.url_map.iter_rules() if r.endpoint != "static"]
    assert len(rules) == 14
    for rule in rules:
        method = "POST" if "POST" in rule.methods else "GET"
        path = rule.rule.replace("<request_id>", "r").replace("<decision>", "accept")
        reply = server.http.open(path, method=method, json={} if method == "POST" else None)
        if (reply.get_json() or {}).get("error") != "Access Denied":
            open_routes.add(rule.rule)
    assert open_routes == {"/api/auth/login", "/api/auth/logout", "/api/auth/status",
                           "/api/support/connect", "/api/support/connect/<request_id>"}


def test_the_right_password_opens_a_session_and_logging_out_ends_it(server):
    assert login(server, "wrong").status_code == 401 and not server.sessions
    assert login(server, "right").status_code == 200
    assert server.sessions["token"]["ip"] == "127.0.0.1"
    server.http.post("/api/auth/logout")
    assert not server.sessions


def test_five_wrong_passwords_lock_out_that_address_only(server):
    for _ in range(5):
        assert login(server, "wrong", HELPER).status_code == 401
    locked = login(server, "right", HELPER)
    assert locked.status_code == 429 and int(locked.headers["Retry-After"]) > 0
    assert login(server, "right").status_code == 200


def test_the_shipped_password_works_here_and_not_through_the_tunnel(server):
    server.config = {"web_server": {"password_auth": {"enabled": True, "password": "admin"}}}
    assert login(server, "admin", HELPER).status_code == 403
    assert login(server, "admin").status_code == 200


def open_support(server, level="read"):
    reply = server.http.post("/api/support/start", json={"level": level, "minutes": 5})
    assert reply.status_code == 200, reply.json
    asked = server.http.post("/api/support/connect", json={"code": reply.json["code"]}, headers=HELPER)
    return asked.json["request_id"]


def test_a_helper_gets_a_token_only_after_accept(server):
    request_id = open_support(server)
    poll = f"/api/support/connect/{request_id}"
    assert not server.http.get(poll, headers=HELPER).json.get("token")
    assert server.http.post(f"/api/support/requests/{request_id}/accept").status_code == 200
    assert server.http.get(poll, headers=HELPER).json["token"]


@pytest.mark.parametrize("already_open", [False, True])
@pytest.mark.parametrize("ending", ["stop", "deadline"])
def test_support_closes_only_a_tunnel_it_opened(server, already_open, ending):
    server.tunnel.running = already_open
    open_support(server)
    assert server.tunnel.running
    if ending == "stop":
        server.http.post("/api/support/stop")
    else:
        server.support.stop()  # what reaching the deadline does to the session
        server.timers[-1].function()
    assert server.tunnel.running is already_open


def test_a_tunnel_without_an_address_opens_no_support_session(server):
    server.tunnel.reports_url = False
    assert server.http.post("/api/support/start", json={}).status_code >= 400
    assert not server.support.status().get("active")


def test_tunnel_settings_change_the_config_in_use_now(server):
    server.config = {"web_server": {"port": 80}}
    server.http.post("/api/tunnel/settings", json={"auto_stop_enabled": False, "auto_stop_seconds": 90})
    assert server.saved[-1] is server.config
    assert server.config["web_server"]["cloudflare_tunnel"] == {"auto_stop_enabled": False, "auto_stop_seconds": 90}
