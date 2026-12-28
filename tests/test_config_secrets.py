"""Stored passwords never leave through the settings API (stt/config_secrets.py)."""
import json
import re
from pathlib import Path

import pytest

from server_source import server_source
from stt.config_secrets import MASK, drop_unchanged, is_secret, is_shipped_password, masked, share_password

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "\n".join(path.read_text(encoding="utf-8")
                   for path in sorted((ROOT / "stt").glob("*_routes.py"))) + "\n" + server_source()


def body_of(route, method):
    start = SOURCE.index(f'@app.route("{route}", methods=["{method}"])')
    end = SOURCE.find("@app.route(", start + 1)
    return SOURCE[start:end]


def test_every_secret_in_the_shipped_settings_is_hidden_and_nothing_else():
    config = json.loads((ROOT / "config" / "config.default.json").read_text(encoding="utf-8"))
    hidden = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                if is_secret(k):
                    hidden.append("/".join([*path, k]))
                walk(v, [*path, k])
    walk(config, [])
    assert sorted(hidden) == ["file_manager/file_mover/smb_password", "live_translation/llm/api_key",
                              "live_translation/remote/token", "web_server/password_auth/password"]


def test_a_masked_copy_hides_values_and_leaves_the_original_alone():
    config = {"a": {"password": "s3cret", "_password_comment": "text", "max_tokens": 5}, "list": [{"token": "t"}],
              "access_token": "shown", "api_key": ""}
    out = masked(config)
    assert out == {"a": {"password": MASK, "_password_comment": "text", "max_tokens": 5}, "list": [{"token": MASK}],
                   "access_token": "shown", "api_key": ""}
    assert config["a"]["password"] == "s3cret"


def test_saving_a_form_back_keeps_the_stored_secret_and_a_new_one_is_taken():
    assert drop_unchanged({"a": {"password": MASK, "x": 1}, "b": [{"token": MASK}]}) == {"a": {"x": 1}, "b": [{}]}
    assert drop_unchanged({"password": "new", "api_key": ""}) == {"password": "new", "api_key": ""}
    assert drop_unchanged({"note": MASK}) == {"note": MASK}
    assert drop_unchanged(None) is None


def test_the_stored_share_password_is_only_used_at_its_own_server():
    same = ("//nas/share", "\\\\NAS\\other", "smb://user@nas/share")
    for path in same:
        assert share_password(MASK, "pw", path, "//nas/share") == "pw"
    for path in ("//elsewhere/share", "", "//nas.evil/share"):
        with pytest.raises(ValueError):
            share_password(MASK, "pw", path, "//nas/share")
    assert share_password("typed", "pw", "//elsewhere/x", "//nas/share") == "typed"
    assert share_password("", "pw", "//nas/x", "//nas/share") == ""


def test_the_shipped_password_is_the_one_the_tunnel_refuses():
    config = json.loads((ROOT / "config" / "config.default.json").read_text(encoding="utf-8"))
    assert is_shipped_password(config["web_server"]["password_auth"]["password"])
    assert is_shipped_password(" Admin ")
    assert not is_shipped_password("") and not is_shipped_password("administrator")


def test_no_route_returns_settings_unmasked():
    for route, method in (("/api/config", "GET"), ("/api/config", "POST"), ("/api/config/reset", "POST"),
                          ("/api/translation/settings", "GET"), ("/api/file-mover/status", "GET")):
        assert "_config_secrets.masked(" in body_of(route, method), route
    assert not re.search(r'"(config|settings)": *(config|host\.config\(\)|trans_config|mover_config)(?![\w.])', SOURCE)


def test_routes_that_save_settings_ignore_unchanged_secrets():
    for route in ("/api/config", "/api/translation/settings"):
        assert "_config_secrets.drop_unchanged(" in body_of(route, "POST"), route
    for route in ("configure", "test", "browse-remote"):
        assert "_config_secrets.share_password(" in body_of(f"/api/file-mover/{route}", "POST"), route


def test_the_shipped_password_is_refused_through_the_tunnel_only():
    login = body_of("/api/auth/login", "POST")
    assert ".is_tunnelled and _config_secrets.is_shipped_password(" in login
    assert login.index("is_shipped_password") < login.index("compare_digest")


def test_the_tunnel_itself_still_starts_because_remote_help_needs_it():
    """Support opens the tunnel and never uses the password, so an install that kept the
    shipped one must still be able to ask for help."""
    assert "is_shipped_password" not in body_of("/api/tunnel/start", "POST")
