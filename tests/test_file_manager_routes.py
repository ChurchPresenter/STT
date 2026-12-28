"""The File Manager and network-share routes, through a real Flask app."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from stt import file_mover_routes, paths
from stt.config_secrets import MASK
from stt.file_manager_routes import Host, register

flask = pytest.importorskip("flask")


@pytest.fixture
def server(tmp_path):
    box = SimpleNamespace(config={"file_manager": {"file_mover": {"destination_path": "//nas/s", "smb_password": "pw"}}},
                          allowed=True, live=None, saved=[], root=tmp_path / "data")
    box.root.mkdir()
    app = flask.Flask(__name__)
    host = Host(
        app_dir=str(box.root), config_file=str(box.root / "config.json"), config=lambda: box.config,
        save_config=lambda c: box.saved.append(json.loads(json.dumps(c))), state=lambda: {"db_name": box.live},
        state_get=lambda key, default=None: default, check_ip_whitelist=lambda: box.allowed,
        control_params=lambda keep_blank=False: flask.request.get_json(silent=True) or {},
        safe_managed_path=lambda p, base_dir=None: paths.safe_managed_path(p, base_dir or str(box.root)),
        make_db_world_readable=lambda p: None, sweep_db_sidecars=lambda: None,
        mover_running=lambda trigger: None, mover_result=lambda trigger, result: None, mover_runtime=lambda: {})
    register(app, host)
    file_mover_routes.register(app, host)
    box.app, box.http = app, app.test_client()
    return box


def test_every_route_refuses_a_device_that_is_not_allowed(server):
    server.allowed = False
    server.app.jinja_loader = __import__("jinja2").DictLoader({"auth-required.html": "log in"})
    rules = [r for r in server.app.url_map.iter_rules() if r.endpoint != "static"]
    assert len(rules) == 26
    for rule in rules:
        method = "POST" if "POST" in rule.methods else "GET"
        assert server.http.open(rule.rule, method=method, json={} if method == "POST" else None).status_code == 403, rule.rule


def test_settings_replaced_while_running_are_the_ones_used(server):
    server.config = {"file_manager": {"hidden_items": ["new"]}}
    assert server.http.get("/api/file-manager/hidden-items").json["hidden_items"] == ["new"]
    (server.root / "a").mkdir()
    assert server.http.post("/api/file-manager/hide", json={"path": str(server.root / "a")}).status_code == 200
    assert server.saved[-1]["file_manager"]["hidden_items"] == ["new", "a"]


def test_nothing_outside_the_data_folder_can_be_reached(server, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    assert server.http.get("/api/file-manager/download", query_string={"path": str(outside)}).status_code == 403
    assert server.http.post("/api/file-manager/delete", json={"path": str(outside)}).status_code == 403
    assert outside.exists()


def test_the_settings_file_and_the_folder_itself_cannot_be_deleted(server):
    (server.root / "config.json").write_text("{}")
    for path in (server.root, server.root / "config.json"):
        assert server.http.post("/api/file-manager/delete", json={"path": str(path)}).status_code == 403
        assert path.exists()


def test_the_database_being_recorded_cannot_be_edited(server):
    db = server.root / "live.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE transcriptions (id INTEGER PRIMARY KEY, text TEXT, translated_text TEXT, "
                 "start_time REAL, end_time REAL, ts_ms INTEGER)")
    conn.execute("INSERT INTO transcriptions VALUES (1, 'before', '', 0, 1, 1)")
    conn.commit()
    conn.close()
    body = {"path": str(db), "backup": "none", "edits": [{"op": "update", "id": 1, "values": {"text": "after"}}]}
    server.live = str(db)
    assert server.http.post("/api/file-manager/db-edit", json=body).status_code == 409
    server.live = None
    assert server.http.post("/api/file-manager/db-edit", json=body).status_code == 200


def test_the_share_password_is_hidden_and_kept(server):
    assert server.http.get("/api/file-mover/status").json["config"]["smb_password"] == MASK
    saved = server.http.post("/api/file-mover/configure", json={"smb_password": MASK, "destination_path": "//nas/t"})
    assert saved.status_code == 200 and server.saved[-1]["file_manager"]["file_mover"]["smb_password"] == "pw"
    assert server.http.post("/api/file-mover/configure",
                            json={"smb_password": MASK, "destination_path": "//other/t"}).status_code == 400
