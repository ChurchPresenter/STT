"""The streaming models' routes, through a real Flask app."""
import os
from types import SimpleNamespace

import pytest

from stt import engine_install, engine_routes, speech_engines
from stt.speech_engines import GIGAAM

flask = pytest.importorskip("flask")
ID = {"id": "gigaam-v4"}


@pytest.fixture
def server(tmp_path, monkeypatch):
    box = SimpleNamespace(config={"model": {"type": "whisper", "whisper": {"model": "small"}}, "audio": {"language": "ru"}},
                          allowed=True, saved=0, state={}, gpu=(True, 10240), uv="uv", models=str(tmp_path / "models"),
                          free=100 * 1024**3, installs=[], outcome="ok")

    def saved(_config):
        box.saved += 1

    def install(models_dir, engine, **kw):
        box.installs.append(engine.id)
        if isinstance(box.outcome, Exception):
            raise box.outcome
        return box.outcome

    monkeypatch.setattr(engine_install, "install", install)
    monkeypatch.setattr(engine_routes, "sys", SimpleNamespace(version_info=(3, 11, 0)))
    monkeypatch.setattr(engine_routes, "active_downloads", {})
    monkeypatch.setattr(engine_routes, "try_register_download", lambda key, total=None: box.free_slot)
    monkeypatch.setattr(engine_routes, "start_download_monitor", lambda *a, **k: None)
    monkeypatch.setattr(engine_routes, "finish_download", lambda *a, **k: None)
    monkeypatch.setattr(engine_routes.shutil, "disk_usage", lambda path: SimpleNamespace(free=box.free))
    box.free_slot = True
    app = flask.Flask(__name__)
    engine_routes.register(app, engine_routes.Host(
        models_dir=box.models, config=lambda: box.config, save_config=saved,
        state_get=lambda key, default=None: box.state.get(key, default), check_ip_whitelist=lambda: box.allowed,
        models_not_writable_response=lambda: None, find_uv=lambda: box.uv, gpu=lambda: box.gpu))
    box.http = app.test_client()
    box.post = lambda action, body=ID: box.http.post("/api/models/engines/" + action, json=body)
    return box


@pytest.fixture
def downloaded(server, monkeypatch):
    monkeypatch.setattr(engine_install, "status", lambda *a: SimpleNamespace(complete=True, state="complete", missing=[]))
    folder = engine_install.engine_dir(server.models, GIGAAM)
    os.makedirs(folder)
    with open(os.path.join(folder, "model.safetensors"), "wb") as f:
        f.write(b"x" * 100)
    return folder


def test_the_list_says_what_each_needs_before_anything_is_downloaded(server):
    data = server.http.get("/api/models/engines").json
    assert data["selected"] == "whisper" and len(data["engines"]) == len(speech_engines.ENGINES)
    first = data["engines"][0]
    assert first["state"] == "absent" and first["download_text"] and first["languages"] == ["ru", "en"]
    assert first["machine_problem"] == first["space_problem"] == ""
    assert not os.path.exists(server.models)


def test_a_device_that_is_not_allowed_gets_nothing(server):
    server.allowed = False
    assert server.http.get("/api/models/engines").status_code == 403
    assert {server.post(a).status_code for a in ("download", "select", "remove")} == {403}
    assert server.post("select", {"id": "whisper"}).status_code == 403


@pytest.mark.parametrize("body", [{"id": "../x"}, {}, [], None])
def test_only_known_models(server, body):
    assert {server.post(a, body).status_code for a in ("download", "select", "remove")} == {400}


@pytest.mark.parametrize("change,words", [
    ({"free": 3 * 1024**3}, "Not enough disk space"), ({"gpu": (False, 0)}, "NVIDIA"),
    ({"gpu": (True, 1000)}, "graphics card memory"), ({"state": {"running": True}}, "Stop transcription"),
    ({"free_slot": False}, "already in progress"), ({"uv": ""}, "uv was not found"),
])
def test_a_download_that_cannot_work_never_starts(server, monkeypatch, change, words):
    for name, value in change.items():
        setattr(server, name, value)
    reply = server.post("download")
    assert reply.status_code >= 400 and words in reply.json["error"] and server.installs == []


def test_download(server):
    assert server.post("download").json["success"] and server.installs == ["gigaam-v4"]
    server.outcome = "cancelled"
    assert server.post("download").json["cancelled"]
    server.outcome = RuntimeError("no such version")
    assert server.post("download").json["error"] == "no such version"


def test_choosing_needs_the_model_and_a_language_it_knows(server, monkeypatch):
    assert "Download" in server.post("select").json["error"]
    monkeypatch.setattr(engine_install, "status", lambda *a: SimpleNamespace(complete=True, state="complete", missing=[]))
    server.config["audio"]["language"] = "uk"
    assert "language" in server.post("select").json["error"] and server.saved == 0
    server.config["audio"]["language"] = "ru"
    assert server.post("select").json["success"]
    assert server.config["model"] == {"type": "whisper", "whisper": {"model": "small"}, "engine": "gigaam-v4"}
    assert server.post("select", {"id": "whisper"}).json["success"] and server.saved == 2
    assert speech_engines.selected(server.config) is None


def test_removing_the_model_in_use_goes_back_to_whisper(server, downloaded):
    server.config["model"]["engine"] = "gigaam-v4"
    server.state["running"] = True
    assert server.post("remove").status_code == 409 and os.path.exists(downloaded)
    server.state["running"] = False
    assert server.post("remove").json["now_using_whisper"]
    assert not os.path.exists(downloaded) and server.config["model"]["engine"] == "whisper"


def test_a_download_in_progress_is_not_removed(server, downloaded):
    engine_routes.active_downloads["gigaam-v4"] = {"status": "downloading"}
    assert server.post("remove").status_code == 409 and os.path.exists(downloaded)
