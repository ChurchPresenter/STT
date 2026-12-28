"""The Model Manager's routes, through a real Flask app."""
import json
import sys
from types import SimpleNamespace

import pytest

from stt import asr_catalog, asr_library_routes, asr_model_routes, translation_model_routes, voice_model_routes

flask = pytest.importorskip("flask")


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(asr_catalog, "_whisper_models_cache", None)
    monkeypatch.setattr(asr_catalog, "_faster_whisper_models_cache", None)
    monkeypatch.setattr(asr_catalog, "WHISPER_MODELS_FILE", str(tmp_path / "whisper.json"))
    monkeypatch.setattr(asr_catalog, "FASTER_WHISPER_MODELS_FILE", str(tmp_path / "faster.json"))
    models = tmp_path / "models"
    models.mkdir()
    box = SimpleNamespace(config={"model": {"type": "whisper"}}, allowed=True, saved=[], models=models, state={})
    app = flask.Flask(__name__)

    def voice_dir(name):
        return str(models / "tts" / name)

    host = asr_model_routes.Host(
        models_dir=str(models), config=lambda: box.config,
        save_config=lambda c: box.saved.append(json.loads(json.dumps(c))),
        state_get=lambda key, default=None: box.state.get(key, default), check_ip_whitelist=lambda: box.allowed,
        models_not_writable_response=lambda: None, lazy_import_ml_libraries=lambda: None,
        remove_tts_model=lambda: app.view_functions["remove_tts_model"](), piper_model_dir=voice_dir,
        supertonic_dir=lambda: voice_dir("supertonic"), is_piper_model_downloaded=lambda name: False,
        is_supertonic_downloaded=lambda: False)
    asr_model_routes.register(app, host)
    asr_library_routes.register(app, host)
    translation_model_routes.register(app, translation_model_routes.Host(
        app_dir=str(tmp_path), models_dir=str(models), check_ip_whitelist=lambda: box.allowed,
        models_not_writable_response=lambda: None, ensure_panns_labels_csv=lambda: None,
        panns_checkpoint_ok=lambda: False, panns_checkpoint_path=lambda: str(tmp_path / "panns.pth"),
        panns_labels_home_path=lambda: str(tmp_path / "labels.csv"), panns_checkpoint_url="", panns_labels_min_bytes=1))
    voice_model_routes.register(app, voice_model_routes.Host(
        bundle_dir=str(tmp_path), models_dir=str(models), config=lambda: box.config, state=lambda: box.state,
        check_ip_whitelist=lambda: box.allowed, piper_model_dir=voice_dir,
        supertonic_dir=lambda: voice_dir("supertonic"), is_piper_model_downloaded=lambda name: False,
        is_supertonic_downloaded=lambda: False, supertonic_styles={}, is_tts_model_loaded=lambda *a: False,
        unload_tts_model=lambda *a: None, local_llm_available=lambda: False))
    box.app, box.http = app, app.test_client()
    return box


def test_only_two_read_only_lists_answer_a_device_that_is_not_allowed(server):
    server.allowed = False
    rules = [r for r in server.app.url_map.iter_rules() if r.endpoint != "static"]
    assert len(rules) == 38
    open_routes = set()
    for rule in rules:
        method = "POST" if "POST" in rule.methods else "GET"
        if server.http.open(rule.rule, method=method, json={} if method == "POST" else None).status_code != 403:
            open_routes.add(rule.rule)
    assert open_routes == {"/api/models/tts-list", "/api/models/tts/download-progress"}


def test_search_works_before_any_model_has_been_loaded(server, monkeypatch):
    """It used names that stayed empty until something else loaded the ML libraries."""
    found = SimpleNamespace(modelId="acme/tiny", id="acme/tiny", downloads=1, likes=1, tags=[], siblings=[],
                            pipeline_tag="automatic-speech-recognition", library_name="transformers", author="acme")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(list_models=lambda **kw: [found]), model_info=lambda *a, **kw: found))
    reply = server.http.get("/api/models/search?query=tiny")
    assert reply.status_code == 200 and "acme/tiny" in reply.get_data(as_text=True)
    assert server.http.get("/api/models/info?model_id=acme/tiny").status_code == 200


def test_the_model_choice_goes_into_the_settings_in_use_now(server):
    server.config = {"model": {"type": "whisper"}, "replaced": True}
    choice = {"live_model": {"type": "huggingface", "huggingface": {"model_id": "acme/tiny"}}}
    assert server.http.post("/api/models/manager", json=choice).json["success"]
    assert server.saved[-1]["replaced"] and server.saved[-1]["model"]["huggingface"]["model_id"] == "acme/tiny"


def test_the_shipped_catalogue_is_offered_and_kept_on_disk(server):
    names = json.dumps(server.http.get("/api/models/faster-whisper/list").json)
    assert all(f'"{name}"' in names for name in asr_catalog.FASTER_WHISPER_MODELS)
    assert json.loads(open(asr_catalog.FASTER_WHISPER_MODELS_FILE, encoding="utf-8").read())["models"]


@pytest.mark.parametrize("route,body", [
    ("/api/models/remove", {"model_name": "../keep", "model_type": "local"}),
    ("/api/models/remove", {"model_name": "../keep", "model_type": "huggingface"}),
    ("/api/models/translation/remove", {"model_id": "../keep"}),
])
def test_nothing_outside_the_models_folder_can_be_removed(server, route, body):
    keep = server.models.parent / "keep"
    keep.mkdir()
    (keep / "model.bin").write_text("x")
    server.http.post(route, json=body)
    assert (keep / "model.bin").exists()


def test_the_local_llm_is_not_installed_while_captions_run(server):
    server.state["running"] = True
    assert server.http.post("/api/models/gguf-runtime/install").status_code == 409


def test_saving_the_whisper_model_does_not_switch_a_streaming_model_off(server):
    server.config = {"model": {"type": "whisper", "engine": "gigaam-v4"}}
    choice = {"live_model": {"type": "whisper", "backend": "faster-whisper", "whisper": {"model": "small"}}}
    assert server.http.post("/api/models/manager", json=choice).json["success"]
    assert server.config["model"]["engine"] == "gigaam-v4"
    assert server.http.get("/api/models/manager").json["live_engine"]["label"] == "GigaAM v4"
    assert server.http.post("/api/models/sync", json={"direction": "live_to_file"}).json["success"]
    assert "engine" not in server.config["file_transcription"]["model"]
    assert server.http.post("/api/models/sync", json={"direction": "file_to_live"}).json["success"]
    assert server.config["model"]["engine"] == "gigaam-v4"
