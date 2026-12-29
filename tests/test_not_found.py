"""A wrong address: a person is sent to a page, a program is told."""
import pytest

from stt import not_found
from tests.conftest import extract_definitions

flask = pytest.importorskip("flask")


@pytest.fixture
def server():
    app = flask.Flask(__name__, static_folder=None)
    allowed = [True]
    ns = extract_definitions("speech_to_text.py", ["page_not_found"], extra_globals={
        "not_found": not_found, "request": flask.request, "jsonify": flask.jsonify, "redirect": flask.redirect,
        "check_ip_whitelist": lambda: allowed[0]})
    app.errorhandler(404)(ns["page_not_found"])
    client = app.test_client()
    client.allowed = allowed
    return client


@pytest.mark.parametrize("path", ["/api/nope", "/api", "/API/nope", "/api/models/typo?x=1", "/static/nope.js"])
@pytest.mark.parametrize("allowed", [True, False])
def test_a_program_is_told_that_nothing_is_there(server, path, allowed):
    server.allowed[0] = allowed
    for reply in (server.get(path), server.post(path)):
        assert reply.status_code == 404
        assert reply.get_json() == {"success": False, "error": "Not found"}


@pytest.mark.parametrize("path", ["/live-setings", "/a/b", "/apiary", "/statics"])
def test_a_person_is_sent_to_a_page(server, path):
    assert server.get(path).headers["Location"] == "/live-settings"
    server.allowed[0] = False
    assert server.get(path).headers["Location"] == "/"
