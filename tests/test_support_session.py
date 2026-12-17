import pytest

from stt import support_session as ss


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def sess(clock):
    return ss.SupportSessions(clock=clock)


def _connect(sess, code, ip="9.9.9.9", accept=True):
    outcome, rid = sess.request_access(code, ip)
    assert outcome == "ok"
    assert sess.decide(rid, accept)
    return rid, sess.poll(rid, ip)


def test_code_is_eight_unambiguous_characters_and_not_stored(sess):
    code, expires = sess.start(ss.LEVEL_READ, 30)
    flat = code.replace("-", "")
    assert len(flat) == 8 and not set(flat) & set("01OIL")
    assert expires == 1000.0 + 30 * 60
    assert code not in repr(vars(sess)) and flat not in repr(vars(sess))


def test_code_alone_grants_nothing_until_the_operator_accepts(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    outcome, rid = sess.request_access(code, "9.9.9.9")
    assert outcome == "ok"
    assert sess.poll(rid, "9.9.9.9") == {"state": "pending"}
    assert sess.authorize("anything", "9.9.9.9", "GET", "/api/diagnostics/report") is False


def test_accepted_request_hands_over_the_token_exactly_once(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    rid, first = _connect(sess, code)
    assert first["state"] == "accepted" and first["token"]
    assert sess.poll(rid, "9.9.9.9") == {"state": "connected"}


def test_code_is_forgiving_about_case_and_separators(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    assert sess.request_access(code.lower().replace("-", " "), "1.1.1.1")[0] == "ok"


def test_denied_request_stays_denied(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    _rid, state = _connect(sess, code, accept=False)
    assert state == {"state": "denied"}


def test_read_level_reaches_only_the_listed_get_routes(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    token = _connect(sess, code)[1]["token"]
    ok = lambda m, p, ip="9.9.9.9": sess.authorize(token, ip, m, p)  # noqa: E731
    assert ok("GET", "/api/diagnostics/report")
    assert ok("GET", "/api/transcription/status")
    assert not ok("POST", "/api/diagnostics/report")
    assert not ok("GET", "/api/config")
    assert not ok("GET", "/api/logs")
    assert not ok("GET", "/api/diagnostics/report", ip="8.8.8.8")  # bound to the helper's address


def test_full_level_reaches_settings_but_never_support_or_tunnel_controls(sess):
    code, _ = sess.start(ss.LEVEL_FULL)
    token = _connect(sess, code)[1]["token"]
    ok = lambda m, p: sess.authorize(token, "9.9.9.9", m, p)  # noqa: E731
    assert ok("POST", "/api/translation/settings")
    assert ok("GET", "/api/support/ping")
    assert not ok("POST", "/api/support/start")
    assert not ok("POST", "/api/support/accept/abc")
    assert not ok("POST", "/api/tunnel/stop")


def test_the_session_dies_at_its_deadline(sess, clock):
    code, _ = sess.start(ss.LEVEL_FULL, 10)
    token = _connect(sess, code)[1]["token"]
    clock.now += 10 * 60
    assert sess.authorize(token, "9.9.9.9", "GET", "/api/health") is False
    assert sess.status() == {"active": False}


def test_stop_revokes_the_token_at_once(sess):
    code, _ = sess.start(ss.LEVEL_FULL)
    token = _connect(sess, code)[1]["token"]
    assert sess.stop() is True
    assert sess.authorize(token, "9.9.9.9", "GET", "/api/health") is False
    assert sess.stop() is False


def test_a_new_session_invalidates_the_old_code_and_token(sess):
    old_code, _ = sess.start(ss.LEVEL_FULL)
    token = _connect(sess, old_code)[1]["token"]
    sess.start(ss.LEVEL_READ)
    assert sess.authorize(token, "9.9.9.9", "GET", "/api/health") is False
    assert sess.request_access(old_code, "9.9.9.9")[0] == "invalid"


def test_wrong_codes_lock_the_address_out_even_for_the_right_code(sess, clock):
    code, _ = sess.start(ss.LEVEL_READ)
    for _ in range(ss.FAIL_LIMIT):
        assert sess.request_access("WRONGWRONG", "6.6.6.6")[0] == "invalid"
    outcome, wait = sess.request_access(code, "6.6.6.6")
    assert outcome == "locked" and wait > 0
    assert sess.request_access(code, "7.7.7.7")[0] == "ok"      # others unaffected
    clock.now += ss.LOCKOUT_SECONDS + 1
    assert sess.request_access(code, "6.6.6.6")[0] == "ok"


def test_no_session_and_wrong_code_look_the_same(sess):
    assert sess.request_access("ABCD-2345", "1.1.1.1") == ("invalid", None)
    sess.start(ss.LEVEL_READ)
    assert sess.request_access("ABCD-2345", "1.1.1.1") == ("invalid", None)


def test_only_one_helper_at_a_time(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    _connect(sess, code)
    assert sess.request_access(code, "5.5.5.5") == ("busy", None)


def test_unanswered_requests_lapse_and_cannot_be_accepted_late(sess, clock):
    code, _ = sess.start(ss.LEVEL_READ)
    _, rid = sess.request_access(code, "9.9.9.9")
    clock.now += ss.PENDING_SECONDS + 1
    assert sess.decide(rid, True) is False
    assert sess.poll(rid, "9.9.9.9") == {"state": "expired"}


def test_another_address_cannot_read_a_request_it_did_not_make(sess):
    code, _ = sess.start(ss.LEVEL_READ)
    _, rid = sess.request_access(code, "9.9.9.9")
    sess.decide(rid, True)
    assert sess.poll(rid, "8.8.8.8") == {"state": "unknown"}


def test_status_never_exposes_the_code_or_token(sess):
    code, _ = sess.start(ss.LEVEL_FULL)
    _connect(sess, code)
    dump = repr(sess.status())
    assert code.replace("-", "") not in dump and "token" not in dump


def test_minutes_are_clamped_and_bad_levels_rejected(sess):
    _, expires = sess.start(ss.LEVEL_READ, 99999)
    assert expires == 1000.0 + ss.MAX_MINUTES * 60
    with pytest.raises(ValueError):
        sess.start("root")
