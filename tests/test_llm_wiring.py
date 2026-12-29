"""Monolith wiring around LLM translation, exercised without importing it.

speech_to_text.py cannot be imported (ML libraries, Flask app, background
threads at import time), so these extract the individual functions and exec them
against a stub namespace — see tests/conftest.py:extract_definitions.

Every case here is a defect that reached a running server. The pure logic in
stt/ was fully covered at the time; what broke was the wiring around it, so that
is what these pin down.
"""

import os
import sys
import threading
from types import SimpleNamespace

from server_source import server_source
import pytest

from conftest import extract_definitions
from stt.model_disk import dir_has_weights, model_presence
from stt import llm_process, session_meta
from stt.coercion import coerce_int
from stt.llm_translate import uses_local_llm
from stt.session_meta import row_label_if_changed


class _StubTorchCuda:
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available


class _StubTorch:
    """Stands in for the lazily-imported torch module."""

    def __init__(self, cuda=False, mps=False):
        self.cuda = _StubTorchCuda(cuda)
        self.backends = type("B", (), {"mps": type("M", (), {
            "is_available": staticmethod(lambda: mps)})()})()


class TestDeviceLabel:
    """_llm_device_label reports where the in-process GGUF actually runs.

    A paired machine records this as the device that translated its captions, so
    a wrong answer is written into a transcript.
    """

    def _label(self, *, config, local_llm):
        ns = extract_definitions("speech_to_text.py", ["_llm_device_label"],
                                 extra_globals={"config": config, "_local_llm": local_llm})
        return ns["_llm_device_label"]()

    CFG_LOCAL = {"live_translation": {"llm": {"provider": "local", "n_gpu_layers": "auto"}}}

    def test_it_is_what_the_models_process_said(self):
        assert self._label(config=self.CFG_LOCAL, local_llm=SimpleNamespace(device="metal")) == "metal"

    def test_none_until_the_model_is_loaded(self):
        assert self._label(config=self.CFG_LOCAL, local_llm=None) is None

    def test_none_for_an_endpoint_provider(self):
        """The device belongs to the other machine; claiming one would be a guess."""
        cfg = {"live_translation": {"llm": {"provider": "endpoint"}}}
        assert self._label(config=cfg, local_llm=SimpleNamespace(device="metal")) is None


class FakeLlm:
    """Stands in for LlmProcess: what get_local_llm does with one."""

    made: list = []
    fails = ""
    said_while_loading = ""
    ask = staticmethod(lambda: "")

    def __init__(self, argv):
        self.argv, self.running, self.device, self.started = argv, True, "cuda", 0.0
        FakeLlm.made.append(self)

    def start(self):
        FakeLlm.said_while_loading = FakeLlm.ask()
        if FakeLlm.fails:
            raise llm_process.LlmStopped(FakeLlm.fails)
        return self

    def alive(self):
        return self.running

    def close(self):
        self.running = False


class TestTheLocalModelsProcess:
    """Loaded once, started again when it stops, and never one that cannot fit."""

    @pytest.fixture
    def server(self, tmp_path, monkeypatch):
        FakeLlm.made, FakeLlm.fails = [], ""
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x")
        self.now, self.free = [1000.0], [None]
        monkeypatch.setattr(llm_process, "LlmProcess", FakeLlm)
        monkeypatch.setattr(llm_process, "free_gpu_mb", lambda: self.free[0])
        ns = extract_definitions(
            "speech_to_text.py",
            ["get_local_llm", "_note_stopped_llm", "unload_local_llm", "is_local_llm_loaded", "llm_runtime_warning"],
            extra_globals={
                "config": {"live_translation": {"translation_method": "llm", "llm": {
                    "provider": "local", "gguf_path": str(model)}}},
                "_local_llm": None, "_local_llm_path": "", "_local_llm_retry_at": 0.0, "_local_llm_error": "",
                "_local_llm_loading": False,
                "_local_llm_lock": threading.Lock(), "local_llm_available": lambda: True, "MODELS_DIR": "/models",
                "llm_process": llm_process, "os": os, "sys": sys, "_LLM_MIN_N_CTX": 1024, "coerce_int": coerce_int,
                "time": SimpleNamespace(monotonic=lambda: self.now[0]), "_llm_passthrough_captions": 0,
                "_llm_runtime_missing": False, "_uses_local_llm": uses_local_llm})
        monkeypatch.setattr(FakeLlm, "ask", staticmethod(ns["llm_runtime_warning"]))
        return ns

    def test_every_caption_uses_the_same_one(self, server):
        first = server["get_local_llm"]()
        assert first is not None and server["get_local_llm"]() is first
        assert len(FakeLlm.made) == 1 and "2048" in first.argv
        assert "is loading" in FakeLlm.said_while_loading
        assert server["llm_runtime_warning"]() == ""

    def test_one_that_stopped_after_a_while_is_started_again_at_once(self, server):
        first = server["get_local_llm"]()
        first.running = False
        second = server["get_local_llm"]()
        assert second is not first and second.argv == first.argv
        assert server["llm_runtime_warning"]() == ""

    def test_one_that_keeps_stopping_waits_and_says_so(self, server):
        first = server["get_local_llm"]()
        first.started, first.running = self.now[0] - 5, False
        assert server["get_local_llm"]() is None
        assert "stopped unexpectedly" in server["llm_runtime_warning"]()
        assert len(FakeLlm.made) == 1
        self.now[0] += llm_process.RETRY_SECONDS
        assert server["get_local_llm"]() is not None

    def test_a_failed_load_is_not_repeated_for_every_caption(self, server):
        FakeLlm.fails = "RuntimeError: no room"
        assert server["get_local_llm"]() is None and server["get_local_llm"]() is None
        assert len(FakeLlm.made) == 1 and "no room" in server["llm_runtime_warning"]()
        FakeLlm.fails = ""
        server["unload_local_llm"]()  # what a changed setting does
        assert server["get_local_llm"]() is not None

    def test_a_card_that_is_too_full_is_said_before_loading(self, server):
        self.free[0] = 100
        assert server["get_local_llm"]() is None
        assert FakeLlm.made == [] and "free graphics card memory" in server["_local_llm_error"]

    def test_unloading_ends_the_process(self, server):
        llm = server["get_local_llm"]()
        assert server["is_local_llm_loaded"]() is True
        server["unload_local_llm"]()
        assert not llm.running and server["is_local_llm_loaded"]() is False

    def test_a_missing_file_is_reported_not_raised(self, server):
        server["config"]["live_translation"]["llm"]["gguf_path"] = "/nonexistent/m.gguf"
        assert server["get_local_llm"]() is None and "not found" in server["_local_llm_error"]


class TestTranslateTextEngineSelection:
    """translate_text must describe the model it was HANDED, not the live one.

    It takes model/tokenizer as parameters but read is_madlad and is_ct2 from the
    globals describing the live model. Batch file transcription loads its own, so
    a MADLAD file model was tokenized as NLLB — no "<2xx>" target prefix, meaning
    no target language reached the model at all.
    """

    MADLAD = "google/madlad400-3b-mt"
    NLLB = "facebook/nllb-200-distilled-600M"

    def _tokenize_style(self, *, live_model_id, passed_model_id, live_is_ct2=False,
                        passed_is_ct2=None):
        seen = {}

        def tokenizer(text, **kw):
            seen["text"] = text
            return {"input_ids": _FakeTensor()}
        tokenizer.src_lang = None

        ns = extract_definitions(
            "speech_to_text.py", ["translate_text"],
            extra_globals={
                "_live_translation_model_id": live_model_id,
                "_live_translation_is_ct2": live_is_ct2,
                "is_madlad_model": lambda mid: "madlad" in (mid or "").lower(),
                "build_madlad_input": lambda text, lang: f"<2{lang}> {text}",
                "NLLB_LANG_CODES": {"ru": "rus_Cyrl"},
                "_translate_text_ct2": lambda *a, **k: seen.setdefault("ct2", True) or "ct2",
                "_apply_glossary": lambda t, s, tl: t,
                "_record_local_translate_ms": lambda ms: None,
                "coerce_float": lambda v, d, **k: d,
                "coerce_int": lambda v, d, **k: d,
                "config": {"live_translation": {}},
            })
        try:
            ns["translate_text"]("Мир вам.", "ru", "en", _FakeModel(), tokenizer,
                                 model_id=passed_model_id, is_ct2=passed_is_ct2)
        except Exception:
            pass  # generation is stubbed out; only the tokenization branch matters
        return seen

    def test_passed_madlad_model_gets_the_target_prefix(self):
        seen = self._tokenize_style(live_model_id=self.NLLB, passed_model_id=self.MADLAD)
        assert seen.get("text", "").startswith("<2en>"), (
            "a MADLAD model must receive its target-language prefix even when the "
            "live model is NLLB")

    def test_passed_nllb_model_is_not_given_a_madlad_prefix(self):
        seen = self._tokenize_style(live_model_id=self.MADLAD, passed_model_id=self.NLLB)
        assert not seen.get("text", "").startswith("<2"), (
            "an NLLB model must not be tokenized as MADLAD because the live model is")

    def test_caller_can_opt_out_of_the_ct2_path(self):
        seen = self._tokenize_style(live_model_id=self.NLLB, passed_model_id=self.NLLB,
                                    live_is_ct2=True, passed_is_ct2=False)
        assert "ct2" not in seen, "a transformers model must not be sent to CTranslate2"

    def test_defaults_still_follow_the_live_globals(self):
        """The live pipeline passes nothing, so its behaviour must be unchanged."""
        seen = self._tokenize_style(live_model_id=self.MADLAD, passed_model_id=None)
        assert seen.get("text", "").startswith("<2en>")


class _FakeTensor:
    def to(self, device):
        return self


class _FakeModel:
    def parameters(self):
        raise StopIteration  # generation is not under test

    def generate(self, **kw):
        raise RuntimeError("not under test")


@pytest.mark.parametrize("name", [
    "_llm_device_label", "get_local_llm", "translate_text", "_translate_via_llm",
])
def test_the_functions_under_test_still_exist(name):
    """A rename would otherwise turn these tests into silent no-ops."""
    extract_definitions("speech_to_text.py", [name], extra_globals={})


class TestNoModelStandsInForTheChosenOne:
    """A caption the chosen engine cannot translate stays in its own language."""

    def ns(self, live_translation, **extra):
        def no_other_model(*args, **kwargs):
            raise AssertionError("another translation model was loaded")

        engines = []
        ns = extract_definitions("speech_to_text.py", ["translate_live_text"], {
            "config": {"live_translation": live_translation}, "_mt_provenance": SimpleNamespace(),
            "MT_ENGINE_NONE": "none", "MT_ENGINE_LLM": "llm", "MT_ENGINE_REMOTE": "remote", "MT_ENGINE_NMT": "nmt",
            "_record_mt_engine": lambda engine, **kw: engines.append(engine),
            "get_live_translation_model": no_other_model, "translate_text": no_other_model,
            "_translation_debug_enabled": lambda: False, "_PEER_DOWN": "down", **extra})
        return ns["translate_live_text"], engines

    # Settings saved by an older version still carry the old choice.
    @pytest.mark.parametrize("old", [{}, {"fallback": "nmt"}, {"fallback": "skip"}])
    def test_a_caption_the_llm_declines(self, old):
        translate, engines = self.ns({"translation_method": "llm", "translation_model": "google/madlad400-3b-mt",
                                      "llm": old}, _translate_via_llm=lambda *a, **k: None)
        assert translate("Мир вам", "ru", "en") == "Мир вам"
        assert engines == ["none"]

    @pytest.mark.parametrize("old", [{}, {"fallback": "local"}, {"fallback": "skip"}])
    def test_a_paired_machine_that_cannot_be_reached(self, old):
        translate, engines = self.ns(
            {"translation_method": "madlad", "translation_model": "google/madlad400-3b-mt",
             "remote": {"enabled": True, "endpoint": "http://h", **old}},
            _get_remote_endpoint=lambda: "http://h", _check_remote_reachable=lambda ep: False,
            _RemoteEndpointError=ValueError, _RemoteTranslateError=OSError)
        assert translate("Мир вам", "ru", "en") == "Мир вам"
        assert engines == ["none"]


class TestTranslationReadyWithLlm:
    """The persistence gate must follow the engine actually producing captions.

    is_live_translation_ready() reports the NMT model's load state. On an LLM
    session that model never loads, so asking it would report "not
    ready" for a whole service and every translated caption would be produced and
    then dropped instead of saved.
    """

    def ns(self, cfg, nmt_loaded=False, llm_loaded=False):
        return extract_definitions(
            "speech_to_text.py", ["is_live_translation_ready"],
            {"config": cfg, "_live_translation_model_loaded": nmt_loaded,
             "is_local_llm_loaded": lambda: llm_loaded})

    def test_offloading_is_ready_regardless(self):
        cfg = {"live_translation": {"remote": {"enabled": True, "endpoint": "http://h"}}}
        assert self.ns(cfg)["is_live_translation_ready"]() is True

    def test_local_llm_gates_on_the_gguf_not_the_nmt_model(self):
        cfg = {"live_translation": {"translation_method": "llm",
                                    "llm": {"provider": "local"}}}
        assert self.ns(cfg, llm_loaded=True)["is_live_translation_ready"]() is True
        assert self.ns(cfg, llm_loaded=False)["is_live_translation_ready"]() is False

    def test_a_loaded_nmt_model_does_not_make_an_unloaded_gguf_ready(self):
        cfg = {"live_translation": {"translation_method": "llm",
                                    "llm": {"provider": "local"}}}
        ready = self.ns(cfg, nmt_loaded=True, llm_loaded=False)["is_live_translation_ready"]()
        assert ready is False, "captions would be persisted while the GGUF still echoes the source"

    def test_endpoint_provider_is_ready_once_it_is_configured(self):
        cfg = {"live_translation": {"translation_method": "llm",
                                    "llm": {"provider": "endpoint", "endpoint": "http://h",
                                            "model": "m"}}}
        assert self.ns(cfg)["is_live_translation_ready"]() is True

    def test_an_unconfigured_endpoint_is_not_ready(self):
        for llm in ({"provider": "endpoint", "endpoint": "", "model": "m"},
                    {"provider": "endpoint", "endpoint": "http://h", "model": ""}):
            cfg = {"live_translation": {"translation_method": "llm", "llm": llm}}
            assert self.ns(cfg)["is_live_translation_ready"]() is False, llm

    def test_the_nmt_path_is_unchanged(self):
        cfg = {"live_translation": {"translation_method": "madlad"}}
        assert self.ns(cfg, nmt_loaded=True)["is_live_translation_ready"]() is True
        assert self.ns(cfg, nmt_loaded=False)["is_live_translation_ready"]() is False


class TestNoTranslationModelChosen:
    """Selecting "None" must be a clean no-op, not an error per caption.

    An empty id used to reach load_translation_model(), where "" joined to
    MODELS_DIR is a real directory — so it loaded the models folder as a model
    and raised, once per caption and again on every preload. Guarding inside
    get_live_translation_model covers all five callers at once, including
    /api/translate/preload, which an offload client calls on every service start
    and which would otherwise load the very model the choice was avoiding.
    """

    def ns(self, model_id, loader_calls, loaded=None):
        def loader(*args, **kwargs):
            loader_calls.append((args, kwargs))
            return ("model", "tokenizer")

        return extract_definitions(
            "speech_to_text.py", ["get_live_translation_model"],
            {"config": {"live_translation": {}},
             "_live_translation_lock": threading.Lock(),
             "_live_translation_model": loaded,
             "_live_translation_tokenizer": None,
             "_live_translation_model_loaded": False,
             "_live_translation_model_loading": False,
             "_live_translation_model_id": None,
             "_live_translation_model_wanted": False,
             "_live_translation_is_ct2": False,
             "_live_translation_device": None,
             "_no_translation_model_logged": False,
             "_ts_get": lambda k, d=None: d,
             "load_translation_model": loader,
             "_warmup_translation_model": lambda *a, **k: None,
             "_record_session_meta_change": lambda *a, **k: None,
             "make_db_world_readable": lambda *a: None})

    @pytest.mark.parametrize("model_id", ["", "   ", None])
    def test_no_model_returns_nothing_and_loads_nothing(self, model_id):
        calls = []
        ns = self.ns(model_id, calls)
        assert ns["get_live_translation_model"](True, model_id=model_id) == (None, None)
        assert calls == [], "an empty model id must never reach the loader"

    def test_a_configured_model_still_loads(self):
        # The regression pin: every existing install goes down this path.
        calls = []
        ns = self.ns("facebook/nllb-200-distilled-600M", calls)
        model, tokenizer = ns["get_live_translation_model"](
            True, model_id="facebook/nllb-200-distilled-600M")
        assert (model, tokenizer) == ("model", "tokenizer")
        assert len(calls) == 1


class TestMtBaselineEstablishesItself:
    """Which caption carries the model name, and which are left NULL.

    The baseline used to be set in initialize_database — the spawned transcription
    worker — while the rows are written by the web process. A global set in one is
    invisible in the other, so the web process saw an empty baseline and repeated
    the label on every row. Safe, but not the deduplication it was meant to be, and
    only visible after a real service. Deriving it from the first caption needs no
    cross-process channel and says the same thing.
    """

    def ns(self, baseline="", label="192.168.2.52:8080 (gemma.gguf)"):
        state = {"value": baseline}
        recorded = {}

        class Local:
            pass

        return extract_definitions(
            "speech_to_text.py", ["_record_mt_engine", "_set_mt_baseline_label"],
            {"config": {"live_translation": {}},
             "_mt_provenance": Local(),
             "_mt_baseline_label": state,
             "_session_mt_row_label": lambda *a, **k: label,
             "_session_row_label_if_changed": row_label_if_changed,
             "_remote_effective_status": lambda: None,
             "_recorded": recorded}), state

    def test_the_first_caption_carries_the_label(self):
        ns, state = self.ns()
        ns["_record_mt_engine"]("remote")
        assert ns["_mt_provenance"].model == "192.168.2.52:8080 (gemma.gguf)"
        assert state["value"] == "192.168.2.52:8080 (gemma.gguf)", "and becomes the baseline"

    def test_every_identical_caption_after_it_is_null(self):
        ns, _ = self.ns()
        ns["_record_mt_engine"]("remote")
        for _ in range(5):
            ns["_record_mt_engine"]("remote")
            assert ns["_mt_provenance"].model is None

    def test_a_changed_model_reasserts_itself(self):
        ns, _state = self.ns(baseline="192.168.2.52:8080 (old.gguf)")
        ns["_record_mt_engine"]("remote")
        assert ns["_mt_provenance"].model == "192.168.2.52:8080 (gemma.gguf)"

    def test_clearing_the_baseline_starts_a_new_session(self):
        # start_transcription resets it, so one session's model cannot become the
        # next one's baseline and silently make a changed setup look unchanged.
        ns, _state = self.ns()
        ns["_record_mt_engine"]("remote")
        assert ns["_record_mt_engine"]("remote") == "remote"
        assert ns["_mt_provenance"].model is None
        ns["_set_mt_baseline_label"]("")
        ns["_record_mt_engine"]("remote")
        assert ns["_mt_provenance"].model == "192.168.2.52:8080 (gemma.gguf)"

    def test_an_empty_label_never_becomes_the_baseline(self):
        ns, state = self.ns(label="")
        ns["_record_mt_engine"]("none")
        assert ns["_mt_provenance"].model is None
        assert state["value"] == "", "an untranslated caption must not fix the baseline"


class TestOffloadReportsWhichEngineAnswered:
    """Both halves of per-caption provenance over /api/translate.

    Paired machines update on different nights, so each side must work with a peer
    that predates the fields: an old server sends none, and an old client ignores them.
    """

    def server_ns(self):
        return extract_definitions("speech_to_text.py", ["_mt_reply_fields"])

    def test_the_server_names_the_leg_that_answered(self):
        fields = self.server_ns()["_mt_reply_fields"]("nmt", "google/madlad400-3b-mt")
        assert fields == {"mt_engine": "nmt", "mt_model": "google/madlad400-3b-mt"}

    def test_the_server_sends_nothing_it_does_not_know(self):
        # A cache entry from before the fields existed has neither.
        assert self.server_ns()["_mt_reply_fields"](None, None) == {}
        assert self.server_ns()["_mt_reply_fields"]("llm", "") == {"mt_engine": "llm"}

    def client_ns(self, reply):
        class Local:
            pass

        class Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return reply

        return extract_definitions(
            "speech_to_text.py", ["_translate_via_remote"],
            {"_mt_provenance": Local(),
             "_peer_request": lambda *a, **k: Resp(),
             "_remote_translate_timeout": lambda: (5, 15),
             "_record_remote_translate_ms": lambda ms: None,
             "_session_peer_provenance": session_meta.peer_provenance,
             "time": __import__("time")})

    def test_the_client_keeps_what_a_new_peer_reports(self):
        ns = self.client_ns({"translated_text": "Hello", "mt_engine": "nmt", "mt_model": "madlad"})
        assert ns["_translate_via_remote"]("Привет", "ru", "en", "http://peer") == "Hello"
        assert ns["_mt_provenance"].peer == {"engine": "nmt", "model": "madlad"}

    def test_an_old_peer_leaves_no_stale_provenance_behind(self):
        ns = self.client_ns({"translated_text": "Hello"})
        ns["_mt_provenance"].peer = {"engine": "llm"}  # left by a previous caption
        ns["_translate_via_remote"]("Привет", "ru", "en", "http://peer")
        assert ns["_mt_provenance"].peer is None


class TestPreloadWarmsTheRightEngine:
    """/api/translate/preload runs on the offload server when its client starts.

    It loaded the NMT model unconditionally — on an LLM box that is the fallback,
    several GB for a model serving about one caption in a hundred, while the model
    doing the work stayed cold. Loading is lazy, so the cost landed on whoever
    spoke first: a measured service opened with six untranslated captions, 56
    seconds, because the GGUF only began loading when the first caption arrived.
    """

    def call(self, live_translation):
        loaded = {"nmt": 0, "llm": 0}

        class Thread:
            def __init__(self, target=None, daemon=None):
                self._t = target

            def start(self):
                self._t()

        ns = extract_definitions(
            "speech_to_text.py", ["translate_preload"],
            {"config": {"live_translation": live_translation},
             "request": type("R", (), {"remote_addr": "192.168.2.62"})(),
             "jsonify": lambda p: p,
             "_paired_client_ok": lambda ip=None: True,
             "get_live_translation_model": lambda *a, **k: loaded.__setitem__("nmt", loaded["nmt"] + 1),
             "_warm_local_llm": lambda *a, **k: loaded.__setitem__("llm", loaded["llm"] + 1),
             "threading": type("T", (), {"Thread": Thread}),
             "is_local_llm_loaded": lambda: False,
             "is_live_translation_model_loaded": lambda: False,
             "is_live_translation_model_loading": lambda: False,
             "_live_translation_model_wanted": False})
        return ns["translate_preload"](), loaded

    LLM_LOCAL = {"enabled": True, "translation_method": "llm",
                 "llm": {"provider": "local", "gguf_file": "m.gguf"}}

    def test_an_llm_box_warms_the_llm_and_not_the_fallback(self):
        body, loaded = self.call(self.LLM_LOCAL)
        assert loaded == {"nmt": 0, "llm": 1}
        assert body["engine"] == "llm"

    def test_an_endpoint_llm_loads_nothing_locally(self):
        body, loaded = self.call({"enabled": True, "translation_method": "llm",
                                  "llm": {"provider": "endpoint", "endpoint": "http://h"}})
        assert loaded == {"nmt": 0, "llm": 0}
        assert body["engine"] == "llm" and body["loaded"] is False
        assert body["success"] is True, "nothing to load is not a failure"

    @pytest.mark.parametrize("method", ["whisper_translate", "whisper_forced_lang"])
    def test_whisper_has_nothing_to_preload(self, method):
        body, loaded = self.call({"enabled": True, "translation_method": method})
        assert loaded == {"nmt": 0, "llm": 0}
        assert body["engine"] == "none"

    @pytest.mark.parametrize("method", ["nllb", "madlad"])
    def test_an_nmt_box_still_loads_its_model(self, method):
        # The regression pin: every existing offload server goes down this path.
        body, loaded = self.call({"enabled": True, "translation_method": method,
                                  "translation_model": "facebook/nllb-200-distilled-600M"})
        assert loaded == {"nmt": 1, "llm": 0}
        assert body["engine"] == "nmt"

    def test_translation_disabled_is_refused(self):
        body, loaded = self.call({"enabled": False})
        assert loaded == {"nmt": 0, "llm": 0}
        assert body["success"] is False

    def test_a_resident_fallback_does_not_suppress_the_warm_up(self):
        """The NMT-loaded check describes the fallback, not the engine in use.

        Asked first, it answered "already loaded" on an LLM box and warmed
        nothing — leaving the model that does the work cold.
        """
        loaded = {"nmt": 0, "llm": 0}

        class Thread:
            def __init__(self, target=None, daemon=None):
                self._t = target

            def start(self):
                self._t()

        ns = extract_definitions(
            "speech_to_text.py", ["translate_preload"],
            {"config": {"live_translation": self.LLM_LOCAL},
             "request": type("R", (), {"remote_addr": "192.168.2.62"})(),
             "jsonify": lambda p: p,
             "_paired_client_ok": lambda ip=None: True,
             "get_live_translation_model": lambda *a, **k: loaded.__setitem__("nmt", loaded["nmt"] + 1),
             "_warm_local_llm": lambda *a, **k: loaded.__setitem__("llm", loaded["llm"] + 1),
             "threading": type("T", (), {"Thread": Thread}),
             "is_local_llm_loaded": lambda: False,
             "is_live_translation_model_loaded": lambda: True,   # the fallback IS resident
             "is_live_translation_model_loading": lambda: False,
             "_live_translation_model_wanted": False})
        body = ns["translate_preload"]()
        assert loaded == {"nmt": 0, "llm": 1}
        assert body["engine"] == "llm"


class TestPromptStyleWiring:
    """_translate_via_llm branches on the shape of the configured model.

    A TranslateGemma is not an instruction model: it takes four fields and no
    prompt. Sending it the chat prompt would put the terminology instructions
    themselves on the screen, translated — and every rule that hangs off the system
    prompt (the input budget's reservation, the corrective retry) has to agree with
    that same decision or the caption is sized and retried against a prompt that was
    never sent.
    """

    def ns(self, llm_cfg, audio_language="ru"):
        from stt import llm_translate as L

        calls = []

        def _local(text, system_prompt, max_tokens, override=None, raw_prompt=None):
            calls.append({"text": text, "system_prompt": system_prompt,
                          "raw_prompt": raw_prompt})
            return "Peace be with you."

        ns = extract_definitions(
            "speech_to_text.py", ["_translate_via_llm"],
            {"config": {"live_translation": {"llm": llm_cfg},
                        "audio": {"language": audio_language}},
             "TRANSLATION_LANGUAGES": {"en": "English", "ru": "Russian"},
             "coerce_int": lambda v, d, lo=None, hi=None: int(v) if v not in (None, "") else d,
             "coerce_float": lambda v, d, lo=None, hi=None: float(v) if v not in (None, "") else d,
             "_DEFAULT_LLM_SYSTEM_PROMPT": L.DEFAULT_SYSTEM_PROMPT_TEMPLATE,
             "_LLM_STYLE_TRANSLATEGEMMA": L.PROMPT_STYLE_TRANSLATEGEMMA,
             "_LLM_RETRY_MIN_SECONDS": 1.5,
             "_llm_prompt_style": L.resolve_prompt_style,
             "_llm_uses_system_prompt": L.uses_system_prompt,
             "_llm_system_prompt": L.build_system_prompt,
             "_llm_tg_prompt": L.build_translategemma_prompt,
             "_llm_tg_messages": L.build_translategemma_messages,
             "_llm_check": L.check_translation,
             "_llm_last_look": L.last_look,
             "_llm_retry_prompt": L.retry_system_prompt,
             "_llm_retry_enabled": lambda cfg: True,
             "_llm_budget_for": lambda cfg, prompt, mt: (4096, None),
             "_llm_input_fits": lambda text, budget, counter=None: True,
             "_translate_via_local_llm": _local,
             "_calls": calls})
        return ns, calls

    LOCAL_TG = {"provider": "local", "gguf_repo": "mradermacher/translategemma-12b-it-GGUF",
                "gguf_file": "translategemma-12b-it.Q4_K_M.gguf"}
    LOCAL_CHAT = {"provider": "local", "gguf_repo": "unsloth/gemma-4-12B-it-GGUF",
                  "gguf_file": "gemma-4-12b-it-Q4_K_M.gguf"}

    def test_a_chat_model_gets_the_system_prompt_and_no_raw_prompt(self):
        ns, calls = self.ns(dict(self.LOCAL_CHAT))
        assert ns["_translate_via_llm"]("Мир вам.", "ru", "en") == "Peace be with you."
        assert calls[0]["raw_prompt"] is None
        assert "church service" in calls[0]["system_prompt"]

    def test_a_translategemma_gets_the_field_prompt_and_no_system_prompt(self):
        ns, calls = self.ns(dict(self.LOCAL_TG))
        assert ns["_translate_via_llm"]("Мир вам.", "ru", "en") == "Peace be with you."
        assert calls[0]["system_prompt"] == ""
        assert calls[0]["raw_prompt"].endswith(
            "type:text,source_lang_code:ru,target_lang_code:en,text:")

    def test_an_explicit_style_overrides_the_model_name(self):
        cfg = dict(self.LOCAL_CHAT)
        cfg["prompt_style"] = "translategemma"
        ns, calls = self.ns(cfg)
        ns["_translate_via_llm"]("Мир вам.", "ru", "en")
        assert calls[0]["raw_prompt"] is not None

    def test_auto_source_language_is_resolved_before_the_fields_are_built(self):
        # Every other engine reads "auto" as "work it out"; TranslateGemma names the
        # source explicitly, and /api/translate reaches here with "auto" in hand.
        ns, calls = self.ns(dict(self.LOCAL_TG), audio_language="ru")
        ns["_translate_via_llm"]("Мир вам.", "auto", "en")
        assert "source_lang_code:ru" in calls[0]["raw_prompt"]

    def test_an_unresolvable_source_omits_the_field_rather_than_guessing(self):
        ns, calls = self.ns(dict(self.LOCAL_TG), audio_language="auto")
        ns["_translate_via_llm"]("Мир вам.", "auto", "en")
        assert "source_lang_code" not in calls[0]["raw_prompt"]

    def test_a_rejected_caption_is_retried_on_a_chat_model(self):
        ns, calls = self.ns(dict(self.LOCAL_CHAT))
        ns["_translate_via_local_llm"] = lambda *a, **k: None
        # A rejection the retry table has a note for: numbers lost from a reference.
        ns["_translate_via_local_llm"] = self._rejecting(calls)
        ns["_translate_via_llm"]("1 Фессалоникийцам 5 глава.", "ru", "en")
        assert len(calls) == 2, "the chat style names the broken rule and asks again"
        assert "previous answer" in calls[1]["system_prompt"]

    def test_a_rejected_caption_is_not_retried_on_a_translategemma(self):
        # There is no system prompt to name the broken rule in, so a second call
        # would spend a caption's latency to get the same answer back.
        ns, calls = self.ns(dict(self.LOCAL_TG))
        ns["_translate_via_local_llm"] = self._rejecting(calls)
        assert ns["_translate_via_llm"]("1 Фессалоникийцам 5 глава.", "ru", "en") is None
        assert len(calls) == 1

    def test_an_ordinary_sentence_that_only_lost_a_figure_is_shown_after_asking_again(self):
        ns, _calls = self.ns(dict(self.LOCAL_CHAT))
        answers = ["The older group reads it twice, then everyone.", "The older group will read it twice, then everyone."]
        given = iter(answers)
        ns["_translate_via_local_llm"] = lambda *a, **k: next(given)
        got = ns["_translate_via_llm"]("Старшая группа прочитает это 2 раза, потом все остальные.", "ru", "en")
        assert got == answers[0] and next(given, None) is None

    @staticmethod
    def _rejecting(calls):
        def _local(text, system_prompt, max_tokens, override=None, raw_prompt=None):
            calls.append({"text": text, "system_prompt": system_prompt,
                          "raw_prompt": raw_prompt})
            # The measured failure: a reference answered with a different passage.
            return "1 Corinthians 11:1-24 — and the recited text of the passage."
        return _local


class TestPassthroughAccounting:
    """What the operator is told when the runtime the config asks for is gone.

    The incident: a rebuilt venv dropped llama-cpp-python mid-service, get_local_llm
    returned None for every caption, the source text went out with HTTP
    200, and the only trace was one identical log line per caption. The count is what
    turns that into a number someone can act on, so it has to count captions — not the
    probes the status poll makes every five seconds.
    """

    def _namespace(self, available):
        return extract_definitions(
            "speech_to_text.py", ["get_local_llm"],
            extra_globals={
                "config": {"live_translation": {"llm": {
                    "provider": "local", "gguf_repo": "r/x", "gguf_file": "m.gguf"}}},
                "_local_llm": None,
                "_local_llm_path": "",
                "_local_llm_retry_at": 0.0,
                "_local_llm_lock": threading.Lock(),
                "local_llm_available": lambda: available,
                "_llm_local_model_path": lambda d, r, f: "/nonexistent/m.gguf",
                "MODELS_DIR": "/models",
                "unload_local_llm": lambda: None,
                "torch": None,
                "os": __import__("os"),
                "_llm_passthrough_captions": 0,
            })

    def test_each_untranslated_caption_is_counted(self):
        ns = self._namespace(available=False)
        for _ in range(3):
            assert ns["get_local_llm"]() is None
        assert ns["_llm_passthrough_captions"] == 3

    def test_nothing_is_counted_while_the_runtime_is_there(self):
        ns = self._namespace(available=True)
        ns["get_local_llm"]()   # fails later, on the missing model file
        assert ns["_llm_passthrough_captions"] == 0
