"""Text-to-speech: the voices, the loaded models and the audio they make.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import threading
import time

from stt import tts_backends
from stt.paths import safe_model_path
from stt.tts_catalog import (
    PIPER_MODELS_CATALOG as _PIPER_MODELS_CATALOG,
    edge_voice_for_lang,
    piper_model_for_lang,
)

srv: Any = None


def _get_tts_backend():
    """Get the configured TTS backend id ('edge', 'piper' or 'supertonic')"""
    return srv.config.get("live_translation", {}).get("tts", {}).get("backend", tts_backends.DEFAULT_BACKEND)


def _tts_settings():
    """The live ``live_translation.tts`` config section."""
    return srv.config.get("live_translation", {}).get("tts", {})


def get_edge_tts_voices():
    """Get cached list of edge-tts voices. Returns list of dicts with Name, ShortName, Gender, Locale."""
    if srv.DEMO:
        # A live call to Microsoft, reached on a language switch even when TTS is off.
        # The demo answers /api/tts/voices from recorded fixtures instead.
        return []
    with srv._edge_tts_voices_lock:
        if srv._edge_tts_voices is not None:
            return srv._edge_tts_voices
    try:
        import edge_tts
    except ImportError:
        print("[TTS] edge-tts not installed. Install with: pip install edge-tts")
        return []
    try:
        import asyncio
        loop = asyncio.new_event_loop()
        voices = loop.run_until_complete(edge_tts.list_voices())
        loop.close()
        with srv._edge_tts_voices_lock:
            srv._edge_tts_voices = voices
        print(f"[TTS] Loaded {len(voices)} edge-tts voices")
        return voices
    except Exception as e:
        print(f"[TTS] Failed to fetch edge-tts voices: {e}")
        return []


def _pick_default_edge_voice(lang_code):
    """Default edge-tts voice ShortName for a language code, or None."""
    return edge_voice_for_lang(lang_code, get_edge_tts_voices())


def _pick_default_piper_model(lang_code):
    """A downloaded piper model id matching a language code, or None."""
    return piper_model_for_lang(lang_code, _PIPER_MODELS_CATALOG, _is_piper_model_downloaded)


def _pick_default_supertonic_voice(lang_code):
    """Supertonic preset for a language: the current one, since voices are
    multilingual. None when the model can't speak the language at all."""
    current = _tts_settings().get("supertonic_voice", "")
    return tts_backends.supertonic_voice_for_lang(lang_code, current)


def _default_voice_for(backend):
    """Fallback shown in the UI when no voice has been chosen for a backend yet."""
    if backend.id == tts_backends.EDGE:
        return "en-US-AriaNeural"
    if backend.id == tts_backends.SUPERTONIC:
        return tts_backends.DEFAULT_SUPERTONIC_VOICE
    return ""  # piper: nothing sensible until a model is downloaded


def _pick_default_voice(backend_id, lang_code):
    """Default voice for a language on any backend."""
    if backend_id == tts_backends.PIPER:
        return _pick_default_piper_model(lang_code)
    if backend_id == tts_backends.SUPERTONIC:
        return _pick_default_supertonic_voice(lang_code)
    return _pick_default_edge_voice(lang_code)


def _switch_tts_voice_for_language(tts_section, old_language, new_language):
    """Point TTS at the right voice after a target-language switch.

    Stashes the outgoing voice as ``old_language``'s preference and reloads the
    model when the new voice needs a different one. Returns the chosen voice, or
    None when the backend has nothing for that language."""
    backend_id = tts_section.get("backend", tts_backends.DEFAULT_BACKEND)
    backend = tts_backends.get_backend(backend_id)
    previous = tts_section.get(backend.voice_key, "")

    new_voice = tts_backends.select_voice(
        backend_id, old_language, new_language, tts_section,
        lambda lang: _pick_default_voice(backend.id, lang),
    )

    if new_voice:
        print(f"[TTS] Auto-switched {backend.id} voice: {previous or '(none)'} -> {new_voice}")
        if backend.is_local and new_voice != previous:
            def _reload():
                unload_tts_model(backend.id)
                get_tts_model(backend=backend.id, model_name=new_voice)
            threading.Thread(target=_reload, daemon=True).start()
    elif backend.id == tts_backends.SUPERTONIC:
        # The only backend that can be loaded and still have nothing to say:
        # its model covers 30 languages, and the target isn't one of them.
        print(f"[TTS] Supertonic has no voice for '{new_language}' - speaking it language-agnostically")
    else:
        print(f"[TTS] No {backend.id} voice available for '{new_language}' - keeping {previous or '(none)'}")

    return new_voice


def _load_piper_model(model_name):
    """Construct a PiperVoice from the named downloaded model. Caller holds _tts_lock."""
    from piper import PiperVoice

    if not model_name:
        print("[TTS ERROR] No piper model configured")
        return None, None

    model_path = os.path.join(srv._tts_cache_dir, "piper", model_name)
    onnx_files = [f for f in os.listdir(model_path) if f.endswith(".onnx")] if os.path.isdir(model_path) else []
    if not onnx_files:
        print(f"[TTS ERROR] No .onnx model found in {model_path}")
        return None, None

    onnx_path = os.path.join(model_path, onnx_files[0])
    json_path = onnx_path + ".json"

    print(f"[TTS] Loading piper model: {model_name}...")
    model = PiperVoice.load(onnx_path, config_path=json_path if os.path.exists(json_path) else None)
    sample_rate = model.config.sample_rate if hasattr(model, "config") else 22050
    return model, sample_rate


def _load_supertonic_model(model_name):
    """Construct the supertonic engine from our own assets dir. Caller holds _tts_lock.

    ``model_name`` is the voice preset, not a model: one model serves every
    voice and language, so it plays no part in loading."""
    from supertonic import TTS as SupertonicTTS

    model_dir = _get_supertonic_dir()
    if not _is_supertonic_downloaded():
        print(f"[TTS ERROR] Supertonic assets not downloaded (expected in {model_dir})")
        return None, None

    print("[TTS] Loading supertonic model...")
    # auto_download=False: the Model Manager owns downloading, so a missing
    # asset surfaces as an error instead of a silent 260MB pull mid-service.
    model = SupertonicTTS(model_dir=model_dir, auto_download=False)
    return model, model.sample_rate


def get_tts_model(use_gpu=False, model_name=None, backend=None):
    """Load a local TTS model (one singleton per backend). Cloud backends need none."""

    backend_id = backend or _get_tts_backend()
    descriptor = tts_backends.get_backend(backend_id)

    if not descriptor.is_local:
        srv._tts_model_loaded = True
        return True  # edge-tts needs no model

    with srv._tts_lock:
        status = srv._ts_get("status", "")
        if srv._tts_local_models.get(descriptor.id) is None and status == "stopping":
            print(f"[TTS] Skipping {descriptor.id} model load - transcription is stopping")
            return None

        if srv._tts_local_models.get(descriptor.id) is None:
            srv._tts_model_loading = True
            try:
                if model_name is None:
                    model_name = _tts_settings().get(descriptor.voice_key, "")
                model, sample_rate = srv._LOCAL_MODEL_LOADERS[descriptor.id](model_name)
                if model is None:
                    return None
                srv._tts_local_models[descriptor.id] = model
                srv._tts_sample_rates[descriptor.id] = sample_rate
                srv._tts_model_loaded = True
                print(f"[TTS] {descriptor.id} model loaded (sample_rate={sample_rate})")
            except Exception as e:
                print(f"[TTS ERROR] Failed to load {descriptor.id} model: {e}")
                srv._tts_local_models.pop(descriptor.id, None)
                srv._tts_model_loaded = False
            finally:
                srv._tts_model_loading = False
        return srv._tts_local_models.get(descriptor.id)


def unload_tts_model(backend=None):
    """Unload a local TTS model to free memory (all of them when backend is None).

    Defaults to every local backend rather than the active one: the common
    caller is "we're switching away from X", and X is by then no longer active.
    """
    import gc

    targets = [backend] if backend else tts_backends.local_backend_ids()

    with srv._tts_lock:
        for backend_id in targets:
            model = srv._tts_local_models.pop(backend_id, None)
            if model is not None:
                print(f"[TTS] Unloading {backend_id} model...")
                del model
                srv._tts_sample_rates.pop(backend_id, None)
                print(f"[TTS] {backend_id} model unloaded")
        if not srv._tts_local_models:
            srv._tts_model_loaded = False
            gc.collect()


def is_tts_model_loaded():
    descriptor = tts_backends.get_backend(_get_tts_backend())
    if not descriptor.is_local:
        return True  # edge-tts is always ready
    return srv._tts_local_models.get(descriptor.id) is not None


def is_tts_model_loading():
    return srv._tts_model_loading


def _synthesize_edge_tts(text, voice=None, speed=1.0):
    """Synthesize speech using edge-tts (Microsoft Edge cloud TTS). Returns (mp3_bytes, sample_rate, 'mp3') or (None, None, None)."""
    try:
        import asyncio
        import edge_tts
        import io

        if voice is None:
            voice = _tts_settings().get("edge_voice", "en-US-AriaNeural")

        # edge-tts rate format: "+0%", "-50%", "+100%" etc
        rate_str = "+0%"
        if speed != 1.0:
            pct = int((speed - 1.0) * 100)
            rate_str = f"{pct:+d}%"

        async def _do_synth():
            communicate = edge_tts.Communicate(text, voice, rate=rate_str)
            buf = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    buf.write(chunk["data"])
            return buf.getvalue()

        loop = asyncio.new_event_loop()
        try:
            # Bound the network call: a hung connection would otherwise block
            # the TTS emit loop indefinitely
            mp3_bytes = loop.run_until_complete(asyncio.wait_for(_do_synth(), timeout=15))
        finally:
            loop.close()

        if not mp3_bytes:
            return None, None, None

        return mp3_bytes, 24000, "mp3"  # edge-tts outputs 24kHz mp3
    except Exception as e:
        print(f"[TTS ERROR] edge-tts synthesis failed: {e}")
        return None, None, None


def _wav_container(pcm_writer, sample_rate):
    """A mono 16-bit WAV file in memory, written by ``pcm_writer(wave_file)``."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        pcm_writer(wav_file)
    return buf.getvalue()


def _synthesize_piper_tts(text, language="en", speed=1.0):
    """Synthesize speech using piper (local). Returns (wav_bytes, sample_rate, 'wav') or (None, None, None).

    ``speed`` is accepted for a uniform backend signature but ignored: piper's
    length scale is baked into the downloaded voice."""
    model = get_tts_model(backend=tts_backends.PIPER)
    if model is None:
        return None, None, None

    try:
        sample_rate = srv._tts_sample_rates.get(tts_backends.PIPER, 22050)
        wav_bytes = _wav_container(lambda wav_file: model.synthesize_wav(text, wav_file), sample_rate)
        return wav_bytes, sample_rate, "wav"
    except Exception as e:
        print(f"[TTS ERROR] Piper synthesis failed: {e}")
        return None, None, None


def _synthesize_supertonic_tts(text, language="en", speed=1.0):
    """Synthesize speech using supertonic (local). Returns (wav_bytes, sample_rate, 'wav') or (None, None, None).

    One model covers 30 languages; anything outside them is synthesized
    language-agnostically rather than refused."""
    model = get_tts_model(backend=tts_backends.SUPERTONIC)
    if model is None:
        return None, None, None

    try:
        import numpy as np

        settings = _tts_settings()
        voice_name = settings.get("supertonic_voice") or tts_backends.DEFAULT_SUPERTONIC_VOICE
        style = _get_supertonic_style(model, voice_name)

        wav, _duration = model.synthesize(
            text,
            voice_style=style,
            lang=tts_backends.supertonic_lang(language),
            total_steps=tts_backends.clamp_supertonic_steps(settings.get("supertonic_steps")),
            speed=tts_backends.clamp_supertonic_speed(speed),
        )

        # float32 (1, N) in [-1, 1] -> the 16-bit PCM the browser decodes
        samples = np.clip(np.asarray(wav).reshape(-1), -1.0, 1.0)
        pcm = (samples * 32767.0).astype("<i2").tobytes()
        sample_rate = srv._tts_sample_rates.get(tts_backends.SUPERTONIC, model.sample_rate)
        wav_bytes = _wav_container(lambda wav_file: wav_file.writeframes(pcm), sample_rate)
        return wav_bytes, sample_rate, "wav"
    except Exception as e:
        print(f"[TTS ERROR] Supertonic synthesis failed: {e}")
        return None, None, None


def _get_supertonic_style(model, voice_name):
    """Voice style vectors for a preset, loaded once per voice."""
    style = srv._supertonic_styles.get(voice_name)
    if style is None:
        style = model.get_voice_style(voice_name=voice_name)
        srv._supertonic_styles[voice_name] = style
    return style


def _record_tts_ms(elapsed_ms, alpha=0.3):
    """Fold a TTS synth timing into the EMA (thread-safe)."""
    with srv._tts_synth_ms_lock:
        prev = srv._tts_synth_ms_ema
        srv._tts_synth_ms_ema = elapsed_ms if prev is None else alpha * elapsed_ms + (1 - alpha) * prev


def synthesize_tts(text, language="en"):
    """Synthesize speech from text. Returns (audio_bytes, sample_rate, format) or (None, None, None).

    The format is reported by the backend that produced the audio rather than
    inferred by the caller.
    """
    speed = _tts_settings().get("speed", 1.0)
    backend = tts_backends.get_backend(_get_tts_backend())

    _t0 = time.perf_counter()
    result = srv._TTS_SYNTHESIZERS[backend.id](text, language, speed)
    try:
        if result and result[0] is not None:
            _record_tts_ms((time.perf_counter() - _t0) * 1000.0)
    except Exception:
        pass
    return result


def _get_piper_model_dir(model_id):
    """Get the directory for a piper model, or None if model_id would escape the
    piper cache dir (model_id is request input on the download/remove routes)."""
    return safe_model_path(os.path.join(srv._tts_cache_dir, "piper"), model_id)


def _is_piper_model_downloaded(model_id):
    """Whether a piper voice is present *and* loadable.

    A voice is two files: the .onnx weights and its .onnx.json config, and
    PiperVoice.load raises without the second. Requiring only the .onnx meant a
    download that dropped between them reported the voice as ready, and the
    failure arrived later from the TTS path with nothing in it about downloads.
    Both must be non-empty: a zero-byte file is what an interrupted transfer
    leaves, and it satisfies "exists".
    """
    model_dir = _get_piper_model_dir(model_id)
    if not (model_dir and os.path.isdir(model_dir)):
        return False
    try:
        names = os.listdir(model_dir)
    except OSError:
        return False

    def _has(name):
        try:
            return os.path.getsize(os.path.join(model_dir, name)) > 0
        except OSError:
            return False

    onnx = [f for f in names if f.endswith(".onnx") and _has(f)]
    return any(_has(f"{f}.json") for f in onnx)


def _get_supertonic_dir():
    """Directory holding the supertonic assets."""
    return os.path.join(srv._tts_cache_dir, "supertonic")


def _supertonic_onnx_files(model_dir):
    """Every .onnx under a supertonic model directory, recursively."""
    found = []
    for root, _dirs, files in os.walk(model_dir):
        found.extend(os.path.join(root, f) for f in files if f.endswith(".onnx"))
    return found


def _is_supertonic_downloaded():
    """Whether every ONNX module supertonic needs is present, and none is empty.

    The download runs inside the third-party package, so it never gets our
    staging or verification — a dropped transfer is entirely possible and there
    is nothing to resume. The presence check the package offers cannot tell a
    finished module from a file that was created and never written, so at least
    refuse the zero-byte case: that is what an interrupted create leaves, and
    calling it ready sends the operator to a failure at speech time instead of a
    button that says Download.
    """
    model_dir = _get_supertonic_dir()
    if not os.path.isdir(model_dir):
        return False
    onnx_files = _supertonic_onnx_files(model_dir)
    if not onnx_files:
        return False
    try:
        if any(os.path.getsize(f) == 0 for f in onnx_files):
            return False
    except OSError:
        return False
    try:
        from supertonic.loader import has_all_onnx_modules
        return bool(has_all_onnx_modules(model_dir))
    except Exception:
        # Package missing or its layout changed - fall back to "are there onnx
        # files here at all", which is what the UI actually needs to know.
        return True
