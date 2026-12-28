"""Local text-to-speech returns audio, not an empty WAV file.

piper 1.3.0 turned ``synthesize`` into a generator that ignores the file it is handed, so
the old call raised nothing and returned a header with no sound. The two engines name their
calls differently: supertonic has only ``synthesize``.
"""
import io
import sys
import wave
from types import SimpleNamespace

import pytest

from conftest import extract_definitions
from stt import tts_backends


class PiperVoice:
    """piper 1.3.0 and later: only synthesize_wav writes to the file."""

    def synthesize(self, text, syn_config=None):
        yield b"\x01\x00" * 100

    def synthesize_wav(self, text, wav_file):
        for chunk in self.synthesize(text):
            wav_file.writeframes(chunk)


class SupertonicTTS:
    sample_rate = 44100

    def synthesize(self, text, **options):
        return Samples(), 0.1


class Samples:
    """The few numpy operations the server applies; CI installs no numpy."""

    def reshape(self, *_):
        return self

    def __mul__(self, _):
        return self

    def astype(self, _):
        return self

    def tobytes(self):
        return b"\x01\x00" * 100


@pytest.mark.parametrize("function,voice", [
    ("_synthesize_piper_tts", PiperVoice()), ("_synthesize_supertonic_tts", SupertonicTTS())])
def test_the_audio_is_not_empty(monkeypatch, function, voice):
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(asarray=lambda a: a, clip=lambda a, lo, hi: a))
    ns = extract_definitions("speech_to_text.py", ["_wav_container", function], {
        "tts_backends": tts_backends, "get_tts_model": lambda backend: voice, "_tts_sample_rates": {},
        "_tts_settings": dict, "_get_supertonic_style": lambda model, name: None})
    data, _rate, kind = ns[function]("Good morning")
    assert kind == "wav"
    with wave.open(io.BytesIO(data)) as wav:
        assert wav.getnframes() == 100
