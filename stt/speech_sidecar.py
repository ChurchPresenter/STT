"""A streaming speech model in a process of its own.

Started by ``stt/streaming_engine.py``, never imported by the server: a crash, a leak or an
out-of-memory error in here costs a restart, not the captions. Reads raw 16 kHz mono s16le
on stdin until it closes and writes one JSON object per line on stdout: ``{"ready": true}``
once, then ``{"words": [{"text", "start", "end"}], "audio": seconds}``.

Both models hold each word until another follows, so the last one before a gap is released
here. They also keep state for as long as they are fed, and are started afresh at a real
pause. Not at every gap: they recognise worse without what came before.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from typing import Any, Callable, Iterator, List, Optional, TextIO, Tuple

RATE = 16000
#: Seconds without new text before the held word is released. Text comes in bursts.
GAP = 0.8
#: (stretch at least this long, seconds without new text that then start the model afresh)
PAUSES = ((600.0, 1.0), (120.0, 1.6), (0.0, 3.0))
#: A stretch with no words at all (music, silence) is started afresh this often.
IDLE_STRETCH = 60.0
#: Heard again by the next stretch. The models look ahead, so a word that has just begun is
#: already in the audio they were given; without this its first syllable would be lost.
OVERLAP = 0.9
MAX_RAM_MB = 6000
#: (text, start, end). The text begins with a space, or it continues the piece before it.
Word = Tuple[str, float, float]


def stretch_over(heard: float, last_word: Optional[float]) -> bool:
    """Whether to start the model afresh. Both are seconds since this stretch began;
    ``last_word`` is when the last piece of text arrived, None when there was none."""
    if last_word is None:
        return heard >= IDLE_STRETCH
    return heard - last_word >= next(pause for since, pause in PAUSES if heard >= since)


class AudioFeed:
    """Bytes from stdin, handed out as exact numbers of samples."""

    def __init__(self, read: Callable[[], bytes]) -> None:
        self._read = read
        self._buf = bytearray()
        self._cond = threading.Condition()
        self._eof = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        while True:
            data = self._read()
            with self._cond:
                self._buf.extend(data)
                self._eof = not data
                self._cond.notify_all()
            if not data:
                return

    def take(self, samples: int) -> bytes:
        """Wait for ``samples``. Shorter, or empty, only once the input has ended."""
        with self._cond:
            self._cond.wait_for(lambda: self._eof or len(self._buf) >= samples * 2)
            n = min(samples * 2, len(self._buf) // 2 * 2)
            data = bytes(self._buf[:n])
            del self._buf[:n]
            return data

    def put_back(self, data: bytes) -> None:
        with self._cond:
            self._buf[:0] = data


class TextToWords:
    """Whole words out of text that arrives in pieces, for a model that gives no times."""

    def __init__(self) -> None:
        self._held = ""
        self._open = False  # the last word was let go before anything followed it

    def add(self, text: str, now: float, *, last: bool = False) -> List[Word]:
        self._held += text
        cut = len(self._held) if last else max(self._held.rfind(" "), self._held.rfind("\n")) + 1
        done, self._held = self._held[:cut], self._held[cut:]
        # Spread back from now at a speaking pace: only their order and rough place matter.
        words = [" " + w for w in done.split()]
        if words:
            if self._open and not done[0].isspace():
                words[0] = words[0][1:]
            self._open = not done[-1].isspace()
        elif done:
            self._open = False
        return [(w, now - 0.3 * (len(words) - i), now - 0.3 * (len(words) - i - 1)) for i, w in enumerate(words)]


def late_ending(released: str, now: str) -> Tuple[str, bool]:
    """What has been added to the last word since it was let go, and whether that word is over.

    A word is let go at a gap, and its full stop often comes just after. Both texts are
    everything the model has written in this stretch.
    """
    added = now[len(released):] if now.startswith(released) else " "
    ending = added.split(None, 1)[0] if added and not added[0].isspace() else ""
    return ending, len(ending) < len(added)


def message(words: List[Word], offset: float, heard: float) -> dict:
    return {"words": [{"text": text.rstrip(), "start": round(offset + max(0.0, start), 3),
                       "end": round(offset + max(0.0, end), 3)} for text, start, end in words if text.strip()],
            "audio": round(heard, 3)}


def ram_mb() -> float:
    """Memory this process holds now, or 0 when it cannot be told."""
    try:
        if sys.platform == "linux":
            with open("/proc/self/statm", encoding="ascii") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
        import psutil

        return float(psutil.Process().memory_info().rss) / 2**20
    except Exception:
        return 0.0


def watch_ram(limit_mb: float) -> None:
    """End this process before it can take the machine with it. The server starts another."""
    def run() -> None:
        while not threading.Event().wait(5):
            used = ram_mb()
            if used > limit_mb:
                print(f"[ENGINE] using {used:.0f} MB of memory, over the {limit_mb:.0f} MB limit; restarting",
                      file=sys.stderr, flush=True)
                os._exit(3)

    threading.Thread(target=run, daemon=True).start()


def load_plainly(cls: Any, folder: str, *_args: Any, config: Any, **_options: Any) -> Any:
    """Build the model and put its weights in, the same with every version of transformers."""
    from safetensors.torch import load_file

    model = cls(config)
    model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")))
    return model


def run_gigaam(folder: str, language: str, feed: AudioFeed, ready: Callable[[], None],
               emit: Callable[[List[Word], float, float], None]) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, PreTrainedModel

    # The model's own loader calls this one, which since transformers 5 builds a model without
    # its memory first. GigaAM works out its filters while it is built and cannot.
    PreTrainedModel.from_pretrained = classmethod(load_plainly)  # type: ignore[assignment]
    model = AutoModel.from_pretrained(folder, trust_remote_code=True, device="cuda", fp16_encoder=True,
                                      local_files_only=True).eval()
    stream = model.create_stream(future_context_ms=640, word_timestamps=True)
    step = RATE * 16 // 100

    def hear(raw: bytes) -> Any:
        return stream.transcribe_partial(torch.from_numpy(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0))

    for _ in range(20):
        hear(bytes(step * 2))
    stream.reset_state()
    ready()
    offset, heard, seen, last = 0.0, 0.0, 0, None
    tail, held = b"", False
    overlap = int(OVERLAP * RATE) * 2

    tokenizer = stream._decoders["e2e"][1].tokenizer
    released: Optional[str] = None  # the text so far when a word was let go, until that word is over

    def written() -> str:
        return "".join(tokenizer.id_to_str(t) for t in stream.decoder_states["e2e"].tokens).replace("\u2581", " ")

    def send(result: Any, before: float = float("inf")) -> None:
        emit([(" " + w.text.strip(), w.start, w.end) for w in result["e2e"].words or [] if w.start < before],
             offset, offset + heard)

    while True:
        raw = feed.take(step)
        if raw:
            result = hear(raw)
            heard += len(raw) / 2 / RATE
            count = len(stream.decoder_states["e2e"].tokens)
            if released is not None and count != seen:
                ending, over = late_ending(released, written())
                if ending:
                    emit([(ending, heard, heard)], offset, offset + heard)
                released = None if over else released + ending
            send(result)
            if count != seen:
                seen, last, held = count, heard, True
            elif held and last is not None and heard - last >= GAP:
                held = False
                send({"e2e": stream._publish(tokenizer, stream.decoder_states["e2e"], True)})
                released = written()
            tail = (tail + raw)[-overlap:]
        if len(raw) < step * 2:
            send(stream.flush())
            return
        if stretch_over(heard, last):
            send(stream.flush(), before=heard - OVERLAP)
            feed.put_back(tail)
            stream.reset_state()
            offset, heard, seen, last, tail, held = offset + heard - OVERLAP, 0.0, 0, None, b"", False
            released = None


def run_nemotron(folder: str, language: str, feed: AudioFeed, ready: Callable[[], None],
                 emit: Callable[[List[Word], float, float], None]) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor, TextIteratorStreamer

    proc = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModelForRNNT.from_pretrained(folder, device_map="cuda", local_files_only=True,
                                             dtype=torch.float32, use_kernels=False).eval()
    # Some languages are known only with a country: "vi" is "vi-VN".
    known = proc.prompt_dictionary
    language = next((k for k in known if k == language or k.startswith(language + "-")), "auto")
    proc.set_num_lookahead_tokens(13)
    delay = proc.streaming_latency_ms / 1000
    hop, n_fft = proc.feature_extractor.hop_length, proc.feature_extractor.n_fft
    first_n, next_n = proc.num_samples_first_audio_chunk, proc.num_samples_per_audio_chunk
    first_mel, next_mel = proc.num_mel_frames_first_audio_chunk, proc.num_mel_frames_per_audio_chunk

    def features(audio: Any, first: bool) -> Any:
        return proc(audio, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=first,
                    language=language, return_tensors="pt").to(model.device, dtype=model.dtype)

    def stretch(take: Callable[[int], bytes], offset: float) -> Tuple[float, bool]:
        """One run of the model, up to a pause. (seconds used, whether the input ended)"""
        audio = np.zeros(0, dtype=np.float32)
        dropped, got, last, ended, held = 0, 0, None, False, False
        text = TextToWords()

        def fill(upto: int) -> bool:
            """Audio up to a sample of this stretch, padded with silence if the input ends."""
            nonlocal audio, got, ended
            raw = take(upto - dropped - len(audio))
            got += len(raw) // 2
            audio = np.concatenate((audio, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0))
            short = upto - dropped - len(audio)
            if short > 0:
                ended = True
                audio = np.concatenate((audio, np.zeros(short, dtype=np.float32)))
            return bool(raw)

        if not fill(first_n):
            return 0.0, True
        head = features(audio[:first_n], True)

        def chunks() -> Iterator[Any]:
            nonlocal audio, dropped, held
            yield head.input_features[:, :first_mel, :]
            mel = first_mel
            while not ended and not stretch_over(got / RATE, last):
                if held and last is not None and got / RATE - last >= GAP:
                    held = False
                    streamer.end()
                start = mel * hop - n_fft // 2
                fill(start + next_n)
                yield features(audio[start - dropped:start - dropped + next_n], False).input_features
                mel += next_mel
                keep = max(0, mel * hop - n_fft // 2 - dropped)
                audio, dropped = audio[keep:], dropped + keep

        class Streamer(TextIteratorStreamer):  # type: ignore[misc]
            def on_finalized_text(self, piece: str, stream_end: bool = False) -> None:
                nonlocal last, held
                if piece.strip() and not stream_end:
                    last, held = got / RATE, True
                words = text.add(piece, got / RATE - delay, last=stream_end)
                if words:
                    emit(words, offset, offset + got / RATE)

        streamer = Streamer(proc.tokenizer, skip_special_tokens=True)
        with torch.inference_mode():
            model.generate(**{**head, "input_features": chunks(), "streamer": streamer})
        if ended:
            return got / RATE, True
        tail = audio[-int(OVERLAP * RATE):]
        put_back((tail * 32768.0).astype(np.int16).tobytes())
        return got / RATE - len(tail) / RATE, False

    quiet, real_emit = [bytes(RATE * 6)], emit
    emit = lambda *_a: None  # noqa: E731 - warm up without sending anything

    def silence(samples: int) -> bytes:
        out, quiet[0] = quiet[0][:samples * 2], quiet[0][samples * 2:]
        return out

    put_back: Callable[[bytes], None] = lambda _data: None
    stretch(silence, 0.0)
    emit, put_back = real_emit, feed.put_back
    ready()
    offset, ended = 0.0, False
    while not ended:
        heard, ended = stretch(feed.take, offset)
        offset += heard


RUNNERS = {"gigaam-v4": run_gigaam, "nemotron-3.5": run_nemotron}


def own_input() -> TextIO:
    """The pipe to the server, moved off standard input.

    Windows lets one thing at a time use a pipe, and starting a library looks at standard input.
    While a thread waits there for the next message, a library that loads waits for that thread:
    GigaAM never got past loading. Must run before this folder leaves ``sys.path``.
    """
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from stt.shutdown_channel import detach_stdin
    finally:
        sys.path.pop(0)
    return detach_stdin().stream


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True, choices=sorted(RUNNERS))
    p.add_argument("--model", required=True)
    p.add_argument("--libraries", required=True)
    p.add_argument("--language", default="auto")
    p.add_argument("--gpu-memory-mb", type=int, default=0)
    a = p.parse_args(argv)

    # Libraries print to stdout; the protocol needs it to itself.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    source = own_input()

    def send(obj: dict) -> None:
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    def emit(words: List[Word], offset: float, heard: float) -> None:
        if words:
            send(message(words, offset, heard))

    # This folder holds modules named like other people's; the model's own libraries come first.
    sys.path[0] = a.libraries
    import torch

    if a.gpu_memory_mb > 0:
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_memory_mb / total))
    watch_ram(MAX_RAM_MB)
    RUNNERS[a.engine](a.model, a.language, AudioFeed(lambda: os.read(source.fileno(), 65536)), lambda: send({"ready": True}), emit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
