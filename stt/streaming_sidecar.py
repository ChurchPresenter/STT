"""Streaming Whisper in a process of its own.

Run by ``stt/streaming_engine.py`` with the interpreter that has SimulStreaming's
dependencies, never imported by the server: a crash or an out-of-memory error in here
costs a restart, not the captions. Reads raw 16 kHz mono s16le on stdin until it closes,
writes one JSON object per line on stdout: ``{"ready": true}`` once, then
``{"words": [{"text", "start", "end"}], "audio": seconds}``.

SimulStreaming (MIT, Charles University): https://github.com/ufal/SimulStreaming
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from typing import Any, List

RATE = 16000


def _load_half(name: str, download_root: str = "", **_: Any) -> Any:
    """Load at the checkpoint's own half precision, which is half the memory of the
    stock loader and what lets it share a 10 GB card with the rest of the server."""
    import torch
    from simulstreaming.whisper.simul_whisper.whisper import _ALIGNMENT_HEADS
    from simulstreaming.whisper.simul_whisper.whisper.model import ModelDimensions, Whisper

    for cls in (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Embedding):
        cls.reset_parameters = lambda self: None  # type: ignore[method-assign,assignment]
    ck = torch.load(os.path.join(download_root, name + ".pt"), map_location="cpu", mmap=True)
    torch.set_default_dtype(torch.float16)
    try:
        model = Whisper(ModelDimensions(**ck["dims"]))
    finally:
        torch.set_default_dtype(torch.float32)
    model.load_state_dict(ck["model_state_dict"])
    model.set_alignment_heads(_ALIGNMENT_HEADS[name])
    model.encoder.register_forward_pre_hook(lambda mod, a: (a[0].half(), *a[1:]))
    return model.half().to("cuda")


def main(argv: "List[str] | None" = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--language", default="auto")
    p.add_argument("--chunk-seconds", type=float, default=1.2)
    p.add_argument("--frame-threshold", type=int, default=25)
    p.add_argument("--memory-mb", type=int, default=0)
    a = p.parse_args(argv)

    # Libraries print to stdout; the protocol needs it to itself.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def send(message: Any) -> None:
        out.write(json.dumps(message, ensure_ascii=False) + "\n")
        out.flush()

    sys.path.insert(0, a.repo)
    import numpy as np
    import torch
    from silero_vad import load_silero_vad

    if a.memory_mb > 0:
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory_mb / total))
    # The pinned package, not torch.hub's live GitHub checkout (which also stops to ask).
    torch.hub.load = lambda *_a, **_k: (load_silero_vad(onnx=True), None)

    import simulstreaming.whisper.simul_whisper.simul_whisper as sw
    from simulstreaming.whisper.whisper_streaming.vac_online_processor import VACOnlineASRProcessor
    from simulstreaming_whisper import SimulWhisperASR, SimulWhisperOnline
    sw.load_model = _load_half

    asr = SimulWhisperASR(
        language=a.language, model_path=a.model, cif_ckpt_path=None, frame_threshold=a.frame_threshold,
        audio_max_len=30.0, audio_min_len=0.0, segment_length=a.chunk_seconds, beams=1, task="transcribe",
        decoder_type="greedy", never_fire=False, init_prompt=None, static_init_prompt=None,
        max_context_tokens=None, logdir=None)
    online = VACOnlineASRProcessor(a.chunk_seconds, SimulWhisperOnline(asr))
    asr.warmup(np.zeros(RATE, dtype=np.float32))
    online.init()
    send({"ready": True})

    buf, cond, eof = bytearray(), threading.Condition(), [False]

    def read() -> None:
        while True:
            data = os.read(0, 65536)
            with cond:
                if data:
                    buf.extend(data)
                else:
                    eof[0] = True
                cond.notify()
            if not data:
                return

    threading.Thread(target=read, daemon=True).start()
    heard = 0

    def emit(result: Any) -> None:
        words = [{"text": w["text"], "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                 for w in (result or {}).get("words") or []]
        if words:
            send({"words": words, "audio": round(heard / RATE, 3)})

    while True:
        with cond:
            cond.wait_for(lambda: eof[0] or len(buf) >= RATE * 2 // 25)
            n = len(buf) // 2 * 2
            raw = bytes(buf[:n])
            del buf[:n]
            done = eof[0]
        if raw:
            heard += len(raw) // 2
            online.insert_audio_chunk(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)
            try:
                emit(online.process_iter())
            except AssertionError as exc:  # SimulStreaming's own loop logs these and carries on
                print(f"[STREAM-ASR] assertion: {exc!r}", file=sys.stderr, flush=True)
        if done:
            emit(online.finish())
            return 0


if __name__ == "__main__":
    sys.exit(main())
