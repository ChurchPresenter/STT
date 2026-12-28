"""The translation LLM's own process. Started by stt/llm_process.py, never imported by the server.

Reads one JSON object per line on stdin and answers each on stdout. The first line out is
``{"device": ...}`` once the model is loaded, or ``{"error": ...}``. It ends when stdin closes,
which is also what happens when the server dies.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import queue
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

#: Prompt tokens worked on at a time. 512 is the library's own choice; 128 took 480 MB less of
#: the card with Gemma 4 12B and was no slower on captions.
MICRO_BATCH = 128


def gpu_layers(setting: str, has_gpu: bool) -> int:
    """All layers on "auto" when there is a card, else the number asked for."""
    try:
        return int(setting)
    except ValueError:
        return -1 if has_gpu else 0


def supported(options: Dict[str, Any], function: Callable[..., Any]) -> Dict[str, Any]:
    """Only the options this version of the library knows."""
    known = inspect.signature(function).parameters
    return {k: v for k, v in options.items() if k in known}


def answer(llm: Any, request: Dict[str, Any]) -> Any:
    op = request["op"]
    if op == "count":
        return len(llm.tokenize(request["text"].encode("utf-8")))
    common = {"temperature": request.get("temperature", 0.0), "max_tokens": request["max_tokens"]}
    if op == "chat":
        return llm.create_chat_completion(messages=request["messages"], **common)
    if op == "complete":
        return llm.create_completion(prompt=request["prompt"], stop=request.get("stop") or [], **common)
    raise ValueError(f"unknown request {op!r}")


def serve(llm: Any, lines: TextIO, send: Callable[[Dict[str, Any]], None]) -> None:
    """Answer until ``lines`` ends. Generations take turns; counting tokens does not wait for them."""
    work: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def handle(request: Dict[str, Any]) -> None:
        try:
            send({"id": request["id"], "result": answer(llm, request)})
        except Exception as e:
            send({"id": request.get("id"), "error": f"{type(e).__name__}: {e}"})

    def generate() -> None:
        while True:
            request = work.get()
            if request is None:
                return
            handle(request)

    worker = threading.Thread(target=generate, daemon=True)
    worker.start()
    for line in lines:
        request = json.loads(line)
        if request["op"] == "count":
            handle(request)
        else:
            work.put(request)
    work.put(None)
    worker.join(1)


def load(path: str, n_ctx: int, layers: str) -> Tuple[Any, str]:
    """The loaded model, and where it runs: "cuda", "metal" or "cpu"."""
    if sys.platform != "darwin":
        # The CUDA build needs the CUDA libraries torch ships, and only finds them once torch is in.
        import torch  # noqa: F401
    import llama_cpp

    has_gpu = bool(llama_cpp.llama_supports_gpu_offload())
    n = gpu_layers(layers, has_gpu)
    options = supported({"n_ubatch": MICRO_BATCH, "flash_attn": True, "swa_full": False},
                        llama_cpp.Llama.__init__) if n else {}
    llm = llama_cpp.Llama(model_path=path, n_ctx=n_ctx, n_gpu_layers=n, verbose=False, **options)
    device = "cpu" if not (n and has_gpu) else "metal" if sys.platform == "darwin" else "cuda"
    return llm, device


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n-ctx", type=int, required=True)
    p.add_argument("--gpu-layers", default="auto")
    a = p.parse_args(argv)

    # Libraries print to stdout; the protocol needs it to itself.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    lock = threading.Lock()

    def send(message: Dict[str, Any]) -> None:
        with lock:
            out.write(json.dumps(message, ensure_ascii=False) + "\n")
            out.flush()

    # This folder holds modules named like other people's.
    sys.path.pop(0)
    try:
        llm, device = load(a.model, a.n_ctx, a.gpu_layers)
    except Exception as e:
        send({"error": f"{type(e).__name__}: {e}"})
        return 1
    send({"device": device})
    serve(llm, os.fdopen(0, encoding="utf-8"), send)
    os._exit(0)  # the native library is not worth taking apart


if __name__ == "__main__":
    sys.exit(main())
