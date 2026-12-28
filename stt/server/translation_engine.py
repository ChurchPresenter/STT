"""Loading and running the translation models in this process.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import shutil
import time
from sys import platform

from stt import model_disk as _model_disk, model_files as _model_files
from stt.ct2_translate import (
    ct2_model_dir as _ct2_model_dir,
    decode_ct2_tokens as _ct2_decode_tokens,
    madlad_source_tokens as _ct2_madlad_source_tokens,
    nllb_ct2_target_prefix as _ct2_nllb_target_prefix,
    nllb_source_tokens as _ct2_nllb_source_tokens,
    resolve_compute_type as _ct2_resolve_compute_type,
    score_to_confidence as _ct2_score_to_confidence,
    strip_target_prefix as _ct2_strip_target_prefix,
)
from stt.llm_translate import local_model_path as _llm_local_model_path
from stt.model_disk import model_presence
from stt.nllb_catalog import (
    NLLB_LANG_CODES,
    build_madlad_input,
    is_madlad_model,
    madlad_anti_repetition_defaults,
    resolve_translation_model_id as _resolve_translation_model_id,
)
from stt.text_utils import count_sentence_units, extract_context_translation
from stt.translation_utils import (
    should_use_fp16 as _should_use_fp16,
    translation_load_dtype as _translation_load_dtype,
)

srv: Any = None


def _local_fallback_ready():
    """Whether this machine could translate locally if the remote went away.

    Answers the question the "fall back to local translation" setting quietly
    assumes: is a local model actually on disk. Whisper-translate modes need no
    separate model — the ASR pass produces the translation — and an LLM session
    is ready when its GGUF is there. Checked on disk rather than by loading,
    because this runs on a settings page, not on the caption path.
    """
    lt = srv.config.get("live_translation", {})
    method = (lt.get("translation_method") or "nllb").strip().lower()
    if method in ("whisper_translate", "whisper_forced_lang"):
        return True
    if method == "llm":
        llm_cfg = lt.get("llm") or {}
        if (llm_cfg.get("provider") or "endpoint").strip().lower() != "local":
            return bool((llm_cfg.get("endpoint") or "").strip())
        path = (llm_cfg.get("gguf_path") or "").strip() or _llm_local_model_path(
            srv.MODELS_DIR, (llm_cfg.get("gguf_repo") or "").strip(),
            (llm_cfg.get("gguf_file") or "").strip())
        return bool(path and os.path.isfile(path))
    model_id = _resolve_live_translation_model_id(lt)
    if not model_id:
        return False
    # A CTranslate2 conversion counts: it is what actually runs, and the HF
    # weights are often deleted afterwards to reclaim the space.
    return model_presence(srv.MODELS_DIR, model_id.replace("/", "--")).downloaded


def _resolve_live_translation_model_id(lt_cfg):
    """Effective live-translation model id for the configured engine.

    Thin wrapper over stt.nllb_catalog.resolve_translation_model_id so session
    provenance (stt/session_meta.py) records the model that actually loads
    rather than a possibly-stale configured string, with no chance of the two
    resolutions drifting apart.
    """
    return _resolve_translation_model_id(lt_cfg, srv.MADLAD_DEFAULT_MODEL)


def _maybe_half_translation_model(model, device, use_fp16):
    """Convert the model to fp16 on GPU when requested (CUDA/MPS only — see
    _should_use_fp16). Returns (model, applied). Never raises: on failure it
    keeps the fp32 model so a bad fp16 path degrades instead of failing the load."""
    if not _should_use_fp16(use_fp16, device):
        return model, False
    try:
        return model.half(), True
    except Exception as e:
        print(f"[LIVE-TRANSLATION] fp16 conversion failed, staying fp32: {e}")
        return model, False


def _load_ct2_translator(hf_model_path, model_id, use_gpu, ct2_compute_type):
    """Load (converting once, cached) a CTranslate2 Translator for the model at
    hf_model_path. CT2 has no Metal backend, so Apple Silicon runs CPU int8 —
    which is the whole point (MADLAD-3B in ~3 GB). Sets _live_translation_device.
    Raises if the HF model isn't downloaded locally (conversion needs the weights)."""
    import ctranslate2
    device = "cuda" if (use_gpu and srv.torch.cuda.is_available()) else "cpu"
    # The card's capability decides whether fp16 is worth naming: a pre-Volta GPU
    # has no fast fp16 path, and int8_float16 there only earns a second cache
    # directory holding the same weights.
    _capability = None
    if device == "cuda":
        try:
            _props = srv.torch.cuda.get_device_properties(0)
            _capability = float(f"{_props.major}.{_props.minor}")
        except Exception:
            _capability = None  # unknown keeps the long-standing answer
    compute_type = _ct2_resolve_compute_type(ct2_compute_type or "auto", device, _capability)
    if not os.path.isdir(hf_model_path):
        raise RuntimeError(
            f"CTranslate2 backend needs '{model_id}' downloaded locally first "
            "(Model Manager). Cannot convert a hub-only model.")
    ct2_dir = _ct2_model_dir(hf_model_path, compute_type)
    # A conversion that was interrupted — the process killed, the machine
    # restarted, the disk filled — left a directory that exists and is not a
    # model. The only test was that the path was there, so the remains were then
    # handed to ctranslate2.Translator, which is a C++ reader: a crash rather
    # than an exception, and nothing to repair it since the path existed.
    if not _model_files.dir_status(ct2_dir, "ct2").complete:
        if os.path.isdir(ct2_dir):
            print(f"[CT2] Previous conversion at {ct2_dir} is incomplete; redoing it",
                  flush=True)
            shutil.rmtree(ct2_dir, ignore_errors=True)
        # One-time conversion from the official HF weights (transiently needs
        # ~model-size RAM). Cached beside the HF model, keyed by compute type.
        #
        # Built under a temporary name and moved into place, so an interruption
        # leaves no directory rather than half a model — the same rule the file
        # downloads follow with their .part staging.
        print(f"[CT2] Converting {model_id} -> {ct2_dir} ({compute_type})... one-time", flush=True)
        from ctranslate2.converters import TransformersConverter
        staging = f"{ct2_dir}.converting"
        shutil.rmtree(staging, ignore_errors=True)
        TransformersConverter(hf_model_path).convert(staging, quantization=compute_type, force=False)
        os.replace(staging, ct2_dir)
    _lt = srv.config.get("live_translation", {})
    intra = max(0, int(_lt.get("ct2_intra_threads", 4)))   # CPU compute threads (P-cores)
    inter = max(1, int(_lt.get("ct2_inter_threads", 1)))   # parallel batches
    translator = ctranslate2.Translator(ct2_dir, device=device, compute_type=compute_type,
                                        intra_threads=intra, inter_threads=inter)
    srv._live_translation_device = device
    print(f"[CT2] Translator loaded ({device}, {compute_type}, intra={intra} inter={inter})")
    return translator


def load_translation_model(use_gpu=True, model_id=None, use_fp16=False, use_ct2=False, ct2_compute_type="auto"):
    """
    Load a translation model (NLLB-200 or MADLAD-400).

    Args:
        use_gpu: Whether to use GPU acceleration
        model_id: HuggingFace model ID (e.g., "facebook/nllb-200-distilled-600M")
                  If None, defaults to facebook/nllb-200-distilled-600M
        use_fp16: Load in half precision on GPU (MPS/CUDA only; ignored on CPU)
        use_ct2: Use the CTranslate2 int8 backend (returns a Translator instead
                 of a transformers model; converts once from local HF weights)
        ct2_compute_type: CT2 quantization ("auto" -> int8 on CPU, int8_float16 on CUDA)

    Returns:
        Tuple of (model, tokenizer) — model is a transformers model or, with
        use_ct2, a ctranslate2.Translator.
    """
    srv._lazy_import_ml_libraries()
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # Use provided model_id or default
    if model_id is None:
        model_id = "facebook/nllb-200-distilled-600M"

    # Check ./models/ directory first for local copy
    local_dir_name = model_id.replace("/", "--")
    local_model_path = os.path.join(srv.MODELS_DIR, local_dir_name)

    if os.path.exists(local_model_path):
        model_path = local_model_path
        print(f"[INFO] Loading translation model from local: {model_path}")
        # Refuse a directory whose files no longer match what was downloaded.
        # An interrupted transfer used to leave a truncated pytorch_model.bin
        # under its real name; the failure surfaced minutes or days later as
        # "PytorchStreamReader failed reading zip archive: failed finding central
        # directory" from torch.load, on whichever thread happened to touch
        # translation next — a message with nothing in it about downloads.
        # Reported from the settings-save thread in the wild, which is why the
        # check belongs here rather than in any start-up precondition.
        #
        # Not on the CT2 path. There the weights are read from the conversion and
        # this directory supplies only the tokenizer, so an operator who reclaimed
        # the HF weights after converting — which the Model Manager treats as
        # downloaded, and which is the documented way to save several gigabytes —
        # would have a working setup refused for missing a file nothing reads.
        if not use_ct2:
            # No weights at all: checked first because transformers' own error
            # ("no file named model.safetensors, or pytorch_model.bin") names no
            # remedy. Usually weights reclaimed after a CT2 conversion. STT-2S.
            _no_weights = _model_disk.missing_weights_message(
                model_presence(srv.MODELS_DIR, local_dir_name), model_id)
            if _no_weights:
                raise _model_disk.ModelUnavailable(_no_weights)
            _incomplete = _model_files.manifest_mismatches(model_path)
            if _incomplete:
                raise _model_disk.ModelUnavailable(
                    f"The translation model '{model_id}' is incomplete on disk — "
                    f"{_model_files.describe_missing(_incomplete)} "
                    f"{'are' if len(_incomplete) > 1 else 'is'} missing or truncated. "
                    f"Download it again in the Model Manager (Settings -> Model Manager); "
                    f"the download now repairs what is already there."
                )
    else:
        model_path = model_id
        print(f"[INFO] Loading translation model from HuggingFace: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    if use_ct2:
        translator = _load_ct2_translator(model_path, model_id, use_gpu, ct2_compute_type)
        srv._live_translation_is_ct2 = True
        return translator, tokenizer
    srv._live_translation_is_ct2 = False

    bin_path = os.path.join(model_path, "pytorch_model.bin") if os.path.isdir(model_path) else None
    if bin_path and os.path.exists(bin_path) and not os.path.exists(os.path.join(model_path, "model.safetensors")):
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_config(cfg)
        state_dict = srv.torch.load(bin_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
    else:
        # Load straight to fp16 when the model is headed for a GPU and fp16 was
        # asked for, instead of loading fp32 and halving afterwards. That order
        # holds both copies at once: MADLAD-3B is ~11.8 GB of fp32 weights, so the
        # peak is ~17.7 GB — more than a 16 GB unified-memory Mac has, which put
        # MPS out of reach for that model even though its fp16 weights are ~5.9 GB.
        # low_cpu_mem_usage streams the checkpoint rather than building a second
        # full copy in RAM first.
        _load_dtype = _translation_load_dtype(
            use_fp16, use_gpu, srv.torch.cuda.is_available(),
            bool(getattr(srv.torch.backends, "mps", None) and srv.torch.backends.mps.is_available()),
        )
        _load_kwargs = {}
        if _load_dtype:
            _load_kwargs = {"torch_dtype": getattr(srv.torch, _load_dtype), "low_cpu_mem_usage": True}
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **_load_kwargs)

    # _maybe_half_translation_model stays as the fallback: it is a no-op when the
    # weights already loaded as fp16, and still does the conversion for the
    # state-dict branch above (which cannot take a load dtype).
    if use_gpu and srv.torch.cuda.is_available():
        model = model.to("cuda")
        srv._live_translation_device = "cuda"
        model, _fp16 = _maybe_half_translation_model(model, "cuda", use_fp16)
        print(f"[INFO] Translation model loaded on GPU (CUDA) (fp16={_fp16})")
    elif use_gpu and hasattr(srv.torch.backends, "mps") and srv.torch.backends.mps.is_available():
        model = model.to("mps")
        srv._live_translation_device = "mps"
        model, _fp16 = _maybe_half_translation_model(model, "mps", use_fp16)
        print(f"[INFO] Translation model loaded on GPU (MPS) (fp16={_fp16})")
    else:
        srv._live_translation_device = "cpu"
        if use_fp16:
            print("[LIVE-TRANSLATION] use_fp16 ignored on CPU")
        print("[INFO] Translation model loaded on CPU")
        if use_gpu:
            # GPU was requested but no accelerator was usable — translations will
            # be seconds-per-sentence instead of sub-second. This is the silent
            # failure mode behind "translations got slower" field reports (e.g. a
            # torch upgrade that dropped CUDA support for the installed driver).
            print(f"[WARNING] Translation model '{model_id}' requested GPU but is running on CPU — "
                  "expect slow translations. Check torch CUDA/MPS availability "
                  "(.venv python -c 'import torch; print(torch.cuda.is_available())').", flush=True)

    return model, tokenizer


def _translate_text_ct2(text, source_lang, target_lang, translator, tokenizer,
                        return_confidence=False, num_alternatives=0, generation_params=None):
    """Translate one string via the CTranslate2 int8 backend.

    CT2 works on token strings: encode with the HF tokenizer, translate_batch,
    decode. NLLB forces the target via target_prefix (stripped on decode);
    MADLAD carries it as a "<2xx>" prefix in the source text. Mirrors the
    transformers path's return shape (text, or dict with confidence/alternatives).
    """
    _is_madlad = is_madlad_model(srv._live_translation_model_id or "")
    gp = generation_params or {}
    num_beams = max(1, int(gp.get("num_beams", 2)))
    no_repeat = int(gp.get("no_repeat_ngram_size", 0))
    rep_pen = float(gp.get("repetition_penalty", 1.0))
    if _is_madlad:
        # MADLAD can loop; apply safe anti-repetition defaults unless tuned.
        rep_pen, no_repeat = madlad_anti_repetition_defaults(rep_pen, no_repeat)

    want_extras = return_confidence or num_alternatives > 0
    num_hyp = min(num_alternatives + 1, 5) if num_alternatives > 0 else 1
    beam_size = max(num_beams, num_hyp)

    tgt_code = None
    if _is_madlad:
        source = _ct2_madlad_source_tokens(tokenizer, text, target_lang)
        target_prefix = None
    else:
        src_code = NLLB_LANG_CODES.get(source_lang, "eng_Latn")
        tgt_code = NLLB_LANG_CODES.get(target_lang, "eng_Latn")
        source = _ct2_nllb_source_tokens(tokenizer, text, src_code)
        target_prefix = _ct2_nllb_target_prefix(tgt_code)

    _kwargs = {"beam_size": beam_size, "num_hypotheses": num_hyp,
               "return_scores": want_extras, "max_decoding_length": 1024}
    if target_prefix is not None:
        _kwargs["target_prefix"] = target_prefix
    if no_repeat > 0:
        _kwargs["no_repeat_ngram_size"] = no_repeat
    if rep_pen != 1.0:
        _kwargs["repetition_penalty"] = rep_pen

    _tr_t0 = time.perf_counter()
    results = translator.translate_batch([source], **_kwargs)
    try:
        _record_local_translate_ms((time.perf_counter() - _tr_t0) * 1000.0)
    except Exception:
        pass

    res = results[0]
    hyps = res.hypotheses
    scores = getattr(res, "scores", None) or []

    def _decode(tok_list):
        toks = _ct2_strip_target_prefix(tok_list, tgt_code) if tgt_code else tok_list
        return _ct2_decode_tokens(tokenizer, toks)

    if not hyps:
        return {"text": text, "confidence": None, "alternatives": []} if want_extras else text

    best = srv._apply_glossary(_decode(hyps[0]), source_lang, target_lang)
    if not want_extras:
        return best
    confidence = _ct2_score_to_confidence(scores[0]) if scores else None
    alternatives = [srv._apply_glossary(_decode(h), source_lang, target_lang) for h in hyps[1:]]
    return {"text": best, "confidence": confidence, "alternatives": alternatives}


def translate_text(text, source_lang, target_lang, model, tokenizer, return_confidence=False,
                   num_alternatives=0, generation_params=None, model_id=None, is_ct2=None):
    """
    Translate text using NLLB-200

    Args:
        text: Text to translate
        source_lang: Source language ISO code (e.g., 'en', 'fr')
        target_lang: Target language ISO code
        model: Loaded NLLB model
        tokenizer: Loaded NLLB tokenizer
        return_confidence: If True, return (text, confidence) tuple
        num_alternatives: Number of alternative translations to return (0 = none)
        generation_params: Dict of generation parameters (num_beams, length_penalty, etc.)

    Returns:
        Translated text string, or dict with text/confidence/alternatives if extras requested
    """
    if not text or not text.strip():
        if return_confidence or num_alternatives > 0:
            return {"text": text, "confidence": None, "alternatives": []}
        return text

    # Which engine this call is for. model/tokenizer are parameters, but these two
    # facts were read from the globals describing the LIVE model — so a caller that
    # loaded its own model (batch file transcription does) got the live model's
    # engine applied to a different model: a MADLAD file model tokenized as NLLB
    # receives no target-language prefix at all, and a transformers model would be
    # sent down the CTranslate2 path. Callers with their own model pass these.
    _ct2 = srv._live_translation_is_ct2 if is_ct2 is None else is_ct2
    _model_id = srv._live_translation_model_id if model_id is None else model_id

    # CTranslate2 backend uses a different (token-string) API — route to it and
    # leave the transformers path below untouched.
    if _ct2:
        return _translate_text_ct2(text, source_lang, target_lang, model, tokenizer,
                                   return_confidence, num_alternatives, generation_params)

    # MADLAD encodes the target as a "<2xx>" prefix on the input (no source
    # language, no forced_bos); NLLB sets tokenizer.src_lang + a forced target
    # token. Everything after tokenization is shared.
    _is_madlad = is_madlad_model(_model_id or "")
    if _is_madlad:
        inputs = tokenizer(build_madlad_input(text, target_lang),
                           return_tensors="pt", padding=True, truncation=True, max_length=1024)
    else:
        # Convert ISO codes to NLLB codes and set the source language
        tokenizer.src_lang = NLLB_LANG_CODES.get(source_lang, "eng_Latn")
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=1024)

    # Move inputs to same device as model (CUDA, MPS, or CPU)
    _device = next(model.parameters()).device
    if _device.type != "cpu":
        inputs = {k: v.to(_device) for k, v in inputs.items()}

    # Merge user generation params with defaults
    gp = generation_params or {}
    num_beams = gp.get("num_beams", 2)
    length_penalty = gp.get("length_penalty", 1.0)
    no_repeat_ngram_size = gp.get("no_repeat_ngram_size", 0)
    repetition_penalty = gp.get("repetition_penalty", 1.0)
    if _is_madlad:
        # MADLAD can loop; apply safe anti-repetition defaults unless tuned.
        repetition_penalty, no_repeat_ngram_size = madlad_anti_repetition_defaults(
            repetition_penalty, no_repeat_ngram_size)

    generate_kwargs = {
        "max_length": 1024,
        "num_beams": num_beams,
        "length_penalty": length_penalty,
        "early_stopping": True,
    }
    if not _is_madlad:
        # NLLB forces the target-language BOS token — validate it is known.
        tgt_nllb = NLLB_LANG_CODES.get(target_lang, "eng_Latn")
        forced_bos_id = tokenizer.convert_tokens_to_ids(tgt_nllb)
        if forced_bos_id == tokenizer.unk_token_id:
            print(f"[LIVE-TRANSLATION WARNING] Unknown target language token: {tgt_nllb} for lang={target_lang}, falling back to eng_Latn")
            forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")
        generate_kwargs["forced_bos_token_id"] = forced_bos_id

    # Only add these if non-default to avoid warnings
    if no_repeat_ngram_size > 0:
        generate_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
    if repetition_penalty != 1.0:
        generate_kwargs["repetition_penalty"] = repetition_penalty

    # Enable confidence scoring and/or alternatives
    if return_confidence or num_alternatives > 0:
        generate_kwargs["return_dict_in_generate"] = True
        generate_kwargs["output_scores"] = True
        if num_alternatives > 0:
            generate_kwargs["num_return_sequences"] = min(num_alternatives + 1, 5)
            generate_kwargs["num_beams"] = max(5, num_alternatives + 1)

    # Generate translation
    _tr_t0 = time.perf_counter()
    translated = model.generate(**inputs, **generate_kwargs)
    try:
        _record_local_translate_ms((time.perf_counter() - _tr_t0) * 1000.0)
    except Exception:
        pass

    if return_confidence or num_alternatives > 0:
        # Extract sequences and scores
        sequences = translated.sequences
        all_decoded = tokenizer.batch_decode(sequences, skip_special_tokens=True)

        # Compute confidence from sequence scores if available
        confidence = None
        if hasattr(translated, 'sequences_scores') and translated.sequences_scores is not None:
            import torch
            confidence = float(torch.exp(translated.sequences_scores[0]).item())

        best_text = srv._apply_glossary(all_decoded[0], source_lang, target_lang)
        alternatives = [srv._apply_glossary(t, source_lang, target_lang) for t in all_decoded[1:]] if len(all_decoded) > 1 else []

        return {"text": best_text, "confidence": confidence, "alternatives": alternatives}

    # Simple mode - decode and return
    result_text = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
    return srv._apply_glossary(result_text, source_lang, target_lang)


def translate_segments(segments, source_lang, target_lang, model, tokenizer, progress_callback=None, generation_params=None, context_window=1, model_id=None, is_ct2=None):
    """
    Translate a list of transcription segments

    Args:
        segments: List of segment dicts with 'text', 'start', 'end' keys
        source_lang: Source language ISO code
        target_lang: Target language ISO code
        model: Loaded NLLB model
        tokenizer: Loaded NLLB tokenizer
        progress_callback: Optional callback function(percent, status) for progress updates
        generation_params: Dict of generation parameters (num_beams, length_penalty, etc.)
        context_window: Number of segments to combine for context (1 = no batching)

    Returns:
        List of translated segment dicts with same structure
    """
    translated_segments = []
    total = len(segments)
    context_window = max(1, context_window)

    for i, seg in enumerate(segments):
        translated_text = None
        if context_window > 1 and i > 0:
            # Translate (context + target) in one call, then extract the target's
            # portion by sentence-count alignment
            start_idx = max(0, i - (context_window - 1))
            context_text = " ".join(segments[j]["text"] for j in range(start_idx, i)).strip()
            if context_text:
                num_ctx_sentences = count_sentence_units(context_text)
                combined_source = context_text + " " + seg["text"]
                ctx_char_ratio = (len(context_text) + 1) / max(1, len(combined_source))
                combined_translated = translate_text(combined_source, source_lang, target_lang, model, tokenizer, generation_params=generation_params, model_id=model_id, is_ct2=is_ct2)
                translated_text = extract_context_translation(combined_translated, num_ctx_sentences, ctx_char_ratio)
        if not translated_text:
            # No context, or alignment failed - translate the segment alone
            translated_text = translate_text(seg["text"], source_lang, target_lang, model, tokenizer, generation_params=generation_params, model_id=model_id, is_ct2=is_ct2)
        translated_segments.append({
            "text": translated_text,
            "start": seg["start"],
            "end": seg["end"]
        })

        # Report progress
        if progress_callback and total > 0:
            percent = int(70 + (i + 1) / total * 20)  # 70-90% range
            progress_callback(percent, f"Translating... ({i + 1}/{total} segments)")

    return translated_segments


def _empty_device_cache():
    """Release cached accelerator memory back to the OS (CUDA and MPS).

    Call AFTER gc.collect(): the allocators can only release blocks whose
    tensors have been collected. On MPS this is what actually returns model
    memory to macOS — without it the process keeps the freed memory reserved
    and a reload allocates a second full copy (swap death on ARM Macs)."""
    if srv.torch is None:
        return
    if srv.torch.cuda.is_available():
        srv.torch.cuda.empty_cache()
    _mps = getattr(srv.torch, "mps", None)
    if _mps is not None and hasattr(_mps, "empty_cache") and srv.torch.backends.mps.is_available():
        try:
            _mps.empty_cache()
        except Exception:
            pass


def _preload_cudnn(use_gpu):
    """Make cuDNN 9 loadable before faster_whisper/ctranslate2 is imported.

    ctranslate2 >= 4.5 dlopens cuDNN 9 itself and knows nothing about the
    venv's nvidia-cudnn wheel or torch's bundled copy, so resolve the lib
    directory from the running interpreter (works for any Python version/venv)
    instead of trusting the loader search path. No-op on macOS or CPU-only."""
    if not use_gpu or platform == "darwin":
        return
    import ctypes
    import importlib.util

    lib_dirs = []
    for mod in ("nvidia.cudnn", "torch"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, AttributeError, ValueError):
            spec = None
        for loc in (spec.submodule_search_locations or []) if spec else []:
            lib_dirs.append(os.path.join(loc, "lib"))
            if platform.startswith("win"):
                lib_dirs.append(os.path.join(loc, "bin"))

    if platform.startswith("win"):
        # cuDNN DLLs live in the wheel's bin/ (nvidia-cudnn) or torch/lib;
        # register them explicitly instead of relying on PATH.
        for d in lib_dirs:
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
        return

    cudnn_libs = [
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn.so.9",
    ]
    lib_dir = next((d for d in lib_dirs
                    if os.path.exists(os.path.join(d, "libcudnn.so.9"))), None)
    if not lib_dir:
        return
    for lib in cudnn_libs:
        lib_full_path = os.path.join(lib_dir, lib)
        if os.path.exists(lib_full_path):
            try:
                ctypes.CDLL(lib_full_path, mode=ctypes.RTLD_GLOBAL)
            except OSError as e:
                print(f"Warning: Could not preload {lib}: {e}")


def cleanup_translation_model(model, tokenizer):
    """Clean up translation model to free memory"""
    import gc

    del model
    del tokenizer

    gc.collect()
    _empty_device_cache()
    print("[CLEANUP] Translation model unloaded")


def _record_local_translate_ms(elapsed_ms, alpha=0.3):
    """Fold one local translation timing into the running EMA (thread-safe)."""
    with srv._local_translate_ms_lock:
        prev = srv._local_translate_ms_ema
        srv._local_translate_ms_ema = elapsed_ms if prev is None else alpha * elapsed_ms + (1 - alpha) * prev


def _record_remote_translate_ms(elapsed_ms, alpha=0.3):
    """Fold one remote-translation round-trip timing into the EMA (thread-safe)."""
    with srv._remote_translate_ms_lock:
        prev = srv._remote_translate_ms_ema
        srv._remote_translate_ms_ema = elapsed_ms if prev is None else alpha * elapsed_ms + (1 - alpha) * prev


def is_live_translation_ready():
    """True when a live translation can actually be produced right now: a remote
    endpoint is configured, the LLM is the engine and is up, or the local NLLB model
    has finished loading. Used to avoid persisting a warmup echo (the source text
    returned unchanged while the model is still loading)."""
    live_cfg = srv.config.get("live_translation", {})
    remote_cfg = live_cfg.get("remote", {})
    if remote_cfg.get("enabled") and remote_cfg.get("endpoint"):
        # A machine configured to offload can produce translations for its own
        # display regardless of whether it also hosts trusted clients. (Serving
        # a paired machine's request always translates locally — see
        # translate_remote's local_only=True — so this never causes chaining.)
        return True
    if live_cfg.get("translation_method") == "llm":
        # The LLM is the engine here; the NMT model is only its fallback, and
        # llm.fallback = "skip" means it is never loaded at all. Asking the NMT
        # flag in that configuration would report "not ready" for the whole
        # session, and every translated caption would be produced and then
        # silently dropped instead of saved.
        llm_cfg = live_cfg.get("llm") or {}
        if (llm_cfg.get("provider") or "endpoint").strip().lower() == "local":
            return srv.is_local_llm_loaded()
        return bool((llm_cfg.get("endpoint") or "").strip() and (llm_cfg.get("model") or "").strip())
    return srv._live_translation_model_loaded


def _warmup_translation_model(model, tokenizer, device):
    """Run one throwaway translation so MPS/CUDA compile their generate kernels
    here rather than on the first real request (a multi-second cold-start spike,
    worst right after a restart / hourly auto-update). No-op on CPU (nothing to
    pre-compile) and when disabled via config. Never raises — a warmup failure
    must not block model availability."""
    try:
        if not srv.config.get("live_translation", {}).get("warmup", True):
            return
        # CTranslate2 Translator has no .generate — warm it via its own path.
        if srv._live_translation_is_ct2:
            t0 = time.perf_counter()
            _translate_text_ct2("Hello.", "en", "es", model, tokenizer)
            print(f"[LIVE-TRANSLATION] Warmup (ct2/{device}) took {(time.perf_counter() - t0) * 1000:.0f}ms")
            return
        if device == "cpu":
            return
        num_beams = int((srv.config.get("live_translation", {}).get("generation_params", {}) or {}).get("num_beams", 2))
        t0 = time.perf_counter()
        # Mirror the real path per engine so the same generate kernels compile.
        _is_madlad = is_madlad_model(srv._live_translation_model_id or "")
        if _is_madlad:
            inputs = tokenizer(build_madlad_input("Hello.", "es"), return_tensors="pt")
            _warm_kwargs = {}
        else:
            tokenizer.src_lang = "eng_Latn"
            inputs = tokenizer("Hello.", return_tensors="pt")
            _warm_kwargs = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids("spa_Latn")}
        _dev = next(model.parameters()).device
        if _dev.type != "cpu":
            inputs = {k: v.to(_dev) for k, v in inputs.items()}
        model.generate(**inputs, max_length=8, num_beams=num_beams, **_warm_kwargs)
        print(f"[LIVE-TRANSLATION] Warmup ({device}) took {(time.perf_counter() - t0) * 1000:.0f}ms")
    except Exception as e:
        print(f"[LIVE-TRANSLATION] Warmup failed (non-fatal): {e}")


def get_live_translation_model(use_gpu=True, model_id=None):
    """Get or load the live translation model (singleton pattern).
    If model_id differs from the currently loaded model, unloads and reloads."""


    with srv._live_translation_lock:
        # No model configured is a choice, not a failure: the operator selected
        # "None" so this machine keeps no fallback weights resident — on a
        # memory-bound box that is the room a larger LLM needs. Guarding here
        # rather than at each caller covers all five of them at once, including
        # /api/translate/preload, which an offload client calls on every service
        # start and which would otherwise load the model the choice was avoiding.
        #
        # Without this, an empty id reached load_translation_model(), where ""
        # joined to MODELS_DIR is a real directory — so it tried to load the
        # models folder as a model and raised, once per caption.
        if not (model_id or "").strip():
            if not srv._no_fallback_model_logged:
                print("[LIVE-TRANSLATION] no fallback model configured — captions this "
                      "engine declines will stay in the source language")
                srv._no_fallback_model_logged = True
            return None, None
        srv._no_fallback_model_logged = False

        # Don't load model if transcription is actively stopping (to prevent GPU memory leak)
        status = srv._ts_get("status", "")
        if srv._live_translation_model is None and status == "stopping":
            print("[LIVE-TRANSLATION] Skipping model load - transcription is stopping")
            return None, None

        srv._live_translation_model_wanted = True

        _lt_cfg = srv.config.get("live_translation", {})
        _want_ct2 = bool(_lt_cfg.get("use_ctranslate2", False))

        # If model_id OR the inference backend changed, unload so it reloads correctly.
        if srv._live_translation_model is not None and (
                (model_id and srv._live_translation_model_id and model_id != srv._live_translation_model_id)
                or (_want_ct2 != srv._live_translation_is_ct2)):
            _why = "backend" if _want_ct2 != srv._live_translation_is_ct2 else "model"
            print(f"[LIVE-TRANSLATION] {_why} changed ({srv._live_translation_model_id}, ct2={srv._live_translation_is_ct2}) -> "
                  f"({model_id}, ct2={_want_ct2}), reloading...")
            import gc
            del srv._live_translation_model
            del srv._live_translation_tokenizer
            srv._live_translation_model = None
            srv._live_translation_tokenizer = None
            srv._live_translation_model_loaded = False
            srv._live_translation_model_id = None
            gc.collect()
            _empty_device_cache()
            get_server_text_cache().clear()  # results were from the old model

        if srv._live_translation_model is None:
            srv._live_translation_model_loading = True
            try:
                print(f"[LIVE-TRANSLATION] Loading live translation model: {model_id or 'default'} (ct2={_want_ct2})...")
                srv._live_translation_model, srv._live_translation_tokenizer = load_translation_model(
                    use_gpu=use_gpu,
                    model_id=model_id,
                    use_fp16=_lt_cfg.get("use_fp16", False),
                    use_ct2=_want_ct2,
                    ct2_compute_type=_lt_cfg.get("ct2_compute_type", "auto"),
                )
                srv._live_translation_model_loaded = True
                srv._live_translation_model_id = model_id
                print(f"[LIVE-TRANSLATION] Live translation model loaded: {model_id or 'default'}")
                # The weights that actually loaded, and the device they landed on.
                # Only knowable here: loading is lazy, so the session db exists first.
                srv._record_session_meta_change(**{
                    "mt.effective.model": model_id,
                    "mt.effective.device": srv._live_translation_device,
                })
                _warmup_translation_model(srv._live_translation_model, srv._live_translation_tokenizer, srv._live_translation_device)
            finally:
                srv._live_translation_model_loading = False
        return srv._live_translation_model, srv._live_translation_tokenizer


def unload_live_translation_model():
    """Unload the live translation model to free GPU memory"""
    import gc

    srv._live_translation_model_wanted = False
    with srv._live_translation_lock:
        if srv._live_translation_model_wanted:
            # A preload re-requested the model while this unload waited on the
            # lock (quick stop->start) — keep it loaded
            print("[LIVE-TRANSLATION] Unload cancelled: model re-requested")
            return
        if srv._live_translation_model is not None:
            print("[LIVE-TRANSLATION] Unloading live translation model...")
            del srv._live_translation_model
            del srv._live_translation_tokenizer
            srv._live_translation_model = None
            srv._live_translation_tokenizer = None
            srv._live_translation_model_loaded = False
            srv._live_translation_model_id = None
            srv._live_translation_device = None
            gc.collect()
            _empty_device_cache()
            # Drop server-side text cache: it may hold results from the model
            # we're unloading (a reload could change model/precision/output).
            get_server_text_cache().clear()
            print("[LIVE-TRANSLATION] Live translation model unloaded")


def is_live_translation_model_loaded():
    """Check if the live translation model is currently loaded"""
    return srv._live_translation_model_loaded


def is_live_translation_model_loading():
    """Check if the live translation model is currently being loaded"""
    return srv._live_translation_model_loading


def get_translation_cache():
    """Get the global translation cache"""
    return srv._translation_cache


def get_server_text_cache():
    """Get the server-side text translation cache (for offloaded requests)."""
    return srv._server_text_cache
