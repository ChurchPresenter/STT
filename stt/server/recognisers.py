"""The speech recognisers, and the one that listens live.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
import json
import os
import threading
from typing import Any, ClassVar

from stt import early_release as _early_release, model_files as _model_files

srv: Any = None


class ModelFactory:
    """Factory class for loading different types of speech-to-text models"""

    _model_cache: ClassVar[dict] = {}  # shared across instances by design
    _cache_lock = threading.Lock()

    @staticmethod
    def load_model(model_config, use_gpu=True):
        """
        Load a speech-to-text model based on configuration with caching

        Args:
            model_config: Dictionary with model configuration
            use_gpu: Whether to use GPU acceleration

        Returns:
            Tuple of (model, processor/tokenizer, model_type)
        """
        # Import ML libraries before using them
        srv._lazy_import_ml_libraries()

        model_type = model_config.get("type", "whisper")
        if use_gpu and srv.torch.cuda.is_available():
            device = "cuda"
        elif use_gpu and hasattr(srv.torch.backends, "mps") and srv.torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        # Create cache key
        cache_key = f"{model_type}_{model_config!s}_{device}"

        # Check cache first
        with ModelFactory._cache_lock:
            if cache_key in ModelFactory._model_cache:
                print(f"Using cached {model_type} model on {device}")
                return ModelFactory._model_cache[cache_key]

        print(f"Loading {model_type} model on {device}...")

        try:
            if model_type == "whisper":
                # Check for backend preference (faster-whisper or standard whisper)
                backend = model_config.get("backend")
                if backend == "faster-whisper":
                    print("Using faster-whisper backend (4-10x faster)")
                    model, processor, model_type_return = ModelFactory._load_faster_whisper(
                        model_config["whisper"], use_gpu
                    )
                else:
                    print("Using standard OpenAI Whisper backend")
                    model, processor, model_type_return = ModelFactory._load_whisper(
                        model_config["whisper"], use_gpu
                    )
            elif model_type == "huggingface":
                model, processor, model_type_return = ModelFactory._load_huggingface(
                    model_config["huggingface"], device
                )
            elif model_type == "custom":
                model, processor, model_type_return = ModelFactory._load_custom(
                    model_config["custom"], device
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            # Cache the loaded model
            with ModelFactory._cache_lock:
                ModelFactory._model_cache[cache_key] = (
                    model,
                    processor,
                    model_type_return,
                )

            return model, processor, model_type_return
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            raise

    @staticmethod
    def cleanup_models():
        """Clean up all cached models to free memory"""
        import gc

        with ModelFactory._cache_lock:
            # First, copy items and clear cache to remove references
            cache_items = list(ModelFactory._model_cache.items())
            ModelFactory._model_cache.clear()

            # Now delete model objects from the copied list
            for cache_key, (model, processor, _) in cache_items:
                try:
                    # Move to CPU first if possible (frees GPU memory faster)
                    if hasattr(model, "cpu"):
                        model.cpu()
                    # Delete the actual model object
                    del model
                    if processor:
                        del processor
                except Exception as e:
                    print(f"[WARNING] Error cleaning up model {cache_key}: {e}")

            # Delete the list too
            del cache_items

        # Force garbage collection OUTSIDE the lock
        # This is CRITICAL for ctranslate2/faster-whisper to release GPU memory
        gc.collect()

        # Now clear the accelerator cache (CUDA or MPS)
        try:
            srv._empty_device_cache()
            print("[OK] All models cleaned up from memory, GPU cache cleared")
        except Exception as e:
            print(f"[OK] All models cleaned up from memory (GPU cleanup: {e})")

    @staticmethod
    def _load_whisper(whisper_config, device):
        """Load OpenAI Whisper model"""
        srv._lazy_import_ml_libraries()

        model_name = whisper_config.get("model", "base")

        print(f"Loading Whisper model: {model_name}")

        # Check if model exists in ./models directory first
        models_dir = srv.MODELS_DIR
        whisper_model_dir = os.path.join(models_dir, f"whisper-{model_name}")

        # Determine download_root based on where model is located
        download_root = None
        if os.path.exists(whisper_model_dir):
            # Model exists in new ./models location
            download_root = whisper_model_dir
            print(f"Using Whisper model from: {whisper_model_dir}")
        else:
            # Fall back to checking old cache location
            whisper_cache_old = os.path.expanduser("~/.cache/whisper")
            model_file = f"{model_name}.pt"
            old_model_path = os.path.join(whisper_cache_old, model_file)
            if os.path.exists(old_model_path):
                print(f"Using Whisper model from cache: {whisper_cache_old}")
            else:
                raise FileNotFoundError(
                    f"Whisper model '{model_name}' is not downloaded. "
                    f"Please download it first from the Model Manager (Settings → Model Manager)."
                )

        # Load the model (model_name can include .en suffix for English-only variants)
        model = srv.whisper.load_model(model_name, download_root=download_root)

        if device == "cuda":
            model = model.cuda()

        return model, None, "whisper"

    @staticmethod
    def _load_faster_whisper(whisper_config, use_gpu=True):
        """Load faster-whisper model (CTranslate2-based, 4-10x faster)"""
        # Must happen BEFORE importing faster_whisper/ctranslate2
        srv._preload_cudnn(use_gpu)

        from faster_whisper import WhisperModel

        model_name = whisper_config.get("model", "small")
        compute_type = whisper_config.get("compute_type", "auto")

        print(f"Loading faster-whisper model: {model_name}")

        # Auto-detect best compute type based on hardware
        if compute_type == "auto":
            if use_gpu and srv.torch.cuda.is_available():
                # Check GPU compute capability for float16 support
                gpu_props = srv.torch.cuda.get_device_properties(0)
                if gpu_props.major >= 7:
                    compute_type = "float16"
                else:
                    compute_type = "float32"
            else:
                compute_type = "int8"  # CPU optimized

        device = "cuda" if use_gpu and srv.torch.cuda.is_available() else "cpu"

        # Check for local model first
        models_dir = srv.MODELS_DIR
        local_model_path = os.path.join(models_dir, f"faster-whisper-{model_name}")

        # Directory existence is not enough. A partial download (or a partial
        # delete) leaves a directory that passes os.path.exists and then fails
        # deep inside the loader — or worse, does not fail at all: with
        # tokenizer.json absent, faster-whisper falls back to
        # tokenizers.Tokenizer.from_pretrained("openai/whisper-tiny"), a Rust
        # builtin with its own HTTP client that honours neither HF_HUB_OFFLINE nor
        # any timeout we can pass. On a connection that stalls rather than
        # refusing, that blocks for ever, and because the worker only reports
        # "running" once the load returns, the UI sits on STARTING with no error.
        # (local_files_only=True does not help: faster-whisper only forwards it to
        # download_model(), which is skipped entirely for a local directory.)
        status = _model_files.faster_whisper_status(local_model_path)
        if status.state == "absent":
            raise FileNotFoundError(
                f"Faster-whisper model '{model_name}' is not downloaded. "
                f"Please download it first from the Model Manager (Settings → Model Manager)."
            )
        if not status.complete:
            raise FileNotFoundError(
                f"Faster-whisper model '{model_name}' is incomplete — "
                f"{_model_files.describe_missing(status.missing)} "
                f"{'are' if len(status.missing) > 1 else 'is'} missing or truncated. "
                f"Open the Model Manager and press Repair on this model."
            )
        model_path = local_model_path
        print(f"Using faster-whisper model from: {local_model_path}")

        print(f"Device: {device}, Compute type: {compute_type}")

        model = WhisperModel(model_path, device=device, compute_type=compute_type)

        return model, None, "faster_whisper"

    @staticmethod
    def _load_huggingface(hf_config, device):
        """Load Hugging Face transformers model"""
        srv._lazy_import_ml_libraries()

        model_id = hf_config.get("model_id", "openai/whisper-tiny")
        use_flash_attention = hf_config.get("use_flash_attention", False)

        # Check if model exists locally in ./models directory
        models_dir = srv.MODELS_DIR
        model_dir_name = model_id.replace("/", "--")
        local_model_path = os.path.join(models_dir, model_dir_name)

        # Use local path if it exists, otherwise tell user to download first
        if os.path.exists(local_model_path):
            model_path = local_model_path
            print(f"Loading Hugging Face model from local path: {local_model_path}")
        else:
            raise FileNotFoundError(
                f"HuggingFace model '{model_id}' is not downloaded. "
                f"Please download it first from the Model Manager (Settings → Model Manager)."
            )

        try:
            # Determine model architecture. Ask the directory we already have
            # before asking the internet: model_info() defaults to timeout=None,
            # and this ran on every load of a fully-local model — so a stalled
            # connection hung the worker with nothing wrong on disk at all.
            pipeline_tag = None
            try:
                with open(os.path.join(model_path, "config.json"), encoding="utf-8") as _cf:
                    pipeline_tag = _model_files.pipeline_tag_from_config(json.load(_cf))
            except (OSError, ValueError) as _cfg_err:
                print(f"[WARN] Could not read local config.json ({_cfg_err}); "
                      f"falling back to the model card")
            if pipeline_tag is None:
                # Only when the local files could not answer. Bounded, and failing
                # open: an unreachable Hub must not stop a downloaded model loading.
                try:
                    pipeline_tag = srv.model_info(model_id, timeout=15).pipeline_tag
                except Exception as _info_err:
                    print(f"[WARN] Could not reach the model card ({_info_err}); "
                          f"inferring from the model id")

            # Load based on architecture
            if (
                "whisper" in model_id.lower()
                or pipeline_tag == "automatic-speech-recognition"
            ):
                # Whisper-based models (including Distil-Whisper)
                torch_dtype = srv.torch.float16 if device == "cuda" else srv.torch.float32

                model_kwargs = {
                    "torch_dtype": torch_dtype,
                    "low_cpu_mem_usage": True,
                }

                if use_flash_attention and device == "cuda":
                    model_kwargs["attn_implementation"] = "flash_attention_2"

                model = srv.AutoModelForSpeechSeq2Seq.from_pretrained(
                    model_path, **model_kwargs
                )
                model.to(device)

                processor = srv.AutoProcessor.from_pretrained(model_path)

                # Create pipeline for easier inference
                pipe = srv.pipeline(
                    "automatic-speech-recognition",
                    model=model,
                    tokenizer=processor.tokenizer,
                    feature_extractor=processor.feature_extractor,
                    max_new_tokens=128,
                    chunk_length_s=30,
                    batch_size=16,
                    torch_dtype=torch_dtype,
                    device=device,
                )

                return pipe, processor, "huggingface_whisper"

            elif "wav2vec2" in model_id.lower():
                # Wav2Vec2 models
                model = srv.AutoModelForCTC.from_pretrained(model_path)
                model.to(device)
                processor = srv.Wav2Vec2Processor.from_pretrained(model_path)

                return model, processor, "huggingface_wav2vec2"

            else:
                # Generic ASR model
                pipe = srv.pipeline(
                    "automatic-speech-recognition", model=model_path, device=device
                )
                return pipe, None, "huggingface_generic"

        except Exception as e:
            print(f"Error loading Hugging Face model: {e}")
            raise

    @staticmethod
    def _load_custom(custom_config, device):
        """Load custom model from local path"""
        srv._lazy_import_ml_libraries()

        model_path = custom_config.get("model_path", "")
        model_type = custom_config.get("model_type", "whisper")

        if not model_path or not os.path.exists(model_path):
            raise ValueError(f"Custom model path not found: {model_path}")

        print(f"Loading custom {model_type} model from: {model_path}")

        if model_type == "whisper":
            # If model_path is a directory (e.g., ./models/whisper-base),
            # check if it contains a .pt file
            if os.path.isdir(model_path):
                pt_files = [f for f in os.listdir(model_path) if f.endswith(".pt")]
                if pt_files:
                    # Use the directory as download_root and extract model name
                    model_file = pt_files[0]
                    model_name = model_file.replace(".pt", "").replace(".en", "")
                    model = srv.whisper.load_model(model_name, download_root=model_path)
                else:
                    raise ValueError(f"No .pt files found in directory: {model_path}")
            else:
                # model_path points directly to a .pt file
                model = srv.whisper.load_model(model_path)

            if device == "cuda":
                model = model.cuda()
            return model, None, "whisper"
        else:
            # Try loading as Hugging Face model
            pipe = srv.pipeline(
                "automatic-speech-recognition", model=model_path, device=device
            )
            return pipe, None, "huggingface_generic"

    @staticmethod
    def transcribe(model, processor, model_type, audio_data, language="auto", whisper_params=None, return_segments=False):
        """
        Transcribe audio using the loaded model

        Args:
            model: The loaded model
            processor: The processor/tokenizer (if applicable)
            model_type: Type of model ('whisper', 'huggingface_whisper', etc.)
            audio_data: Audio data as numpy array
            language: Language code (default: 'en', 'auto' for auto-detection)
            whisper_params: Dict of Whisper decoding parameters (optional)
                          For Whisper models: beam_size, temperature, condition_on_previous_text, etc.
                          See LIVE_TRANSCRIPTION_PARAMS and FILE_TRANSCRIPTION_PARAMS constants
            return_segments: If True, return list of segments with timestamps instead of just text

        Returns:
            If return_segments=False: Transcription text (str)
            If return_segments=True: List of segment dicts with 'text', 'start', 'end' keys
        """
        try:
            if model_type == "whisper":
                # Original Whisper model (OpenAI whisper)
                # Build params dict with language and whisper_params
                params = {}
                if language != "auto":
                    params["language"] = language

                # OpenAI whisper supported parameters (transcribe-level + DecodingOptions)
                whisper_transcribe_params = {
                    "verbose", "temperature", "compression_ratio_threshold",
                    "logprob_threshold", "no_speech_threshold",
                    "condition_on_previous_text", "initial_prompt",
                    "word_timestamps", "prepend_punctuations", "append_punctuations",
                    "clip_timestamps", "hallucination_silence_threshold",
                    "carry_initial_prompt",
                    # DecodingOptions params
                    "task", "language", "sample_len", "best_of", "beam_size",
                    "patience", "length_penalty", "prefix", "suppress_tokens",
                    "suppress_blank", "without_timestamps", "max_initial_timestamp",
                    "fp16",
                }

                if whisper_params:
                    for k, v in whisper_params.items():
                        if k.startswith("_"):
                            continue
                        if k in whisper_transcribe_params:
                            params[k] = v

                result = model.transcribe(audio_data, **params)

                if return_segments:
                    # Return Whisper's native segments with timestamps
                    segments = result.get("segments", [])
                    return [{"text": seg["text"].strip(), "start": seg["start"], "end": seg["end"]} for seg in segments if seg["text"].strip()]
                return result["text"].strip()

            elif model_type == "faster_whisper":
                # faster-whisper model (CTranslate2-based)
                # Build params dict with language and whisper_params
                params = {
                    "vad_filter": False,  # External VAD already screens; internal VAD over-chunks long buffers
                }
                if language != "auto":
                    params["language"] = language

                # faster-whisper supported parameters (different from standard whisper)
                # NOTE: initial_prompt and hotwords are intentionally excluded.
                # Both are tokenized into the decoder prefix and consume decoder positions
                # (max 448 total). The full Bible-book hotwords list is ~227 tokens alone,
                # leaving only ~220 positions for actual transcription — not enough for
                # dense speech. Whisper's language setting is sufficient for recognition.
                faster_whisper_params = {
                    "beam_size", "best_of", "patience", "length_penalty",
                    "repetition_penalty", "no_repeat_ngram_size",
                    "temperature", "compression_ratio_threshold",
                    "log_prob_threshold", "no_speech_threshold",
                    "condition_on_previous_text",
                    "prefix", "suppress_blank", "suppress_tokens",
                    "without_timestamps", "max_initial_timestamp",
                    "word_timestamps", "prepend_punctuations",
                    "append_punctuations", "vad_filter", "vad_parameters",
                    "task",
                }

                # Parameter name mapping (whisper -> faster-whisper)
                param_mapping = {
                    "logprob_threshold": "log_prob_threshold",  # Different naming
                }

                if whisper_params:
                    for k, v in whisper_params.items():
                        if k.startswith("_"):
                            continue
                        # Map parameter name if needed
                        mapped_key = param_mapping.get(k, k)
                        # Only include if faster-whisper supports it
                        if mapped_key in faster_whisper_params:
                            params[mapped_key] = v

                # faster-whisper returns (segments_iterator, info)
                segments_iter, info = model.transcribe(audio_data, **params)

                # Convert iterator to list with standard format
                segments = []
                full_text = []
                for seg in segments_iter:
                    text = seg.text.strip()
                    if text:
                        seg_dict = {
                            "text": text,
                            "start": seg.start,
                            "end": seg.end,
                            "no_speech_prob": getattr(seg, "no_speech_prob", 0),
                            "avg_logprob": getattr(seg, "avg_logprob", 0),
                            # Detected source language (ISO code) so rows can record source_language
                            # even when audio.language is 'auto'. Same for every seg in the chunk.
                            "language": getattr(info, "language", None),
                        }
                        # Extract word-level confidence if available
                        if hasattr(seg, 'words') and seg.words:
                            seg_dict["words"] = [
                                {
                                    "word": w.word,
                                    "probability": getattr(w, "probability", None),
                                    "start": w.start,
                                    "end": w.end,
                                }
                                for w in seg.words
                            ]
                        segments.append(seg_dict)
                        full_text.append(text)

                if return_segments:
                    return segments
                return " ".join(full_text)

            elif model_type == "huggingface_whisper":
                # Hugging Face Whisper pipeline
                generate_kwargs = {}
                if language != "auto":
                    generate_kwargs["language"] = language

                # Map Whisper params to HuggingFace generate_kwargs
                if whisper_params:
                    if "beam_size" in whisper_params:
                        generate_kwargs["num_beams"] = whisper_params["beam_size"]
                    if "temperature" in whisper_params:
                        _hf_temp = whisper_params["temperature"]
                        if isinstance(_hf_temp, (list, tuple)):
                            # HF supports a fallback tuple in long-form generation
                            generate_kwargs["temperature"] = tuple(float(t) for t in _hf_temp)
                        elif isinstance(_hf_temp, (int, float)):
                            generate_kwargs["temperature"] = _hf_temp
                    # Quality thresholds: honored by HF Whisper long-form generation;
                    # stripped via the retry below when the installed transformers
                    # version doesn't accept them.
                    if "compression_ratio_threshold" in whisper_params:
                        generate_kwargs["compression_ratio_threshold"] = whisper_params["compression_ratio_threshold"]
                    if "logprob_threshold" in whisper_params:
                        generate_kwargs["logprob_threshold"] = whisper_params["logprob_threshold"]
                    if "no_speech_threshold" in whisper_params:
                        generate_kwargs["no_speech_threshold"] = whisper_params["no_speech_threshold"]
                    if "condition_on_previous_text" in whisper_params:
                        # HF names this condition_on_prev_tokens
                        generate_kwargs["condition_on_prev_tokens"] = whisper_params["condition_on_previous_text"]

                _hf_optional_keys = (
                    "compression_ratio_threshold", "logprob_threshold",
                    "no_speech_threshold", "condition_on_prev_tokens",
                )

                def _hf_pipeline_call(**call_kwargs):
                    try:
                        return model(audio_data, generate_kwargs=generate_kwargs, **call_kwargs) if generate_kwargs else model(audio_data, **call_kwargs)
                    except (TypeError, ValueError) as hf_err:
                        stripped = {k: v for k, v in generate_kwargs.items() if k not in _hf_optional_keys}
                        if len(stripped) == len(generate_kwargs):
                            raise
                        print(f"[WARNING] HF pipeline rejected quality thresholds ({hf_err}); retrying without them")
                        return model(audio_data, generate_kwargs=stripped, **call_kwargs) if stripped else model(audio_data, **call_kwargs)

                if return_segments:
                    # Request timestamps from HuggingFace pipeline
                    result = _hf_pipeline_call(return_timestamps=True)
                    chunks = result.get("chunks", [])
                    segments = []
                    for chunk in chunks:
                        text = chunk.get("text", "").strip()
                        timestamp = chunk.get("timestamp", (0, 0))
                        if text and timestamp:
                            start = timestamp[0] if timestamp[0] is not None else 0
                            end = timestamp[1] if timestamp[1] is not None else start
                            segments.append({"text": text, "start": start, "end": end})
                    return segments

                result = _hf_pipeline_call()
                return result["text"].strip()

            elif model_type == "huggingface_wav2vec2":
                # Wav2Vec2 model (doesn't support language parameter or timestamps)
                import torch

                inputs = processor(
                    audio_data, sampling_rate=16000, return_tensors="pt", padding=True
                )

                with torch.no_grad():
                    logits = model(inputs.input_values.to(model.device)).logits

                predicted_ids = torch.argmax(logits, dim=-1)
                transcription = processor.batch_decode(predicted_ids)
                text = transcription[0].strip()

                if return_segments:
                    # Wav2Vec2 doesn't provide timestamps, return as single segment
                    return [{"text": text, "start": 0, "end": 0}] if text else []
                return text

            elif model_type == "huggingface_generic":
                # Generic Hugging Face pipeline
                # Try to pass language if supported, otherwise just use audio
                try:
                    if return_segments:
                        if language == "auto":
                            result = model(audio_data, return_timestamps=True)
                        else:
                            result = model(audio_data, return_timestamps=True, generate_kwargs={"language": language})
                        chunks = result.get("chunks", [])
                        segments = []
                        for chunk in chunks:
                            text = chunk.get("text", "").strip()
                            timestamp = chunk.get("timestamp", (0, 0))
                            if text and timestamp:
                                start = timestamp[0] if timestamp[0] is not None else 0
                                end = timestamp[1] if timestamp[1] is not None else start
                                segments.append({"text": text, "start": start, "end": end})
                        return segments

                    if language == "auto":
                        result = model(audio_data)
                    else:
                        result = model(
                            audio_data, generate_kwargs={"language": language}
                        )
                except (TypeError, ValueError, RuntimeError) as e:
                    # Fallback if language parameter not supported
                    print(f"[WARNING] Model language parameter failed ({e}), falling back to auto-detect")
                    result = model(audio_data)
                    if return_segments:
                        text = result["text"].strip()
                        return [{"text": text, "start": 0, "end": 0}] if text else []
                return result["text"].strip()

            else:
                raise ValueError(f"Unknown model type: {model_type}")

        except Exception as e:
            print(f"Transcription error: {e}")
            return [] if return_segments else ""


class WhisperLiveTranscriber:
    """
    Streaming transcription using whisper-live approach.

    Uses a rolling numpy buffer instead of dual confirmed/active buffers.
    Segments are finalized when the same output is repeated N times (same_output_threshold).

    Ported from: Whisper-Live-main/whisper_live/backend/base.py
    """

    RATE = 16000  # Sample rate in Hz

    def __init__(
        self,
        sample_rate=16000,
        same_output_threshold=7,
        no_speech_thresh=0.45,
        send_last_n_segments=10,
        early_release_passes=0,
    ):
        """
        Initialize the transcriber.

        Args:
            sample_rate: Audio sample rate (default 16000)
            same_output_threshold: Number of repeated outputs before finalizing (default 7)
            no_speech_thresh: Threshold for filtering no-speech segments (default 0.45)
            send_last_n_segments: Number of recent segments to keep (default 10)
            early_release_passes: Repeats needed for a complete sentence, 0 = off (stt/early_release.py)
        """
        self.RATE = sample_rate
        self.same_output_threshold = same_output_threshold
        self.early_release_passes = early_release_passes
        self.no_speech_thresh = no_speech_thresh
        self.send_last_n_segments = send_last_n_segments

        # Frame buffer (numpy array of float32 audio samples)
        self.frames_np = None
        self.frames_offset = 0.0  # Time offset when buffer was clipped
        self.timestamp_offset = 0.0  # Current transcription position

        # Segment tracking
        self.transcript = []  # List of completed segments
        self.current_out = ""  # Current incomplete output
        self.prev_out = ""  # Previous output for comparison
        self.same_output_count = 0
        self.end_time_for_same_output = None
        self._last_seg_confidence = {}  # Word-level confidence from last segment
        self.live_words_from = 0.0
        self.last_spoken_end = None  # Where the last finished segment's last word ended

        # Threading lock for buffer access
        self.lock = threading.Lock()

    def _is_similar_output(self, text1, text2, threshold=0.85):
        """
        Check if two outputs are similar enough to count as 'same'.

        Uses fuzzy matching because Whisper often returns slightly different text
        each iteration (e.g., "I'm going to" vs "I'm gonna").

        Args:
            text1: First text to compare
            text2: Second text to compare
            threshold: Similarity threshold (0.0-1.0), default 0.85

        Returns:
            bool: True if texts are similar enough
        """
        if not text1 or not text2:
            return False
        from difflib import SequenceMatcher
        ratio = SequenceMatcher(None, text1.lower().strip(), text2.lower().strip()).ratio()
        return ratio >= threshold

    def add_frames(self, audio_bytes, sample_width=2):
        """
        Add audio frames to the buffer.

        Converts bytes to float32 numpy array and appends to rolling buffer.
        If buffer exceeds 45 seconds, clips oldest 30 seconds.

        Args:
            audio_bytes: Raw audio bytes (int16 PCM)
            sample_width: Bytes per sample (default 2 for int16)
        """
        # Convert bytes to float32 numpy array normalized to [-1, 1]
        frame_np = srv.np.frombuffer(audio_bytes, dtype=srv.np.int16).astype(srv.np.float32) / 32768.0

        with self.lock:
            # Clip buffer if it exceeds 45 seconds
            if self.frames_np is not None and self.frames_np.shape[0] > 45 * self.RATE:
                self.frames_offset += 30.0
                self.frames_np = self.frames_np[int(30 * self.RATE):]
                # Ensure timestamp_offset doesn't fall behind frames_offset
                if self.timestamp_offset < self.frames_offset:
                    self.timestamp_offset = self.frames_offset

            # Append frames
            if self.frames_np is None:
                self.frames_np = frame_np.copy()
            else:
                self.frames_np = srv.np.concatenate((self.frames_np, frame_np), axis=0)

    def get_audio_chunk_for_processing(self):
        """
        Get the next audio chunk to transcribe.

        Returns audio from timestamp_offset to end of buffer.

        Returns:
            tuple: (audio_np, duration) - audio as float32 numpy array and duration in seconds
        """
        with self.lock:
            if self.frames_np is None:
                return srv.np.array([], dtype=srv.np.float32), 0.0

            samples_to_skip = max(0, int((self.timestamp_offset - self.frames_offset) * self.RATE))
            audio_chunk = self.frames_np[samples_to_skip:].copy()

        duration = audio_chunk.shape[0] / self.RATE if audio_chunk.shape[0] > 0 else 0.0
        return audio_chunk, duration

    def get_buffer_duration(self):
        """Get total duration of audio in buffer in seconds."""
        with self.lock:
            if self.frames_np is None:
                return 0.0
            return self.frames_np.shape[0] / self.RATE

    def update_segments(self, segments, duration):
        """
        Process segments from Whisper transcription using Whisper-Live's approach.

        Key insight: Whisper returns segments with timestamps. We finalize all
        segments except the last one immediately. The last segment stays as
        "in-progress" and only finalizes when it repeats (same_output_threshold).

        This prevents overlapping text because we use Whisper's segment boundaries
        instead of guessing where phrases end.

        Args:
            segments: List of dicts with 'text', 'start', 'end' keys
            duration: Duration of the audio chunk that was transcribed

        Returns:
            dict: {
                'completed_segments': list of newly completed segments,
                'current_text': current incomplete text (last segment),
                'is_finalized': whether last segment was just finalized
            }
        """
        result = {
            'completed_segments': [],
            'current_text': '',
            'is_finalized': False
        }

        if not segments:
            return result

        # FIX: Detect garbage output from Whisper (overwhelmed by too much audio)
        # When Whisper gets 30+ seconds, it often returns just '...' or empty text
        all_text = ' '.join(seg.get('text', '').strip() for seg in segments)
        if len(all_text) < 5 or all_text == '...' or all_text.strip() == '':
            # Whisper is overwhelmed - force buffer trim and skip garbage
            with self.lock:
                if self.frames_np is not None:
                    buffer_duration = self.frames_np.shape[0] / self.RATE
                    current_pos = self.timestamp_offset - self.frames_offset
                    chunk_to_process = buffer_duration - current_pos
                    if chunk_to_process > 10:
                        # Force advance to keep only 10 seconds
                        extra_advance = chunk_to_process - 10
                        self.timestamp_offset += extra_advance
            return result  # Skip processing garbage segments

        offset = None

        # Process all segments except the last one (finalize them immediately)
        # This is the key difference from our previous approach
        if len(segments) > 1:
            for seg in segments[:-1]:
                text = seg.get('text', '').strip()
                if not text:
                    continue

                start = self.timestamp_offset + seg.get('start', 0)
                end = self.timestamp_offset + min(duration, seg.get('end', duration))

                if start >= end:
                    continue

                completed = {
                    'start': start,
                    'end': end,
                    'text': text,
                    'completed': True,
                }
                self._note_spoken_end(seg.get('words'))
                # Pass through word-level confidence data if available
                if 'words' in seg:
                    completed['words'] = seg['words']
                if 'avg_logprob' in seg:
                    completed['avg_logprob'] = seg['avg_logprob']
                if 'no_speech_prob' in seg:
                    completed['no_speech_prob'] = seg['no_speech_prob']
                if seg.get('language'):
                    completed['language'] = seg['language']
                self.transcript.append(completed)
                result['completed_segments'].append(completed)
                # print(f"[SEGMENT] Finalized: '{text[:50]}...' ({seg.get('start', 0):.1f}s-{seg.get('end', 0):.1f}s)" if len(text) > 50 else f"[SEGMENT] Finalized: '{text}'", flush=True)
                offset = min(duration, seg.get('end', duration))

        # Handle the last segment (in-progress until repeated)
        last_seg = segments[-1]
        self.current_out = last_seg.get('text', '').strip()
        # Store last segment's confidence data for finalization
        self.live_words_from = self.timestamp_offset  # its word times count from here
        self._last_seg_confidence = {
            k: last_seg[k] for k in ('words', 'avg_logprob', 'no_speech_prob', 'language') if k in last_seg
        }
        result['current_text'] = self.current_out

        # Check if last segment is repeating (same_output_threshold logic)
        if self._is_similar_output(self.current_out, self.prev_out) and self.current_out:
            self.same_output_count += 1
            if self.end_time_for_same_output is None:
                self.end_time_for_same_output = last_seg.get('end', duration)

            # Debug logging for same_output tracking
        else:
            self.same_output_count = 0
            self.end_time_for_same_output = None

        # Finalize last segment if repeated enough times
        if self.same_output_count >= _early_release.repeats_needed(
                self.current_out, self.same_output_threshold, self.early_release_passes):
            if self.current_out:
                completed = {
                    'start': self.timestamp_offset,
                    'end': self.timestamp_offset + min(duration, self.end_time_for_same_output or duration),
                    'text': self.current_out,
                    'completed': True,
                }
                self._note_spoken_end(last_seg.get('words'))
                # Pass through word-level confidence from last segment
                if 'words' in last_seg:
                    completed['words'] = last_seg['words']
                if 'avg_logprob' in last_seg:
                    completed['avg_logprob'] = last_seg['avg_logprob']
                if 'no_speech_prob' in last_seg:
                    completed['no_speech_prob'] = last_seg['no_speech_prob']
                if last_seg.get('language'):
                    completed['language'] = last_seg['language']
                self.transcript.append(completed)
                result['completed_segments'].append(completed)
                result['is_finalized'] = True
                # FIX: Save the text that was just finalized so phrase_complete knows not to re-process
                result['just_finalized_text'] = self.current_out
                print(f"[SAME_OUTPUT] Finalized last segment: '{self.current_out[:50]}...'" if len(self.current_out) > 50 else f"[SAME_OUTPUT] Finalized: '{self.current_out}'", flush=True)
                offset = min(duration, self.end_time_for_same_output or duration)

            # Reset
            self.current_out = ''
            self.prev_out = ''
            self.same_output_count = 0
            self.end_time_for_same_output = None
            result['current_text'] = ''
        else:
            self.prev_out = self.current_out

        # Advance timestamp_offset by the end of finalized segments
        if offset is not None:
            with self.lock:
                self.timestamp_offset += offset

        # PROACTIVE FIX: ALWAYS check buffer size and limit it, not just when offset is None
        # This prevents the buffer from slowly growing over time even when segments are finalizing
        with self.lock:
            if self.frames_np is not None:
                buffer_duration = self.frames_np.shape[0] / self.RATE
                current_pos = self.timestamp_offset - self.frames_offset
                chunk_to_process = buffer_duration - current_pos
                # If chunk exceeds 20 seconds, force advance to keep ~15 seconds
                # This is more aggressive than before to prevent Whisper from being overwhelmed
                if chunk_to_process > 20:
                    extra_advance = chunk_to_process - 15  # Keep 15 seconds
                    self.timestamp_offset += extra_advance

        return result

    def _note_spoken_end(self, words):
        """Word times count from timestamp_offset, so this goes before that moves on.

        Unknown without words: a segment's own end includes the silence after it.
        """
        ends = [w.get('end') for w in words or [] if w.get('end') is not None]
        self.last_spoken_end = self.timestamp_offset + ends[-1] if ends else None

    def force_finalize(self):
        """
        Force finalize current text (e.g., on phrase timeout / silence detection).

        Returns:
            dict: Segment if there was text to finalize, None otherwise
        """
        if not self.current_out:
            return None

        # Get current duration from buffer
        _, duration = self.get_audio_chunk_for_processing()

        segment = {
            'start': self.timestamp_offset,
            'end': self.timestamp_offset + duration,
            'text': self.current_out,
            'completed': True,
        }
        # Include stored confidence data from last segment
        if hasattr(self, '_last_seg_confidence') and self._last_seg_confidence:
            segment.update(self._last_seg_confidence)
        self._note_spoken_end(self._last_seg_confidence.get('words'))
        self.transcript.append(segment)

        # Update timestamp offset
        with self.lock:
            self.timestamp_offset += duration

        # Reset
        self.current_out = ""
        self.prev_out = ""
        self.same_output_count = 0
        self.end_time_for_same_output = None

        return segment

    def get_recent_segments(self):
        """Get the most recent completed segments."""
        return self.transcript[-self.send_last_n_segments:] if self.transcript else []

    def get_all_text(self):
        """Get all transcribed text concatenated."""
        return " ".join(seg['text'] for seg in self.transcript if seg.get('text'))

    def audio_end_time(self):
        """Seconds of audio heard so far, on the clock segment start/end times use."""
        with self.lock:
            buffered = 0 if self.frames_np is None else self.frames_np.shape[0]
            return self.frames_offset + buffered / float(self.RATE)

    def reset(self):
        """Reset transcriber state for new session."""
        with self.lock:
            self.frames_np = None
            self.frames_offset = 0.0
            self.timestamp_offset = 0.0
        self.transcript = []
        self.current_out = ""
        self.prev_out = ""
        self.same_output_count = 0
        self.end_time_for_same_output = None
