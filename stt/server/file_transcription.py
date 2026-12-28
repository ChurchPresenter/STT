"""Transcribing an uploaded file.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import tempfile
import threading
import uuid

from stt.config_utils import validate_file
from stt.nllb_catalog import TRANSLATION_LANGUAGES, supported_target

srv: Any = None


def transcribe_file_endpoint():
    """Handle file upload and start transcription in background thread"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    temp_upload = None
    try:
        # Get uploaded file
        if "file" not in srv.request.files:
            return srv.jsonify({"success": False, "error": "No file uploaded"}), 400

        file = srv.request.files["file"]
        output_format = srv.request.form.get("format", "txt")
        if output_format not in ("txt", "srt", "vtt", "json"):
            return srv.jsonify({"success": False, "error": f"Invalid format: {output_format}"}), 400
        language = srv.request.form.get("language", "auto")  # Get language from upload form
        translate_to = srv.request.form.get("translate_to", "")  # Optional translation target

        # Validate file
        is_valid, error_msg = validate_file(file)
        if not is_valid:
            return srv.jsonify({"success": False, "error": error_msg}), 400

        # Save uploaded file temporarily with proper cleanup
        temp_upload = tempfile.NamedTemporaryFile(
            delete=False, suffix=os.path.splitext(file.filename)[1]
        )
        file.save(temp_upload.name)
        temp_upload.close()

        # Generate session ID
        session_id = str(uuid.uuid4())

        # Start transcription in background thread with proper error handling
        def safe_transcription():
            try:
                process_file_transcription(
                    temp_upload.name, output_format, session_id, file.filename, language, translate_to
                )
            except Exception as e:
                print(f"[ERROR] Background transcription failed: {e}")
                srv.socketio.emit(
                    "file_error",
                    {
                        "session_id": session_id,
                        "error": f"Transcription failed: {e!s}",
                    },
                )

        thread = threading.Thread(target=safe_transcription)
        thread.daemon = True
        thread.start()

        return srv.jsonify(
            {
                "success": True,
                "session_id": session_id,
                "message": "Transcription started",
            }
        )

    except Exception as e:
        # Clean up temp file if it exists
        if temp_upload and os.path.exists(temp_upload.name):
            try:
                os.unlink(temp_upload.name)
            except OSError:
                pass
        return srv.jsonify({"success": False, "error": str(e)}), 500


def process_file_transcription(file_path, output_format, session_id, filename, language=None, translate_to=None):
    """Process file transcription in background thread with proper resource cleanup

    Args:
        file_path: Path to the uploaded file
        output_format: Output format (txt, srt, vtt, json)
        session_id: Unique session ID for progress tracking
        filename: Original filename
        language: Source language code (or 'auto')
        translate_to: Target language code for translation (optional)
    """
    import gc
    wav_path = None
    model = None
    processor = None
    translation_model = None
    translation_tokenizer = None

    try:
        # Send initial progress
        srv.socketio.emit(
            "file_progress",
            {"session_id": session_id, "percent": 5, "status": "Extracting audio..."},
        )

        # Extract/convert audio to WAV
        wav_path = srv.extract_audio_from_file(file_path)

        srv.socketio.emit(
            "file_progress",
            {"session_id": session_id, "percent": 10, "status": "Loading audio..."},
        )

        # Load entire audio file for transcription (no chunking - let Whisper handle segmentation)
        import librosa
        audio_data, sr = librosa.load(wav_path, sr=16000)
        audio_duration = len(audio_data) / sr

        srv.socketio.emit(
            "file_progress",
            {
                "session_id": session_id,
                "percent": 20,
                "status": f"Loading model... (audio: {int(audio_duration // 60)}m {int(audio_duration % 60)}s)",
            },
        )

        # Load model using file transcription settings (or fall back to main config)
        ft_config = srv.config.get("file_transcription", {})
        ft_model_config = ft_config.get("model", srv.config["model"])
        ft_use_gpu = ft_config.get(
            "use_gpu", srv.config.get("performance", {}).get("use_gpu", True)
        )
        # Use language from upload request, or fall back to config, or finally default to auto
        ft_language = language if language is not None else ft_config.get("language", "auto")

        model, processor, model_type = srv.ModelFactory.load_model(
            ft_model_config, ft_use_gpu
        )

        srv.socketio.emit(
            "file_progress",
            {
                "session_id": session_id,
                "percent": 30,
                "status": "Transcribing audio (this may take a while)...",
            },
        )

        # Transcribe entire audio file at once - Whisper handles segmentation naturally
        whisper_params = srv.config.get("whisper_decoding", {}).get(
            "file_transcription", srv.FILE_TRANSCRIPTION_PARAMS
        )

        segments = srv.ModelFactory.transcribe(
            model, processor, model_type, audio_data,
            language=ft_language, whisper_params=whisper_params,
            return_segments=True
        )
        segments = [dict(s, text=srv.apply_profanity_filter(s.get("text", ""))) for s in segments]

        srv.socketio.emit(
            "file_progress",
            {"session_id": session_id, "percent": 55, "status": f"Found {len(segments)} segments..."},
        )

        # Initialize translated_segments as None (will be populated if translation is requested)
        translated_segments = None
        target_language_name = None

        # Handle translation if requested
        _ft_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
        if translate_to and translate_to.strip() and supported_target(translate_to, _ft_method):
            source_lang = ft_language if ft_language != "auto" else "en"

            # Check translation method
            ft_translation_method = srv.config.get("live_translation", {}).get("translation_method", "nllb")
            remote_cfg = srv.config.get("live_translation", {}).get("remote", {})

            if ft_translation_method in ("whisper_translate", "whisper_forced_lang") and model is not None:
                # Whisper-based translation: run a second pass on the same audio with translation params
                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 60, "status": "Translating with Whisper (pass 2)..."},
                )

                pass2_params = dict(whisper_params)
                pass2_language = ft_language
                if ft_translation_method == "whisper_translate" and translate_to == "en":
                    pass2_params["task"] = "translate"
                elif ft_translation_method == "whisper_forced_lang":
                    pass2_language = translate_to

                pass2_segments = srv.ModelFactory.transcribe(
                    model, processor, model_type, audio_data,
                    language=pass2_language, whisper_params=pass2_params,
                    return_segments=True
                )

                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 85, "status": f"Whisper translation: {len(pass2_segments)} segments..."},
                )

                # Build translated_segments by matching pass 1 and pass 2 results
                translated_segments = []
                for i, seg in enumerate(segments):
                    translated_seg = dict(seg)
                    if i < len(pass2_segments):
                        translated_seg["translated_text"] = pass2_segments[i].get("text", "").strip()
                    else:
                        # More segments in pass 1 than pass 2 — use last pass 2 text or original
                        translated_seg["translated_text"] = pass2_segments[-1].get("text", "").strip() if pass2_segments else seg.get("text", "")
                    translated_segments.append(translated_seg)

                # If pass 2 had more segments, append remaining translated text to last segment
                if len(pass2_segments) > len(segments) and translated_segments:
                    extra_text = " ".join(s.get("text", "").strip() for s in pass2_segments[len(segments):] if s.get("text", "").strip())
                    if extra_text:
                        translated_segments[-1]["translated_text"] += " " + extra_text

            elif remote_cfg.get("enabled") and remote_cfg.get("endpoint"):
                # Remote path: send each segment to Machine B, no local model load needed
                try:
                    _file_remote_ep = srv._get_remote_endpoint()
                except srv._RemoteEndpointError as e:
                    print(f"[FILE_TRANSLATE] Endpoint error: {e}")
                    _file_remote_ep = None
                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 65, "status": "Translating via remote server..."},
                )
                translated_segments = []
                total = len(segments)
                for i, seg in enumerate(segments):
                    text = seg.get("text", "").strip()
                    translated_text = srv._translate_via_remote(text, source_lang, translate_to, _file_remote_ep) if (text and _file_remote_ep) else text
                    translated_seg = dict(seg)
                    translated_seg["translated_text"] = translated_text
                    translated_segments.append(translated_seg)
                    if total > 0:
                        pct = 65 + int(30 * (i + 1) / total)
                        srv.socketio.emit("file_progress", {"session_id": session_id, "percent": pct, "status": f"Translating... {i+1}/{total}"})
            elif ft_translation_method == "llm":
                # The LLM translates the file too. Without this branch the method
                # was silently ignored here: a box configured for LLM translation
                # loaded the NMT model for every batch file and translated with
                # that instead, which is the opposite of what the settings said.
                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 60, "status": "Unloading transcription model..."},
                )
                if model:
                    del model
                    model = None
                if processor:
                    del processor
                    processor = None
                srv.ModelFactory.cleanup_models()
                gc.collect()
                srv._empty_device_cache()

                translated_segments = []
                _declined = []
                total = len(segments)
                for i, seg in enumerate(segments):
                    text = (seg.get("text") or "").strip()
                    out = srv._translate_via_llm(text, source_lang, translate_to) if text else ""
                    translated_seg = dict(seg)
                    if out is None:
                        # Remember it and fall back in one pass below, rather than
                        # loading the NMT model for the first declined segment and
                        # holding both models for the rest of the file.
                        _declined.append(i)
                        translated_seg["translated_text"] = text
                    else:
                        translated_seg["translated_text"] = out
                    translated_segments.append(translated_seg)
                    if total > 0:
                        pct = 60 + int(30 * (i + 1) / total)
                        srv.socketio.emit("file_progress", {"session_id": session_id, "percent": pct,
                                                        "status": f"Translating (LLM)... {i+1}/{total}"})

                if _declined:
                    # Same contract as a live caption: anything the LLM could not
                    # translate usably goes to the NMT model rather than being left
                    # in the source language without saying so.
                    print(f"[FILE-TRANSLATE] LLM declined {len(_declined)}/{total} segments; "
                          "using the NMT model for those")
                    srv.socketio.emit("file_progress", {"session_id": session_id, "percent": 92,
                                                    "status": f"Retranslating {len(_declined)} segment(s) with the NMT model..."})
                    try:
                        # Empty means no fallback weights are configured — the same
                        # choice the live path offers. Checked rather than left to
                        # fail, because "" reaches load_translation_model as the
                        # models directory and raises something unreadable.
                        _fb_id = (ft_config.get("translation_model") or "").strip()
                        if not _fb_id:
                            raise ValueError("no NMT fallback model configured")
                        _fb_model, _fb_tok = srv.load_translation_model(ft_use_gpu, model_id=_fb_id)
                        for i in _declined:
                            _src = (segments[i].get("text") or "").strip()
                            if _src:
                                translated_segments[i]["translated_text"] = srv.translate_text(
                                    _src, source_lang, translate_to, _fb_model, _fb_tok,
                                    model_id=_fb_id)
                        srv.cleanup_translation_model(_fb_model, _fb_tok)
                    except Exception as e:
                        print(f"[FILE-TRANSLATE] NMT fallback failed: {e}")
            elif not (ft_config.get("translation_model") or "").strip():
                # No NMT model chosen: transcribe and leave it untranslated, the same
                # answer the live caption path gives (get_live_translation_model returns
                # None and the caption stays in the source language). Without this the
                # empty id reached load_translation_model, where "" joined to MODELS_DIR
                # is the models *directory* — so it tried to load that folder as a model
                # and failed the whole upload with an opaque transformers error. A fresh
                # install ships no model, so this is the default path, not an edge case.
                print("[FILE-TRANSLATE] no translation model configured; "
                      "the file is transcribed but not translated")
                srv.socketio.emit("file_progress", {
                    "session_id": session_id, "percent": 65,
                    "status": "No translation model selected — skipping translation"})
                translated_segments = []
            else:
                # Local path: unload transcription model to free VRAM, load NLLB locally
                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 60, "status": "Unloading transcription model..."},
                )

                # CRITICAL: Unload transcription model BEFORE loading translation model
                # This frees GPU memory for the translation model
                if model:
                    del model
                    model = None
                if processor:
                    del processor
                    processor = None

                srv.ModelFactory.cleanup_models()
                gc.collect()
                srv._empty_device_cache()
                print("[CLEANUP] Transcription model unloaded before translation")

                srv.socketio.emit(
                    "file_progress",
                    {"session_id": session_id, "percent": 65, "status": "Loading translation model..."},
                )

                # Load translation model (use configured model or default)
                translation_model_id = ft_config.get("translation_model", "facebook/nllb-200-distilled-600M")
                translation_model, translation_tokenizer = srv.load_translation_model(ft_use_gpu, model_id=translation_model_id)

                # Create progress callback for translation
                def translation_progress(percent, status):
                    srv.socketio.emit(
                        "file_progress",
                        {"session_id": session_id, "percent": percent, "status": status},
                    )

                # Get generation params from live_translation config (shared settings)
                ft_gen_params = srv.config.get("live_translation", {}).get("generation_params", {})
                ft_context_window = srv.config.get("live_translation", {}).get("context_window", 1)

                translated_segments = srv.translate_segments(
                    segments, source_lang, translate_to,
                    translation_model, translation_tokenizer,
                    progress_callback=translation_progress,
                    generation_params=ft_gen_params,
                    context_window=ft_context_window,
                    # This model was loaded here, not by the live pipeline — say so,
                    # or it is tokenized as whatever the live model happens to be.
                    model_id=translation_model_id,
                    is_ct2=False,
                )

                # Cleanup translation model
                if translation_model:
                    del translation_model
                    translation_model = None
                if translation_tokenizer:
                    del translation_tokenizer
                    translation_tokenizer = None
                gc.collect()
                srv._empty_device_cache()

            target_language_name = TRANSLATION_LANGUAGES.get(translate_to, translate_to)
            print(f"[INFO] Translation complete: {len(translated_segments)} segments translated to {target_language_name}")
            print("[CLEANUP] Translation model unloaded")

        # Send segments for client-side formatting
        srv.socketio.emit(
            "file_progress",
            {"session_id": session_id, "percent": 95, "status": "Preparing results..."},
        )

        # Build completion data
        completion_data = {
            "session_id": session_id,
            "segments": segments,  # Original transcription segments
            "format": output_format,
            "duration": segments[-1]["end"] if segments else 0,
            "total_segments": len(segments),
            "filename": filename,
            "source_language": ft_language,
        }

        # Add translation data if available
        if translated_segments:
            completion_data["translated_segments"] = translated_segments
            completion_data["target_language"] = translate_to
            completion_data["target_language_name"] = target_language_name

        # Send completion with segments array for client-side format switching
        srv.socketio.emit("file_complete", completion_data)

    except Exception as e:
        srv.socketio.emit("file_error", {"session_id": session_id, "error": str(e)})
    finally:
        # Cleanup resources
        try:
            # Clean up models
            if model:
                del model
            if processor:
                del processor
            if translation_model:
                del translation_model
            if translation_tokenizer:
                del translation_tokenizer

            # Clear model cache to prevent blocking live transcription
            srv.ModelFactory.cleanup_models()
            print("[CLEANUP] Model cache cleared after file transcription")

            # Accelerator cleanup (CUDA or MPS)
            srv._empty_device_cache()
            print("[CLEANUP] GPU cache cleared")

            gc.collect()

            # Clean up temp files
            if os.path.exists(file_path):
                os.unlink(file_path)
            if wav_path and os.path.exists(wav_path):
                os.unlink(wav_path)
        except Exception as cleanup_error:
            print(f"[WARNING] Error during cleanup: {cleanup_error}")


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/transcribe-file", methods=["POST"])(transcribe_file_endpoint)
