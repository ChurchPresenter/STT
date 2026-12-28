"""Sending audio to listeners.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import time
from queue import Empty, Full

srv: Any = None


def _queue_hq_chunk(chunk):
    """Worker side: pass one full-quality chunk to the server, never waiting.

    Called from the capture's pipe reader, which must keep draining ffmpeg, so a chunk
    nobody wants (or that would not fit) is dropped."""
    if srv.hq_stream_queue is None:
        return
    try:
        if not srv.transcription_state.get("audio_hq_enabled", False):
            return
        srv.hq_stream_queue.put_nowait(chunk)
    except Full:
        pass  # listener behind; drop rather than stall the capture
    except (BrokenPipeError, EOFError, ConnectionError):
        pass  # server shutting down


def emit_hq_stream():
    """Background task that streams full-quality chunks to the audio_stream_hq room"""
    while True:
        try:
            data = srv.hq_stream_queue.get(timeout=0.5)
            srv.socketio.emit("audio_chunk_hq", data, room="audio_stream_hq")
        except Empty:
            pass
        except Exception as e:
            print(f"[AUDIO-HQ] emit error: {e}", flush=True)


def emit_audio_stream():
    """Background task that streams live audio chunks to web clients"""
    while True:
        try:
            data = srv.audio_stream_queue.get(timeout=0.5)
            srv.socketio.emit("audio_chunk", data, room="audio_stream")
        except Empty:
            pass  # No audio queued within the timeout window
        except Exception as e:
            print(f"[AUDIO-STREAM] emit error: {e}", flush=True)


def emit_tts_audio():
    """Background task that synthesizes speech from translated text and emits audio.
    Buffers segments until a sentence-ending punctuation is found so TTS speaks
    complete phrases rather than tiny fragments."""
    import base64

    _tts_buffer = []  # Buffered segments waiting for sentence end
    _tts_buffer_last_update = 0  # Timestamp of last buffer addition
    _tts_was_off = True  # Start as off so first enable skips existing segments

    while True:
        if srv._server_shutting_down.is_set():
            return
        tts_config = srv.config.get("live_translation", {}).get("tts", {})
        trans_config = srv.config.get("live_translation", {})

        if not tts_config.get("enabled", False) or not trans_config.get("enabled", False):
            _tts_buffer.clear()
            # Mark that TTS is off so we can skip existing segments when re-enabled
            _tts_was_off = True
            srv.socketio.sleep(1)
            continue

        # When TTS is first enabled mid-session, skip to the latest segment
        # so we don't replay everything from the beginning
        if _tts_was_off:
            _tts_was_off = False
            srv._tts_spoken.prime(srv.get_translation_cache().max_segment_id())

        if not srv._ts_get("running", False):
            srv._tts_spoken.reset()
            _tts_buffer.clear()
            srv.socketio.sleep(1)
            continue

        # A session rollover restarts row ids low. SpokenTracker's baseline is a
        # monotonic high-water mark, so without this reset every new id looks
        # already-spoken and TTS goes silent for the rest of the service —
        # quietly, which is the worst way for it to fail.
        if srv._tts_session.changed(srv._ts_get("session_id")):
            print("[SESSION] New session — resetting TTS spoken tracker", flush=True)
            srv._tts_spoken.reset()
            _tts_buffer.clear()

        try:
            target_lang = trans_config.get("target_language", "en")
            cache = srv.get_translation_cache()

            # Get segments that have been translated but not yet spoken.
            # Keyed off a spoken-id set rather than a high-water mark so a
            # segment translated *after* a newer one (which is what the
            # newest-first backlog drain produces) still gets voiced.
            # Prune before snapshotting: an eviction racing between the two then
            # only means we pruned less, never that a live id got folded away.
            srv._tts_spoken.prune(cache.min_segment_id())
            available = dict(cache.translated_segments())
            new_segments = [
                {"id": seg_id, "translated_text": available[seg_id]}
                for seg_id in srv._tts_spoken.select_unspoken(available)
            ]

            # Add new segments to buffer (select_unspoken already returns id order)
            for segment in new_segments:
                _tts_buffer.append(segment)
                srv._tts_spoken.mark_spoken([segment["id"]])
                _tts_buffer_last_update = time.time()

            # Check if buffer has a complete phrase to speak
            # Speak when: buffer ends with sentence punctuation, or buffer has been waiting too long (flush timeout)
            if _tts_buffer:
                combined_text = " ".join(s["translated_text"] for s in _tts_buffer).strip()
                last_char = combined_text.rstrip()[-1] if combined_text.rstrip() else ""
                sentence_complete = last_char in ".!?;:。！？"
                flush_timeout = time.time() - _tts_buffer_last_update > 4.0  # Flush after 4s of no new segments

                if sentence_complete or flush_timeout:
                    # Check if TTS is still enabled
                    if not srv.config.get("live_translation", {}).get("tts", {}).get("enabled", False):
                        _tts_buffer.clear()
                        continue

                    try:
                        audio_bytes, sample_rate, audio_format = srv.synthesize_tts(combined_text, language=target_lang)
                    except Exception as synth_err:
                        # Drop the buffered text: retrying the same input every
                        # cycle would loop forever on a persistent failure
                        print(f"[TTS] Synthesis failed, dropping buffered text: {synth_err}")
                        _tts_buffer.clear()
                        continue
                    if audio_bytes:
                        audio_b64 = base64.b64encode(audio_bytes).decode('ascii')
                        srv.socketio.emit("tts_audio", {
                            "segment_id": _tts_buffer[-1]["id"],
                            "audio": audio_b64,
                            "format": audio_format,
                            "sample_rate": sample_rate,
                            "text": combined_text,
                        }, room="tts_audio")

                    _tts_buffer.clear()

        except (BrokenPipeError, EOFError, ConnectionError):
            # Manager proxy gone — server restarting/shutting down. Exit quietly.
            srv._server_shutting_down.set()
            return
        except Exception as e:
            print(f"[TTS EMIT ERROR] {e}")

        srv.socketio.sleep(0.5)
