"""From audio to saved captions.

The stages of run_live_session in live_worker.py. ``worker`` lasts as long as the process and
``run`` as long as the session. See stt/server/__init__.py for ``srv``.
"""
import json
import time
from datetime import datetime
from typing import Any

from stt import early_release as _early_release, metrics as _metrics
from stt.segments import attribute_words_to_sentences, words_json_or_none, words_to_session_ms
from stt.session_meta import MT_ENGINE_WHISPER
from stt.text_utils import (
    distribute_whisper_translation,
    filter_hallucinated_text,
    is_fuzzy_duplicate,
    remove_overlapping_prefix,
    scope_whisper_translation,
    split_closed_parts,
    split_into_sentences,
)

srv: Any = None


def transcribe_live_audio(worker, run):
    """Turn the current audio into text, and into a translation when Whisper does that."""
    # Get language from config
    run.live_language = run.process_config.get("audio", {}).get("language", "auto")
    run._whisper_translated_text = None
    run._pass2_timed = []  # (session_start, session_end, text) per pass-2 segment
    # A streaming model has already heard the audio; its words are waiting in the transcriber.
    segments = [] if worker.engine is not None else _transcribe_with_whisper(worker, run)

    # Update segments using Whisper-Live's approach
    # This finalizes all segments except the last one immediately
    run.result = run.live_transcriber.update_segments(segments, run.chunk_duration)

    run._cjk_filter_enabled = srv.config.get("hallucination_filter", {}).get("cjk_filter_enabled", True)
    # Music rows are transcribed but auto-denied when the user
    # hasn't opted in to seeing lyrics (restorable in /corrections).
    # The threshold in effect is recorded in the deny reason
    # ('music:<thr>') so Music Sensitivity can be tuned against
    # each denied row's stored music_prob.
    run._transcribe_music_enabled = run.process_config.get("speech_type_detection", {}).get("transcribe_detected_music", False)
    run._music_deny_reason = f"music:{run.process_config.get('speech_type_detection', {}).get('music_prob_threshold', 0.5):g}"


def _transcribe_with_whisper(worker, run):
    """The recognised segments of the rolling buffer."""
    # Get whisper params from config or use defaults
    whisper_params = run.process_config.get("whisper_decoding", {}).get(
        "live_transcription", srv.LIVE_TRANSCRIPTION_PARAMS
    )

    # Live requires temperature 0: nonzero output varies between
    # passes, same_output_threshold never triggers, and no rows
    # save. Covers hand-edited configs the save endpoint missed.
    _temp_val = whisper_params.get("temperature", 0)
    if isinstance(_temp_val, (list, tuple)) or (_temp_val or 0) != 0:
        whisper_params = dict(whisper_params)
        whisper_params["temperature"] = 0.0
        if not vars(srv).get("_live_temp_clamp_warned"):
            vars(srv)["_live_temp_clamp_warned"] = True
            print(f"[LIVE] temperature {_temp_val!r} forced to 0.0 — nonzero temperature prevents segment finalization (no rows would save)")

    # Enable word_timestamps for confidence highlighting if configured
    corrections_config = run.process_config.get("corrections", {})
    if corrections_config.get("confidence_highlighting", True) and corrections_config.get("enabled", True):
        whisper_params = dict(whisper_params)  # Copy to avoid mutating config
        whisper_params["word_timestamps"] = True

    # No cross-capture prompt: feeding the previous captions back as
    # initial_prompt was measured against real services (2026-10-18)
    # and lost words, re-emitted captions already shown, and looped
    # on the prompt where speech gave way to music.

    # Transcribe the audio chunk and get segments with timestamps
    # This is key to avoiding overlaps - Whisper knows segment boundaries
    _infer_t0 = time.perf_counter()
    segments = srv.ModelFactory.transcribe(
        worker.audio_model,
        worker.processor,
        worker.model_type,
        run.audio_chunk,
        language=run.live_language,
        whisper_params=whisper_params,
        return_segments=True
    )
    # Health metrics: fold this chunk's transcribe time into the
    # running EMA / real-time-factor and push to shared state at
    # most ~1/s. Never let instrumentation break transcription.
    try:
        _infer_ms = (time.perf_counter() - _infer_t0) * 1000.0
        _now = time.time()
        if run._perf_first_ts is None:
            run._perf_first_ts = _now
        run._perf_state = _metrics.update_perf_ema(
            run._perf_state, _infer_ms, run.chunk_duration
        )
        if _now - run._perf_last_push >= 1.0:
            run._perf_last_push = _now
            try:
                _qd = srv.audio_stream_queue.qsize()
            except (NotImplementedError, OSError):
                _qd = None
            srv.transcription_state.update({
                "infer_ms_ema": run._perf_state["infer_ms_ema"],
                "rtf_ema": run._perf_state["rtf_ema"],
                "segments_total": run._perf_state["segments_total"],
                "segments_per_min": _metrics.segments_per_minute(
                    run._perf_state["segments_total"], run._perf_first_ts, _now
                ),
                "rows_saved": len(run.saved_sentences),
                "queue_depth": _qd,
            })
    except Exception:
        pass

    # === Whisper Translation Pass (dual-pass) ===
    # If Whisper-based translation is active, run a second pass on the same audio
    _trans_cfg = run.process_config.get("live_translation", {})
    _trans_method = _trans_cfg.get("translation_method", "nllb")
    _trans_enabled = _trans_cfg.get("enabled", False)
    if _trans_enabled and _trans_method in ("whisper_translate", "whisper_forced_lang") and segments:
        try:
            _target_lang = _trans_cfg.get("target_language", "en")
            _pass2_params = dict(whisper_params)  # Copy pass 1 params
            _pass2_language = run.live_language

            if _trans_method == "whisper_translate" and _target_lang == "en":
                _pass2_params["task"] = "translate"
            elif _trans_method == "whisper_forced_lang":
                _pass2_language = _target_lang

            _pass2_segments = srv.ModelFactory.transcribe(
                worker.audio_model, worker.processor, worker.model_type,
                run.audio_chunk,
                language=_pass2_language,
                whisper_params=_pass2_params,
                return_segments=True
            )
            if _pass2_segments:
                run._whisper_translated_text = " ".join(
                    s.get("text", "").strip() for s in _pass2_segments if s.get("text", "").strip()
                )
                # Session-time pass-2 segments (timestamp_offset hasn't
                # advanced yet — update_segments runs after this) so the
                # translation can later be scoped to the batch's time span
                _pass2_offset = run.live_transcriber.timestamp_offset
                run._pass2_timed = [
                    (
                        _pass2_offset + (s.get("start") or 0),
                        _pass2_offset + (s.get("end") or 0),
                        s.get("text", "").strip(),
                    )
                    for s in _pass2_segments if s.get("text", "").strip()
                ]
                if run._whisper_translated_text:
                    print(f"[WHISPER-TRANSLATE] Pass 2: '{run._whisper_translated_text[:80]}'", flush=True)
        except Exception as _wt_err:
            print(f"[WHISPER-TRANSLATE] Pass 2 error: {_wt_err}", flush=True)
    return segments


def _strip_repeat(worker, text, saved, **options):
    """``text`` without what was already saved. Whisper reads the same audio repeatedly; a
    streaming model hears it once, so there a repeat was spoken."""
    return text if worker.engine is not None else remove_overlapping_prefix(text, saved, **options)


def store_completed_sentences(worker, run):
    """Save the sentences the speaker has finished."""
    # Handle completed segments (save to DB)
    if run.result['completed_segments']:
        # A segment boundary finalized -> the live hypothesis
        # restarts on a fresh incomplete segment.
        run._hyp_buffer.reset()
        confidence_threshold = run.process_config.get("corrections", {}).get("confidence_threshold", 0.7)
        # Collect the batch of completed segments into one text so
        # sentences spanning Whisper's segment boundaries stay intact
        batch_parts = []
        batch_start = None
        batch_end = 0
        batch_confidences = []
        for segment in run.result['completed_segments']:
            segment_text = segment.get('text', '').strip()
            # Compute average word confidence for this segment
            word_confidences = segment.get('words', [])
            if word_confidences:
                probs = [w.get('probability') for w in word_confidences if w.get('probability') is not None]
                if probs:
                    batch_confidences.append(sum(probs) / len(probs))
            if not segment_text:
                continue
            # Remove overlapping prefix from previous saved text
            if run.saved_sentences:
                segment_text = _strip_repeat(worker, segment_text, run.saved_sentences[-1])
            # The rolling buffer can re-transcribe words already held in
            # the pending fragment - strip those too
            if segment_text and run.pending_remainder:
                segment_text = _strip_repeat(worker, segment_text, run.pending_remainder)
            if not segment_text:
                continue  # Entire segment was overlap
            batch_parts.append(segment_text)
            if batch_start is None:
                batch_start = segment.get('start', 0)
            batch_end = segment.get('end', 0)

        if batch_parts:
            batch_text = " ".join(batch_parts)
            segment_start = batch_start if batch_start is not None else 0
            segment_end = batch_end
            segment_confidence = sum(batch_confidences) / len(batch_confidences) if batch_confidences else None
            segment_speech_type = srv.finalized_audio_type(run.process_config, srv.transcription_state)
            srv.transcription_state['audio_type'] = segment_speech_type
            segment_audio_tag = srv.transcription_state.get("audio_tag")
            segment_music_prob = srv.transcription_state.get("music_prob")
            # Source language ISO code: configured value, or Whisper's
            # detected language when audio.language is 'auto'.
            _detected_lang = next((s.get('language') for s in run.result['completed_segments'] if s.get('language')), None)
            # Never NULL on a non-blank row: configured -> detected -> 'und' (ISO 639 undetermined)
            src_lang = (run.live_language if (run.live_language and run.live_language != "auto") else _detected_lang) or "und"
            # Prepend the fragment held from the previous capture so it
            # can complete its sentence
            if run.pending_remainder:
                batch_text = run.pending_remainder + " " + batch_text
                if run.pending_remainder_meta:
                    segment_start = run.pending_remainder_meta[0]
                    if segment_confidence is None:
                        segment_confidence = run.pending_remainder_meta[2]

            # Split into sentences
            if all(s.get("closed") for s in run.result['completed_segments']):
                sentences, remainder = split_closed_parts(batch_parts, run.pending_remainder)
            else:
                sentences, remainder = split_into_sentences(batch_text)

            if run.pending_buffer_enabled:
                # Hold the incomplete remainder for the next capture
                # instead of saving a fragment row
                if remainder:
                    if sentences or run.pending_remainder_since is None:
                        # Fresh fragment (old one consumed or none existed)
                        run.pending_remainder_since = run.now
                        run.pending_remainder_meta = (batch_end if sentences else segment_start, batch_end, segment_confidence)
                    elif run.pending_remainder_meta:
                        # Fragment still growing - keep its start, extend its end
                        run.pending_remainder_meta = (run.pending_remainder_meta[0], batch_end, run.pending_remainder_meta[2])
                else:
                    run.pending_remainder_since = None
                    run.pending_remainder_meta = None
                run.pending_remainder = remainder
                remainder = ""  # Insert block below must not save the held fragment

            # Per-word timing+confidence for words_json, attributed to
            # each re-split sentence by max temporal overlap. Built from
            # this batch's words (already in hand); a sentence stitched
            # across chunks keeps only its in-chunk words, never wrong ones.
            _word_stream = words_to_session_ms(run.result['completed_segments'])
            _sentence_word_groups = attribute_words_to_sentences(_word_stream, len(sentences))
            _words_source = worker.model_type

            # Save substantial sentences to DB
            MIN_WORDS = run.min_words_threshold
            _newly_inserted_ids = []  # Track IDs for Whisper translation caching
            _accepted_rows = []  # (row_id, text) of non-denied rows — whisper translation targets
            with srv._db_lock:
                try:
                    timestamp = run.now.strftime("%Y-%m-%d %H:%M:%S")
                    ts_ms = int(run.now.timestamp() * 1000)
                    for _sidx, sentence in enumerate(sentences):
                        # CJK filter: applied here so we have both versions for shadow row
                        _cjk_deny = False
                        _cjk_shadow = None
                        if run._cjk_filter_enabled:
                            _cjk_stripped = filter_hallucinated_text(sentence, run.live_language)
                            if not _cjk_stripped.strip():
                                _cjk_deny = True
                                print(f"[CJK→DENIED] '{sentence[:40]}'", flush=True)
                            elif _cjk_stripped != sentence:
                                _cjk_shadow = sentence  # original with CJK → shadow row
                                sentence = _cjk_stripped

                        _disp = srv.decide_segment(sentence, cjk_deny=_cjk_deny, music_label=segment_speech_type, audio_tag=segment_audio_tag, transcribe_music=run._transcribe_music_enabled, music_reason=run._music_deny_reason)
                        if _disp.stripped:
                            print(f"[HALLUCINATION→STRIPPED] kept '{_disp.text[:40]}'", flush=True)
                        sentence = _disp.text
                        if _disp.denied and _disp.hallucination:
                            print(f"[HALLUCINATION→DENIED] '{sentence[:40]}'", flush=True)
                        elif _disp.music:
                            print(f"[MUSIC→DENIED] '{sentence[:40]}'", flush=True)
                        _denied = 1 if _disp.denied else 0
                        _denied_reason = _disp.reason

                        # original_text = verbatim ASR before profanity normalization
                        # (words_json `w` tokens are the fullest-raw form, never filtered)
                        _verbatim = sentence
                        sentence = srv.apply_profanity_filter(sentence)
                        word_count = len(sentence.split())
                        is_dup = is_fuzzy_duplicate(sentence, run.saved_sentences, run.fuzzy_threshold)
                        needs_review = 1 if (segment_confidence is not None and segment_confidence < confidence_threshold) else 0
                        _words_json = words_json_or_none(_sentence_word_groups[_sidx] if _sidx < len(_sentence_word_groups) else None)
                        if _denied or (word_count >= MIN_WORDS and not is_dup):
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id, _denied, _denied_reason),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            if not _denied:
                                _accepted_rows.append((_newly_inserted_ids[-1], sentence))
                                run.saved_sentences.append(sentence)
                                conf_str = f", conf={segment_confidence:.2f}" if segment_confidence is not None else ""
                                print(f"[DB INSERT] '{sentence[:50]}...'{conf_str}" if len(sentence) > 50 else f"[DB INSERT] '{sentence}'{conf_str}", flush=True)
                            # Shadow row: full original sentence with CJK preserved, denied
                            if _cjk_shadow:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                    (timestamp, _cjk_shadow, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _cjk_shadow, _words_json, _words_source, srv.live_session_id),
                                )
                                _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[CJK SHADOW→DENIED] '{_cjk_shadow[:40]}'", flush=True)
                        elif word_count < MIN_WORDS:
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            print(f"[SHORT→DENIED] '{sentence}' ({word_count} words)", flush=True)
                        elif is_dup:
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                (timestamp, sentence, segment_start, segment_end, segment_confidence, needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim, _words_json, _words_source, srv.live_session_id),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            print(f"[DUP→DENIED] '{sentence[:40]}'", flush=True)
                    # Run-on safety valve: flush a held fragment that never
                    # completes a sentence (word cap or age cap exceeded)
                    if run.pending_buffer_enabled and run.pending_remainder and (
                        len(run.pending_remainder.split()) > run.pending_max_words
                        or (run.pending_remainder_since is not None and (run.now - run.pending_remainder_since).total_seconds() > run.pending_max_age)
                    ):
                        remainder = run.pending_remainder
                        if run.pending_remainder_meta:
                            segment_start = run.pending_remainder_meta[0]
                            segment_end = run.pending_remainder_meta[1]
                        run.pending_remainder = ""
                        run.pending_remainder_since = None
                        run.pending_remainder_meta = None
                        print(f"[PENDING FLUSH] Run-on fragment hit cap: '{remainder[:50]}'", flush=True)
                    # Save substantial remainder (run-on flush, or pending buffer disabled)
                    if remainder:
                        # CJK filter on remainder
                        _rem_cjk_deny = False
                        _rem_cjk_shadow = None
                        if run._cjk_filter_enabled:
                            _rem_stripped = filter_hallucinated_text(remainder, run.live_language)
                            if not _rem_stripped.strip():
                                _rem_cjk_deny = True
                                print(f"[CJK REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                            elif _rem_stripped != remainder:
                                _rem_cjk_shadow = remainder
                                remainder = _rem_stripped
                        _rem_disp = srv.decide_segment(remainder, cjk_deny=_rem_cjk_deny, music_label=segment_speech_type, audio_tag=segment_audio_tag, transcribe_music=run._transcribe_music_enabled, music_reason=run._music_deny_reason)
                        if _rem_disp.stripped:
                            print(f"[HALLUCINATION→STRIPPED] kept '{_rem_disp.text[:40]}'", flush=True)
                        remainder = _rem_disp.text
                        if _rem_disp.denied and _rem_disp.hallucination:
                            print(f"[HALLUCINATION REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                        elif _rem_disp.music:
                            print(f"[MUSIC REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                        _rem_denied = 1 if _rem_disp.denied else 0
                        _rem_denied_reason = _rem_disp.reason
                        _verbatim_rem = remainder
                        remainder = srv.apply_profanity_filter(remainder)
                        rem_word_count = len(remainder.split())
                        rem_is_dup = is_fuzzy_duplicate(remainder, run.saved_sentences, run.fuzzy_threshold)
                        rem_needs_review = 1 if (segment_confidence is not None and segment_confidence < confidence_threshold) else 0
                        if _rem_denied or (rem_word_count >= MIN_WORDS and not rem_is_dup):
                            # words_json NULL: the remainder is the trailing fragment, not one of
                            # the attributed `sentences` (and may be carried text with no words).
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id, _rem_denied, _rem_denied_reason),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            if not _rem_denied:
                                _accepted_rows.append((_newly_inserted_ids[-1], remainder))
                                run.saved_sentences.append(remainder)
                                print(f"[DB INSERT REMAINDER] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DB INSERT REMAINDER] '{remainder}'", flush=True)
                            if _rem_cjk_shadow:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                    (timestamp, _rem_cjk_shadow, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _rem_cjk_shadow, _words_source, srv.live_session_id),
                                )
                                _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[CJK SHADOW REMAINDER→DENIED] '{_rem_cjk_shadow[:40]}'", flush=True)
                        elif rem_word_count < MIN_WORDS:
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            print(f"[SHORT REMAINDER→DENIED] '{remainder}' ({rem_word_count} words)", flush=True)
                        elif rem_is_dup:
                            run.persistent_db_cursor.execute(
                                "INSERT INTO transcriptions (timestamp, text, start_time, end_time, confidence, needs_review, speech_type, audio_tag, music_prob, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                (timestamp, remainder, segment_start, segment_end, segment_confidence, rem_needs_review, segment_speech_type, segment_audio_tag, segment_music_prob, ts_ms, src_lang, _verbatim_rem, _words_source, srv.live_session_id),
                            )
                            _newly_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            print(f"[DUP REMAINDER→DENIED] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DUP REMAINDER→DENIED] '{remainder}'", flush=True)
                    # segment_id links a transcript row to its translation
                    # (same row here); populate it equal to the row id.
                    if _newly_inserted_ids:
                        run.persistent_db_cursor.executemany(
                            "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                            [(str(_rid), _rid) for _rid in _newly_inserted_ids],
                        )
                        # Link this segment's partial snapshots to the first
                        # final row so replay can pair partials with their final
                        if run.current_partial_row_ids:
                            run.persistent_db_cursor.executemany(
                                "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                [(str(_newly_inserted_ids[0]), _pid) for _pid in run.current_partial_row_ids],
                            )
                    worker.persistent_db_conn.commit()
                    # Start a fresh partial run for the next segment
                    run.current_partial_row_ids = []
                    run.current_partial_seq = 0
                    run.last_partial_text = ""
                    # Cache Whisper translation for accepted rows only, distributing
                    # the whole-chunk pass-2 translation across them instead of
                    # duplicating it on every row. Denied rows are never emitted
                    # as translations, so they get none.
                    if run._whisper_translated_text and _accepted_rows:
                        _target_lang = run.process_config.get("live_translation", {}).get("target_language", "en")
                        _tcache = srv.get_translation_cache()
                        # Scope pass-2 text to this batch's time span (drops the
                        # in-progress tail's translation); fall back to full text
                        _wt_text = scope_whisper_translation(run._pass2_timed, batch_end) or run._whisper_translated_text
                        _parts = distribute_whisper_translation(
                            _wt_text, [t for _, t in _accepted_rows]
                        )
                        for (_row_id, _), _part in zip(_accepted_rows, _parts):
                            if not _part:
                                continue
                            _tcache.set(_row_id, "", _part, _target_lang)
                            # Also save to DB translated_text column
                            run.persistent_db_cursor.execute(
                                "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                                " translation_ts_ms = ?, mt_engine = ?, mt_model = ? WHERE id = ?",
                                (_part, _target_lang, int(time.time() * 1000),
                                 MT_ENGINE_WHISPER, run._whisper_mt_model, _row_id),
                            )
                        worker.persistent_db_conn.commit()
                    # Track saved_sentences and database row count
                    # Periodically verify database row count matches
                    if len(run.saved_sentences) % 10 == 0:
                        db_count = run.persistent_db_cursor.execute("SELECT COUNT(*) FROM transcriptions WHERE COALESCE(is_final, 1) = 1").fetchone()[0]
                        if db_count != len(run.saved_sentences) + 1:  # +1 for default first entry
                            pass  # Row count mismatch — non-critical
                    # print(f"[LOOP-DEBUG] {time.strftime('%H:%M:%S')} - DB commit done", flush=True)
                except Exception as db_error:
                    print(f"[ERROR] DB save failed: {db_error}")


def store_finished_phrase(worker, run):
    """Save what is left when the speaker pauses."""
    # Handle phrase completion (silence timeout)
    if run.phrase_complete:
        # FIX: Check if update_segments already finalized via same_output
        # If so, don't double-process (it's already in completed_segments)
        just_finalized = run.result.get('just_finalized_text', '')
        if just_finalized:
            finalized_segment = None  # Already handled
        else:
            # FIX: Capture pending text BEFORE force_finalize (which clears current_out)
            # This handles the case where same_output finalization already cleared current_out
            pending_text = run.result.get('current_text', '').strip()

            # Force finalize any remaining text
            finalized_segment = run.live_transcriber.force_finalize()

            # FIX: If force_finalize returned nothing but we had pending text, create segment from it
            if finalized_segment is None and pending_text:
                finalized_segment = {
                    'text': pending_text,
                    'start': run.live_transcriber.timestamp_offset,
                    'end': run.live_transcriber.timestamp_offset + run.chunk_duration,
                    'completed': True
                }

        if finalized_segment or run.pending_remainder:
            segment_text = (finalized_segment or {}).get('text', '').strip()
            segment_start = (finalized_segment or {}).get('start', 0)
            segment_end = (finalized_segment or {}).get('end', 0)
            _phrase_words = (finalized_segment or {}).get('words') or []
            # Remove overlapping prefix from previous saved text
            if segment_text and run.saved_sentences:
                segment_text = _strip_repeat(worker, segment_text, run.saved_sentences[-1])
            if segment_text and run.pending_remainder:
                segment_text = _strip_repeat(worker, segment_text, run.pending_remainder)
            # Silence boundary: no more words are coming, so flush the
            # held fragment together with (or instead of) the new text
            if run.pending_remainder:
                segment_text = (run.pending_remainder + " " + segment_text).strip() if segment_text else run.pending_remainder
                if run.pending_remainder_meta:
                    segment_start = run.pending_remainder_meta[0]
                    if not segment_end:
                        segment_end = run.pending_remainder_meta[1]
                run.pending_remainder = ""
                run.pending_remainder_since = None
                run.pending_remainder_meta = None

            if segment_text:  # Check again after overlap removal
                sentences, remainder = split_into_sentences(segment_text)
                MIN_WORDS = run.min_words_threshold
                _phrase_speech_type = srv.finalized_audio_type(run.process_config, srv.transcription_state)
                srv.transcription_state['audio_type'] = _phrase_speech_type
                _phrase_audio_tag = srv.transcription_state.get("audio_tag")
                _phrase_music_prob = srv.transcription_state.get("music_prob")
                # Segment-level confidence from per-word probabilities
                _phrase_threshold = run.process_config.get("corrections", {}).get("confidence_threshold", 0.7)
                _phrase_probs = [w.get('probability') for w in _phrase_words if w.get('probability') is not None]
                _phrase_conf = (sum(_phrase_probs) / len(_phrase_probs)) if _phrase_probs else None
                _phrase_needs_review = 1 if (_phrase_conf is not None and _phrase_conf < _phrase_threshold) else 0
                # Source language (configured, or Whisper-detected when 'auto')
                _phrase_src = (run.live_language if (run.live_language and run.live_language != "auto") else (finalized_segment or {}).get('language')) or "und"
                # Per-word words_json attributed to each sentence by max
                # temporal overlap (same approach as the batch path).
                _phrase_stream = words_to_session_ms([finalized_segment] if finalized_segment else [])
                _phrase_word_groups = attribute_words_to_sentences(_phrase_stream, len(sentences))
                _phrase_words_source = worker.model_type
                _phrase_inserted_ids = []
                _phrase_accepted_rows = []  # (row_id, text) of non-denied rows — whisper translation targets
                with srv._db_lock:
                    try:
                        timestamp = run.now.strftime("%Y-%m-%d %H:%M:%S")
                        ts_ms = int(run.now.timestamp() * 1000)
                        for _sidx, sentence in enumerate(sentences):
                            # CJK filter: applied here so we have both versions for shadow row
                            _cjk_deny = False
                            _cjk_shadow = None
                            if run._cjk_filter_enabled:
                                _cjk_stripped = filter_hallucinated_text(sentence, run.live_language)
                                if not _cjk_stripped.strip():
                                    _cjk_deny = True
                                    print(f"[CJK→DENIED] '{sentence[:40]}'", flush=True)
                                elif _cjk_stripped != sentence:
                                    _cjk_shadow = sentence
                                    sentence = _cjk_stripped

                            _disp = srv.decide_segment(sentence, cjk_deny=_cjk_deny, music_label=_phrase_speech_type, audio_tag=_phrase_audio_tag, transcribe_music=run._transcribe_music_enabled, music_reason=run._music_deny_reason)
                            if _disp.stripped:
                                print(f"[HALLUCINATION→STRIPPED] kept '{_disp.text[:40]}'", flush=True)
                            sentence = _disp.text
                            if _disp.denied and _disp.hallucination:
                                print(f"[HALLUCINATION→DENIED] '{sentence[:40]}'", flush=True)
                            elif _disp.music:
                                print(f"[MUSIC→DENIED] '{sentence[:40]}'", flush=True)
                            _denied = 1 if _disp.denied else 0
                            _denied_reason = _disp.reason

                            _verbatim = sentence
                            sentence = srv.apply_profanity_filter(sentence)
                            word_count = len(sentence.split())
                            is_dup = is_fuzzy_duplicate(sentence, run.saved_sentences, run.fuzzy_threshold)
                            _phrase_words_json = words_json_or_none(_phrase_word_groups[_sidx] if _sidx < len(_phrase_word_groups) else None)
                            if _denied or (word_count >= MIN_WORDS and not is_dup):
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id, _denied, _denied_reason),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                if not _denied:
                                    _phrase_accepted_rows.append((_phrase_inserted_ids[-1], sentence))
                                    run.saved_sentences.append(sentence)
                                    print(f"[DB INSERT PHRASE] '{sentence[:50]}...'" if len(sentence) > 50 else f"[DB INSERT PHRASE] '{sentence}'", flush=True)
                                if _cjk_shadow:
                                    run.persistent_db_cursor.execute(
                                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                        (timestamp, _cjk_shadow, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _cjk_shadow, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                    )
                                    _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                    print(f"[CJK SHADOW→DENIED] '{_cjk_shadow[:40]}'", flush=True)
                            elif word_count < MIN_WORDS:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[SHORT→DENIED] '{sentence}' ({word_count} words)", flush=True)
                            elif is_dup:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_json, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                    (timestamp, sentence, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim, _phrase_words_json, _phrase_words_source, srv.live_session_id),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[DUP→DENIED] '{sentence[:40]}'", flush=True)
                        # Also save substantial remainder from phrase_complete
                        if remainder:
                            _rem_cjk_deny = False
                            _rem_cjk_shadow = None
                            if run._cjk_filter_enabled:
                                _rem_stripped = filter_hallucinated_text(remainder, run.live_language)
                                if not _rem_stripped.strip():
                                    _rem_cjk_deny = True
                                    print(f"[CJK REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                                elif _rem_stripped != remainder:
                                    _rem_cjk_shadow = remainder
                                    remainder = _rem_stripped
                            _rem_disp = srv.decide_segment(remainder, cjk_deny=_rem_cjk_deny, music_label=_phrase_speech_type, audio_tag=_phrase_audio_tag, transcribe_music=run._transcribe_music_enabled, music_reason=run._music_deny_reason)
                            if _rem_disp.stripped:
                                print(f"[HALLUCINATION→STRIPPED] kept '{_rem_disp.text[:40]}'", flush=True)
                            remainder = _rem_disp.text
                            if _rem_disp.denied and _rem_disp.hallucination:
                                print(f"[HALLUCINATION REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                            elif _rem_disp.music:
                                print(f"[MUSIC REMAINDER→DENIED] '{remainder[:40]}'", flush=True)
                            _rem_denied = 1 if _rem_disp.denied else 0
                            _rem_denied_reason = _rem_disp.reason
                            _verbatim_rem = remainder
                            remainder = srv.apply_profanity_filter(remainder)
                            rem_word_count = len(remainder.split())
                            rem_is_dup = is_fuzzy_duplicate(remainder, run.saved_sentences, run.fuzzy_threshold)
                            if _rem_denied or (rem_word_count >= MIN_WORDS and not rem_is_dup):
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id, _rem_denied, _rem_denied_reason),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                if not _rem_denied:
                                    _phrase_accepted_rows.append((_phrase_inserted_ids[-1], remainder))
                                    run.saved_sentences.append(remainder)
                                if _rem_cjk_shadow:
                                    run.persistent_db_cursor.execute(
                                        "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'cjk_shadow')",
                                        (timestamp, _rem_cjk_shadow, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _rem_cjk_shadow, _phrase_words_source, srv.live_session_id),
                                    )
                                    _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                            elif rem_word_count < MIN_WORDS:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'short')",
                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[SHORT REMAINDER→DENIED] '{remainder}' ({rem_word_count} words)", flush=True)
                            elif rem_is_dup:
                                run.persistent_db_cursor.execute(
                                    "INSERT INTO transcriptions (timestamp, text, start_time, end_time, speech_type, audio_tag, music_prob, confidence, needs_review, ts_ms, source_language, original_text, words_source, session_id, is_final, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 'dup')",
                                    (timestamp, remainder, segment_start, segment_end, _phrase_speech_type, _phrase_audio_tag, _phrase_music_prob, _phrase_conf, _phrase_needs_review, ts_ms, _phrase_src, _verbatim_rem, _phrase_words_source, srv.live_session_id),
                                )
                                _phrase_inserted_ids.append(run.persistent_db_cursor.lastrowid)
                                print(f"[DUP REMAINDER→DENIED] '{remainder[:50]}...'" if len(remainder) > 50 else f"[DUP REMAINDER→DENIED] '{remainder}'", flush=True)
                        if _phrase_inserted_ids:
                            run.persistent_db_cursor.executemany(
                                "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                [(str(_rid), _rid) for _rid in _phrase_inserted_ids],
                            )
                            # Link this segment's partial snapshots to the first
                            # final row so replay can pair partials with their final
                            if run.current_partial_row_ids:
                                run.persistent_db_cursor.executemany(
                                    "UPDATE transcriptions SET segment_id = ? WHERE id = ?",
                                    [(str(_phrase_inserted_ids[0]), _pid) for _pid in run.current_partial_row_ids],
                                )
                        worker.persistent_db_conn.commit()
                        # Start a fresh partial run for the next segment
                        run.current_partial_row_ids = []
                        run.current_partial_seq = 0
                        run.last_partial_text = ""
                        # Cache Whisper translation for accepted phrase rows only,
                        # distributing the whole-chunk pass-2 translation across
                        # them instead of duplicating it on every row.
                        if run._whisper_translated_text and _phrase_accepted_rows:
                            _target_lang = run.process_config.get("live_translation", {}).get("target_language", "en")
                            _tcache = srv.get_translation_cache()
                            # Scope pass-2 text to the finalized span; fall back to full text
                            _wt_text = scope_whisper_translation(run._pass2_timed, segment_end) or run._whisper_translated_text
                            _parts = distribute_whisper_translation(
                                _wt_text, [t for _, t in _phrase_accepted_rows]
                            )
                            for (_row_id, _), _part in zip(_phrase_accepted_rows, _parts):
                                if not _part:
                                    continue
                                _tcache.set(_row_id, "", _part, _target_lang)
                                run.persistent_db_cursor.execute(
                                    "UPDATE transcriptions SET translated_text = ?, translation_language = ?,"
                                    " translation_ts_ms = ?, mt_engine = ?, mt_model = ? WHERE id = ?",
                                    (_part, _target_lang, int(time.time() * 1000),
                                     MT_ENGINE_WHISPER, run._whisper_mt_model, _row_id),
                                )
                            worker.persistent_db_conn.commit()
                    except Exception as db_error:
                        print(f"[ERROR] phrase_complete DB save failed: {db_error}")

                # print(f"[PHRASE_COMPLETE] Finalized: '{segment_text[:40]}...'")

        # Clear live preview (single update: readers in the
        # Flask process never see a half-written generation)
        srv.transcription_state.update({
            "live_text": "",
            "live_start": 0,
            "live_end": 0,
        })
        # Phrase finalized -> the live hypothesis restarts.
        run._hyp_buffer.reset()
        # Reset phrase_time so next silence doesn't immediately re-trigger
        run.phrase_time = None


def note_spoken_time(worker, run):
    """Record when the newest caption was said, for the latency figures (stt/caption_latency.py)."""
    try:
        with srv._db_lock:
            # A fragment held back for its next words was heard after the caption just saved.
            spoken_end = None if run.pending_remainder else run.live_transcriber.last_spoken_end
            run.spoken_times.note(worker.persistent_db_conn, srv.db_name, spoken_end, time.time())
    except Exception as e:  # a figure, never worth a caption
        print(f"[LATENCY] could not time a caption: {type(e).__name__}: {e}", flush=True)


def note_no_speech(worker, run):
    """Every pass: music or quiet now goes on the latency graph, which has no captions then."""
    try:
        music = srv.transcription_state.get("audio_type") == "Music"
        if music or not run.speech_detected:
            with srv._db_lock:
                (run.music_times if music else run.quiet_times).heard(worker.persistent_db_conn, srv.db_name, time.time())
    except Exception as e:  # a figure, never worth a caption
        print(f"[LATENCY] could not note music or quiet: {type(e).__name__}: {e}", flush=True)


def _live_spoken_ms(worker, run, words_shown):
    """When the last word of the live text was said (stt/caption_latency.py), 0 when not known."""
    transcriber = run.live_transcriber
    if worker.engine is not None:
        end = transcriber.live_spoken_end
    else:
        words = transcriber._last_seg_confidence.get('words') or []
        end = words[min(words_shown, len(words)) - 1].get('end') if words and words_shown else None
        end = transcriber.live_words_from + end if end is not None else None
    said = run.spoken_times.clock.when(end) if end is not None else None
    return int(said * 1000) if said is not None else 0


def show_live_preview(worker, run):
    """Show the words still being spoken."""
    # Update live preview with current incomplete text only
    # (finalized segments are already shown separately from the database)
    # Prepend any held fragment so it stays visible until its sentence completes
    _raw_current = run.result.get('current_text', '')
    # LocalAgreement: reveal only the stabilized prefix of the current
    # segment so the live line stops rewriting itself. Held-back tail
    # words appear when the phrase finalizes (via the DB path). The word
    # confidences are truncated to match the shown prefix.
    _stabilize = worker.engine is None and run.process_config.get("audio", {}).get("stabilize_live_text", True)
    _stable_current = run._hyp_buffer.stabilize(_raw_current) if _stabilize else _raw_current
    _stable_word_count = len(_stable_current.split())
    # The rolling buffer can hear saved words again; without this
    # they show a second time in front of the new ones.
    current_text = (_strip_repeat(worker, _stable_current, run.saved_sentences[-1], log=False)
                    if run.saved_sentences else _stable_current)
    _repeated_words = _stable_word_count - len(current_text.split())
    if run.pending_remainder:
        current_text = (run.pending_remainder + " " + current_text).strip()
    if current_text:
        # Every decode that produced text tells the music override whether
        # it is finding speech or only credits (stt/music_gate.py).
        _credit_only = srv.decide_segment(current_text, count=False)
        if srv._music_gate.record(_credit_only.denied and _credit_only.reason == "hallucination", time.time()):
            print(f"[MUSIC-GATE] only credits came back from music; not forcing decodes for "
                  f"{int(srv._music_gate.cooldown)}s (shut {srv._music_gate.trips}x this session)", flush=True)
        # Single update so text/timing/confidence stay consistent
        # for readers in the Flask process
        _live_update = {
            "live_text": current_text,
            "live_start": run.live_transcriber.timestamp_offset,
            "live_end": run.live_transcriber.timestamp_offset + run.chunk_duration,
        }
        if hasattr(run.live_transcriber, '_last_seg_confidence'):
            _conf_words = run.live_transcriber._last_seg_confidence.get('words', [])
            # Keep confidences aligned to the (possibly truncated) shown words
            _live_update["live_word_confidences"] = (
                _conf_words[_repeated_words:_stable_word_count] if _stabilize
                else _conf_words[_repeated_words:])
        _live_update["live_spoken_ms"] = _live_spoken_ms(worker, run, _stable_word_count)
        srv.transcription_state.update(_live_update)

        # Throttled partial snapshot (is_final=0): the row's own
        # ts_ms is the arrival time — what makes replay faithful
        if run.record_partials and current_text != run.last_partial_text:
            _p_now_ms = int(time.time() * 1000)
            if _p_now_ms - run.last_partial_write_ms >= run.partials_min_interval_ms:
                try:
                    # Per-word timings are deliberately not stored on a
                    # partial: nothing reads words_json off an is_final=0
                    # row — not this server (every reference is an INSERT,
                    # there is no SELECT) and not the ChurchPresenter BLE
                    # replay, which reads id/ts_ms/text/translated_text/
                    # speech_type/segment_id/session_id/start_time/
                    # is_final/denied and nothing else. Each snapshot
                    # re-serialised the whole growing word list and the
                    # final row supersedes all of them: measured on a real
                    # 167-minute service that was 4.18 MB of a 9.1 MB
                    # database, 46% of the file, for data no reader has.
                    # Set database.partials_store_words to bring it back.
                    _p_words = (_live_update.get("live_word_confidences")
                                if run.partials_store_words else None)
                    # Whisper invents stock subtitle credits over silence
                    # ("Продолжение следует…", the DimaTorzok family). The
                    # live preview already hides them (_live_preview_suppressed)
                    # and finals deny them, but the partial row used to store
                    # them as clean text — so the artifacts survived in the
                    # session DB and in anything replaying it. Flag rather
                    # than drop, so the row still records what the ASR emitted.
                    _p_denied, _p_denied_reason = srv.classify_partial_row(current_text)
                    with srv._db_lock:
                        run.persistent_db_cursor.execute(
                            "INSERT INTO transcriptions (timestamp, text, start_time, end_time, ts_ms, original_text, words_json, words_source, session_id, is_final, partial_seq, denied, denied_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                            (
                                datetime.now(srv.configured_timezone).strftime("%Y-%m-%d %H:%M:%S"),
                                current_text,
                                _live_update["live_start"],
                                _live_update["live_end"],
                                _p_now_ms,
                                current_text,
                                json.dumps(_p_words) if _p_words else None,
                                worker.model_type,
                                srv.live_session_id,
                                run.current_partial_seq,
                                _p_denied,
                                _p_denied_reason,
                            ),
                        )
                        run.current_partial_row_ids.append(run.persistent_db_cursor.lastrowid)
                        worker.persistent_db_conn.commit()
                    run.current_partial_seq += 1
                    run.last_partial_write_ms = _p_now_ms
                    run.last_partial_text = current_text
                except Exception as _p_err:
                    print(f"[PARTIAL] Snapshot write failed: {_p_err}", flush=True)
    elif _early_release.live_line_is_stale(
            current_text, bool(run.result.get('completed_segments')) or _repeated_words > 0):
        srv.transcription_state.update({"live_text": "", "live_start": 0, "live_end": 0})
