"""The audio side of a live session: collecting it, and telling speech from silence.

The stages of run_live_session in live_worker.py. ``worker`` lasts as long as the process and
``run`` as long as the session. See stt/server/__init__.py for ``srv``.
"""
import statistics
import time
from queue import Full
from typing import Any

from stt import mic_watch

srv: Any = None


def watch_microphone(worker, run):
    """Every pass: a microphone that was unplugged is looked for, and the operator is told."""
    if run.mic_watch is None:
        return
    seen = run.mic_watch.poll()
    if seen == mic_watch.OK:
        return
    if seen == mic_watch.LOST:
        silence = run.mic_watch.silence()
        if silence:
            run.data_queue.put(silence)
        if not srv.transcription_state.get("audio_lost"):
            print(f"[AUDIO] Microphone disconnected; looking for it for {mic_watch.SEARCH_SECONDS:.0f}s", flush=True)
            _show_microphone(True, mic_watch.lost_message(run.mic_watch.name))
        return
    if seen == mic_watch.BACK:
        print(f"[AUDIO] Microphone is back on {worker.source.device_name}", flush=True)
        srv.transcription_state["audio_device"] = str(worker.source.device_name)
        _show_microphone(False, None)
        return
    print("[AUDIO] Microphone did not come back; stopping transcription", flush=True)
    worker.end_reason = mic_watch.gave_up_message(run.mic_watch.name)
    worker.is_running = False


def _show_microphone(lost, message):
    with srv._transcription_state_lock:
        srv.transcription_state["audio_lost"] = lost
        srv.transcription_state["error"] = message


def collect_live_audio(worker, run):
    """Take the waiting audio, feed calibration with it and write it to the recording."""
    # Track accumulated new data for session file
    run.accumulated_new_data = bytes()
    # Use timeout to prevent deadlock
    if srv._audio_queue_lock.acquire(timeout=5.0):
        try:
            while not run.data_queue.empty():
                data = run.data_queue.get()
                skip_transcription = False

                # Calibration mode: collect environmental data (two-step process)
                if worker.calibration_mode and worker.calibration_data:
                    skip_transcription = True
                    current_step = srv.calibration_state.get("step", 1)

                    # Check if we need to reset the local timer for Step 2
                    if srv.calibration_state.get("reset_timer", False):
                        worker.calibration_data["start_time"] = time.time()
                        srv.calibration_state["reset_timer"] = False
                        print(f"[CALIBRATION] Timer reset for Step 2 - new start_time: {worker.calibration_data['start_time']}", flush=True)

                    # CRITICAL FIX: If starting at Step 2 from the beginning (skip_step1),
                    # reset the timer on the FIRST audio frame to avoid premature completion
                    if current_step == 2 and not worker.calibration_data.get("step2_timer_initialized", False):
                        worker.calibration_data["start_time"] = time.time()
                        worker.calibration_data["step2_timer_initialized"] = True
                        print(f"[CALIBRATION] Step 2 timer initialized on first frame - start_time: {worker.calibration_data['start_time']}", flush=True)

                    # print(f"[CALIBRATION-DEBUG] Processing audio data - Step {current_step}")
                    try:
                        # Calculate energy level
                        audio_np = srv.np.frombuffer(data, dtype=srv.np.int16).astype(srv.np.float32) / 32768.0
                        raw_energy = srv.np.sqrt(srv.np.mean(audio_np**2)) * 32768
                        worker.calibration_data["energy_levels"].append(raw_energy)
                        srv.calibration_data_shared["energy_levels"].append(raw_energy)

                        if current_step == 1:
                            # STEP 1: Collect noise floor (NO speech detection)

                            # Check if step 1 is already complete (waiting for user to click "Start Step 2")
                            if not srv.calibration_state.get("step1_complete", False):
                                sample_dict = {
                                    "energy": raw_energy,
                                    "timestamp": time.time(),
                                }

                                # Store in step 1 data and shared data
                                srv.calibration_step1_data["noise_energies"].append(raw_energy)
                                srv.calibration_data_shared["noise_samples"].append(sample_dict)
                                worker.calibration_data["noise_samples"].append(sample_dict)
                                srv.calibration_state["noise_samples"] = len(worker.calibration_data["noise_samples"])

                                # Check if step 1 is complete
                                elapsed = time.time() - worker.calibration_data["start_time"]
                                if elapsed >= worker.calibration_data["duration"]:
                                    # Calculate noise statistics for step 2
                                    noise_list = list(srv.calibration_step1_data["noise_energies"])
                                    print(f"[CALIBRATION] Step 1 time elapsed: {elapsed:.1f}s >= {worker.calibration_data['duration']}s, noise samples collected: {len(noise_list)}", flush=True)

                                    if noise_list:
                                        srv.calibration_step1_data["avg_noise"] = statistics.mean(noise_list)
                                        srv.calibration_step1_data["max_noise"] = max(noise_list)
                                        print(f"[CALIBRATION] Step 1 complete - avg_noise: {srv.calibration_step1_data['avg_noise']:.1f}, max_noise: {srv.calibration_step1_data['max_noise']:.1f}", flush=True)
                                    else:
                                        # No noise samples collected - use conservative defaults
                                        srv.calibration_step1_data["avg_noise"] = 300.0
                                        srv.calibration_step1_data["max_noise"] = 500.0
                                        print("[CALIBRATION] Step 1 complete - WARNING: No noise samples collected, using defaults", flush=True)

                                    # Mark step 1 as complete but DON'T auto-transition
                                    # Wait for user to click "Start Step 2" button
                                    srv.calibration_state["step1_complete"] = True
                                    print("[CALIBRATION] Set step1_complete = True", flush=True)
                                    # DON'T set step = 2 yet - user must manually continue

                        elif current_step == 2:
                            # STEP 2: Collect speech with temporary low threshold
                            # Use noise floor + 100 as temporary threshold
                            temp_threshold = int(srv.calibration_step1_data.get("avg_noise", 300) + 100)

                            # Temporarily override energy threshold for this check
                            old_threshold = run.process_config["audio"]["energy_threshold"]
                            run.process_config["audio"]["energy_threshold"] = temp_threshold

                            is_speech = run.has_speech(data, worker.source.SAMPLE_RATE)

                            # Restore original threshold
                            run.process_config["audio"]["energy_threshold"] = old_threshold

                            sample_dict = {
                                "energy": raw_energy,
                                "timestamp": time.time(),
                            }

                            if is_speech:
                                worker.calibration_data["speech_samples"].append(sample_dict)
                                srv.calibration_data_shared["speech_samples"].append(sample_dict)
                                srv.calibration_state["speech_samples"] = len(worker.calibration_data["speech_samples"])

                                # Track when speech ends for pause detection
                                worker.calibration_data["last_speech_time"] = time.time()

                                # Measure VAD probability if VAD enabled
                                if worker.vad_model is not None:
                                    try:
                                        # silero-vad pip package - simple call
                                        audio_tensor = srv.torch.from_numpy(audio_np).float()
                                        speech_prob = worker.vad_model(audio_tensor, worker.source.SAMPLE_RATE).item()
                                        worker.calibration_data["vad_probabilities"].append(speech_prob)
                                        srv.calibration_data_shared["vad_probabilities"].append(speech_prob)
                                    except (RuntimeError, TypeError, ValueError):
                                        pass
                            else:
                                # Still collecting some noise during speech phase
                                worker.calibration_data["noise_samples"].append(sample_dict)
                                srv.calibration_data_shared["noise_samples"].append(sample_dict)
                                srv.calibration_state["noise_samples"] = len(worker.calibration_data["noise_samples"])

                                # Track silence durations between speech segments
                                # Only record if we've had speech before and this is a new silence period
                                if "last_speech_time" in worker.calibration_data and "silence_start_time" not in worker.calibration_data:
                                    # Just transitioned from speech to silence
                                    worker.calibration_data["silence_start_time"] = time.time()
                                elif "last_speech_time" in worker.calibration_data and "silence_start_time" in worker.calibration_data:
                                    # Already in silence, check if enough time passed to record it
                                    current_silence = time.time() - worker.calibration_data["silence_start_time"]
                                    if current_silence > 0.3:  # Only record meaningful silences
                                        # Mark that we've recorded this silence period
                                        worker.calibration_data["silence_start_time"] = time.time()

                            # If we just detected speech after silence, record the pause duration
                            if is_speech and "silence_start_time" in worker.calibration_data:
                                silence_duration = time.time() - worker.calibration_data["silence_start_time"]
                                if silence_duration > 0.3:  # Only record pauses > 0.3s
                                    worker.calibration_data["silence_durations"].append(silence_duration)
                                    srv.calibration_data_shared["silence_durations"].append(silence_duration)
                                    srv.calibration_state["silence_samples"] = len(worker.calibration_data["silence_durations"])
                                    print(f"[CALIBRATION] Detected pause: {silence_duration:.2f}s", flush=True)
                                # Clear silence tracking
                                del worker.calibration_data["silence_start_time"]

                            # Check if step 2 is complete
                            elapsed = time.time() - worker.calibration_data["start_time"]

                            # Debug logging every 5 seconds
                            if not hasattr(worker.calibration_data, '_last_log_time'):
                                worker.calibration_data['_last_log_time'] = 0
                            if elapsed - worker.calibration_data.get('_last_log_time', 0) >= 5:
                                print(f"[CALIBRATION-TIMER] Step 2 - elapsed: {elapsed:.1f}s / {worker.calibration_data['duration']}s", flush=True)
                                worker.calibration_data['_last_log_time'] = elapsed

                            # Force completion if elapsed significantly exceeds duration (safety mechanism)
                            if elapsed >= worker.calibration_data["duration"] or elapsed > (worker.calibration_data["duration"] * 2):
                                if elapsed > (worker.calibration_data["duration"] * 2):
                                    print(f"[CALIBRATION] WARNING: Forced completion - elapsed {elapsed:.1f}s exceeds 2x duration {worker.calibration_data['duration']}s", flush=True)
                                # Both steps complete - end calibration
                                worker.calibration_mode = False
                                srv.calibration_state["active"] = False
                                print(f"[CALIBRATION] Complete - {len(worker.calibration_data['speech_samples'])} speech samples, {len(worker.calibration_data['noise_samples'])} noise samples, elapsed: {elapsed:.1f}s", flush=True)

                    except Exception as calib_error:
                        print(f"[CALIBRATION] Error: {calib_error}")

                # Always stream audio to web clients regardless of VAD/transcription state
                if srv.transcription_state.get("audio_stream_enabled", False):
                    try:
                        srv.audio_stream_queue.put_nowait(data)
                    except Full:
                        pass  # Queue full, drop chunk to prevent lag

                # Add audio to WhisperLive transcriber buffer (replaces old dual-buffer approach)
                if not skip_transcription:
                    run.live_transcriber.add_frames(data)
                    run.spoken_times.clock.mark(run.live_transcriber.audio_end_time(), run.data_queue.taken_put_at)
                    if worker.engine is not None:
                        worker.engine.feed(data)
                    run.accumulated_new_data += data
        finally:
            srv._audio_queue_lock.release()
    else:
        print("[WARN] Failed to acquire audio queue lock, skipping this iteration")

    # Write accumulated audio data to session file IMMEDIATELY (before phrase logic)
    if worker.session_audio_file and run.accumulated_new_data:
        try:
            # For continuous append, we need to handle WAV format properly
            # First write: write full WAV header + data
            # Subsequent writes: append only PCM data, update header
            if not worker.session_audio_written:
                # First write - create WAV file with header
                temp_audio = srv.sr.AudioData(
                    run.accumulated_new_data,
                    worker.source.SAMPLE_RATE,
                    worker.source.SAMPLE_WIDTH,
                )
                temp_wav = temp_audio.get_wav_data()
                with open(worker.session_audio_file, "wb") as f:
                    f.write(temp_wav)
                worker.session_audio_written = True
                print(
                    "[BACKUP] Started session audio file"
                )
            else:
                # Append PCM data only (skip WAV header)
                with open(worker.session_audio_file, "ab") as f:
                    f.write(run.accumulated_new_data)
        except Exception as e:
            print(
                f"[WARNING] Failed to append to session file: {e}"
            )


def judge_live_audio(worker, run):
    """Decide whether the new audio is speech, music or a pause."""
    # Levels, speech and music are judged on a second of audio, which is what they were
    # tuned on, however small the pieces it arrives in.
    run.gate_audio = run.accumulated_new_data if worker.engine is None else (
        run.gate_audio + run.accumulated_new_data)[-max(
            len(run.accumulated_new_data), worker.source.SAMPLE_RATE * worker.source.SAMPLE_WIDTH):]
    # Calculate and store audio level for volume meter
    try:
        # Convert audio bytes to numpy array for level calculation
        audio_np = (
            srv.np.frombuffer(
                run.gate_audio, dtype=srv.np.int16
            ).astype(srv.np.float32)
            / 32768.0
        )

        # Calculate RMS (Root Mean Square) for audio level
        if len(audio_np) > 0:
            rms = srv.np.sqrt(srv.np.mean(audio_np**2))
        else:
            rms = 0

        # Convert to dB
        if rms > 0:
            db = 20 * srv.np.log10(rms)
        else:
            db = -60  # Silence

        # Normalize to 0-100% for display (assuming -60dB to 0dB range)
        level = max(0, min(100, (db + 60) * (100 / 60)))

        # Convert RMS back to raw energy value
        raw_energy = float(rms * 32768.0)

        # Store in shared state (parent process will emit via Socket.IO)
        srv.transcription_state["audio_level"] = level
        srv.transcription_state["audio_db"] = db
        srv.transcription_state["audio_energy"] = raw_energy
        srv.transcription_state["audio_silent"] = run.digital_silence.feed(run.accumulated_new_data, time.monotonic())

        # Hand the raw pre-VAD buffer to the background
        # PANNs detector (non-blocking; never stalls draining).
        srv.submit_music_detection(run.process_config, srv.transcription_state, audio_np, worker.source.SAMPLE_RATE)
    except Exception as e:
        print(f"[WARNING] Audio level calculation failed: {e}")

    # Check if audio contains speech using VAD
    run.speech_detected = run.has_speech(run.gate_audio, worker.source.SAMPLE_RATE)

    # Let confidently-detected music through to transcription even
    # when VAD would drop it. Music is always transcribed; the
    # transcribe_detected_music toggle only controls whether its
    # rows are visible or auto-denied ('music') at insert time.
    _std_cfg = run.process_config.get("speech_type_detection", {})
    # The override backs off when only subtitle credits come back from it
    # (an instrumental prelude): stt/music_gate.py.
    if (not run.speech_detected
            and (srv.transcription_state.get("music_prob") or 0.0)
                > _std_cfg.get("music_prob_threshold", 0.5)
            and (not _std_cfg.get("music_override_backoff", True)
                 or srv._music_gate.allow(time.time()))):
        run.speech_detected = True

    # Check if phrase is complete (silence after speech)
    run.phrase_complete = False
