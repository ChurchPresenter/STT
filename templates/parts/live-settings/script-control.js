
        // Transcription control functions
        async function startTranscription() {
            try {
                const response = await fetch('/api/transcription/start', {
                    method: 'POST'
                });
                const data = await response.json();
                if (data.success) {
                    showAlert(data.message, 'success');
                    updateStatus();
                } else {
                    showAlert(data.error, 'error');
                }
            } catch (error) {
                showAlert('Error: ' + error.message, 'error');
            }
        }

        async function stopTranscription() {
            try {
                const response = await fetch('/api/transcription/stop', {
                    method: 'POST'
                });
                const data = await response.json();
                if (data.success) {
                    showAlert(data.message, 'success');
                    updateStatus();
                    // Clear transcription display and segment state
                    clearTranscriptionDisplay();
                } else {
                    showAlert(data.error, 'error');
                }
            } catch (error) {
                showAlert('Error: ' + error.message, 'error');
            }
        }

        function clearTranscriptionDisplay() {
            // Clear the preview display
            const preview = document.getElementById('transcription_preview');
            if (preview) {
                preview.innerHTML = '<p style="color: var(--text-muted); text-align: center; margin: 30px 0;">No transcriptions yet. Start speaking...</p>';
            }
            // Reset segment tracking state
            previewSegments = [];
            previewLastEndTime = 0;
            previewLastSegmentCount = 0;
            previewLastInProgressText = '';
        }

        // Roll to a new session database without touching the loaded models —
        // the expensive part of Stop/Start is reloading them, and splitting a
        // service into parts does not need that.
        async function resetSession() {
            if (!confirm('Start a new session?\n\nThe current recording and transcript are finished off and saved, and a new session begins immediately. Models stay loaded, so there is no gap.')) {
                return;
            }
            const btn = document.getElementById('btn_reset_session');
            const original = btn.textContent;
            btn.disabled = true;
            btn.textContent = 'Starting…';
            try {
                // The server finishes the old session before answering, which
                // includes a deliberate pause for in-flight readers.
                const response = await fetch('/api/transcription/reset-session', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                const data = await response.json();
                if (data.success) {
                    showAlert('New session started: ' + data.session_id, 'success');
                    clearTranscriptionDisplay();
                    updateStatus();
                } else {
                    showAlert('Error: ' + (data.error || 'Session reset failed'), 'error');
                }
            } catch (error) {
                showAlert('Error resetting session: ' + error.message, 'error');
            } finally {
                btn.textContent = original;
                btn.disabled = false;
            }
        }

        // Wipe every caption screen (web viewers, translation, ChurchPresenter)
        // while the recording carries on in the same session file. Whatever was
        // mid-sentence at this moment stays off the screens when it finalises.
        async function clearAllScreens() {
            if (!confirm('Clear all screens?\n\nEvery display, ChurchPresenter included, starts fresh. Nothing is deleted: the recording continues in the same session and keeps everything said so far.')) {
                return;
            }
            const btn = document.getElementById('btn_clear_display');
            const original = btn.textContent;
            btn.disabled = true;
            btn.textContent = 'Clearing…';
            try {
                const response = await fetch('/api/transcription/clear-display', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                const data = await response.json();
                if (data.success) {
                    showAlert('All screens cleared', 'success');
                    clearTranscriptionDisplay();
                } else {
                    showAlert('Error: ' + (data.error || 'Clear failed'), 'error');
                }
            } catch (error) {
                showAlert('Error clearing screens: ' + error.message, 'error');
            } finally {
                btn.textContent = original;
                updateStatus();
            }
        }

        async function forceResetTranscription() {
            if (!confirm('WARNING: Force reset will forcefully kill the transcription process and reset the state.\n\nThis should only be used if the system is stuck.\n\nAre you sure you want to continue?')) {
                return;
            }

            try {
                showAlert('Force resetting transcription...', 'success');

                const response = await fetch('/api/transcription/force-reset', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();
                if (data.success) {
                    showAlert(data.message, 'success');
                    updateStatus();
                    // Clear transcription display and segment state
                    clearTranscriptionDisplay();
                } else {
                    showAlert('Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error: ' + error.message, 'error');
            }
        }



        async function resetConfig() {
            // Build the warning from the currently-loaded config so the listed values
            // can never drift from reality.
            const c = currentConfig || {};
            const audio = c.audio || {};
            const vad = c.vad || {};
            const dec = (c.whisper_decoding && c.whisper_decoding.live_transcription) || {};
            const model = c.model?.whisper?.model ?? '(default)';
            const gpuOn = (c.performance?.use_gpu) !== false;
            const message =
                'Reset ALL settings to defaults?\n\n' +
                'This resets config.json to defaults. Your current values (shown) will be lost:\n' +
                '* Model: Whisper ' + model + '\n' +
                '* Energy Threshold: ' + (audio.energy_threshold ?? '(default)') + '\n' +
                '* Phrase Timeout: ' + (audio.phrase_timeout ?? '(default)') + 's\n' +
                '* Language: ' + (audio.language || 'auto') + '\n' +
                '* VAD: ' + (vad.enabled !== false ? 'enabled' : 'disabled') + ', threshold ' + (vad.threshold ?? '(default)') + '\n' +
                '* Whisper Decoding: beam size ' + (dec.beam_size ?? '(default)') + ', temperature ' + (dec.temperature ?? '(default)') + '\n' +
                '* GPU: ' + (gpuOn ? 'enabled' : 'disabled') + '\n\n' +
                'This will save immediately and may require restarting transcription.';
            if (!confirm(message)) {
                return;
            }

            try {
                // Call the server reset endpoint to reset config.json to defaults
                const response = await fetch('/api/config/reset', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ create_backup: true })
                });

                const data = await response.json();

                if (data.success) {
                    // Reload all settings from the reset config
                    await loadSettings();
                    await loadLiveModelConfig();

                    showAlert('All settings reset to defaults and saved.\n\n' + (data.needs_restart ? 'Restart transcription to apply changes.' : ''), 'success');
                } else {
                    showAlert('Error resetting config: ' + (data.error || 'Unknown error'), 'error');
                }
            } catch (error) {
                showAlert('Error resetting config: ' + error.message, 'error');
            }
        }
