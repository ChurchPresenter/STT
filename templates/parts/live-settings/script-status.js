
        // Update transcription status
        // Reflect setup readiness in the getting-started checklist. Each row's
        // mark flips ☐→☑; once both pass the checklist collapses to "Ready",
        // shown only while Start can be pressed.
        function renderSetupChecklist(setup, status) {
            const checklist = document.getElementById('setup_checklist');
            const ready = document.getElementById('setup_ready');
            if (!checklist || !ready) return;
            const setMark = (rowId, ok) => {
                const row = document.getElementById(rowId);
                if (!row) return;
                const mark = row.querySelector('.setup-mark');
                if (mark) { mark.textContent = ok ? '☑' : '☐'; mark.style.color = ok ? 'var(--success)' : 'var(--danger)'; }
            };
            setMark('setup_row_model', setup.model_ready);
            setMark('setup_row_mic', setup.mic_ready);
            checklist.style.display = setup.ready ? 'none' : 'block';
            const active = ['starting', 'running', 'stopping'].includes(status);
            ready.style.display = (setup.ready && !active) ? 'block' : 'none';
        }

        async function updateStatus() {
            try {
                const response = await pollFetch('/api/transcription/status');
                const data = await response.json();
                if (data.success) {
                    const state = data.state;
                    const setup = data.setup || { ready: true };
                    const statusText = document.getElementById('status_text');
                    const statusMessage = document.getElementById('status_message');
                    const statusModel = document.getElementById('status_model');
                    const statusIndicator = document.getElementById('status_indicator');
                    const btnStart = document.getElementById('btn_start');
                    const btnStop = document.getElementById('btn_stop');
                    const btnResetSession = document.getElementById('btn_reset_session');

                    // Reflect setup readiness in the checklist and Start button.
                    renderSetupChecklist(setup, state.status);

                    statusText.textContent = state.status.toUpperCase();
                    statusMessage.textContent = state.message;

                    // Update loaded model display
                    if (state.loaded_model && state.loaded_model !== '') {
                        statusModel.textContent = state.loaded_model;
                        statusModel.style.color = 'var(--accent-hover)';
                    } else {
                        statusModel.textContent = 'Not loaded';
                        statusModel.style.color = 'var(--text-muted)';
                    }

                    // Update global transcription state for UI locks
                    transcriptionState.running = (state.status === 'running' || state.status === 'starting');

                    // Anchor the running-for timer to the backend start time
                    if (state.status === 'running' && state.start_time) {
                        transcriptionStartTime = state.start_time;
                    } else {
                        transcriptionStartTime = null;
                    }

                    // File-playback trackbar metadata (the bar itself is drawn by
                    // updateRunningTimer from the interpolated elapsed time).
                    playbackIsFile = (state.status === 'running') && !!state.is_file_playback;
                    playbackDuration = (state.playback_duration != null) ? Number(state.playback_duration) : null;
                    if (playbackIsFile) {
                        document.getElementById('playback_source').textContent = state.playback_source || 'audio file';
                    }
                    if (!playbackIsFile) renderPlaybackBar(null);

                    // Handle different status states
                    if (btnResetSession) btnResetSession.disabled = (state.status !== 'running');
                    const btnClearDisplay = document.getElementById('btn_clear_display');
                    if (btnClearDisplay) btnClearDisplay.disabled = (state.status !== 'running');

                    if (state.status === 'running') {
                        statusIndicator.className = 'status-indicator running';
                        btnStart.disabled = true;
                        btnStop.disabled = false;
                        statusText.style.color = 'var(--success)';
                        // The chosen model keeps stopping, or the microphone is unplugged: no captions until it is back.
                        if (state.error) {
                            statusMessage.textContent = state.error;
                            statusText.style.color = 'var(--danger)';
                        }
                    } else if (state.status === 'starting') {
                        statusIndicator.className = 'status-indicator starting';
                        btnStart.disabled = true;
                        btnStop.disabled = false; // Allow stopping during startup
                        statusText.style.color = 'var(--warning)';
                        if (state.error) statusMessage.textContent = state.error;  // waiting for the microphone
                    } else if (state.status === 'stopping') {
                        statusIndicator.className = 'status-indicator starting';
                        btnStart.disabled = true;
                        btnStop.disabled = true; // Disable both during shutdown
                        statusText.style.color = 'var(--warning)';
                    } else if (state.status === 'error') {
                        statusIndicator.className = 'status-indicator stopped';
                        btnStart.disabled = !setup.ready;
                        btnStart.title = setup.ready ? '' : 'Complete setup first: ' + [setup.model_hint, setup.mic_hint].filter(Boolean).join(' ');
                        btnStop.disabled = true;
                        statusText.style.color = 'var(--danger)';
                        if (state.error) {
                            statusMessage.textContent = state.error;
                            // Only show alert once per error
                            if (!window._lastShownError || window._lastShownError !== state.error) {
                                window._lastShownError = state.error;
                                showAlert(state.error, 'error');
                            }
                        }
                    } else {
                        statusIndicator.className = 'status-indicator stopped';
                        btnStart.disabled = !setup.ready;
                        btnStart.title = setup.ready ? '' : 'Complete setup first: ' + [setup.model_hint, setup.mic_hint].filter(Boolean).join(' ');
                        btnStop.disabled = true;
                        statusText.style.color = 'var(--danger)';
                    }
                }
            } catch (error) {
                console.error('Error fetching status:', error);
            }
        }

        // Session summary strip: read what the page already knows (status
        // poll, form selects) rather than adding endpoints.
        (function () {
            function sel(id) {
                var e = document.getElementById(id);
                return e && e.selectedIndex >= 0 && e.options[e.selectedIndex] ? e.options[e.selectedIndex].text : '';
            }
            function set(id, v) { var e = document.getElementById(id); if (e) e.textContent = v || '—'; }
            function paint() {
                set('sum_mic', sel('audio_device'));
                set('sum_lang', sel('live_language'));
            }
            function paintTranslation() {
                pollFetch('/api/translation/status').then(function (r) { return r.json(); }).then(function (d) {
                    if (!d || !d.success) return;
                    set('sum_trans', d.enabled ? (d.target_language_name || d.target_language) : 'Off');
                    set('sum_trans_sub', d.enabled ? (d.model_loaded ? 'Model loaded' : d.model_loading ? 'Loading model' : 'Model not loaded') : 'Enable on Translation page');
                }).catch(function () {});
            }
            paint(); paintTranslation();
            setInterval(paint, 1000);
            setInterval(paintTranslation, 5000);
        })();

        // Show alert message
        function showAlert(message, type) {
            const alert = document.getElementById('alert_message');
            alert.textContent = message;
            alert.className = `alert ${type} show`;
            setTimeout(() => {
                alert.classList.remove('show');
            }, 5000);
        }

        // Socket.IO events
        socket.on('connect', () => {
            // console.log('Connected to transcription service');
        });

        socket.on('connect_error', (error) => {
            console.error('Socket connection error:', error);
            showAlert('WebSocket connection failed. Some features may not work.', 'error');
        });

        socket.on('disconnect', (reason) => {
            console.warn('Socket disconnected:', reason);
        });

        socket.on('reconnect', () => {
            // console.log('Reconnected - reloading transcription history');
            // Clear segment state to reload fresh data on reconnect
            previewSegments = [];
            previewLastEndTime = 0;
            previewLastSegmentCount = 0;
            previewLastInProgressText = '';
        });

        // Unified transcription update (segments with temporal data)
        socket.on('transcription_update', (data) => {
            // console.log('[UPDATE] segments:', data.segments?.length || 0,
            //             'in_progress:', data.in_progress_segment?.text?.substring(0, 40) || 'none');
            updateTranscriptionPreview(data);
            updateAudioType(data.is_running ? data.audio_type : null);
            updateDetectionMode(data.is_running ? data.detection_mode : null);
            if (!data.is_running) updateAudioTag(null, null);
        });

        // Data capture runs always; rendering is gated on visibility (optimization).
        let isPageVisible = !document.hidden;
        let audioLevelCount = 0;
        let lastAudioEnergy = 0;
        let sameEnergyCount = 0;
        let lastAudioData = null;  // most recent audio_level payload, for repaint-on-return

        document.addEventListener('visibilitychange', () => {
            isPageVisible = !document.hidden;
            // Became visible again — paint the history that accumulated while hidden.
            if (isPageVisible) updateVolumeIndicator(lastAudioData || {});
        });

        socket.on('audio_level', (data) => {
            audioLevelCount++;

            // Live TYPE from pre-VAD detection (shows Music even when not transcribing)
            if (data.audio_type !== undefined) updateAudioType(data.audio_type);
            if (data.detection_mode !== undefined) updateDetectionMode(data.detection_mode);
            if (data.audio_tag !== undefined || data.music_prob !== undefined) updateAudioTag(data.audio_tag, data.music_prob);

            // Detect frozen audio level (same energy for too long)
            if (Math.abs(data.energy - lastAudioEnergy) < 1) {
                sameEnergyCount++;
                if (sameEnergyCount === 20) {
                    console.warn(`[AUDIO-FROZEN] Audio energy stuck at ${data.energy} for 20+ updates`);
                }
            } else {
                if (sameEnergyCount >= 20) {
                    // console.log(`[AUDIO-RESUMED] Audio energy changed after ${sameEnergyCount} frozen updates`);
                }
                sameEnergyCount = 0;
            }
            lastAudioEnergy = data.energy;

            // Log every 50 updates (commented out to reduce console spam)
            // if (audioLevelCount % 50 === 0) {
            //     console.log(`[AUDIO] #${audioLevelCount} energy=${data.energy?.toFixed(0)} level=${data.level?.toFixed(1)} visible=${isPageVisible}`);
            // }

            // Always record into the rolling history (keeps accumulating while the
            // tab is backgrounded); only paint the meter/canvas when visible.
            recordAudioSample(data);
            lastAudioData = data;
            if (isPageVisible) {
                updateVolumeIndicator(data);
            }
        });

        // Segment-based transcription tracking (Whisper-Live pattern)
        let previewSegments = [];  // [{id, text, start, end}, ...]
        let previewLastEndTime = 0;
        let previewLastSegmentCount = 0;
        let previewLastInProgressText = '';

        // Update transcription preview - uses Whisper-Live's temporal validation pattern
        function updateAudioType(audioType) {
            const statusEl = document.getElementById('volume_status');
            if (!statusEl) return;
            const types = {
                'Speaking': { color: 'var(--success)', label: 'Speaking' },
                'Music':    { color: 'var(--accent)', label: 'Music' },
                'Quiet':    { color: 'var(--text-muted)', label: 'Quiet' },
            };
            if (!audioType) {
                statusEl.textContent = 'Waiting';
                statusEl.style.color = 'var(--text-muted)';
                return;
            }
            const t = types[audioType] || { color: 'var(--text-muted)', label: audioType };
            statusEl.textContent = t.label;
            statusEl.style.color = t.color;
        }

        // Show which detector is actually producing the label: the PANNs audio
        // tagger, or the basic energy fallback (used when PANNs is disabled or its
        // model/labels failed to load).
        function updateDetectionMode(mode) {
            const el = document.getElementById('detection_mode');
            if (!el) return;
            if (!mode) { el.style.display = 'none'; return; }
            const modes = {
                'panns':  { label: 'PANNs',  color: 'var(--accent)', bg: 'var(--accent-subtle)' },
                'energy': { label: 'Energy', color: 'var(--warning)', bg: 'var(--warning-bg)' },
            };
            const m = modes[mode] || { label: String(mode), color: 'var(--text-muted)', bg: 'rgba(90,94,102,0.15)' };
            el.textContent = m.label;
            el.style.color = m.color;
            el.style.background = m.bg;
            el.title = mode === 'panns'
                ? 'PANNs audio tagger is classifying music vs speech'
                : 'Energy-based fallback (PANNs disabled or model/labels unavailable) — cannot detect Music';
            el.style.display = 'inline-block';
        }

        function updateAudioTag(tag, musicProb) {
            const el = document.getElementById('audio_tag_display');
            if (!el) return;
            if (!tag) { el.style.display = 'none'; return; }
            const probStr = (musicProb != null) ? ` · <span style="color: var(--accent);">${Math.round(musicProb * 100)}%</span>` : '';
            el.innerHTML = tag + probStr;
            el.style.display = 'block';
        }

        function updateTranscriptionPreview(data) {
            const preview = document.getElementById('transcription_preview');
            const segments = data.segments || [];
            const inProgressSegment = data.in_progress_segment;

            const hasSegments = segments && segments.length > 0;
            const hasInProgress = inProgressSegment && inProgressSegment.text && inProgressSegment.text.trim();

            if (!hasSegments && !hasInProgress) {
                preview.innerHTML = '<p style="color: var(--text-muted); text-align: center; margin: 30px 0;">No transcriptions yet. Start speaking...</p>';
                previewSegments = [];
                previewLastEndTime = 0;
                previewLastSegmentCount = 0;
                previewLastInProgressText = '';
                return;
            }

            // Process completed segments - use ID for ordering (chronological from DB)
            let segmentsChanged = false;
            segments.forEach(seg => {
                if (seg.completed === true && !seg.denied) {
                    // Check for duplicate by ID only - no temporal validation
                    // ID ordering from database is already chronological
                    const exists = previewSegments.some(s => s.id === seg.id);
                    if (!exists) {
                        previewSegments.push({
                            id: seg.id,
                            text: seg.text,
                            start: parseFloat(seg.start) || 0,
                            end: parseFloat(seg.end) || 0
                        });
                        segmentsChanged = true;
                    }
                }
            });
            // Sort by ID to ensure correct order
            previewSegments.sort((a, b) => a.id - b.id);

            const inProgressText = hasInProgress ? inProgressSegment.text : '';

            // Check if anything changed
            if (!segmentsChanged && inProgressText === previewLastInProgressText && previewSegments.length === previewLastSegmentCount) {
                return;
            }

            previewLastInProgressText = inProgressText;
            previewLastSegmentCount = previewSegments.length;

            // Build display from validated segments
            let fullText = previewSegments.map(s => s.text).join(' ');

            // Build display HTML
            let displayHTML = '';
            if (fullText) {
                displayHTML = `<span class="finalized-text">${fullText}</span>`;
            }
            if (hasInProgress) {
                if (displayHTML) {
                    displayHTML += ' ';
                }
                displayHTML += `<span class="in-progress-text">${inProgressSegment.text}</span>`;
            }

            preview.innerHTML = `<div class="preview-flow">${displayHTML}</div>`;

            // Scroll to bottom to show latest text
            preview.scrollTop = preview.scrollHeight;
        }

        // Audio visualization data
        let energyThreshold = 3500; // Will be updated from config
        let peakEnergy = 0;
        let peakHoldTime = 0;
        const PEAK_HOLD_DURATION = 2000; // Hold the peak this long before it starts decaying
        const PEAK_DECAY = 0.85; // After the hold, ease the peak down by this factor per update (smooth, not a hard reset)
        let transcriptionStartTime = null; // epoch seconds from backend; null when not running

        // Timeline data - store last 60 seconds (120 samples at 0.5s intervals)
        const timelineData = [];
        const maxTimelinePoints = 120; // 60 seconds of history
