
        // Record one audio sample into the rolling history + peak meter. This runs
        // on EVERY audio_level event, even when the tab is hidden, so the timeline
        // keeps a continuous last-60s window instead of freezing when you switch
        // away. (Rendering is separate and stays visible-only — see below.)
        function recordAudioSample(data) {
            const energy = data.energy !== undefined ? data.energy : 0;

            // Peak-hold meter: jump up instantly to new maxima, hold the peak for
            // PEAK_HOLD_DURATION, then decay smoothly toward the current level.
            const currentTime = Date.now();
            if (energy >= peakEnergy) {
                peakEnergy = energy;
                peakHoldTime = currentTime;
            } else if (currentTime - peakHoldTime > PEAK_HOLD_DURATION) {
                peakEnergy = Math.max(energy, peakEnergy * PEAK_DECAY);
            }

            // Append to the rolling window (kept to the last maxTimelinePoints).
            timelineData.push({ energy: energy, timestamp: currentTime });
            if (timelineData.length > maxTimelinePoints) {
                timelineData.shift();
            }
        }

        // Render the meter text + timeline canvas from current state. Visible-only:
        // no point painting a hidden tab (recordAudioSample already kept the data).
        function updateVolumeIndicator(data) {
            const energy = (data && data.energy !== undefined) ? data.energy : 0;

            const volumeCurrent = document.getElementById('volume_current');
            const volumePeak = document.getElementById('volume_peak');
            if (volumeCurrent) volumeCurrent.textContent = Math.round(energy);
            if (volumePeak) volumePeak.textContent = Math.round(peakEnergy);

            drawTimeline();
        }

        // Draw the audio-energy timeline. Signal-aware: the waveform and the
        // area under it are GREEN where energy is above the activation threshold
        // (would trigger transcription) and MUTED grey below it — so the effect
        // of the threshold you're tuning is visible at a glance. All colours come
        // from theme tokens (re-read each draw, so it follows light/dark).
        function drawTimeline() {
            const canvas = document.getElementById('audio_timeline');
            if (!canvas) return;

            const style = getComputedStyle(document.documentElement);
            const accentColor = style.getPropertyValue('--accent').trim();
            const bgColor = style.getPropertyValue('--bg-base').trim();
            const mutedColor = style.getPropertyValue('--text-muted').trim();
            const secondaryColor = style.getPropertyValue('--text-secondary').trim();
            const gridColor = style.getPropertyValue('--border').trim();
            const activeColor = style.getPropertyValue('--success').trim();  // above threshold

            const ctx = canvas.getContext('2d');

            // HiDPI + responsive: size the backing store to the on-screen size so
            // the drawing is crisp and not horizontally stretched. Only reallocate
            // when the size actually changes (cheap on steady state).
            const dpr = window.devicePixelRatio || 1;
            const W = canvas.clientWidth, H = canvas.clientHeight || 180;
            if (!W) return;  // hidden / not laid out yet
            const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
            if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);  // draw in CSS pixels

            ctx.clearRect(0, 0, W, H);
            ctx.fillStyle = bgColor;
            ctx.fillRect(0, 0, W, H);

            if (timelineData.length === 0) {
                ctx.fillStyle = mutedColor;
                ctx.font = '13px system-ui, sans-serif';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText('Waiting for audio…', W / 2, H / 2);
                return;
            }

            const PAD = 3;
            const maxScale = Math.max(energyThreshold * 1.6, Math.max(...timelineData.map(d => d.energy)), 1);
            const yFor = (e) => H - PAD - (Math.min(e, maxScale) / maxScale) * (H - 2 * PAD);
            const thresholdY = yFor(energyThreshold);
            const stepX = W / Math.max(1, maxTimelinePoints - 1);
            const pts = timelineData.map((d, i) => ({ x: i * stepX, y: yFor(d.energy), e: d.energy }));

            // Faint horizontal grid
            ctx.strokeStyle = gridColor;
            ctx.lineWidth = 1;
            for (let i = 1; i < 4; i++) {
                const y = Math.round((H / 4) * i) + 0.5;
                ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
            }

            // Area under the curve, split at the threshold line via clip regions:
            // green above (active), grey below (silent). Flat tints via globalAlpha.
            const fillArea = (top, bottom, color, alpha) => {
                if (bottom - top <= 0) return;
                ctx.save();
                ctx.beginPath(); ctx.rect(0, top, W, bottom - top); ctx.clip();
                ctx.globalAlpha = alpha; ctx.fillStyle = color;
                ctx.beginPath();
                ctx.moveTo(pts[0].x, H);
                pts.forEach(p => ctx.lineTo(p.x, p.y));
                ctx.lineTo(pts[pts.length - 1].x, H);
                ctx.closePath(); ctx.fill();
                ctx.restore();
            };
            fillArea(0, thresholdY, activeColor, 0.22);
            fillArea(thresholdY, H, mutedColor, 0.12);

            // Waveform line, coloured per-segment by above/below threshold
            ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
            for (let i = 1; i < pts.length; i++) {
                const a = pts[i - 1], b = pts[i];
                ctx.strokeStyle = (b.e >= energyThreshold) ? activeColor : mutedColor;
                ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
            }

            // Threshold line (dashed accent)
            ctx.strokeStyle = accentColor; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
            ctx.beginPath(); ctx.moveTo(0, thresholdY + 0.5); ctx.lineTo(W, thresholdY + 0.5); ctx.stroke();
            ctx.setLineDash([]);

            // Threshold pill label
            const lbl = `Activation ${energyThreshold}`;
            ctx.font = '600 11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
            const tw = ctx.measureText(lbl).width;
            const px = 8, ph = 17, py = (thresholdY > ph + 6) ? thresholdY - ph - 3 : thresholdY + 3;
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(px, py, tw + 16, ph, 8);
            else ctx.rect(px, py, tw + 16, ph);
            ctx.fillStyle = accentColor; ctx.fill();
            ctx.fillStyle = '#fff'; ctx.textAlign = 'left';
            ctx.fillText(lbl, px + 8, py + ph / 2 + 0.5);

            // Live readout (top-right)
            const last = pts[pts.length - 1];
            ctx.font = '600 11px system-ui, sans-serif'; ctx.textAlign = 'right'; ctx.textBaseline = 'top';
            ctx.fillStyle = secondaryColor;
            const peakStr = (typeof peakEnergy === 'number') ? ` · peak ${Math.round(peakEnergy)}` : '';
            ctx.fillText(`level ${Math.round(last.e)}${peakStr}`, W - 8, 7);

            // Current-position marker + dot
            ctx.strokeStyle = accentColor; ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
            ctx.beginPath(); ctx.moveTo(last.x, 0); ctx.lineTo(last.x, H); ctx.stroke(); ctx.setLineDash([]);
            ctx.fillStyle = (last.e >= energyThreshold) ? activeColor : mutedColor;
            ctx.beginPath(); ctx.arc(last.x, last.y, 3.5, 0, Math.PI * 2); ctx.fill();

            // Time axis
            ctx.fillStyle = mutedColor; ctx.font = '10px system-ui, sans-serif'; ctx.textBaseline = 'bottom';
            ctx.textAlign = 'left';   ctx.fillText('-60s', 6, H - 3);
            ctx.textAlign = 'center'; ctx.fillText('-30s', W / 2, H - 3);
            ctx.textAlign = 'right';  ctx.fillText('now', W - 6, H - 3);
        }

        // Initialize timeline with empty data
        setTimeout(() => {
            drawTimeline();
        }, 100);

        // Repaint immediately on a theme toggle (the canvas re-reads tokens each draw).
        new MutationObserver(() => drawTimeline())
            .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

        // Load model status from model manager
        async function loadModelStatus() {
            try {
                const response = await fetch('/api/models/manager');
                const data = await response.json();

                if (data.success) {
                    const liveModel = data.live_model;
                    const fileModel = data.file_transcription_model;

                    // Update live model status
                    const liveStatus = document.getElementById('live_model_status');
                    if (data.live_engine) {
                        liveStatus.textContent = data.live_engine.label;
                    } else if (liveModel.type === 'whisper') {
                        // Check for faster-whisper backend
                        const isFasterWhisper = liveModel.backend === 'faster-whisper';
                        const prefix = isFasterWhisper ? 'Faster Whisper' : 'Whisper';
                        liveStatus.textContent = `${prefix} ${liveModel.whisper?.model || 'tiny'}`;
                    } else if (liveModel.type === 'huggingface') {
                        liveStatus.textContent = `HF: ${liveModel.huggingface?.model_id?.split('/')[1] || 'model'}`;
                    } else if (liveModel.type === 'custom') {
                        liveStatus.textContent = `Custom: ${liveModel.custom?.model_name || 'model'}`;
                    } else {
                        liveStatus.textContent = 'Not configured';
                    }
                }
            } catch (error) {
                console.error('Error loading model status:', error);
            }
        }

        // Check audio device availability and update status
        async function checkAudioDeviceStatus() {
            try {
                const response = await pollFetch('/api/audio-devices');
                const data = await response.json();

                const liveStatus = document.getElementById('live_model_status');
                if (!data.success || !data.devices || data.devices.length === 0) {
                    // No audio devices available
                    if (liveStatus.textContent === 'Loading...' || liveStatus.textContent === 'Not configured') {
                        liveStatus.textContent = 'No audio device available';
                        liveStatus.style.color = 'var(--danger)';
                    }
                } else {
                    // Audio devices available, restore normal color
                    liveStatus.style.color = 'var(--text-muted)';
                }
            } catch (error) {
                console.error('Error checking audio device status:', error);
            }
        }

        // Load audio devices
        async function loadAudioDevices() {
            try {
                const response = await pollFetch('/api/audio-devices');
                const data = await response.json();

                const select = document.getElementById('audio_device');
                select.innerHTML = '';

                if (data.success) {
                    if (data.devices && data.devices.length > 0) {
                        data.devices.forEach(device => {
                            const option = document.createElement('option');
                            option.value = device.device_id;  // Use device_id (e.g., 'plughw:1,0') for proper identification
                            option.textContent = device.name + (device.is_default ? ' (Default)' : '');
                            option.selected = device.is_default;
                            select.appendChild(option);
                        });

                        // Select the input the recorder will open. The server matches it by
                        // name, because card numbers change between reboots.
                        if (data.missing_device_name) {
                            const missing = document.createElement('option');
                            missing.value = '';  // saving the page then leaves the saved input alone
                            missing.textContent = data.missing_device_name + ' (not connected)';
                            select.prepend(missing);
                            select.value = '';
                        } else if (data.selected_device_id || window.savedAudioDevice) {
                            select.value = data.selected_device_id || window.savedAudioDevice;
                            // If saved device not found, keep the default selection
                            if (select.value === '') {
                                // Find and select the default device
                                const defaultOption = Array.from(select.options).find(opt =>
                                    opt.textContent.includes('(Default)')
                                );
                                if (defaultOption) {
                                    select.value = defaultOption.value;
                                }
                            }
                        }
                    } else {
                        // No devices found
                        const option = document.createElement('option');
                        option.value = '';
                        option.textContent = 'No audio devices found';
                        option.disabled = true;
                        select.appendChild(option);
                    }
                } else {
                    // API error
                    const option = document.createElement('option');
                    option.value = '';
                    option.textContent = 'Error loading devices';
                    option.disabled = true;
                    select.appendChild(option);
                }
            } catch (error) {
                console.error('Error loading audio devices:', error);
                const option = document.createElement('option');
                option.value = '';
                option.textContent = 'Connection error';
                option.disabled = true;
                select.appendChild(option);
            }
        }

        // Check transcription status and lock audio device if running
        function checkAndLockAudioDevice() {
            const isRunning = transcriptionState?.running || false;
            const audioDeviceSelect = document.getElementById('audio_device');

            if (audioDeviceSelect) {
                if (isRunning) {
                    audioDeviceSelect.disabled = true;
                    audioDeviceSelect.style.opacity = '0.6';
                    audioDeviceSelect.style.cursor = 'not-allowed';
                    audioDeviceSelect.title = 'Stop live transcription before changing audio device';
                } else {
                    audioDeviceSelect.disabled = false;
                    audioDeviceSelect.style.opacity = '1';
                    audioDeviceSelect.style.cursor = '';
                    audioDeviceSelect.title = '';
                }
            }

            // Show/hide warning banner
            const warningBanner = document.getElementById('audio_device_lock_warning');
            if (warningBanner) {
                warningBanner.style.display = isRunning ? 'block' : 'none';
            }
        }

        // Initialize on page load
        window.addEventListener('load', async () => {
            await loadSettings();          // must complete first — sets window.savedAudioDevice
            updateVADAvailability();
            updatePANNsAvailability();
            loadModelStatus();
            await loadLiveModelConfig();   // already calls loadAvailableFasterWhisperModels internally
            loadAudioDevices().then(() => { // runs after savedAudioDevice is set
                checkAudioDeviceStatus();
            });
            updateStatus();
            checkAndLockAudioDevice(); // Initial check
            // Poll status every 2 seconds
            setInterval(updateStatus, 2000);
            setInterval(checkAudioDeviceStatus, 5000); // Check audio devices every 5 seconds
            setInterval(checkAndLockAudioDevice, 2000); // Check lock status
            setInterval(updateRunningTimer, 1000); // Tick the running-for timer every second
        });

        // Render how long transcription has been running (anchored to backend start_time)
        function updateRunningTimer() {
            const el = document.getElementById('running_timer');
            if (!el) return;
            if (!transcriptionStartTime) { el.textContent = '--:--'; renderPlaybackBar(null); return; }
            const elapsed = Math.max(0, Math.floor(Date.now() / 1000 - transcriptionStartTime));
            let s = elapsed;
            const h = Math.floor(s / 3600); s %= 3600;
            const m = Math.floor(s / 60); const sec = s % 60;
            const pad = (n) => String(n).padStart(2, '0');
            el.textContent = h > 0 ? `${h}:${pad(m)}:${pad(sec)}` : `${pad(m)}:${pad(sec)}`;
            // Playback elapsed ~= wall-clock elapsed (ffmpeg -re plays in real time).
            renderPlaybackBar(elapsed);
        }

        // File-playback trackbar. Metadata (source name, total duration, whether
        // this session is a file) is set from the status poll in updateStatus();
        // the elapsed position is interpolated here every second for smoothness.
        let playbackIsFile = false;
        let playbackDuration = null;   // seconds, or null when unknown length
        function fmtClock(total) {
            if (total == null || !isFinite(total) || total < 0) return '--:--';
            let s = Math.floor(total);
            const h = Math.floor(s / 3600); s %= 3600;
            const m = Math.floor(s / 60); const sec = s % 60;
            const pad = (n) => String(n).padStart(2, '0');
            return h > 0 ? `${h}:${pad(m)}:${pad(sec)}` : `${pad(m)}:${pad(sec)}`;
        }
        function renderPlaybackBar(elapsed) {
            const box = document.getElementById('playback_trackbar');
            if (!box) return;
            if (!playbackIsFile || elapsed == null) { box.style.display = 'none'; return; }
            box.style.display = '';
            const shown = playbackDuration != null ? Math.min(elapsed, playbackDuration) : elapsed;
            document.getElementById('playback_elapsed').textContent = fmtClock(shown);
            document.getElementById('playback_total').textContent = fmtClock(playbackDuration);
            const fill = document.getElementById('playback_fill');
            if (playbackDuration != null && playbackDuration > 0) {
                fill.style.width = Math.max(0, Math.min(1, elapsed / playbackDuration)) * 100 + '%';
            } else {
                // Unknown length: no meaningful percentage — show elapsed only.
                fill.style.width = '0%';
            }
        }

        // Unsaved changes detection
        // Which sections have unsaved edits. This panel holds two independent
        // save targets — the main settings and the glossary, different endpoints
        // — so a single boolean let the bar's Save clear a glossary edit it had
        // never sent anywhere.
        const dirtySections = new Set();

        function sectionOf(target) {
            return (target && target.closest && target.closest('#dictionary-settings-section'))
                ? 'dictionary' : 'settings';
        }

        function refreshUnsavedBar() {
            document.getElementById('unsaved-bar')
                .classList.toggle('is-visible', dirtySections.size > 0);
        }

        function markDirty(event) {
            dirtySections.add(sectionOf(event && event.target));
            refreshUnsavedBar();
        }

        function markClean() {
            dirtySections.clear();
            refreshUnsavedBar();
        }

        // Each saver clears only what it actually saved, so saving one section
        // can't dismiss the other's pending edit.
        function markSectionClean(section) {
            dirtySections.delete(section);
            refreshUnsavedBar();
        }

        // The bar promises to save whatever is unsaved, so it has to cover both
        // endpoints. Only the sections actually edited are sent.
        async function saveDirtySections() {
            const sections = [...dirtySections];
            if (!sections.length) return;
            if (sections.includes('settings')) await saveSettings(true);
            if (sections.includes('dictionary')) await saveDictionary(true);
            if (!dirtySections.size) showAlert('Settings saved!', 'success');
        }
        unsavedGuard.add({ dirty: () => dirtySections.size > 0, save: saveDirtySections });

        (function() {
            const panel = document.querySelector('.settings-panel');
            panel.addEventListener('input', markDirty);
            panel.addEventListener('change', markDirty);

            // Close calibration modal on Escape
            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') {
                    const modal = document.getElementById('calibrationModal');
                    if (modal && modal.style.display !== 'none') closeCalibrationModal();
                }
            });
        })();

        // Calibration functions
        let calibrationResults = null;

        let _calibrationOpener = null;
