
        function startCalibration() {
            _calibrationOpener = document.activeElement;
            const modal = document.getElementById('calibrationModal');
            modal.style.display = 'flex';
            document.getElementById('calibration_instructions').style.display = 'block';
            document.getElementById('calibration_progress').style.display = 'none';
            document.getElementById('calibration_results').style.display = 'none';
            document.getElementById('calibration_controls').style.display = 'block';
            // Move focus into the modal
            requestAnimationFrame(() => {
                const first = modal.querySelector('button:not([disabled]), input, [tabindex]:not([tabindex="-1"])');
                if (first) first.focus();
            });
        }

        async function runCalibration() {
            try {
                // Clear previous results to ensure fresh data is displayed
                calibrationResults = null;

                // Hide instructions, show progress
                document.getElementById('calibration_instructions').style.display = 'none';
                document.getElementById('calibration_controls').style.display = 'none';
                document.getElementById('calibration_progress').style.display = 'block';

                // Start calibration (15 seconds per step)
                const skipStep1 = document.getElementById('skip_step1_checkbox')?.checked || false;
                const startResponse = await fetch('/api/calibration/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ duration: 15, skip_step1: skipStep1 })
                });

                const startData = await startResponse.json();
                if (!startData.success) {
                    showAlert('Failed to start calibration: ' + startData.error, 'error');
                    return;
                }

                // Poll for progress (two-step calibration)
                const progressInterval = setInterval(async () => {
                    // The outer try/catch doesn't cover this async callback:
                    // an unhandled fetch error would leave the interval
                    // polling forever with the modal stuck
                    let statusData;
                    try {
                        const statusResponse = await fetch('/api/calibration/status');
                        statusData = await statusResponse.json();
                    } catch (pollError) {
                        clearInterval(progressInterval);
                        showAlert('Calibration aborted — lost contact with server: ' + pollError.message, 'error');
                        closeCalibrationModal();
                        return;
                    }

                    if (statusData.calibrating) {
                        const progress = Math.round(statusData.progress);
                        const step = statusData.step || 1;
                        const step1_complete = statusData.step1_complete || false;

                        // Debug logging (commented out for production)
                        // console.log(`[Calibration] step=${step}, step1_complete=${step1_complete}, progress=${progress}%, elapsed=${statusData.elapsed}s`);

                        // Update progress bar
                        document.getElementById('calibration_bar').style.transform = 'scaleX(' + (progress / 100) + ')';

                        // Check if Step 1 is complete but Step 2 hasn't started yet
                        if (step === 1 && step1_complete) {
                            // console.log('[Calibration] Showing "Start Step 2" button');
                            // Show "Start Step 2" button
                            document.getElementById('calibration_status').innerHTML =
                                `Step 1 Complete! <button onclick="startStep2()" class="btn-save" style="margin-left: 10px; padding: 8px 16px; cursor: pointer; width: auto; margin-top: 0;">Start Step 2</button>`;
                        } else {
                            // Normal progress display
                            let message = '';
                            if (step === 1) {
                                message = `Step 1 of 2: Stay quiet... ${progress}% (${Math.round(statusData.elapsed)}s / ${statusData.duration}s)`;
                            } else if (step === 2) {
                                message = `Step 2 of 2: Speak normally... ${progress}% (${Math.round(statusData.elapsed)}s / ${statusData.duration}s)`;
                            }

                            document.getElementById('calibration_status').textContent = message;
                        }
                    } else {
                        clearInterval(progressInterval);

                        // Get results
                        try {
                            const resultsResponse = await fetch('/api/calibration/results');
                            const resultsData = await resultsResponse.json();

                            if (resultsData.success) {
                                displayCalibrationResults(resultsData);
                            } else {
                                showAlert('Calibration failed: ' + resultsData.error, 'error');
                                closeCalibrationModal();
                            }
                        } catch (resultsError) {
                            showAlert('Failed to fetch calibration results: ' + resultsError.message, 'error');
                            closeCalibrationModal();
                        }
                    }
                }, 500);

            } catch (error) {
                showAlert('Error during calibration: ' + error.message, 'error');
                closeCalibrationModal();
            }
        }

        function displayCalibrationResults(data) {
            calibrationResults = data;

            document.getElementById('calibration_progress').style.display = 'none';
            document.getElementById('calibration_results').style.display = 'block';

            const current = data.current_settings;
            const suggested = data.suggested_settings;
            const analysis = data.analysis;

            let html = `
                <div style="background: var(--bg-elevated); padding: 15px; border-radius: 8px; margin-bottom: 15px; color: var(--text-primary);">
                    <h4 style="margin-top: 0; color: var(--text-primary); font-size: 0.88em; font-weight: 600;">Environment Analysis</h4>
                    <p><strong>Confidence:</strong> ${data.confidence.toUpperCase()}</p>
            `;

            if (analysis.noise_level) {
                html += `
                    <p><strong>Noise Level:</strong> ${analysis.noise_level.environment}
                       (avg: ${analysis.noise_level.average}, max: ${analysis.noise_level.maximum})</p>
                `;
            }

            if (analysis.pause_pattern) {
                html += `
                    <p><strong>Speech Pattern:</strong> ${analysis.pause_pattern.total_pauses} pauses detected
                       (median: ${analysis.pause_pattern.median_pause}s)</p>
                `;
            }

            html += `</div>`;

            // Settings comparison
            html += `
                <table style="width: 100%; border-collapse: collapse; color: var(--text-primary);">
                    <tr style="background: var(--bg-elevated);">
                        <th style="padding: 10px; text-align: left; color: var(--text-primary); font-size: 0.82em; font-weight: 600;">Setting</th>
                        <th style="padding: 10px; text-align: center; color: var(--text-primary); font-size: 0.82em; font-weight: 600;">Current</th>
                        <th style="padding: 10px; text-align: center; color: var(--text-primary); font-size: 0.82em; font-weight: 600;">Suggested</th>
                    </tr>
            `;

            // Energy Threshold
            if (suggested.energy_threshold !== undefined) {
                const change = suggested.energy_threshold !== current.energy_threshold ? 'changed' : 'unchanged';
                html += `
                    <tr>
                        <td style="padding: 10px;">Energy Threshold (${change})</td>
                        <td style="padding: 10px; text-align: center;">${current.energy_threshold}</td>
                        <td style="padding: 10px; text-align: center; font-weight: bold; color: var(--success);">
                            ${suggested.energy_threshold}
                        </td>
                    </tr>
                `;
            }

            // Phrase Timeout
            if (suggested.phrase_timeout !== undefined) {
                const change = suggested.phrase_timeout !== current.phrase_timeout ? 'changed' : 'unchanged';
                html += `
                    <tr>
                        <td style="padding: 10px;">Phrase Timeout (${change})</td>
                        <td style="padding: 10px; text-align: center;">${current.phrase_timeout}s</td>
                        <td style="padding: 10px; text-align: center; font-weight: bold; color: var(--success);">
                            ${suggested.phrase_timeout}s
                        </td>
                    </tr>
                `;
            }

            // VAD Settings
            if (suggested.vad_threshold !== undefined) {
                const change = suggested.vad_threshold !== current.vad_threshold ? 'changed' : 'unchanged';
                html += `
                    <tr>
                        <td style="padding: 10px;">VAD Threshold (${change})</td>
                        <td style="padding: 10px; text-align: center;">${current.vad_threshold}</td>
                        <td style="padding: 10px; text-align: center; font-weight: bold; color: var(--success);">
                            ${suggested.vad_threshold}
                        </td>
                    </tr>
                `;
            }

            html += `</table>`;

            document.getElementById('results_content').innerHTML = html;
        }

        async function applyCalibrationResults() {
            if (!calibrationResults) return;

            const suggested = calibrationResults.suggested_settings;

            // Update UI form fields
            if (suggested.energy_threshold !== undefined) {
                document.getElementById('energy_threshold').value = suggested.energy_threshold;
                updateThresholdDisplay(suggested.energy_threshold);
            }

            if (suggested.phrase_timeout !== undefined) {
                document.getElementById('phrase_timeout').value = suggested.phrase_timeout;
                document.getElementById('phraseValue').textContent = suggested.phrase_timeout;
            }

            if (suggested.vad_threshold !== undefined) {
                document.getElementById('vad_threshold').value = suggested.vad_threshold;
                document.getElementById('vadValue').textContent = suggested.vad_threshold;
            }

            if (suggested.vad_enabled !== undefined) {
                document.getElementById('vad_enabled').checked = suggested.vad_enabled;
            }

            closeCalibrationModal();
            showAlert('Calibration settings applied to form.\n\nClick "Save Settings" to persist changes.', 'success');
        }

        function closeCalibrationModal() {
            document.getElementById('calibrationModal').style.display = 'none';
            calibrationResults = null;
            // Return focus to the element that opened the modal
            if (_calibrationOpener && _calibrationOpener.focus) {
                _calibrationOpener.focus();
            }
            _calibrationOpener = null;
        }

        async function startStep2() {
            try {
                const response = await fetch('/api/calibration/continue', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();
                if (data.success) {
                    // The progress polling will automatically update to show Step 2
                    // console.log('Step 2 started');
                } else {
                    showAlert('Failed to start Step 2: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error starting Step 2: ' + error.message, 'error');
            }
        }

        // ========================================
        // Live Model Configuration Functions
        // ========================================
