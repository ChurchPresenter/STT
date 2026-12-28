
        // File Mover Functions
        async function loadFileMoverConfig() {
            try {
                const response = await pollFetch('/api/file-mover/status');
                const data = await response.json();

                if (data.success) {
                    const config = data.config || {};

                    // Populate form fields
                    document.getElementById('destPath').value = config.destination_path || '';
                    document.getElementById('smbUsername').value = config.smb_username || '';
                    document.getElementById('smbPassword').value = config.smb_password || '';
                    document.getElementById('smbDomain').value = config.smb_domain || '';

                    // Source patterns - join array to string
                    const patterns = config.source_patterns || [];
                    document.getElementById('sourcePatterns').value = patterns.join('\n');

                    document.getElementById('moveOnTranscriptionStop').checked = config.move_on_transcription_stop !== false;
                    document.getElementById('deleteSource').checked = config.delete_source !== false;
                    document.getElementById('preserveStructure').checked = config.preserve_structure !== false;

                    // Update status display
                    updateFileMoverStatus();

                    // Update live runtime/activity display
                    renderFileMoverRuntime(data.runtime);
                }
            } catch (error) {
                console.error('Failed to load file mover config:', error);
            }
        }

        function formatRuntimeTime(iso) {
            if (!iso) return '';
            try {
                const d = new Date(iso);
                return d.toLocaleString();
            } catch (e) {
                return iso;
            }
        }

        function renderFileMoverRuntime(runtime) {
            const activitySpan = document.getElementById('fileMoverActivity');
            const textSpan = document.getElementById('fileMoverRuntimeText');
            if (!runtime) {
                if (activitySpan) activitySpan.innerHTML = '';
                return;
            }

            const triggerLabel = runtime.trigger === 'auto' ? 'auto (on stop)'
                : runtime.trigger === 'manual' ? 'manual' : '';

            if (runtime.state === 'running') {
                // Live indicator visible even when the panel is collapsed
                if (activitySpan) {
                    activitySpan.innerHTML = '<span class="fm-running-dot"></span> Running…';
                    activitySpan.style.color = 'var(--accent)';
                }
                if (textSpan) {
                    textSpan.textContent = `Running now (${triggerLabel})` +
                        (runtime.started_at ? ` — started ${formatRuntimeTime(runtime.started_at)}` : '');
                }
                return;
            }

            // Not running — clear the header badge
            if (activitySpan) activitySpan.innerHTML = '';

            if (!textSpan) return;
            if (runtime.state === 'idle' || !runtime.finished_at) {
                textSpan.textContent = 'No runs recorded yet';
                return;
            }

            const when = formatRuntimeTime(runtime.finished_at);
            const moved = runtime.moved || 0;
            const failed = runtime.failed || 0;
            if (runtime.state === 'success') {
                textSpan.innerHTML = `<span style="color: var(--success);">✓</span> ${when} — ${triggerLabel}: moved ${moved}` +
                    (failed > 0 ? `, <span style="color: var(--warning);">${failed} failed</span>` : '');
            } else {
                textSpan.innerHTML = `<span style="color: var(--danger);">✗</span> ${when} — ${triggerLabel}: ` +
                    (runtime.message || 'failed');
            }
        }

        // Poll runtime status so the UI reflects automatic moves triggered
        // in the background (e.g. when live transcription is stopped).
        async function pollFileMoverRuntime() {
            try {
                const response = await pollFetch('/api/file-mover/status');
                const data = await response.json();
                if (data.success) {
                    renderFileMoverRuntime(data.runtime);
                }
            } catch (error) {
                // Silent — polling failures shouldn't spam the console
            }
        }

        function updateFileMoverStatus() {
            const enabled = document.getElementById('moveOnTranscriptionStop').checked;
            const statusSpan = document.getElementById('fileMoverStatus');

            if (enabled) {
                statusSpan.textContent = '(Auto-move on stop)';
                statusSpan.style.color = 'var(--success)';
            } else {
                statusSpan.textContent = '(Manual only)';
                statusSpan.style.color = 'var(--text-secondary)';
            }
        }

        const shareGuard = unsavedGuard.track(
            ['destPath', 'sourcePatterns', 'smbUsername', 'smbPassword', 'smbDomain',
             'moveOnTranscriptionStop', 'deleteSource', 'preserveStructure'],
            () => saveFileMoverConfig());

        async function saveFileMoverConfig() {
            try {
                // Get patterns from textarea and split by lines
                const patternsText = document.getElementById('sourcePatterns').value;
                const patterns = patternsText.split('\n')
                    .map(p => p.trim())
                    .filter(p => p.length > 0);

                const configData = {
                    move_on_transcription_stop: document.getElementById('moveOnTranscriptionStop').checked,
                    destination_path: document.getElementById('destPath').value.trim(),
                    smb_username: document.getElementById('smbUsername').value.trim(),
                    smb_password: document.getElementById('smbPassword').value,
                    smb_domain: document.getElementById('smbDomain').value.trim(),
                    source_patterns: patterns,
                    delete_source: document.getElementById('deleteSource').checked,
                    preserve_structure: document.getElementById('preserveStructure').checked
                };

                const response = await fetch('/api/file-mover/configure', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(configData)
                });

                const data = await response.json();

                if (data.success) {
                    showFileMoverMessage('Configuration saved successfully', 'success');
                    shareGuard.clean();
                    loadFileMoverConfig(); // Reload to update pending moves display
                } else {
                    showFileMoverMessage(data.error || 'Failed to save configuration', 'error');
                }
            } catch (error) {
                showFileMoverMessage('Error: ' + error.message, 'error');
            }
        }

        async function testConnection() {
            const destPath = document.getElementById('destPath').value.trim();
            if (!destPath) {
                showFileMoverMessage('Please enter a destination path', 'error');
                return;
            }

            try {
                showFileMoverMessage('Testing connection...', 'info');

                const response = await fetch('/api/file-mover/test', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        destination_path: destPath,
                        smb_username: document.getElementById('smbUsername').value.trim(),
                        smb_password: document.getElementById('smbPassword').value,
                        smb_domain: document.getElementById('smbDomain').value.trim()
                    })
                });

                const data = await response.json();

                if (data.success) {
                    showFileMoverMessage('✓ Connection successful! Destination is accessible and writable.', 'success');
                } else {
                    showFileMoverMessage('✗ Connection failed: ' + (data.error || 'Unable to access destination'), 'error');
                }
            } catch (error) {
                showFileMoverMessage('Error testing connection: ' + error.message, 'error');
            }
        }

        async function triggerFileMover() {
            try {
                showFileMoverMessage('Running file mover...', 'info');

                const response = await fetch('/api/file-mover/trigger', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.success) {
                    const action = data.delete_source ? 'Moved' : 'Copied';
                    const msg = `✓ File mover completed! ${action}: ${data.moved}, Failed: ${data.failed}`;
                    showFileMoverMessage(msg, data.failed > 0 ? 'warning' : 'success');
                    loadFileMoverConfig(); // Reload to update pending moves
                } else {
                    showFileMoverMessage('✗ Failed to run file mover: ' + (data.error || 'Unknown error'), 'error');
                }
            } catch (error) {
                showFileMoverMessage('Error: ' + error.message, 'error');
            }
        }

        function showFileMoverMessage(message, type = 'info') {
            const messageDiv = document.getElementById('fileMoverMessage');
            messageDiv.style.display = 'block';
            messageDiv.className = `alert ${type}`;
            messageDiv.textContent = message;

            // Auto-hide after 5 seconds for success messages
            if (type === 'success') {
                setTimeout(() => {
                    messageDiv.style.display = 'none';
                }, 5000);
            }
        }

        // Load file mover config on page load
        document.addEventListener('DOMContentLoaded', () => {
            loadFileMoverConfig();
            // Poll every 5s so background/auto moves show up live in the UI
            setInterval(pollFileMoverRuntime, 5000);
        });
