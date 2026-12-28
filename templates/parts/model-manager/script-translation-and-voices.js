
        function switchModelTab(tabName) {
            // Update tab buttons. The clicked tab comes from the implicit event
            // when a user clicks; when called programmatically there is none, so
            // fall back to matching the tab whose handler names this pane.
            document.querySelectorAll('.model-tab').forEach(tab => {
                tab.classList.remove('active');
            });
            const clicked = (typeof event !== 'undefined' && event && event.target) ? event.target : null;
            if (clicked && clicked.classList.contains('model-tab')) {
                clicked.classList.add('active');
            } else {
                document.querySelectorAll('.model-tab').forEach(tab => {
                    const handler = tab.getAttribute('onclick') || '';
                    if (handler.includes("'" + tabName + "'")) tab.classList.add('active');
                });
            }

            // Show/hide model lists
            document.querySelectorAll('.model-list').forEach(list => {
                list.style.display = 'none';
            });
            document.getElementById(tabName + '_models').style.display = 'block';

            // Show/hide refresh buttons based on active tab
            const refreshWhisperBtn = document.getElementById('refresh_whisper_btn');
            const refreshFasterWhisperBtn = document.getElementById('refresh_faster_whisper_btn');
            if (refreshWhisperBtn) {
                refreshWhisperBtn.style.display = tabName === 'whisper' ? 'block' : 'none';
            }
            if (refreshFasterWhisperBtn) {
                refreshFasterWhisperBtn.style.display = tabName === 'faster_whisper' ? 'block' : 'none';
            }

            // Load translation models when switching to the translation tab
            if (tabName === 'translation') {
                loadNLLBModels();
                refreshGgufRuntimeNotice();
            }

            if (tabName === 'streaming') {
                loadEngines();
            }

            // Load Piper TTS models when switching to the TTS tab
            if (tabName === 'tts') {
                loadTTSModels();
            }

            // Load downloaded models when switching to my_downloaded tab
            if (tabName === 'my_downloaded') {
                loadDownloadedModels();
            }

            // Load faster whisper models when switching to that tab
            if (tabName === 'faster_whisper') {
                loadFasterWhisperModels();
            }

            // Refresh custom model dropdowns when switching tabs
            populateCustomModelDropdowns();
        }

        // Load NLLB translation models list
        async function loadNLLBModels(refresh = false) {
            const listEl = document.getElementById('nllb_models_list');

            try {
                const url = refresh ? '/api/models/nllb-list?refresh=true' : '/api/models/nllb-list';
                // NLLB (live HF list) + MADLAD (static catalog) share this list and
                // the model-agnostic download/remove buttons.
                const [nllbData, madladData] = await Promise.all([
                    fetch(url).then(r => r.json()).catch(() => ({})),
                    fetch('/api/models/madlad-list').then(r => r.json()).catch(() => ({})),
                ]);
                const models = [...(nllbData.models || []), ...(madladData.models || [])];
                const data = { success: (nllbData.success || madladData.success), models };

                if (data.success && data.models && data.models.length > 0) {
                    let html = '';
                    data.models.forEach(model => {
                        const isDownloaded = model.downloaded;
                        const statusText = isDownloaded ? '✅ Downloaded' : 'Not downloaded';
                        // A model whose files no longer match its manifest. The
                        // loader already refuses it and tells the operator to
                        // download it again — but the buttons keyed off presence
                        // alone, so it offered Remove and no way to comply.
                        const isIncomplete = model.state === 'incomplete';
                        const statusColor = isIncomplete ? 'var(--warning)'
                            : isDownloaded ? 'var(--success)' : '#999';
                        const btnText = isIncomplete ? 'Repair'
                            : isDownloaded ? 'Remove' : 'Download';
                        const btnBg = isIncomplete ? 'var(--warning)'
                            : isDownloaded ? 'var(--danger)' : 'var(--success)';
                        // Repair is a download: it resumes what is there rather
                        // than starting over.
                        const btnAction = (isDownloaded && !isIncomplete)
                            ? `removeTranslationModel('${model.model_id}')`
                            : `downloadTranslationModel('${model.model_id}')`;

                        // Check if this is the recommended model
                        const isRecommended = model.model_id === 'facebook/nllb-200-distilled-600M';
                        const recommendedBadge = isRecommended ? '<span style="background: var(--success-bg); color: var(--success); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.7em; margin-left: 8px;">Recommended</span>' : '';

                        html += `
                            <div class="model-item model-item--success">
                                <div class="model-info">
                                    <div class="model-name" style="color: var(--success);">
                                        🌐 ${model.name}${recommendedBadge}
                                    </div>
                                    <div class="model-details">${model.description}</div>
                                    ${isIncomplete ? `<div class="model-details" style="color: var(--warning);">Incomplete — ${model.missing_text} missing or truncated${model.on_disk_text ? `, ${model.on_disk_text} on disk` : ''}. Repair continues the download; Remove discards it.</div>` : ''}
                                    <div class="model-details" style="margin-top: 4px;">
                                        <span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em;">${model.size}</span>
                                        <span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em; margin-left: 5px;">GPU Recommended</span>
                                        ${model.downloads > 0 ? `<span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em; margin-left: 5px;">📥 ${formatNumber(model.downloads)}</span>` : ''}
                                    </div>
                                </div>
                                <div class="model-actions">
                                    <span id="nllb_status_${model.name}" style="margin-right: 10px; font-size: 0.85em; color: ${statusColor};">${statusText}</span>
                                    <button class="model-btn" id="nllb_btn_${model.name}" onclick="${btnAction}" style="background: ${btnBg};">${btnText}</button>
                                    ${isIncomplete ? `<button class="model-btn remove" onclick="removeTranslationModel('${model.model_id}')">Remove</button>` : ''}
                                </div>
                            </div>
                        `;
                    });
                    listEl.innerHTML = html;

                    // Update button states based on transcription status
                    updateDownloadButtons();
                } else {
                    listEl.innerHTML = `
                        <div class="model-item model-item--success">
                            <div class="model-info">
                                <div class="model-name" style="color: var(--text-secondary);">No translation models found</div>
                                <div class="model-details">Click "Check for Updates" to refresh the list</div>
                            </div>
                        </div>
                    `;
                }
            } catch (error) {
                console.error('Error loading NLLB models:', error);
                listEl.innerHTML = `
                    <div class="model-item model-item--danger">
                        <div class="model-info">
                            <div class="model-name" style="color: var(--danger);">Error loading models</div>
                            <div class="model-details">${error.message}</div>
                        </div>
                    </div>
                `;
            }
        }

        // Format large numbers
        function formatNumber(num) {
            if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M';
            if (num >= 1000) return (num / 1000).toFixed(1) + 'K';
            return num.toString();
        }

        // Refresh NLLB models list from HuggingFace
        async function refreshNLLBModels() {
            const listEl = document.getElementById('nllb_models_list');
            listEl.innerHTML = `
                <div class="model-item model-item--warning">
                    <div class="model-info">
                        <div class="model-name" style="color: var(--warning);">🔄 Checking for new models...</div>
                    </div>
                </div>
            `;
            await loadNLLBModels(true);
            showAlert('✅ Translation models list updated!', 'success');
        }

        // Download a translation model
        async function downloadTranslationModel(modelId) {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }

            const modelName = modelId.split('/').pop();
            const statusEl = document.getElementById(`nllb_status_${modelName}`);
            const btnEl = document.getElementById(`nllb_btn_${modelName}`);

            try {
                statusEl.innerHTML = '<span style="color: var(--warning);">⏳ Starting...</span>';
                btnEl.textContent = 'Downloading...';
                btnEl.disabled = true;
                btnEl.style.background = 'var(--warning)';

                // Start download progress tracking
                startDownloadProgress(modelId);

                const response = await fetch('/api/models/translation/download', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_id: modelId })
                });

                const data = await response.json();

                if (data.success) {
                    // Poll for completion
                    pollTranslationDownload(modelId);
                } else {
                    showAlert('❌ Download failed: ' + data.error, 'error');
                    statusEl.innerHTML = '<span style="color: var(--danger);">Failed</span>';
                    btnEl.textContent = 'Retry';
                    btnEl.disabled = false;
                    btnEl.style.background = 'var(--success)';
                    stopDownloadProgress(modelId);
                }
            } catch (error) {
                showAlert('❌ Download error: ' + error.message, 'error');
                statusEl.innerHTML = '<span style="color: var(--danger);">Error</span>';
                btnEl.textContent = 'Retry';
                btnEl.disabled = false;
                btnEl.style.background = 'var(--success)';
                stopDownloadProgress(modelId);
            }
        }

        // Poll for translation model download progress
        async function pollTranslationDownload(modelId) {
            const modelName = modelId.split('/').pop();
            const statusEl = document.getElementById(`nllb_status_${modelName}`);
            const btnEl = document.getElementById(`nllb_btn_${modelName}`);

            let pollFailures = 0;
            const poll = async () => {
                try {
                    const response = await fetch('/api/models/nllb-download-progress');
                    const data = await response.json();
                    pollFailures = 0;

                    if (data.status === 'complete' || data.status === 'completed') {
                        stopDownloadProgress(modelId);
                        showAlert(`✅ ${modelName} downloaded successfully!`, 'success');
                        statusEl.innerHTML = '<span style="color: var(--success);">✅ Downloaded</span>';
                        btnEl.textContent = 'Remove';
                        btnEl.disabled = false;
                        btnEl.style.background = 'var(--danger)';
                        btnEl.onclick = () => removeTranslationModel(modelId);
                    } else if (data.status === 'error') {
                        stopDownloadProgress(modelId);
                        showAlert('❌ Download failed: ' + data.message, 'error');
                        statusEl.innerHTML = '<span style="color: var(--danger);">Failed</span>';
                        btnEl.textContent = 'Retry';
                        btnEl.disabled = false;
                        btnEl.style.background = 'var(--success)';
                    } else {
                        statusEl.innerHTML = `<span style="color: var(--warning);">⏳ ${data.message || 'Downloading...'}</span>`;

                        // Update localStorage so main download progress box shows actual progress
                        const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
                        if (downloads[modelId]) {
                            downloads[modelId].progress = {
                                percentage: data.progress,
                                message: data.message
                            };
                            downloads[modelId].status = 'downloading';
                            localStorage.setItem('activeDownloads', JSON.stringify(downloads));
                            updateDownloadUI();
                        }

                        setTimeout(poll, 2000);
                    }
                } catch (error) {
                    pollFailures++;
                    if (pollFailures >= 10) {
                        stopDownloadProgress(modelId);
                        statusEl.innerHTML = '<span style="color: var(--danger);">Status unknown — server unreachable</span>';
                        btnEl.textContent = 'Retry';
                        btnEl.disabled = false;
                        return;
                    }
                    setTimeout(poll, 3000);
                }
            };

            poll();
        }

        // Remove a translation model
        async function removeTranslationModel(modelId) {
            const modelName = modelId.split('/').pop();

            if (!confirm(`Are you sure you want to remove ${modelName}?`)) {
                return;
            }

            try {
                const response = await fetch('/api/models/translation/remove', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_id: modelId })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ ${modelName} removed successfully!`, 'success');
                    loadNLLBModels();
                } else {
                    showAlert('❌ Remove failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Remove error: ' + error.message, 'error');
            }
        }

        // ============== TTS Models (Piper - Local) ==============

        let _ttsDownloadPoll = null;

        async function loadTTSModels(refresh = false) {
            const listEl = document.getElementById('tts_models_list');
            try {
                const url = '/api/models/tts-list' + (refresh ? '?refresh=1' : '');
                const resp = await fetch(url);
                const data = await resp.json();
                if (!data.success) {
                    listEl.innerHTML = `<div class="model-item model-item--danger"><div class="model-info"><div class="model-name" style="color: var(--danger);">${data.error || 'Error loading Piper models'}</div></div></div>`;
                    return;
                }
                listEl.innerHTML = '';
                for (const model of data.models) {
                    const isDownloaded = model.downloaded;
                    const badge = isDownloaded
                        ? '<span style="background: var(--success-bg); color: var(--success); padding: 2px 8px; border-radius: 10px; font-size: 0.75em; margin-left: 8px;">Downloaded</span>'
                        : '<span style="background: var(--border); color: var(--text-secondary); padding: 2px 8px; border-radius: 10px; font-size: 0.75em; margin-left: 8px;">Available</span>';
                    const langBadge = `<span style="background: var(--bg-elevated); color: var(--info); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.7em;">${model.language}</span>`;
                    const btnId = 'tts_btn_' + model.id.replace(/[^a-zA-Z0-9]/g, '_');
                    const btn = isDownloaded
                        ? `<button id="${btnId}" class="model-btn remove" onclick="removeTTSModel('${model.id}')">Remove</button>`
                        : `<button id="${btnId}" class="model-btn download" onclick="downloadTTSModel('${model.id}')">Download</button>`;
                    listEl.innerHTML += `
                        <div class="model-item ${isDownloaded ? 'model-item--success' : 'model-item--accent'}">
                            <div class="model-info">
                                <div class="model-name">🔊 ${model.name} ${badge}</div>
                                <div class="model-details">${model.quality} quality ${langBadge} <span style="color: var(--text-secondary); font-size: 0.8em; margin-left: 4px;">~${model.size}</span></div>
                            </div>
                            <div class="model-actions">${btn}</div>
                        </div>`;
                }
            } catch (e) {
                listEl.innerHTML = `<div class="model-item model-item--danger"><div class="model-info"><div class="model-name" style="color: var(--danger);">Error loading Piper models</div><div class="model-details">${e.message}</div></div></div>`;
            }
        }

        async function downloadTTSModel(modelId) {
            const btnId = 'tts_btn_' + modelId.replace(/[^a-zA-Z0-9]/g, '_');
            const btn = document.getElementById(btnId);
            if (btn) { btn.disabled = true; btn.textContent = 'Downloading...'; btn.style.opacity = '0.6'; }
            try {
                const resp = await fetch('/api/models/tts/download', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({model_name: modelId})
                });
                const data = await resp.json();
                if (data.success) {
                    // Show in the unified progress box (live percentage + cancel)
                    startDownloadProgress('tts-' + modelId);

                    if (_ttsDownloadPoll) clearInterval(_ttsDownloadPoll);
                    let ttsPollFailures = 0;
                    _ttsDownloadPoll = setInterval(async () => {
                        try {
                            const st = await fetch('/api/models/tts/download-progress');
                            const sd = await st.json();
                            ttsPollFailures = 0;
                            if (sd.status === 'completed') {
                                clearInterval(_ttsDownloadPoll);
                                _ttsDownloadPoll = null;
                                loadTTSModels();
                            } else if (sd.status === 'failed') {
                                clearInterval(_ttsDownloadPoll);
                                _ttsDownloadPoll = null;
                                if (btn) { btn.disabled = false; btn.textContent = 'Download'; btn.style.opacity = ''; }
                                alert('Download failed: ' + (sd.error || 'Unknown error'));
                                loadTTSModels();
                            }
                        } catch (_) {
                            // Server unreachable for ~30s: stop polling and reset the button
                            if (++ttsPollFailures >= 10) {
                                clearInterval(_ttsDownloadPoll);
                                _ttsDownloadPoll = null;
                                if (btn) { btn.disabled = false; btn.textContent = 'Download'; btn.style.opacity = ''; }
                            }
                        }
                    }, 3000);
                } else {
                    if (btn) { btn.disabled = false; btn.textContent = 'Download'; btn.style.opacity = ''; }
                    alert('Error: ' + (data.error || 'Failed to start download'));
                }
            } catch (e) {
                if (btn) { btn.disabled = false; btn.textContent = 'Download'; btn.style.opacity = ''; }
                alert('Error: ' + e.message);
            }
        }

        async function removeTTSModel(modelId) {
            if (!confirm('Remove Piper model: ' + modelId + '?')) return;
            try {
                const resp = await fetch('/api/models/tts/remove', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({model_name: modelId})
                });
                const data = await resp.json();
                if (data.success) {
                    loadTTSModels();
                } else {
                    alert('Error removing: ' + (data.error || 'Unknown error'));
                }
            } catch (e) {
                alert('Error: ' + e.message);
            }
        }

        // ============== Silero VAD Status (pip package) ==============

        // Load Silero VAD status - now managed via pip package, no download needed
        async function loadSileroVADStatus() {
            const statusEl = document.getElementById('silero_vad_status');

            try {
                const response = await fetch('/api/models/silero-vad-status');
                const data = await response.json();

                if (data.success) {
                    const isAvailable = data.downloaded;
                    const statusText = isAvailable ? '✅ Available' : '❌ Not installed';
                    const statusColor = isAvailable ? 'var(--success)' : 'var(--danger)';
                    const sourceText = data.source || 'pip package';

                    statusEl.innerHTML = `
                        <div class="model-item ${isAvailable ? 'model-item--success' : 'model-item--danger'}">
                            <div class="model-info">
                                <div class="model-name" style="color: ${isAvailable ? 'var(--success)' : 'var(--danger)'};">
                                    🔊 Silero VAD
                                    <span style="background: var(--success-bg); color: var(--success); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.7em; margin-left: 8px;">Voice Activity Detection</span>
                                </div>
                                <div class="model-details">Detects speech segments in audio for improved transcription accuracy</div>
                                <div class="model-details" style="margin-top: 4px;">
                                    <span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em;">${sourceText}</span>
                                    ${!isAvailable ? '<span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em; margin-left: 5px;">pip install silero-vad</span>' : ''}
                                </div>
                            </div>
                            <div class="model-actions">
                                <span style="font-size: 0.85em; color: ${statusColor};">${statusText}</span>
                            </div>
                        </div>
                    `;
                } else {
                    statusEl.innerHTML = `
                        <div class="model-item model-item--danger">
                            <div class="model-info">
                                <div class="model-name" style="color: var(--danger);">Error checking VAD status</div>
                                <div class="model-details">${data.error || 'Unknown error'}</div>
                            </div>
                        </div>
                    `;
                }
            } catch (error) {
                console.error('Error loading Silero VAD status:', error);
                statusEl.innerHTML = `
                    <div class="model-item model-item--danger">
                        <div class="model-info">
                            <div class="model-name" style="color: var(--danger);">Error checking VAD status</div>
                            <div class="model-details">${error.message}</div>
                        </div>
                    </div>
                `;
            }
        }

        // Load PANNs (music/speech detector) status + download control
        async function loadPANNsStatus() {
            const statusEl = document.getElementById('panns_status');
            try {
                const response = await fetch('/api/models/panns-status');
                const data = await response.json();
                if (!data.success) throw new Error(data.error || 'Unknown error');

                const ready = data.downloaded;
                const installed = data.package_installed;
                const statusText = ready ? '✅ Ready' : (installed ? '⬇️ Not downloaded' : '❌ Not installed');
                const statusColor = ready ? 'var(--success)' : 'var(--danger)';
                let action;
                if (ready) {
                    action = `<span style="font-size: 0.85em; color: ${statusColor};">${statusText}</span>`;
                } else if (installed) {
                    action = `<button class="model-btn download" onclick="downloadPANNsModel(this)">⬇️ Download (~312 MB)</button>`;
                } else {
                    action = `<span style="background: var(--bg-elevated); padding: 2px 8px; border-radius: var(--radius-sm); font-size: 0.8em;">pip install panns-inference</span>`;
                }

                statusEl.innerHTML = `
                    <div class="model-item ${ready ? 'model-item--success' : 'model-item--danger'}">
                        <div class="model-info">
                            <div class="model-name" style="color: ${ready ? 'var(--success)' : 'var(--danger)'};">
                                🎵 PANNs CNN14
                                <span style="background: var(--success-bg); color: var(--success); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.7em; margin-left: 8px;">Music / Speech Detection</span>
                            </div>
                            <div class="model-details">Labels each segment as Speaking / Music / Quiet for reliable music handling</div>
                            <div id="panns_dl_progress" class="model-details" style="margin-top: 4px; display: none;"></div>
                        </div>
                        <div class="model-actions">${action}</div>
                    </div>
                `;
            } catch (error) {
                console.error('Error loading PANNs status:', error);
                statusEl.innerHTML = `
                    <div class="model-item model-item--danger">
                        <div class="model-info">
                            <div class="model-name" style="color: var(--danger);">Error checking PANNs status</div>
                            <div class="model-details">${error.message}</div>
                        </div>
                    </div>
                `;
            }
        }

        async function downloadPANNsModel(btn) {
            try {
                btn.disabled = true;
                btn.textContent = 'Starting…';
                const resp = await fetch('/api/models/panns/download', { method: 'POST' });
                const data = await resp.json();
                if (!data.success) {
                    alert('Download failed: ' + (data.error || 'Unknown error'));
                    loadPANNsStatus();
                    return;
                }
                // Poll the shared download tracker until the checkpoint is ready
                const progEl = document.getElementById('panns_dl_progress');
                if (progEl) progEl.style.display = 'block';
                const poll = setInterval(async () => {
                    try {
                        const s = await fetch('/api/models/panns-status').then(r => r.json());
                        if (s.downloaded) {
                            clearInterval(poll);
                            loadPANNsStatus();
                            return;
                        }
                        const dl = await fetch('/api/models/download-status').then(r => r.json()).catch(() => null);
                        const entry = dl && (dl.active_downloads || []).find(d => d.model === 'panns_cnn14');
                        if (progEl && entry) {
                            const pct = entry.percentage != null ? entry.percentage + '%' : Math.round((entry.downloaded || 0) / 1e6) + ' MB';
                            progEl.textContent = `Downloading… ${pct}`;
                            if (entry.status === 'failed') { clearInterval(poll); progEl.textContent = 'Download failed: ' + (entry.error || ''); loadPANNsStatus(); }
                        }
                    } catch (e) { /* keep polling */ }
                }, 1500);
            } catch (error) {
                alert('Download error: ' + error.message);
                loadPANNsStatus();
            }
        }

        async function loadDownloadedModels() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                if (data.success) {
                    const downloadedModelsList = document.getElementById('downloaded_models_list');
                    let html = '';

                    if (data.downloaded_models && data.downloaded_models.length > 0) {
                        html += '<div style="margin: 10px 0; padding: 10px; background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-sm);">';
                        data.downloaded_models.forEach(model => {
                            let displayType, typeIcon, statusClass;
                            const dir = model.directory || model.name;
                            if (dir.startsWith('whisper-')) {
                                displayType = 'Whisper'; typeIcon = '🤖'; statusClass = 'model-item--accent';
                            } else if (dir.startsWith('faster-whisper')) {
                                displayType = 'Faster Whisper'; typeIcon = '⚡'; statusClass = 'model-item--warning';
                            } else if (dir.startsWith('facebook--nllb-')) {
                                displayType = 'NLLB Translation'; typeIcon = '🌐'; statusClass = 'model-item--success';
                            } else if (model.type === 'piper') {
                                displayType = 'Piper TTS'; typeIcon = '🔊'; statusClass = 'model-item--accent';
                            } else if (model.type === 'supertonic') {
                                displayType = 'Supertonic TTS'; typeIcon = '🔊'; statusClass = 'model-item--accent';
                            } else if (model.type === 'huggingface') {
                                displayType = 'HuggingFace'; typeIcon = '🤗'; statusClass = 'model-item--accent';
                            } else {
                                displayType = 'Local'; typeIcon = '💾'; statusClass = 'model-item--accent';
                            }
                            // A directory with no weight file used to be omitted
                            // from this list entirely, so the one folder that was
                            // wasting disk and breaking the loader was also the
                            // one that could not be removed from here.
                            const incompleteBadge = model.state === 'incomplete'
                                ? '<span style="background: var(--warning-bg); color: var(--warning); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.75em; margin-left: 6px;">Incomplete</span>'
                                : '';
                            html += `
                                <div class="model-item ${statusClass}">
                                    <div class="model-info">
                                        <div class="model-name">${typeIcon} ${model.name}</div>
                                        <div class="model-details"><span style="background: var(--bg-elevated); padding: 1px 6px; border-radius: var(--radius-sm); font-size: 0.75em;">${displayType}</span>${incompleteBadge}</div>
                                    </div>
                                    <div class="model-actions">
                                        <button class="model-btn remove" onclick="removeModel('${model.type === 'piper' || model.type === 'supertonic' ? dir : model.name}', '${model.type}')">Remove</button>
                                    </div>
                                </div>
                            `;
                        });
                        html += '</div>';
                    } else {
                        html = `
                            <div class="model-item">
                                <div class="model-info">
                                    <div class="model-name">No models found</div>
                                    <div class="model-details">Downloaded models will appear here</div>
                                </div>
                            </div>
                        `;
                    }

                    downloadedModelsList.innerHTML = html;
                }
            } catch (error) {
                console.error('Error loading downloaded models:', error);
            }
        }
