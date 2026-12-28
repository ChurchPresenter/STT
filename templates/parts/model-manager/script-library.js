        let modelData = {
            live_model: {},
            file_transcription_model: {}
        };

        // Transcription status tracking
        let isTranscriptionRunning = false;

        async function checkTranscriptionStatus() {
            try {
                const response = await pollFetch('/api/transcription/status');
                const data = await response.json();
                isTranscriptionRunning = data.state?.running || false;
                updateDownloadButtons();
            } catch (error) {
                console.error('Error checking transcription status:', error);
            }
        }

        function updateDownloadButtons() {
            const warningBanner = document.getElementById('transcription-warning');
            if (!warningBanner) return;

            // Get all download buttons (class "download") but NOT remove/delete buttons
            const downloadButtons = document.querySelectorAll('.model-btn.download');

            // Also get specific buttons by onclick attribute
            const uploadBtn = document.querySelector('button[onclick="openUploadModal()"]');
            const hfDownloadBtn = document.querySelector('button[onclick="downloadCustomHuggingFaceModel()"]');
            const refreshWhisperBtn = document.getElementById('refresh_whisper_btn');
            const refreshFasterWhisperBtn = document.getElementById('refresh_faster_whisper_btn');
            const refreshNllbBtn = document.querySelector('button[onclick="refreshNLLBModels()"]');

            // Get NLLB download buttons (they use downloadTranslationModel onclick)
            const nllbDownloadBtns = document.querySelectorAll('button[onclick^="downloadTranslationModel"]');

            const allDownloadBtns = [uploadBtn, hfDownloadBtn, refreshWhisperBtn, refreshFasterWhisperBtn, refreshNllbBtn, ...downloadButtons, ...nllbDownloadBtns];

            if (isTranscriptionRunning) {
                warningBanner.style.display = 'block';
                allDownloadBtns.forEach(btn => {
                    if (btn && !btn.classList.contains('remove')) {
                        btn.disabled = true;
                        btn.dataset.disabledByTranscription = 'true';
                        btn.style.opacity = '0.5';
                        btn.style.cursor = 'not-allowed';
                    }
                });
            } else {
                warningBanner.style.display = 'none';
                allDownloadBtns.forEach(btn => {
                    if (btn && btn.dataset.disabledByTranscription === 'true') {
                        btn.disabled = false;
                        btn.dataset.disabledByTranscription = '';
                        btn.style.opacity = '1';
                        btn.style.cursor = 'pointer';
                    }
                });
            }
        }

        // Load available Whisper models. Optional liveValue/fileValue are selected after loading.
        async function loadAvailableWhisperModels(liveValue, fileValue) {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                if (data.success && data.whisper_models) {
                    const whisperModels = data.whisper_models;

                    // Filter to only show downloaded models
                    const downloadedModels = whisperModels.filter(m => m.downloaded);

                    // Update both Live and File Whisper dropdowns
                    const liveSelect = document.getElementById('config_live_whisper_model');
                    const fileSelect = document.getElementById('config_file_whisper_model');

                    // Clear existing options
                    liveSelect.innerHTML = '';
                    fileSelect.innerHTML = '';

                    if (downloadedModels.length > 0) {
                        // Populate with downloaded models
                        downloadedModels.forEach(model => {
                            const sizes = {
                                'tiny': '~75MB',
                                'tiny.en': '~75MB',
                                'base': '~142MB',
                                'base.en': '~142MB',
                                'small': '~466MB',
                                'small.en': '~466MB',
                                'medium': '~1.5GB',
                                'medium.en': '~1.5GB',
                                'large': '~3GB',
                                'large-v2': '~3GB',
                                'large-v3': '~3GB'
                            };

                            const descriptions = {
                                'tiny': 'fastest',
                                'tiny.en': 'fastest, English',
                                'base': 'balanced',
                                'base.en': 'balanced, English',
                                'small': 'good',
                                'small.en': 'good, English',
                                'medium': 'better',
                                'medium.en': 'better, English',
                                'large': 'best',
                                'large-v2': 'best v2',
                                'large-v3': 'best v3'
                            };

                            const sizeStr = sizes[model.name] || '';
                            const descStr = descriptions[model.name] || '';
                            const label = `${model.name.charAt(0).toUpperCase() + model.name.slice(1)} (${descStr}) • ${sizeStr}`;

                            const option1 = document.createElement('option');
                            option1.value = model.name;
                            option1.textContent = label;
                            liveSelect.appendChild(option1);

                            const option2 = document.createElement('option');
                            option2.value = model.name;
                            option2.textContent = label;
                            fileSelect.appendChild(option2);
                        });
                    } else {
                        // No downloaded models
                        const noModelOption = document.createElement('option');
                        noModelOption.value = '';
                        noModelOption.textContent = 'No Whisper models downloaded';
                        noModelOption.disabled = true;
                        liveSelect.appendChild(noModelOption.cloneNode(true));
                        fileSelect.appendChild(noModelOption);
                    }

                    // Restore selections after populating options. Via the
                    // remembered configuration, so a configured model that is
                    // not downloaded is shown as such instead of vanishing.
                    rememberSelection('config_live_whisper_model', liveValue);
                    rememberSelection('config_file_whisper_model', fileValue);
                    applyConfiguredSelection('config_live_whisper_model');
                    applyConfiguredSelection('config_file_whisper_model');
                }
            } catch (error) {
                console.error('Error loading Whisper models:', error);
            }
        }

        // Load Whisper models library
        async function loadWhisperModelsLibrary() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                if (data.success && data.whisper_models) {
                    const whisperList = document.getElementById('whisper_models_list');
                    whisperList.innerHTML = '';

                    // Model details now come from the API!
                    data.whisper_models.forEach(model => {
                        const isDownloaded = model.downloaded;
                        const modelNameCap = model.name.charAt(0).toUpperCase() + model.name.slice(1);

                        const statusBadge = isDownloaded
                            ? '<span style="background: var(--success-bg); color: var(--success); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;">✓ Downloaded</span>'
                            : '<span style="background: var(--bg-elevated); color: var(--text-secondary); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;">Available</span>';

                        whisperList.innerHTML += `
                            <div class="model-item">
                                <div class="model-info">
                                    <div class="model-name">${modelNameCap}${statusBadge}</div>
                                    <div class="model-details">${model.params} parameters • ${model.size} • ${model.desc} • ${model.lang}</div>
                                </div>
                                <div class="model-actions">
                                    <button class="model-btn download"
                                            data-model-name="${model.name}"
                                            onclick="downloadWhisperModel('${model.name}')"
                                            ${isDownloaded ? 'disabled' : ''}>
                                        ${isDownloaded ? 'Downloaded' : 'Download'}
                                    </button>
                                    <button class="model-btn remove"
                                            onclick="removeWhisperModel('${model.name}')"
                                            ${!isDownloaded ? 'disabled' : ''}>
                                        Remove
                                    </button>
                                </div>
                            </div>
                        `;
                    });

                    // Update button states based on transcription status
                    updateDownloadButtons();
                }
            } catch (error) {
                console.error('Error loading Whisper models library:', error);
            }
        }

        // Remove a Whisper model
        async function removeWhisperModel(modelName) {
            if (!confirm(`Are you sure you want to remove the Whisper "${modelName}" model?\n\nThis will delete the model files from ./models/whisper-${modelName}/ (and ~/.cache/whisper if present).`)) {
                return;
            }

            try {
                showLoading(true);

                const response = await fetch('/api/models/remove-whisper', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_name: modelName })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ ${data.message}`, 'success');

                    // Refresh the library and dropdowns
                    await loadWhisperModelsLibrary();
                    await loadAvailableWhisperModels();
                } else {
                    showAlert('❌ Remove failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Remove error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // Load Faster Whisper models library
        // Last listing, so Remove can tell the operator what it is about to
        // delete without a second round trip.
        let lastFasterWhisperModels = [];

        async function loadFasterWhisperModels() {
            try {
                const response = await fetch('/api/models/faster-whisper/list');
                const data = await response.json();

                if (data.success && data.models) {
                    lastFasterWhisperModels = data.models;
                    const listEl = document.getElementById('faster_whisper_models_list');
                    listEl.innerHTML = '';

                    data.models.forEach(model => {
                        const isDownloaded = model.downloaded;
                        // Three states. "incomplete" is a directory that exists
                        // but is missing (or has a truncated) required file. It
                        // used to report as simply not downloaded, which hid it
                        // from the dropdown and disabled Remove — on the one
                        // folder most in need of removing, since the loader
                        // picked it up regardless and hung on it.
                        const isIncomplete = model.state === 'incomplete';
                        const onDisk = model.state !== 'absent';
                        const modelNameCap = model.name.charAt(0).toUpperCase() + model.name.slice(1);

                        const statusBadge = isDownloaded
                            ? '<span style="background: var(--success-bg); color: var(--success); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;">✓ Downloaded</span>'
                            : isIncomplete
                            ? `<span style="background: var(--warning-bg); color: var(--warning); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;">Incomplete${model.missing_text ? ' — missing ' + escapeHtml(model.missing_text) : ''}</span>`
                            : '<span style="background: var(--bg-elevated); color: var(--text-secondary); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;">Available</span>';

                        listEl.innerHTML += `
                            <div class="model-item">
                                <div class="model-info">
                                    <div class="model-name">${modelNameCap}${statusBadge}</div>
                                    <div class="model-details">${model.params} parameters • ${model.size} • ${model.lang}</div>
                                    ${isIncomplete ? `<div class="model-details" style="color: var(--warning);">${model.on_disk_text} downloaded so far${model.missing_text ? ` — missing ${model.missing_text}` : ''}. Repair continues from here; Remove discards it.</div>` : ''}
                                    <div class="model-details" style="color: var(--text-secondary); font-size: 0.75em;">${model.repo}</div>
                                </div>
                                <div class="model-actions">
                                    <button class="model-btn download"
                                            onclick="downloadFasterWhisperModel('${model.name}')"
                                            ${isDownloaded ? 'disabled' : ''}>
                                        ${isDownloaded ? 'Downloaded' : isIncomplete ? 'Repair' : 'Download'}
                                    </button>
                                    <button class="model-btn remove"
                                            onclick="removeFasterWhisperModel('${model.name}')"
                                            ${!onDisk ? 'disabled' : ''}>
                                        Remove
                                    </button>
                                </div>
                            </div>
                        `;
                    });

                    // Update button states based on transcription status
                    updateDownloadButtons();
                }
            } catch (error) {
                console.error('Error loading Faster Whisper models:', error);
                document.getElementById('faster_whisper_models_list').innerHTML = `
                    <div class="model-item">
                        <div class="model-info">
                            <div class="model-name" style="color: var(--danger);">Error loading models</div>
                            <div class="model-details">${error.message}</div>
                        </div>
                    </div>
                `;
            }
        }

        // Download a Faster Whisper model
        async function downloadFasterWhisperModel(modelName) {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }

            try {
                // Start download progress tracking
                startDownloadProgress(`faster-whisper-${modelName}`);

                showAlert(`⚡ Downloading faster-whisper-${modelName}...`, 'success');

                const response = await fetch('/api/models/faster-whisper/download', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_name: modelName })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Downloaded faster-whisper-${modelName}`, 'success');
                } else {
                    showAlert('❌ Download failed: ' + data.error + ' — press Repair to continue from where it stopped.', 'error');
                }
            } catch (error) {
                showAlert('❌ Download error: ' + error.message + ' — press Repair to continue from where it stopped.', 'error');
            } finally {
                // Refresh on failure too, not only on success. A part-downloaded
                // model becomes Incomplete with a Repair button, and refreshing
                // only the success path meant the row still read "Download" —
                // so the one moment the operator needed to see Repair was the
                // one moment it was hidden, until they reloaded the page.
                await loadFasterWhisperModels();
                // Stop download progress tracking
                stopDownloadProgress(`faster-whisper-${modelName}`);
            }
        }

        // Remove a Faster Whisper model
        async function removeFasterWhisperModel(modelName) {
            const row = (lastFasterWhisperModels || []).find(m => m.name === modelName);
            const discards = row && row.on_disk_text
                ? `\n\nThis deletes ${row.on_disk_text} from ./models/faster-whisper-${modelName}/.`
                  + (row.state === 'incomplete'
                     ? ' That includes a part-finished download — Repair would continue it instead.'
                     : '')
                : `\n\nThis will delete the model files from ./models/faster-whisper-${modelName}/`;
            if (!confirm(`Are you sure you want to remove the faster-whisper-${modelName} model?${discards}`)) {
                return;
            }

            try {
                showLoading(true);

                const response = await fetch('/api/models/faster-whisper/remove', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_name: modelName })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Removed faster-whisper-${modelName}`, 'success');
                    await loadFasterWhisperModels();
                } else {
                    showAlert('❌ Remove failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Remove error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // Refresh Whisper models from the package
        async function refreshWhisperModels() {
            try {
                showLoading(true);
                showAlert('🔄 Checking for new Whisper models...', 'success');

                const response = await fetch('/api/models/refresh-whisper', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.success) {
                    // Build status message
                    let messages = [];

                    if (data.new_models && data.new_models.length > 0) {
                        messages.push(`🎉 Found ${data.new_models.length} new model(s): ${data.new_models.join(', ')}`);
                    }

                    if (data.removed_models && data.removed_models.length > 0) {
                        messages.push(`⚠️ Removed ${data.removed_models.length} deprecated model(s): ${data.removed_models.join(', ')}`);
                    }

                    if (messages.length > 0) {
                        showAlert(messages.join(' | '), messages[0].startsWith('⚠️') ? 'error' : 'success');
                    } else {
                        showAlert(`✅ ${data.message}. No changes detected.`, 'success');
                    }

                    // Reload the library and dropdowns
                    await loadWhisperModelsLibrary();
                    await loadAvailableWhisperModels();
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error checking for models: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // Refresh Faster Whisper models list from HuggingFace
        async function refreshFasterWhisperModels() {
            try {
                showLoading(true);
                showAlert('🔄 Checking for new Faster Whisper models...', 'success');

                const response = await fetch('/api/models/refresh-faster-whisper', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.success) {
                    // Build status message
                    let messages = [];

                    if (data.new_models && data.new_models.length > 0) {
                        messages.push(`🎉 Found ${data.new_models.length} new model(s): ${data.new_models.join(', ')}`);
                    }

                    if (data.removed_models && data.removed_models.length > 0) {
                        messages.push(`⚠️ Removed ${data.removed_models.length} deprecated model(s): ${data.removed_models.join(', ')}`);
                    }

                    if (messages.length > 0) {
                        showAlert(messages.join(' | '), messages[0].startsWith('⚠️') ? 'error' : 'success');
                    } else {
                        showAlert(`✅ ${data.message}. No changes detected.`, 'success');
                    }

                    // Reload the faster whisper models list
                    await loadFasterWhisperModels();
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error checking for models: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // Load disk space information
        async function loadDiskSpace() {
            try {
                const response = await pollFetch('/api/disk-space');
                const data = await response.json();

                if (data.success) {
                    const diskSpace = data.disk_space;

                    // Update the display
                    document.getElementById('disk-space-path').textContent = diskSpace.path;
                    document.getElementById('disk-space-total').textContent = diskSpace.total_formatted;
                    document.getElementById('disk-space-free').textContent = diskSpace.free_formatted;
                    document.getElementById('disk-space-used').textContent = diskSpace.used_formatted;
                    document.getElementById('disk-space-percent').textContent = diskSpace.percent_used + '%';

                    // Update the progress bar
                    const progressBar = document.getElementById('disk-space-bar');
                    progressBar.style.transform = 'scaleX(' + (diskSpace.percent_used / 100) + ')';

                    // Change color based on usage
                    if (diskSpace.percent_used >= 90) {
                        progressBar.style.background = 'var(--danger)';
                    } else if (diskSpace.percent_used >= 75) {
                        progressBar.style.background = 'var(--warning)';
                    } else {
                        progressBar.style.background = 'var(--success)';
                    }
                } else {
                    console.error('Error loading disk space:', data.error);
                    document.getElementById('disk-space-path').textContent = 'Error loading disk space';
                }
            } catch (error) {
                console.error('Error loading disk space:', error);
                document.getElementById('disk-space-path').textContent = 'Error loading disk space';
            }
        }

        // Load model manager data on page load
        document.addEventListener('DOMContentLoaded', async () => {
            await loadWhisperModelsLibrary(); // Load Whisper models for library display
            await loadFasterWhisperModels(); // Load Faster Whisper models for library display
            loadModelManager();
            updateConfigUI();
            loadTranslationConfig(); // Load translation model config
            loadDiskSpace(); // Load disk space information
            loadSileroVADStatus(); // Load Silero VAD status
            loadPANNsStatus(); // Load PANNs music/speech detector status
            loadTTSModels(); // Load TTS models
            refreshGgufRuntimeNotice(); // Whether llama-cpp-python can run a GGUF here

            // Check transcription status and poll periodically
            checkTranscriptionStatus();
            setInterval(checkTranscriptionStatus, 5000);

            // Check for active downloads and verify they're still in progress
            await verifyActiveDownloads();

            // Restore progress UI
            updateDownloadUI();

            // Wait for any immediate auto-dismissals to complete
            setTimeout(() => {
                startProgressPolling();
            }, 100);

            // Sync custom HF model ID with configuration panel
            const customHfInput = document.getElementById('custom_hf_model_id');
            const configContext = document.getElementById('config_context');
            const configModelType = document.getElementById('config_model_type');

            // Pre-fill custom input from current configuration context
            function updateCustomInputFromConfig() {
                const context = configContext.value;
                if (context === 'live') {
                    customHfInput.value = document.getElementById('config_live_hf_model').value || '';
                } else {
                    customHfInput.value = document.getElementById('config_file_hf_model').value || '';
                }
            }

            // Update when context changes — sync model type to match the new context first
            configContext.addEventListener('change', function() {
                syncModelTypeToContext();
                updateCustomInputFromConfig();
                updateConfigUI();
            });

            // Update when model type changes
            configModelType.addEventListener('change', function() {
                updateConfigUI();
                if (this.value === 'huggingface') {
                    updateCustomInputFromConfig();
                }
            });

            // Update custom input when config inputs change
            document.getElementById('config_live_hf_model').addEventListener('change', function() {
                if (configContext.value === 'live') {
                    customHfInput.value = this.value;
                }
            });

            document.getElementById('config_file_hf_model').addEventListener('change', function() {
                if (configContext.value === 'file') {
                    customHfInput.value = this.value;
                }
            });
        });
