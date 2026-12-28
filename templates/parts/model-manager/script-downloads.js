
        async function downloadWhisperModel(modelName) {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }

            try {
                // Start download progress tracking
                startDownloadProgress(`whisper-${modelName}`);

                showAlert(`📥 Downloading Whisper ${modelName} model...`, 'success');

                // Trigger the download by calling a dedicated endpoint
                const response = await fetch('/api/models/download', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_type: 'whisper',
                        model_name: modelName
                    })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Whisper ${modelName} downloaded successfully!`, 'success');

                    // Refresh the Whisper models library and dropdown
                    await loadWhisperModelsLibrary();
                    await loadAvailableWhisperModels();
                } else {
                    showAlert('❌ Download failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Download error: ' + error.message, 'error');
            } finally {
                // Stop download progress tracking
                stopDownloadProgress(`whisper-${modelName}`);
            }
        }

        // ---- GGUF models for LLM translation --------------------------------

        function formatGgufSize(bytes) {
            if (!bytes) return '';
            const gb = bytes / (1024 * 1024 * 1024);
            return gb >= 1 ? gb.toFixed(1) + ' GB' : (bytes / (1024 * 1024)).toFixed(0) + ' MB';
        }

        async function loadGgufRepoFiles() {
            const repo = document.getElementById('gguf_repo_input').value.trim();
            const listEl = document.getElementById('gguf_files_list');
            if (!repo) {
                showAlert('Enter a HuggingFace GGUF repo id.', 'error');
                return;
            }
            listEl.innerHTML = '<div class="model-item"><div class="model-info"><div class="model-name" style="color: var(--text-secondary);">Loading quantisations…</div></div></div>';
            try {
                const data = await fetch('/api/models/gguf-repo-files?repo_id=' + encodeURIComponent(repo)).then(r => r.json());
                if (!data.success) {
                    listEl.innerHTML = `<div class="model-item"><div class="model-info"><div class="model-name" style="color: var(--warning);">${escapeHtml(data.error || 'Could not read that repo')}</div></div></div>`;
                    return;
                }
                if (!data.files.length) {
                    listEl.innerHTML = '<div class="model-item"><div class="model-info"><div class="model-name" style="color: var(--text-secondary);">No .gguf files in that repo.</div></div></div>';
                    return;
                }
                // Which GGUF is currently selected, so a downloaded model can be
                // activated from here instead of leaving the operator to guess
                // that the choice lives on another page.
                let active = {};
                try {
                    active = (await fetch('/api/translation/settings').then(r => r.json())).settings || {};
                } catch (e) { /* the "in use" marker is advisory */ }
                const activeLlm = active.llm || {};
                const isActive = f => activeLlm.gguf_repo === data.repo_id && activeLlm.gguf_file === f.name;

                // Say it before the download, not after a service. A reasoning model
                // writes its thinking into the reply; the caption validator rejects
                // that, so no caption would be translated.
                const warning = data.reasoning
                    ? '<div class="model-item model-item--warning">' +
                      '<div class="model-info"><div class="model-name" style="color: var(--warning);">' +
                      '⚠️ This looks like a reasoning model</div>' +
                      '<div class="model-meta">It reasons aloud into its reply, which is rejected as a ' +
                      'caption — so no caption would be translated. Choose an ' +
                      'instruction model instead (Instruct / -it).</div></div></div>'
                    : '';

                listEl.innerHTML = warning + data.files.map(f => {
                    // Q4_K_M is the usual size/quality balance, so it is called out
                    // rather than leaving a dozen equally-weighted choices.
                    const recommended = /Q4_K_M/i.test(f.name);
                    const inUse = isActive(f);
                    let action;
                    if (!f.downloaded) {
                        action = `<button class="model-btn download" onclick="downloadGgufFile('${escapeHtml(data.repo_id)}', '${escapeHtml(f.name)}')">Download</button>`;
                    } else if (inUse) {
                        action = `<button class="model-btn" disabled>In use</button>`;
                    } else {
                        action = `<button class="model-btn" style="background: var(--accent);" onclick="useGgufForTranslation('${escapeHtml(data.repo_id)}', '${escapeHtml(f.name)}')">Use for Translation</button>`;
                    }
                    return `
                    <div class="model-item ${inUse ? 'model-item--success' : ''}">
                        <div class="model-info">
                            <div class="model-name">${escapeHtml(f.name)}${recommended ? ' <span style="color: var(--accent); font-size: 0.8em;">recommended</span>' : ''}</div>
                            <div style="color: var(--text-secondary); font-size: 0.8em;">${formatGgufSize(f.size_bytes)}${f.downloaded ? ' — downloaded' : ''}${inUse ? ' — active LLM translation model' : ''}</div>
                        </div>
                        ${action}
                    </div>`;
                }).join('');
            } catch (e) {
                listEl.innerHTML = `<div class="model-item"><div class="model-info"><div class="model-name" style="color: var(--warning);">${escapeHtml(e.message || String(e))}</div></div></div>`;
            }
        }

        async function useGgufForTranslation(repoId, fileName) {
            try {
                const data = await fetch('/api/translation/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ llm: { provider: 'local', gguf_repo: repoId, gguf_file: fileName } })
                }).then(r => r.json());
                if (data.success === false) {
                    showAlert('❌ Could not select that model: ' + (data.error || 'unknown error'), 'error');
                    return;
                }
                // Selecting a model is not the same as switching engine — say so
                // instead of quietly changing how a live service translates.
                const settings = await fetch('/api/translation/settings').then(r => r.json()).catch(() => null);
                const method = settings && settings.settings ? settings.settings.translation_method : null;
                if (method === 'llm') {
                    showAlert(`✅ ${fileName} is now the LLM translation model.`, 'success');
                } else {
                    showAlert(`✅ ${fileName} selected. Translation Method is still "${method || 'not set'}" — set it to LLM in Translation Settings to use it.`, 'warning');
                }
                loadGgufRepoFiles();
            } catch (error) {
                showAlert('❌ Could not select that model: ' + error.message, 'error');
            }
        }

        async function downloadGgufFile(repoId, fileName) {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }
            try {
                startDownloadProgress(repoId);
                // include= keeps this to the one quantisation; the repo holds a dozen.
                const data = await fetch('/api/models/download', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_id: repoId, include: fileName })
                }).then(r => r.json());
                if (data.success) {
                    showAlert(`✅ ${fileName} downloaded`, 'success');
                    loadGgufRepoFiles();
                    await installGgufRuntime();
                } else {
                    showAlert('❌ Download failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Download error: ' + error.message, 'error');
            } finally {
                stopDownloadProgress(repoId);
            }
        }

        async function refreshGgufRuntimeNotice() {
            try {
                const data = await fetch('/api/models/gguf-list').then(r => r.json());
                document.getElementById('gguf_runtime_notice').style.display =
                    data.runtime_available === false ? '' : 'none';
            } catch (e) { /* the notice is advisory; a failed probe just leaves it hidden */ }
        }

        async function installGgufRuntime() {
            const btn = document.getElementById('gguf_runtime_install_btn');
            const msg = document.getElementById('gguf_runtime_install_msg');
            const status = document.getElementById('gguf_runtime_status');
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before installing.', 'error');
                return;
            }
            btn.disabled = true;
            msg.textContent = '';
            status.textContent = 'Getting the program library that runs these models ready. The first time this can take several minutes.';
            try {
                const start = await fetch('/api/models/gguf-runtime/install', { method: 'POST' }).then(r => r.json());
                if (!start.success) throw new Error(start.error || 'Install failed');
                // Poll until the server reports a terminal state.
                for (;;) {
                    const st = await fetch('/api/models/gguf-runtime/status').then(r => r.json());
                    if (st.state === 'error') throw new Error(st.message || 'Install failed');
                    if (st.state === 'done') break;
                    await new Promise(res => setTimeout(res, 2000));
                }
                status.textContent = 'Ready to run.';
                refreshGgufRuntimeNotice();
            } catch (e) {
                status.textContent = 'This model cannot run yet: ' + e.message;
                refreshGgufRuntimeNotice();
            } finally {
                btn.disabled = false;
            }
        }

        async function downloadHuggingFaceModel(modelId) {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }

            try {
                // Start download progress tracking
                startDownloadProgress(modelId);

                const response = await fetch('/api/models/download', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_id: modelId
                    })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ ${data.message}`, 'success');

                    // Refresh downloaded models list
                    loadDownloadedModels();
                    populateCustomModelDropdowns();
                } else {
                    showAlert('❌ Download failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Download error: ' + error.message, 'error');
            } finally {
                // Stop download progress tracking
                stopDownloadProgress(modelId);
            }
        }

        async function downloadCustomHuggingFaceModel() {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before downloading models.', 'error');
                return;
            }

            const modelId = document.getElementById('custom_hf_model_id').value.trim();

            if (!modelId) {
                showAlert('❌ Please enter a model ID', 'error');
                return;
            }

            // Validate model ID format (should be organization/model-name)
            if (!modelId.includes('/')) {
                showAlert('❌ Invalid model ID format. Use: organization/model-name', 'error');
                return;
            }

            // A GGUF repo publishes a dozen quantisations of one model and this
            // path downloads the whole repo — 40+ GB to obtain the ~2.5 GB file
            // that will actually be used. Send the operator to the picker instead.
            if (/-gguf$|_gguf$|\bgguf\b/i.test(modelId)) {
                showAlert('That looks like a GGUF repo. Use "LLM Translation Models (GGUF)" on the Translation Models tab to pick a single quantisation — downloading the whole repo would fetch every variant.', 'warning');
                document.getElementById('gguf_repo_input').value = modelId;
                switchModelTab('translation');
                loadGgufRepoFiles();
                return;
            }

            // Clear the input field
            document.getElementById('custom_hf_model_id').value = '';

            // Download the model
            await downloadHuggingFaceModel(modelId);
        }

        function configureWhisperModel(modelName, context) {
            try {
                const modelConfig = {
                    type: 'whisper',
                    whisper: {
                        model: modelName
                    }
                };

                if (context === 'live' || context === 'both') {
                    modelData.live_model = modelConfig;
                    // Update the UI
                    document.getElementById('config_live_whisper_model').value = modelName;
                }
                if (context === 'file' || context === 'both') {
                    modelData.file_transcription_model = modelConfig;
                    // Update the UI
                    document.getElementById('config_file_whisper_model').value = modelName;
                }

                saveModelManager();
                showAlert(`✅ Whisper ${modelName} configured for ${context === 'both' ? 'both contexts' : context + ' transcription'}`, 'success');
            } catch (error) {
                showAlert('❌ Error configuring model: ' + error.message, 'error');
            }
        }

        let isVerifyingDownloads = false;
