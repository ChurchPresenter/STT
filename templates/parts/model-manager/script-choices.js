
        async function loadModelManager() {
            try {
                const response = await fetch('/api/models/manager');
                const data = await response.json();

                if (data.success) {
                    modelData = data;
                    populateModelForms();
                    updateModelSummary();
                } else {
                    showAlert('Error loading model manager: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error loading model manager: ' + error.message, 'error');
            }
        }

        // What each per-context model dropdown is configured to, from
        // /api/models/manager. Remembered because these dropdowns are rebuilt
        // from "what is downloaded" by three async loaders that finish after the
        // configuration has been applied, and a rebuild drops the selection
        // silently. That is why the panel opened blank on a machine whose
        // configured model is not downloaded — it showed no setting at all
        // instead of the setting it has.
        const _configuredSelection = {};

        function rememberSelection(id, value) {
            if (value) _configuredSelection[id] = value;
        }

        // Re-apply after a rebuild. A configured model that is not downloaded is
        // added to the list rather than dropped: the panel must show what this
        // machine is set to, and Save must not quietly replace it with whatever
        // happens to be on disk.
        function applyConfiguredSelection(id) {
            const sel = document.getElementById(id);
            const want = _configuredSelection[id];
            if (!sel || !want) return;
            if (![...sel.options].some(o => o.value === want)) {
                const opt = document.createElement('option');
                opt.value = want;
                opt.textContent = want + ' (not downloaded)';
                sel.insertBefore(opt, sel.firstChild);
            }
            sel.value = want;
        }

        function populateModelForms() {
            const liveModel = modelData.live_model;
            const fileModel = modelData.file_transcription_model;

            // Determine model types
            let liveModelType;
            if (liveModel.type === 'whisper' && liveModel.backend === 'faster-whisper') {
                liveModelType = 'faster_whisper';
            } else if (liveModel.type === 'huggingface' || liveModel.type === 'custom') {
                liveModelType = 'downloaded';
            } else {
                liveModelType = 'whisper';
            }
            document.getElementById('config_model_type').value = liveModelType;

            // Record every configured selection first, so each dropdown can be
            // restored whenever its options are rebuilt — whatever order the
            // loaders below finish in.
            rememberSelection('config_live_whisper_model', liveModel.whisper?.model);
            rememberSelection('config_file_whisper_model', fileModel.whisper?.model);
            if (liveModelType === 'faster_whisper') {
                rememberSelection('config_live_faster_whisper_model', liveModel.whisper?.model || 'base');
            }
            if (fileModel.type === 'whisper' && fileModel.backend === 'faster-whisper') {
                rememberSelection('config_file_faster_whisper_model', fileModel.whisper?.model || 'base');
            }
            rememberSelection('config_live_downloaded_model',
                liveModel.huggingface?.model_id || liveModel.custom?.model_path || '');
            rememberSelection('config_file_downloaded_model',
                fileModel.huggingface?.model_id || fileModel.custom?.model_path || '');

            ['config_live_faster_whisper_model', 'config_file_faster_whisper_model',
             'config_live_downloaded_model', 'config_file_downloaded_model'].forEach(applyConfiguredSelection);

            // Load whisper dropdowns with correct selection (async, after options are populated)
            loadAvailableWhisperModels(
                liveModel.whisper?.model || 'tiny',
                fileModel.whisper?.model || 'base'
            );

            // Populate custom model dropdowns and faster-whisper dropdowns
            populateCustomModelDropdowns();
            loadFasterWhisperModelDropdowns();

            // Update UI based on current context
            updateConfigUI();
        }

        function syncModelTypeToContext() {
            if (!modelData) return;
            const context = document.getElementById('config_context').value;
            const m = context === 'live' ? modelData.live_model : modelData.file_transcription_model;
            let modelType;
            if (m.type === 'whisper' && m.backend === 'faster-whisper') {
                modelType = 'faster_whisper';
            } else if (m.type === 'huggingface' || m.type === 'custom') {
                modelType = 'downloaded';
            } else {
                modelType = 'whisper';
            }
            document.getElementById('config_model_type').value = modelType;
        }

        // "Configure Model For" is a 3-button group backed by the hidden
        // #config_context input, so existing reads of its .value still work.
        function setConfigContext(val) {
            const inp = document.getElementById('config_context');
            if (inp.value === val) return;
            inp.value = val;
            document.querySelectorAll('.ctx-btn').forEach(function (b) {
                b.classList.toggle('active', b.dataset.ctx === val);
            });
            updateConfigUI();
            inp.dispatchEvent(new Event('change'));  // fire listeners (custom-HF sync, etc.)
        }

        function updateConfigUI() {
            const context = document.getElementById('config_context').value;
            const modelTypeSelect = document.getElementById('config_model_type');
            const currentModelType = modelTypeSelect.value;

            updateStreamingNotice();

            // Hide all settings first
            document.getElementById('config_live_whisper_settings').style.display = 'none';
            document.getElementById('config_file_whisper_settings').style.display = 'none';
            document.getElementById('config_live_faster_whisper_settings').style.display = 'none';
            document.getElementById('config_file_faster_whisper_settings').style.display = 'none';
            document.getElementById('config_live_huggingface_settings').style.display = 'none';
            document.getElementById('config_file_huggingface_settings').style.display = 'none';
            document.getElementById('config_live_downloaded_settings').style.display = 'none';
            document.getElementById('config_file_downloaded_settings').style.display = 'none';
            document.getElementById('config_translation_settings').style.display = 'none';

            if (context === 'translation') {
                // Hide model type selector for translation
                modelTypeSelect.parentElement.style.display = 'none';
                document.getElementById('config_translation_settings').style.display = 'block';
                populateTranslationModelDropdown();
                return;
            }

            // Show model type selector for transcription contexts
            modelTypeSelect.parentElement.style.display = '';

            // Update model type options - both Whisper and Faster Whisper available for all contexts
            modelTypeSelect.innerHTML = `
                <option value="faster_whisper">Faster Whisper (4-10x faster)</option>
                <option value="whisper">Whisper (OpenAI)</option>
                <option value="downloaded">Downloaded Models</option>
            `;

            // Restore previously selected model type if still valid
            if (currentModelType && modelTypeSelect.querySelector(`option[value="${currentModelType}"]`)) {
                modelTypeSelect.value = currentModelType;
            }

            const modelType = modelTypeSelect.value;

            // Show appropriate settings based on context and model type
            if (context === 'live') {
                if (modelType === 'whisper') {
                    document.getElementById('config_live_whisper_settings').style.display = 'block';
                } else if (modelType === 'faster_whisper') {
                    document.getElementById('config_live_faster_whisper_settings').style.display = 'block';
                    loadFasterWhisperModelDropdowns();
                } else if (modelType === 'downloaded') {
                    document.getElementById('config_live_downloaded_settings').style.display = 'block';
                }
            } else if (context === 'file') {
                if (modelType === 'whisper') {
                    document.getElementById('config_file_whisper_settings').style.display = 'block';
                } else if (modelType === 'faster_whisper') {
                    document.getElementById('config_file_faster_whisper_settings').style.display = 'block';
                    loadFasterWhisperModelDropdowns();
                } else if (modelType === 'downloaded') {
                    document.getElementById('config_file_downloaded_settings').style.display = 'block';
                }
            }
        }

        function updateConfigModelUI() {
            updateConfigUI();
        }

        async function populateCustomModelDropdowns() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                if (data.success && data.downloaded_models) {
                    // Combine all downloaded models (HuggingFace + Local)
                    const allModels = data.downloaded_models;

                    // Populate live downloaded models dropdown
                    const liveDownloadedSelect = document.getElementById('config_live_downloaded_model');
                    liveDownloadedSelect.innerHTML = '<option value="">Select a downloaded model</option>';

                    // Populate file downloaded models dropdown
                    const fileDownloadedSelect = document.getElementById('config_file_downloaded_model');
                    fileDownloadedSelect.innerHTML = '<option value="">Select a downloaded model</option>';

                    if (allModels.length > 0) {
                        allModels.forEach(model => {
                            const typeIcon = model.type === 'huggingface' ? '🤗' : '💾';
                            const displayName = `${typeIcon} ${model.name}`;
                            const option = `<option value="${model.path}" data-type="${model.type}">${displayName}</option>`;
                            liveDownloadedSelect.innerHTML += option;
                            fileDownloadedSelect.innerHTML += option;
                        });
                    } else {
                        liveDownloadedSelect.innerHTML = '<option value="">No models downloaded</option>';
                        fileDownloadedSelect.innerHTML = '<option value="">No models downloaded</option>';
                    }
                    applyConfiguredSelection('config_live_downloaded_model');
                    applyConfiguredSelection('config_file_downloaded_model');
                }
            } catch (error) {
                console.error('Error loading models:', error);
                // Fallback to show no models available
                document.getElementById('config_live_downloaded_model').innerHTML = '<option value="">No models downloaded</option>';
                document.getElementById('config_file_downloaded_model').innerHTML = '<option value="">No models downloaded</option>';
            }
        }

        async function loadFasterWhisperModelDropdowns() {
            try {
                const response = await fetch('/api/models/faster-whisper/list');
                const data = await response.json();

                const liveSelect = document.getElementById('config_live_faster_whisper_model');
                const fileSelect = document.getElementById('config_file_faster_whisper_model');

                if (data.success && data.models) {
                    // Filter to only downloaded models
                    const downloadedModels = data.models.filter(m => m.downloaded);

                    if (downloadedModels.length > 0) {
                        liveSelect.innerHTML = '';
                        fileSelect.innerHTML = '';

                        downloadedModels.forEach(model => {
                            const option = `<option value="${model.name}">${model.name} (${model.params} • ${model.size})</option>`;
                            liveSelect.innerHTML += option;
                            fileSelect.innerHTML += option;
                        });
                    } else {
                        liveSelect.innerHTML = '<option value="">No faster-whisper models downloaded</option>';
                        fileSelect.innerHTML = '<option value="">No faster-whisper models downloaded</option>';
                    }
                    applyConfiguredSelection('config_live_faster_whisper_model');
                    applyConfiguredSelection('config_file_faster_whisper_model');
                }
            } catch (error) {
                console.error('Error loading faster-whisper models:', error);
                document.getElementById('config_live_faster_whisper_model').innerHTML = '<option value="">Error loading models</option>';
                document.getElementById('config_file_faster_whisper_model').innerHTML = '<option value="">Error loading models</option>';
            }
        }

        function updateModelSummary() {
            const liveSummary = document.getElementById('live_model_summary');
            const fileSummary = document.getElementById('file_model_summary');

            liveSummary.innerHTML = generateModelSummary(modelData.live_model);
            if (modelData.live_engine) {
                liveSummary.innerHTML = `<strong>Streaming:</strong> ${modelData.live_engine.label}<br><strong>Stand-in:</strong><br>` + liveSummary.innerHTML;
            }
            fileSummary.innerHTML = generateModelSummary(modelData.file_transcription_model);
        }

        function generateModelSummary(model) {
            const type = model.type || 'whisper';
            const isFasterWhisper = type === 'whisper' && model.backend === 'faster-whisper';
            const displayType = isFasterWhisper ? 'faster-whisper' : type;
            let summary = `<strong>Type:</strong> ${displayType}<br>`;

            if (type === 'whisper') {
                summary += `<strong>Model:</strong> ${model.whisper?.model || 'tiny'}`;
            } else if (type === 'huggingface') {
                summary += `<strong>Model ID:</strong> ${model.huggingface?.model_id || 'openai/whisper-base'}<br>`;
                summary += `<strong>Flash Attention:</strong> ${model.huggingface?.use_flash_attention ? 'Yes' : 'No'}`;
            } else if (type === 'custom') {
                summary += `<strong>Path:</strong> ${model.custom?.model_path || 'Not set'}<br>`;
                summary += `<strong>Type:</strong> ${model.custom?.model_type || 'whisper'}`;
            }

            return summary;
        }

        // Unsaved changes detection.
        //
        // Scoped to the configuration controls by id prefix rather than bound to
        // the whole panel: this page also carries model search boxes, a GGUF repo
        // field and an upload file picker, and typing in any of those is not an
        // edit to a setting. Delegated from the panel so a control rebuilt after
        // a model list refresh is still covered.
        let unsavedChanges = false;

        function markDirty() {
            if (!unsavedChanges) {
                unsavedChanges = true;
                document.getElementById('unsaved-bar').classList.add('is-visible');
            }
        }

        function markClean() {
            unsavedChanges = false;
            document.getElementById('unsaved-bar').classList.remove('is-visible');
        }
        unsavedGuard.add({ dirty: () => unsavedChanges, save: () => saveModelManager() });

        (function () {
            const panel = document.querySelector('.model-manager-panel');
            if (!panel) return;
            const isConfigControl = (el) => el && typeof el.id === 'string' && el.id.startsWith('config_');
            panel.addEventListener('input', (e) => { if (isConfigControl(e.target)) markDirty(); });
            panel.addEventListener('change', (e) => { if (isConfigControl(e.target)) markDirty(); });
        })();

        async function saveModelManager() {
            showLoading(true);

            try {
                const context = document.getElementById('config_context').value;

                // Handle translation context separately
                if (context === 'translation') {
                    await saveTranslationConfig();
                    showLoading(false);
                    return;
                }

                // Get model type from dropdown
                const modelType = document.getElementById('config_model_type').value;

                // Collect live model data
                const liveModel = {
                    type: modelType
                };

                if (modelType === 'whisper') {
                    liveModel.backend = 'whisper';
                    liveModel.whisper = {
                        model: document.getElementById('config_live_whisper_model').value
                    };
                } else if (modelType === 'faster_whisper') {
                    // Faster Whisper model - uses whisper type with faster-whisper backend
                    liveModel.type = 'whisper';
                    liveModel.backend = 'faster-whisper';
                    liveModel.whisper = {
                        model: document.getElementById('config_live_faster_whisper_model').value
                    };
                } else if (modelType === 'downloaded') {
                    // Check if it's a HuggingFace model (path contains '--') or custom model
                    const downloadedPath = document.getElementById('config_live_downloaded_model').value;
                    if (downloadedPath.includes('--')) {
                        // HuggingFace model (e.g., ./models/openai--whisper-base)
                        liveModel.type = 'huggingface';
                        liveModel.huggingface = {
                            model_id: downloadedPath,
                            use_flash_attention: false
                        };
                    } else {
                        // Custom/local model
                        liveModel.type = 'custom';
                        liveModel.custom = {
                            model_path: downloadedPath,
                            model_type: 'custom'
                        };
                    }
                }

                // Collect file model data
                const fileModel = {
                    type: modelType
                };

                if (modelType === 'whisper') {
                    fileModel.backend = 'whisper';
                    fileModel.whisper = {
                        model: document.getElementById('config_file_whisper_model').value
                    };
                } else if (modelType === 'faster_whisper') {
                    // Faster Whisper model - uses whisper type with faster-whisper backend
                    fileModel.type = 'whisper';
                    fileModel.backend = 'faster-whisper';
                    fileModel.whisper = {
                        model: document.getElementById('config_file_faster_whisper_model').value
                    };
                } else if (modelType === 'downloaded') {
                    // Check if it's a HuggingFace model (path contains '--') or custom model
                    const downloadedPath = document.getElementById('config_file_downloaded_model').value;
                    if (downloadedPath.includes('--')) {
                        // HuggingFace model (e.g., ./models/openai--whisper-base)
                        fileModel.type = 'huggingface';
                        fileModel.huggingface = {
                            model_id: downloadedPath,
                            use_flash_attention: false
                        };
                    } else {
                        // Custom/local model
                        fileModel.type = 'custom';
                        fileModel.custom = {
                            model_path: downloadedPath,
                            model_type: 'custom'
                        };
                    }
                }

                const response = await fetch('/api/models/manager', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        live_model: liveModel,
                        file_transcription_model: fileModel
                    })
                });

                const data = await response.json();
                if (data.success) {
                    showAlert('✅ Model configurations saved successfully!', 'success');
                    markClean();
                    loadModelManager(); // Reload to show updated data
                } else {
                    showAlert('❌ Error saving models: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error saving models: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // --- Translation Model Configuration ---
        // Remembered from the last /api/translation/settings read, so a rebuild
        // that isn't told which model is configured can still show the truth.
        let _configuredTranslationModel = '';

        // The LLM as last read from config, for the "LLM in use" row and the
        // summary card — which must agree, being two views of one fact.
        let _activeLlm = { name: 'no GGUF selected', backend: 'llama.cpp (GGUF)' };

        // {repo: [{name, size_bytes}]} from /api/models/gguf-list — the GGUFs
        // downloaded on THIS machine. Same source as the Translation Settings
        // page, so the two panels can never offer different models.
        let _ggufModels = {};
