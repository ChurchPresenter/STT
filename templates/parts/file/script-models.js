
        /**
         * Update UI based on selected model type (Whisper vs Downloaded)
         */
        function updateFileModelTypeUI() {
            const modelType = document.getElementById('file_model_type').value;
            const whisperConfig = document.getElementById('file_whisper_config');
            const fasterWhisperConfig = document.getElementById('file_faster_whisper_config');
            const downloadedConfig = document.getElementById('file_downloaded_config');

            whisperConfig.style.display = 'none';
            fasterWhisperConfig.style.display = 'none';
            downloadedConfig.style.display = 'none';

            if (modelType === 'whisper') {
                whisperConfig.style.display = 'block';
                // Load available Whisper models
                loadAvailableWhisperModels();
            } else if (modelType === 'faster_whisper') {
                fasterWhisperConfig.style.display = 'block';
                loadAvailableFasterWhisperModels();
            } else if (modelType === 'downloaded') {
                downloadedConfig.style.display = 'block';
                // Load available downloaded models
                loadAvailableDownloadedModels();
            }
        }

        /**
         * Load available downloaded models for the dropdown
         */
        async function loadAvailableDownloadedModels() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                const select = document.getElementById('file_downloaded_model_select');
                select.innerHTML = '<option value="">Select a downloaded model</option>';

                if (data.success && data.downloaded_models && data.downloaded_models.length > 0) {
                    data.downloaded_models.forEach(model => {
                        const typeIcon = model.type === 'huggingface' ? '🤗' : '💾';
                        const option = document.createElement('option');
                        option.value = model.path;
                        option.textContent = `${typeIcon} ${model.name}`;
                        option.dataset.type = model.type;
                        select.appendChild(option);
                    });
                } else {
                    select.innerHTML = '<option value="">No models downloaded</option>';
                }
            } catch (error) {
                console.error('Error loading downloaded models:', error);
                document.getElementById('file_downloaded_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        /**
         * Load available downloaded Whisper models for the dropdown
         */
        async function loadAvailableWhisperModels() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();

                const select = document.getElementById('file_whisper_model_select');
                select.innerHTML = '';

                if (data.success && data.whisper_models) {
                    // Filter to only show downloaded models
                    const downloadedModels = data.whisper_models.filter(m => m.downloaded);

                    if (downloadedModels.length > 0) {
                        downloadedModels.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.name;
                            option.textContent = `${model.name.charAt(0).toUpperCase() + model.name.slice(1)} (${model.desc}) • ${model.size}`;
                            select.appendChild(option);
                        });
                    } else {
                        select.innerHTML = '<option value="">No Whisper models downloaded</option>';
                    }
                } else {
                    select.innerHTML = '<option value="">Error loading models</option>';
                }
            } catch (error) {
                console.error('Error loading Whisper models:', error);
                document.getElementById('file_whisper_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        /**
         * Load available downloaded Faster Whisper models for the dropdown
         */
        async function loadAvailableFasterWhisperModels() {
            try {
                const response = await fetch('/api/models/faster-whisper/list');
                const data = await response.json();

                const select = document.getElementById('file_faster_whisper_model_select');
                select.innerHTML = '';

                if (data.success && data.models) {
                    // Filter to only show downloaded models
                    const downloadedModels = data.models.filter(m => m.downloaded);

                    if (downloadedModels.length > 0) {
                        downloadedModels.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.name;
                            option.textContent = `${model.name} (${model.params} - ${model.size})`;
                            select.appendChild(option);
                        });
                    } else {
                        select.innerHTML = '<option value="">No Faster Whisper models downloaded</option>';
                    }
                } else {
                    select.innerHTML = '<option value="">Error loading models</option>';
                }
            } catch (error) {
                console.error('Error loading Faster Whisper models:', error);
                document.getElementById('file_faster_whisper_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        /**
         * Load current file model configuration from server
         */
        async function loadFileModelConfig() {
            try {
                const response = await fetch('/api/models/manager');
                const data = await response.json();

                if (data.success) {
                    const fileModel = data.file_transcription_model;

                    // Determine model type from type + backend
                    let modelType;
                    if (fileModel.type === 'huggingface' || fileModel.type === 'custom') {
                        modelType = 'downloaded';
                    } else if (fileModel.type === 'whisper' && fileModel.backend === 'faster-whisper') {
                        modelType = 'faster_whisper';
                    } else {
                        modelType = 'whisper';
                    }
                    document.getElementById('file_model_type').value = modelType;

                    // Set whisper-specific settings
                    if (modelType === 'whisper') {
                        document.getElementById('file_whisper_model_select').value =
                            fileModel.whisper?.model || 'base';
                    }

                    // Set faster-whisper-specific settings
                    if (modelType === 'faster_whisper') {
                        await loadAvailableFasterWhisperModels();
                        document.getElementById('file_faster_whisper_model_select').value =
                            fileModel.whisper?.model || '';
                    }

                    // Set downloaded model settings
                    if (modelType === 'downloaded') {
                        const downloadedPath = fileModel.huggingface?.model_id ||
                                             fileModel.custom?.model_path || '';
                        document.getElementById('file_downloaded_model_select').value = downloadedPath;
                    }

                    // Update UI visibility
                    updateFileModelTypeUI();
                }
            } catch (error) {
                console.error('Error loading file model config:', error);
            }
        }

        /**
         * Save the file model configuration (silent version for combined save)
         */
        async function saveFileModelConfigSilent() {
            const modelType = document.getElementById('file_model_type').value;

            // Build the configuration object for file transcription
            const fileModel = {
                type: modelType
            };

            if (modelType === 'whisper') {
                fileModel.backend = 'whisper';
                fileModel.whisper = {
                    model: document.getElementById('file_whisper_model_select').value
                };
            } else if (modelType === 'faster_whisper') {
                // Faster Whisper uses whisper type with backend flag
                fileModel.type = 'whisper';
                fileModel.backend = 'faster-whisper';
                fileModel.whisper = {
                    model: document.getElementById('file_faster_whisper_model_select').value
                };
            } else if (modelType === 'downloaded') {
                const downloadedPath = document.getElementById('file_downloaded_model_select').value;

                if (!downloadedPath) {
                    throw new Error('Please select a downloaded model');
                }

                // Determine if HuggingFace or custom based on path format
                if (downloadedPath.includes('--')) {
                    fileModel.type = 'huggingface';
                    fileModel.huggingface = {
                        model_id: downloadedPath,
                        use_flash_attention: false
                    };
                } else {
                    fileModel.type = 'custom';
                    fileModel.custom = {
                        model_path: downloadedPath,
                        model_type: 'custom'
                    };
                }
            }

            // Get current live model config (don't change it)
            const currentResponse = await fetch('/api/models/manager');
            const currentData = await currentResponse.json();

            if (!currentData.success) {
                throw new Error('Error loading current configuration');
            }

            // Save with both live (unchanged) and file (updated) configs
            const response = await fetch('/api/models/manager', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    live_model: currentData.live_model,  // Keep live unchanged
                    file_transcription_model: fileModel   // Update file only
                })
            });

            const data = await response.json();

            if (!data.success) {
                throw new Error(data.error);
            }

            loadFileModelConfig();  // Reload to show updated config
            loadModelStatus();      // Update the model status display at the top
        }

        // Load settings on page load
        window.addEventListener('load', () => {
            loadSettings();
            loadModelStatus();
            loadAvailableWhisperModels();
            loadFileModelConfig();
            loadWordHighlightingConfig();
        });
