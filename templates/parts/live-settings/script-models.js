
        /**
         * Update UI based on selected model type (Faster Whisper vs Downloaded)
         */
        function updateLiveModelTypeUI() {
            const modelType = document.getElementById('live_model_type').value;
            const whisperConfig = document.getElementById('live_whisper_config');
            const fasterWhisperConfig = document.getElementById('live_faster_whisper_config');
            const downloadedConfig = document.getElementById('live_downloaded_config');

            whisperConfig.style.display = 'none';
            fasterWhisperConfig.style.display = 'none';
            downloadedConfig.style.display = 'none';

            if (modelType === 'whisper') {
                whisperConfig.style.display = 'block';
                loadAvailableWhisperModels();
            } else if (modelType === 'faster_whisper') {
                fasterWhisperConfig.style.display = 'block';
                loadAvailableFasterWhisperModels();
            } else if (modelType === 'downloaded') {
                downloadedConfig.style.display = 'block';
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

                const select = document.getElementById('live_downloaded_model_select');
                select.innerHTML = '<option value="">Select a downloaded model</option>';

                if (data.success && data.downloaded_models && data.downloaded_models.length > 0) {
                    data.downloaded_models.forEach(model => {
                        const option = document.createElement('option');
                        option.value = model.path;
                        option.textContent = model.name;
                        option.dataset.type = model.type;
                        select.appendChild(option);
                    });
                } else {
                    select.innerHTML = '<option value="">No models downloaded</option>';
                }
            } catch (error) {
                console.error('Error loading downloaded models:', error);
                document.getElementById('live_downloaded_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        /**
         * Load available downloaded Faster Whisper models for the dropdown
         */
        async function loadAvailableWhisperModels() {
            try {
                const response = await fetch('/api/models/list');
                const data = await response.json();
                const select = document.getElementById('live_whisper_model_select');
                const currentVal = select.value;

                if (data.success && data.whisper_models) {
                    const downloaded = data.whisper_models.filter(m => m.downloaded);
                    if (downloaded.length > 0) {
                        select.innerHTML = '';
                        downloaded.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.name;
                            option.textContent = `${model.name} (${model.desc}) - ${model.size}`;
                            select.appendChild(option);
                        });
                        if (currentVal) select.value = currentVal;
                    } else {
                        select.innerHTML = '<option value="">No Whisper models downloaded -- visit Model Manager</option>';
                    }
                } else {
                    select.innerHTML = '<option value="">Error loading models</option>';
                }
            } catch (error) {
                console.error('Error loading Whisper models:', error);
                document.getElementById('live_whisper_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        async function loadAvailableFasterWhisperModels() {
            try {
                const response = await fetch('/api/models/faster-whisper/list');
                const data = await response.json();

                const select = document.getElementById('live_faster_whisper_model_select');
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
                document.getElementById('live_faster_whisper_model_select').innerHTML =
                    '<option value="">Error loading models</option>';
            }
        }

        /**
         * Load current live model configuration from server
         */
        // The streaming model listening in Whisper's place, or null.
        let liveEngine = null;

        function updateLiveEngineUI() {
            document.querySelectorAll('[data-whisper-only]').forEach(el => { el.style.display = liveEngine ? 'none' : ''; });
            document.getElementById('live_streaming_notice').style.display = liveEngine ? 'block' : 'none';
            if (!liveEngine) return;
            document.getElementById('live_streaming_name').textContent = liveEngine.label;
            const select = document.getElementById('live_language');
            const known = select.value === 'auto' || liveEngine.languages.includes(select.value.split('-')[0]);
            const warning = document.getElementById('live_streaming_language');
            warning.style.display = known ? 'none' : 'block';
            const option = select.options[select.selectedIndex];
            warning.textContent = known ? '' : `${liveEngine.label} does not understand ${option ? option.text : select.value}, so transcription will not start. Choose another language, or Whisper.`;
        }

        document.getElementById('live_language').addEventListener('change', updateLiveEngineUI);

        async function loadLiveModelConfig() {
            try {
                const response = await fetch('/api/models/manager');
                const data = await response.json();

                if (data.success) {
                    liveEngine = data.live_engine;
                    updateLiveEngineUI();
                    const liveModel = data.live_model;
                    const modelName = liveModel.whisper?.model || 'tiny';

                    // Determine model type from type + backend
                    let modelType;
                    if (liveModel.type === 'huggingface' || liveModel.type === 'custom') {
                        modelType = 'downloaded';
                    } else if (liveModel.type === 'whisper' && liveModel.backend === 'faster-whisper') {
                        modelType = 'faster_whisper';
                    } else {
                        modelType = 'whisper';
                    }
                    document.getElementById('live_model_type').value = modelType;

                    if (modelType === 'whisper') {
                        await loadAvailableWhisperModels();
                        document.getElementById('live_whisper_model_select').value = modelName;
                    } else if (modelType === 'faster_whisper') {
                        await loadAvailableFasterWhisperModels();
                        document.getElementById('live_faster_whisper_model_select').value = modelName;
                    } else if (modelType === 'downloaded') {
                        await loadAvailableDownloadedModels();
                        const downloadedPath = liveModel.huggingface?.model_id ||
                                             liveModel.custom?.model_path || '';
                        document.getElementById('live_downloaded_model_select').value = downloadedPath;
                    }

                    // Update UI visibility without reloading models
                    document.getElementById('live_whisper_config').style.display = modelType === 'whisper' ? 'block' : 'none';
                    document.getElementById('live_faster_whisper_config').style.display = modelType === 'faster_whisper' ? 'block' : 'none';
                    document.getElementById('live_downloaded_config').style.display = modelType === 'downloaded' ? 'block' : 'none';
                }
            } catch (error) {
                console.error('Error loading live model config:', error);
            }
        }

