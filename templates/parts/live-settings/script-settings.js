        const socket = io.connect(window.location.origin, {
            transports: ['websocket', 'polling']
        });
        let currentConfig = {};
        let peakVolume = 0;
        let transcriptionState = { running: false }; // Track transcription state for UI locks

        // Check if VAD model is downloaded
        async function checkVADModelStatus() {
            try {
                const response = await fetch('/api/models/silero-vad-status');
                const data = await response.json();
                return data.success && data.downloaded;
            } catch (error) {
                console.error('Error checking VAD status:', error);
                return false;
            }
        }

        // Update VAD toggle availability based on model status
        async function updateVADAvailability() {
            const vadAvailable = await checkVADModelStatus();
            const vadCheckbox = document.getElementById('vad_enabled');
            const vadThreshold = document.getElementById('vad_threshold');
            const warningEl = document.getElementById('vad_not_downloaded_warning');

            if (!vadAvailable) {
                vadCheckbox.disabled = true;
                vadCheckbox.checked = false;
                vadThreshold.disabled = true;
                warningEl.style.display = 'block';
            } else {
                vadCheckbox.disabled = false;
                vadThreshold.disabled = false;
                warningEl.style.display = 'none';
            }
        }

        // Check if the PANNs checkpoint is downloaded
        async function checkPANNsModelStatus() {
            try {
                const response = await fetch('/api/models/panns-status');
                const data = await response.json();
                return data.success && data.downloaded;
            } catch (error) {
                console.error('Error checking PANNs status:', error);
                return false;
            }
        }

        // Update PANNs detection controls based on model status
        async function updatePANNsAvailability() {
            const available = await checkPANNsModelStatus();
            const ids = ['std_enabled', 'music_prob_threshold', 'smoothing_window', 'panns_device', 'transcribe_detected_music'];
            const warningEl = document.getElementById('panns_not_downloaded_warning');
            ids.forEach(id => { const el = document.getElementById(id); if (el) el.disabled = !available; });
            if (!available) {
                document.getElementById('std_enabled').checked = false;
                warningEl.style.display = 'block';
            } else {
                warningEl.style.display = 'none';
            }
        }

        // Load settings from server
        async function loadSettings() {
            try {
                const response = await fetch('/api/config');
                const data = await response.json();

                if (data.success) {
                    currentConfig = data.config;
                    populateForm(currentConfig);
                }
            } catch (error) {
                showAlert('Failed to load settings: ' + error.message, 'error');
            }
        }

        // Update threshold display when user changes the input
        function updateThresholdDisplay(value) {
            const threshold = parseInt(value) || 3500;
            document.getElementById('threshold_display').textContent = threshold;
            energyThreshold = threshold;
        }

        // Populate form with config data
        function populateForm(config) {
            // Store the saved audio device for later selection
            window.savedAudioDevice = config.audio?.default_microphone || '';

            const threshold = config.audio?.energy_threshold || 3500;
            document.getElementById('energy_threshold').value = threshold;
            document.getElementById('loudness_normalization').checked = config.audio?.loudness_normalization?.enabled === true;
            document.getElementById('threshold_display').textContent = threshold;
            energyThreshold = threshold; // Update the histogram threshold

            document.getElementById('phrase_timeout').value = config.audio?.phrase_timeout || 2;
            document.getElementById('phraseValue').textContent = config.audio?.phrase_timeout || 2;
            document.getElementById('same_output_threshold').value = config.audio?.same_output_threshold || 7;
            document.getElementById('sameOutputValue').textContent = config.audio?.same_output_threshold || 7;
            document.getElementById('early_release_passes').value = config.audio?.early_release_passes || 0;
            document.getElementById('earlyReleaseValue').textContent = config.audio?.early_release_passes || 0;
            document.getElementById('fuzzy_duplicate_threshold').value = config.audio?.fuzzy_duplicate_threshold || 0.85;
            document.getElementById('fuzzyThresholdValue').textContent = config.audio?.fuzzy_duplicate_threshold || 0.85;
            document.getElementById('min_words').value = config.audio?.min_words || 0;
            document.getElementById('minWordsValue').textContent = config.audio?.min_words || 0;
            document.getElementById('live_language').value = config.audio?.language || 'auto';
            updateLiveEngineUI();
            document.getElementById('vad_enabled').checked = config.vad?.enabled !== false;
            document.getElementById('vad_threshold').value = config.vad?.threshold || 0.5;
            document.getElementById('vadValue').textContent = config.vad?.threshold || 0.5;
            document.getElementById('use_gpu').checked = config.performance?.use_gpu !== false;

            // Music / speech detection (PANNs)
            const std = config.speech_type_detection || {};
            document.getElementById('std_enabled').checked = (std.method || 'panns') === 'panns';
            document.getElementById('music_prob_threshold').value = std.music_prob_threshold ?? 0.5;
            document.getElementById('musicProbValue').textContent = std.music_prob_threshold ?? 0.5;
            document.getElementById('smoothing_window').value = std.smoothing_window ?? 4;
            document.getElementById('smoothingValue').textContent = std.smoothing_window ?? 4;
            document.getElementById('panns_device').value = std.device || 'cpu';
            document.getElementById('transcribe_detected_music').checked = std.transcribe_detected_music === true;

            // Load Whisper decoding parameters
            const whisperDecoding = config.whisper_decoding?.live_transcription || {};
            document.getElementById('beam_size').value = whisperDecoding.beam_size || 3;
            document.getElementById('beamSizeValue').textContent = whisperDecoding.beam_size || 3;
            // Temperature is locked at 0 for live (nonzero prevents segment finalization)
            document.getElementById('temperature').value = 0.0;
            document.getElementById('temperatureValue').textContent = '0.0';
            document.getElementById('compression_ratio').value = whisperDecoding.compression_ratio_threshold ?? 2.4;
            document.getElementById('compressionRatioValue').textContent = whisperDecoding.compression_ratio_threshold ?? 2.4;
            document.getElementById('logprob_threshold').value = whisperDecoding.logprob_threshold ?? -1.0;
            document.getElementById('logprobValue').textContent = whisperDecoding.logprob_threshold ?? -1.0;
            document.getElementById('no_speech_threshold').value = whisperDecoding.no_speech_threshold ?? 0.6;
            document.getElementById('noSpeechValue').textContent = whisperDecoding.no_speech_threshold ?? 0.6;

            // Load corrections settings
            const corr = config.corrections || {};
            document.getElementById('corrections_enabled').checked = corr.enabled !== false;
            document.getElementById('confidence_highlighting').checked = corr.confidence_highlighting !== false;
            document.getElementById('confidence_threshold').value = corr.confidence_threshold || 0.7;
            document.getElementById('confidenceThresholdValue').textContent = corr.confidence_threshold || 0.7;

            // Load custom dictionary settings
            const dict = config.custom_dictionary || {};
            document.getElementById('nllb_glossary_enabled').checked = dict.nllb_glossary_enabled !== false;

            // Load dictionary content
            loadDictionaryContent();
        }

        async function loadDictionaryContent() {
            try {
                const resp = await fetch('/api/dictionary');
                const data = await resp.json();
                if (data.success && data.dictionary) {
                    // Format glossary as source=target lines
                    const glossary = data.dictionary.glossary || {};
                    const lines = [];
                    for (const [langPair, mappings] of Object.entries(glossary)) {
                        for (const [src, tgt] of Object.entries(mappings)) {
                            lines.push(`${src}=${tgt}`);
                        }
                    }
                    document.getElementById('glossary_list').value = lines.join('\n');
                }
            } catch (e) {
                console.error('Failed to load dictionary:', e);
            }
        }

        async function saveDictionary(quiet) {
            try {
                // Parse glossary lines (source=target format)
                const glossaryLines = document.getElementById('glossary_list').value
                    .split('\n').map(s => s.trim()).filter(Boolean);

                // Get current target language for glossary key
                const targetLang = currentConfig.live_translation?.target_language || 'en';
                const sourceLang = currentConfig.audio?.language || 'en';
                const langPair = `${sourceLang}_to_${targetLang}`;

                const glossary = {};
                if (glossaryLines.length > 0) {
                    glossary[langPair] = {};
                    for (const line of glossaryLines) {
                        const eqIdx = line.indexOf('=');
                        if (eqIdx > 0) {
                            const src = line.substring(0, eqIdx).trim();
                            const tgt = line.substring(eqIdx + 1).trim();
                            if (src && tgt) {
                                glossary[langPair][src] = tgt;
                            }
                        }
                    }
                }

                const resp = await fetch('/api/dictionary', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ dictionary: { glossary } })
                });
                const data = await resp.json();
                if (data.success) {
                    if (!quiet) showAlert('Dictionary saved!', 'success');
                    markSectionClean('dictionary');
                } else {
                    showAlert('Failed to save dictionary: ' + (data.error || ''), 'error');
                }
            } catch (e) {
                showAlert('Failed to save dictionary: ' + e.message, 'error');
            }
        }

        // Save all settings to server (model config + audio/VAD/performance settings)
        async function saveSettings(quiet) {
            try {
                // 1. Build and save model configuration
                const modelType = document.getElementById('live_model_type').value;
                const liveModel = { type: 'whisper' }; // Base type is whisper

                if (modelType === 'whisper') {
                    liveModel.backend = 'whisper';
                    liveModel.whisper = {
                        model: document.getElementById('live_whisper_model_select').value
                    };
                } else if (modelType === 'faster_whisper') {
                    // Faster Whisper uses whisper type with backend flag
                    liveModel.backend = 'faster-whisper';
                    liveModel.whisper = {
                        model: document.getElementById('live_faster_whisper_model_select').value
                    };
                } else if (modelType === 'downloaded') {
                    const downloadedPath = document.getElementById('live_downloaded_model_select').value;

                    if (!downloadedPath) {
                        showAlert('Please select a downloaded model', 'error');
                        return;
                    }

                    // Determine if HuggingFace or custom based on path format
                    if (downloadedPath.includes('--')) {
                        liveModel.type = 'huggingface';
                        liveModel.huggingface = {
                            model_id: downloadedPath,
                            use_flash_attention: false
                        };
                    } else {
                        liveModel.type = 'custom';
                        liveModel.custom = {
                            model_path: downloadedPath,
                            model_type: 'custom'
                        };
                    }
                }

                // Get current file model config (don't change it)
                const currentResponse = await fetch('/api/models/manager');
                const currentData = await currentResponse.json();

                if (!currentData.success) {
                    showAlert('Error loading current model configuration', 'error');
                    return;
                }

                // Save model config
                const modelResponse = await fetch('/api/models/manager', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        live_model: liveModel,
                        file_transcription_model: currentData.file_transcription_model
                    })
                });

                const modelData = await modelResponse.json();
                if (!modelData.success) {
                    showAlert('Error saving model config: ' + modelData.error, 'error');
                    return;
                }

                // 2. Build and save audio/VAD/performance settings
                const settings = {
                    audio: {
                        // Empty means the list has nothing to choose; undefined is not sent
                        default_microphone: document.getElementById('audio_device').value || undefined,
                        energy_threshold: parseInt(document.getElementById('energy_threshold').value),
                        phrase_timeout: parseFloat(document.getElementById('phrase_timeout').value),
                        language: document.getElementById('live_language').value,
                        same_output_threshold: parseInt(document.getElementById('same_output_threshold').value),
                        early_release_passes: parseInt(document.getElementById('early_release_passes').value),
                        fuzzy_duplicate_threshold: parseFloat(document.getElementById('fuzzy_duplicate_threshold').value),
                        min_words: parseInt(document.getElementById('min_words').value),
                        loudness_normalization: {
                            enabled: document.getElementById('loudness_normalization').checked
                        }
                    },
                    vad: {
                        enabled: document.getElementById('vad_enabled').checked,
                        threshold: parseFloat(document.getElementById('vad_threshold').value)
                    },
                    speech_type_detection: {
                        method: document.getElementById('std_enabled').checked ? 'panns' : 'whisper',
                        music_prob_threshold: parseFloat(document.getElementById('music_prob_threshold').value),
                        smoothing_window: parseInt(document.getElementById('smoothing_window').value),
                        device: document.getElementById('panns_device').value,
                        transcribe_detected_music: document.getElementById('transcribe_detected_music').checked
                    },
                    performance: {
                        use_gpu: document.getElementById('use_gpu').checked
                    },
                    whisper_decoding: {
                        live_transcription: {
                            beam_size: parseInt(document.getElementById('beam_size').value),
                            best_of: 1,  // Keep fixed at 1 for live
                            temperature: 0.0,  // Locked: nonzero prevents segment finalization in live mode
                            condition_on_previous_text: false,  // Keep fixed at false for live
                            compression_ratio_threshold: parseFloat(document.getElementById('compression_ratio').value),
                            logprob_threshold: parseFloat(document.getElementById('logprob_threshold').value),
                            no_speech_threshold: parseFloat(document.getElementById('no_speech_threshold').value)
                        }
                    },
                    corrections: {
                        enabled: document.getElementById('corrections_enabled').checked,
                        confidence_threshold: parseFloat(document.getElementById('confidence_threshold').value),
                        confidence_highlighting: document.getElementById('confidence_highlighting').checked,
                    },
                    custom_dictionary: {
                        file: "custom_dictionary.json",
                        nllb_glossary_enabled: document.getElementById('nllb_glossary_enabled').checked
                    }
                };

                const response = await fetch('/api/config', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(settings)
                });

                const data = await response.json();
                if (data.success) {
                    // Reload model config and status
                    loadLiveModelConfig();
                    loadModelStatus();
                    showAlert('All settings saved successfully!', 'success');
                    currentConfig = data.config;
                    markSectionClean('settings');
                    if (window.refreshSysreqBanner) window.refreshSysreqBanner();
                } else {
                    showAlert('Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error: ' + error.message, 'error');
            }
        }
