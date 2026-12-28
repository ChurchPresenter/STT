        const socket = io.connect();
        let currentSessionId = null;
        let selectedFile = null;
        let transcriptionText = '';
        let selectedFormat = 'txt';
        let currentSegments = null;  // Store segments for format switching
        let currentFormat = 'txt';   // Track currently displayed format
        let currentTranslatedSegments = null;  // Store translated segments
        let translationText = '';  // Store formatted translation text
        let wordHighlightingConfig = null;  // Store word highlighting configuration
        let currentFilename = '';  // Store original filename for HTML title

        const dropzone = document.getElementById('dropzone');
        const fileInput = document.getElementById('fileInput');
        const fileInfo = document.getElementById('fileInfo');
        const uploadBtn = document.getElementById('transcribeBtn');

        // Toggle translation settings visibility
        function updateTranslationUI() {
            const checked = document.getElementById('ft_translate').checked;
            document.getElementById('translation_settings').style.display = checked ? 'block' : 'none';
            updateTranscribeButtonText();
        }

        // Update transcribe button text based on translation setting
        function updateTranscribeButtonText() {
            const translateEnabled = document.getElementById('ft_translate').checked;
            const btn = document.getElementById('transcribeBtn');
            if (btn) {
                btn.textContent = translateEnabled ? '▶️ Transcribe + Translate' : '▶️ Transcribe';
            }
        }

        function onFtTranslationMethodChange() {
            const method = document.getElementById('ft_translation_method').value;
            const nllbGroup = document.getElementById('ft_nllb_model_group');
            const nllbWarning = document.getElementById('nllb_warning');
            const hint = document.getElementById('ft_translate_hint');

            if (method === 'nllb') {
                nllbGroup.style.display = '';
                if (nllbWarning) nllbWarning.style.display = '';
                if (hint) hint.textContent = 'Uses NLLB-200 model for translation';
            } else {
                nllbGroup.style.display = 'none';
                if (nllbWarning) nllbWarning.style.display = 'none';
                if (method === 'whisper_translate') {
                    if (hint) hint.textContent = 'Whisper translates audio directly to English (official feature)';
                    // Force English target
                    const targetSelect = document.getElementById('ft_translate_to');
                    if (targetSelect.value !== 'en') {
                        targetSelect.value = 'en';
                    }
                } else {
                    if (hint) hint.textContent = 'Experimental: Whisper outputs in the target language. Quality varies.';
                }
            }
        }

        // Check if NLLB translation model is downloaded
        async function checkNLLBModelStatus() {
            try {
                const response = await fetch('/api/models/nllb-status');
                const data = await response.json();

                const warningEl = document.getElementById('nllb_warning');
                if (warningEl) {
                    if (data.success && data.downloaded) {
                        warningEl.style.display = 'none';
                    } else {
                        warningEl.style.display = 'block';
                    }
                }
            } catch (error) {
                console.error('Error checking NLLB status:', error);
            }
        }

        // Load available translation models (NLLB)
        async function loadTranslationModels(selectedModel = null) {
            const select = document.getElementById('ft_translation_model');
            if (!select) return;

            try {
                const response = await fetch('/api/models/nllb-list');
                const data = await response.json();

                select.innerHTML = '';

                if (data.success && data.models) {
                    const downloadedModels = data.models.filter(m => m.downloaded);
                    if (downloadedModels.length > 0) {
                        downloadedModels.forEach(m => {
                            const option = document.createElement('option');
                            option.value = m.model_id;
                            option.textContent = `${m.name} (${m.size})`;
                            if (selectedModel && m.model_id === selectedModel) {
                                option.selected = true;
                            }
                            select.appendChild(option);
                        });
                    } else {
                        select.innerHTML = '<option value="">No models downloaded - visit Model Manager</option>';
                    }
                } else {
                    select.innerHTML = '<option value="">Error loading models</option>';
                }
            } catch (error) {
                console.error('Error loading translation models:', error);
                select.innerHTML = '<option value="">Error loading models</option>';
            }
        }



        // Load settings from server
        async function loadSettings() {
            try {
                const response = await fetch('/api/file-transcription/settings');
                const data = await response.json();

                if (data.success) {
                    const s = data.settings;
                    document.getElementById('ft_use_gpu').checked = s.use_gpu !== false;
                    document.getElementById('ft_language').value = s.language || 'en';

                    // Load translation settings
                    document.getElementById('ft_translate').checked = s.translate_enabled === true;
                    if (s.translate_to) {
                        document.getElementById('ft_translate_to').value = s.translate_to;
                    }
                    // Translation method (shared with live translation config)
                    const ftMethod = s.translation_method || 'nllb';
                    document.getElementById('ft_translation_method').value = ftMethod;
                    onFtTranslationMethodChange();

                    updateTranslationUI();
                    updateTranscribeButtonText();

                    // Load translation models with saved selection
                    await loadTranslationModels(s.translation_model);
                }

                // Check NLLB model status
                checkNLLBModelStatus();
            } catch (error) {
                console.error('Failed to load settings:', error);
            }
        }

        // Load word highlighting configuration
        async function loadWordHighlightingConfig() {
            try {
                const response = await fetch('/api/word-highlighting/words');
                const data = await response.json();
                if (data.success) {
                    wordHighlightingConfig = data;
                    // Update checkbox state based on whether highlighting is enabled and has words
                    const checkbox = document.getElementById('applyWordHighlighting');
                    if (checkbox && data.enabled && data.words && data.words.length > 0) {
                        checkbox.checked = true;
                    }
                }
            } catch (error) {
                console.error('Failed to load word highlighting config:', error);
            }
        }

        // Escape HTML entities for safe display
        // Escape special regex characters
        function escapeRegex(string) {
            return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        }

        // Apply word highlighting to text (client-side version)
        function applyWordHighlightingClient(text) {
            const config = wordHighlightingConfig;
            const applyHighlighting = document.getElementById('applyWordHighlighting')?.checked;

            if (!applyHighlighting || !config || !config.enabled || !config.words || config.words.length === 0) {
                return escapeHtml(text);
            }

            let result = escapeHtml(text);

            // Get list of disabled color groups
            const disabledColors = config.disabled_colors || [];

            for (const entry of config.words) {
                try {
                    const word = entry.word || '';
                    const color = entry.color || '#ffff00';

                    // Skip if this color group is disabled
                    if (disabledColors.includes(color)) {
                        continue;
                    }

                    const flags = entry.case_sensitive ? 'g' : 'gi';

                    // Build pattern with word boundaries (supporting Unicode/Cyrillic)
                    let pattern;
                    if (entry.is_regex) {
                        pattern = new RegExp(`(?<![A-Za-z\\u0400-\\u04FF0-9])(${word})(?![A-Za-z\\u0400-\\u04FF0-9])`, flags);
                    } else {
                        const escaped = escapeRegex(word);
                        pattern = new RegExp(`(?<![A-Za-z\\u0400-\\u04FF0-9])(${escaped})(?![A-Za-z\\u0400-\\u04FF0-9])`, flags);
                    }

                    result = result.replace(pattern, `<span style="color: ${color};">$1</span>`);
                } catch (e) {
                    console.warn('Invalid highlighting pattern:', entry.word, e);
                }
            }

            return result;
        }

        // The language and the translation also go with each upload, so once a file was sent
        // with them they have served their purpose (script-upload.js).
        const uploadGuard = unsavedGuard.track(['ft_language', 'ft_translate', 'ft_translate_to'], () => saveSettings(true));
        const settingsGuard = unsavedGuard.track(
            ['ft_translation_model', 'ft_use_gpu', 'file_model_type', 'file_whisper_model_select',
             'file_faster_whisper_model_select', 'file_downloaded_model_select'],
            () => saveSettings(true));

        // Save settings to server (includes model config)
        async function saveSettings(quiet) {
            const settings = {
                use_gpu: document.getElementById('ft_use_gpu').checked,
                language: document.getElementById('ft_language').value,
                translate_enabled: document.getElementById('ft_translate').checked,
                translate_to: document.getElementById('ft_translate_to').value,
                translation_model: document.getElementById('ft_translation_model').value
            };

            try {
                // Save general settings
                const response = await fetch('/api/file-transcription/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(settings)
                });

                const data = await response.json();
                if (!data.success) {
                    alert('❌ Error: ' + data.error);
                    return;
                }

                // Also save model config
                await saveFileModelConfigSilent();
                uploadGuard.clean();
                settingsGuard.clean();
                if (quiet !== true) alert('✅ Settings saved successfully!');
            } catch (error) {
                alert('❌ Error: ' + error.message);
            }
        }

        // Reload settings from config (includes model config)
        function reloadSettings() {
            uploadGuard.clean();
            settingsGuard.clean();
            loadSettings();
            loadFileModelConfig();
        }

        // Force reset transcription (emergency use)
        async function forceResetTranscription() {
            if (!confirm('⚠️ WARNING: Force reset will forcefully kill the transcription process and reset the state.\n\nThis should only be used if the system is stuck.\n\nAre you sure you want to continue?')) {
                return;
            }

            try {
                alert('🔄 Force resetting transcription...');

                const response = await fetch('/api/transcription/force-reset', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.success) {
                    alert('✅ Transcription reset successfully! Go to Live Transcription to start.');
                } else {
                    alert('❌ Failed to reset: ' + data.error);
                }
            } catch (error) {
                alert('❌ Error resetting transcription: ' + error.message);
            }
        }

        // Load model status from model manager
        async function loadModelStatus() {
            try {
                const response = await fetch('/api/models/manager');
                const data = await response.json();

                if (data.success) {
                    const fileModel = data.file_transcription_model;
                    const statusElement = document.getElementById('ft_model_status');

                    if (fileModel.type === 'whisper') {
                        statusElement.textContent = `Whisper ${fileModel.whisper?.model || 'base'}`;
                    } else if (fileModel.type === 'huggingface') {
                        statusElement.textContent = `HF: ${fileModel.huggingface?.model_id?.split('/')[1] || 'model'}`;
                    } else if (fileModel.type === 'custom') {
                        statusElement.textContent = `Custom: ${fileModel.custom?.model_type || 'whisper'}`;
                    }
                }
            } catch (error) {
                console.error('Error loading model status:', error);
                document.getElementById('ft_model_status').textContent = 'Error';
            }
        }

        // Track current view state for HTML toggle
        let showingHtmlPreview = true;
        let showingTranslationHtmlPreview = true;
