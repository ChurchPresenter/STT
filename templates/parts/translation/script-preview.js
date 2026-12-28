        let availableLanguages = {};
        let availableLanguagesByMethod = {};
        let currentSettings = {};
        let lastRemoteModel = '';
        // Which sections have unsaved edits. This panel holds two independent
        // save targets — translation settings and TTS settings, different
        // endpoints — so a single boolean let the bar's Save clear a TTS edit
        // it had never sent anywhere.
        const dirtySections = new Set();

        function sectionOf(target) {
            return (target && target.closest && target.closest('#tts-settings-section'))
                ? 'tts' : 'translation';
        }

        function refreshUnsavedBar() {
            document.getElementById('unsaved-bar')
                .classList.toggle('is-visible', dirtySections.size > 0);
        }

        function markDirty(event) {
            if (event && event.target && event.target.closest('[data-not-saved]')) return;  // a search box, not a setting
            dirtySections.add(sectionOf(event && event.target));
            refreshUnsavedBar();
        }

        function markClean() {
            dirtySections.clear();
            refreshUnsavedBar();
        }

        // Each saver clears only what it actually saved, so saving one section
        // can't dismiss the other's pending edit.
        function markSectionClean(section) {
            dirtySections.delete(section);
            refreshUnsavedBar();
        }

        // The bar promises to save whatever is unsaved, so it has to cover both
        // endpoints. Only the sections actually edited are sent: re-posting
        // untouched translation settings could overwrite a change made from
        // another browser, or one Machine A pushed to us.
        async function saveDirtySections() {
            const sections = [...dirtySections];
            if (!sections.length) return;
            if (sections.includes('translation')) await saveSettings(true);
            if (sections.includes('tts')) await saveTTSSettings(true);
            // One message for one press, however many endpoints were involved.
            if (!dirtySections.size) showAlert('Settings saved!', 'success');
        }
        unsavedGuard.add({ dirty: () => dirtySections.size > 0, save: saveDirtySections });

        // Socket.IO connection for real-time preview
        const socket = io.connect(window.location.origin, {
            transports: ['websocket', 'polling']
        });

        // Listen for translation updates
        socket.on('translation_update', (data) => {
            updateTranslationPreview(data);
        });

        // Handle clean language switch — update status display
        socket.on('language_switched', (data) => {
            checkStatus();
            showAlert(`Switched to ${data.language_name}. New segments will use the new language.`, 'success');
        });

        // Also listen for transcription updates (for original text when translation disabled)
        socket.on('transcription_update', (data) => {
            updateOriginalPreview(data);
        });

        function updateTranslationPreview(data) {
            const originalDiv = document.getElementById('preview_original');
            const translatedDiv = document.getElementById('preview_translated');

            // Build original text from segments
            let originalHTML = '';
            if (data.segments && data.segments.length > 0) {
                originalHTML = data.segments.map(s => s.original_text || '').join(' ');
            }
            if (data.in_progress && data.in_progress.original_text) {
                if (originalHTML) originalHTML += ' ';
                originalHTML += `<span class="in-progress">${data.in_progress.original_text}</span>`;
            }

            // Build translated text from segments
            let translatedHTML = '';
            if (data.segments && data.segments.length > 0) {
                translatedHTML = data.segments.map(s => s.translated_text || '').join(' ');
            }
            if (data.in_progress && data.in_progress.translated_text) {
                if (translatedHTML) translatedHTML += ' ';
                translatedHTML += `<span class="in-progress">${data.in_progress.translated_text}</span>`;
            }

            // Update display
            if (originalHTML) {
                originalDiv.innerHTML = originalHTML;
            } else {
                originalDiv.innerHTML = '<span class="preview-empty">No transcription yet...</span>';
            }

            if (translatedHTML) {
                translatedDiv.innerHTML = translatedHTML;
            } else if (data.segments && data.segments.length > 0) {
                translatedDiv.innerHTML = '<span class="preview-empty">Translation in progress...</span>';
            } else {
                translatedDiv.innerHTML = '<span class="preview-empty">Enable translation to see translations...</span>';
            }

            // Auto-scroll to bottom
            originalDiv.parentElement.scrollTop = originalDiv.parentElement.scrollHeight;
            translatedDiv.parentElement.scrollTop = translatedDiv.parentElement.scrollHeight;
        }

        function updateOriginalPreview(data) {
            // Only update original if translation is disabled (otherwise translation_update handles it)
            if (currentSettings.enabled) return;

            const originalDiv = document.getElementById('preview_original');
            let originalHTML = '';

            if (data.segments && data.segments.length > 0) {
                originalHTML = data.segments.map(s => s.text || '').join(' ');
            }
            if (data.in_progress_segment && data.in_progress_segment.text) {
                if (originalHTML) originalHTML += ' ';
                originalHTML += `<span class="in-progress">${data.in_progress_segment.text}</span>`;
            }

            if (originalHTML) {
                originalDiv.innerHTML = originalHTML;
            } else {
                originalDiv.innerHTML = '<span class="preview-empty">Start transcription to see preview...</span>';
            }

            originalDiv.parentElement.scrollTop = originalDiv.parentElement.scrollHeight;
        }

        // Load settings on page load
        document.addEventListener('DOMContentLoaded', async () => {
            await loadNLLBModels();
            loadSettings();
            checkStatus();
            // Poll status every 3 seconds
            setInterval(checkStatus, 3000);

            // Unsaved changes detection
            const panel = document.querySelector('.settings-panel');
            panel.addEventListener('input', markDirty);
            panel.addEventListener('change', markDirty);
        });

        async function loadNLLBModels(method, selectModelId) {
            // Populate the translation-model dropdown for the active engine,
            // re-selecting selectModelId if it's present in the new list.
            method = method || document.getElementById('translation_method').value;
            const isMadlad = method === 'madlad';
            const endpoint = isMadlad ? '/api/models/madlad-list' : '/api/models/nllb-list';
            const label = isMadlad ? 'MADLAD' : 'NLLB';
            try {
                const response = await fetch(endpoint);
                const data = await response.json();

                const modelSelect = document.getElementById('translation_model');
                const modelHint = document.getElementById('model_hint');
                modelSelect.innerHTML = '';

                // "None" is a real choice: it keeps no translation model in memory.
                const noneOption = document.createElement('option');
                noneOption.value = '';
                noneOption.textContent = 'None — captions stay untranslated';
                modelSelect.appendChild(noneOption);

                if (data.success && data.models) {
                    // Filter only downloaded models
                    const downloadedModels = data.models.filter(m => m.downloaded);

                    if (downloadedModels.length === 0) {
                        noneOption.textContent = 'None — no ' + label + ' models downloaded';
                        modelHint.textContent = 'Download ' + label + ' models from the Model Manager page';
                        modelHint.style.color = 'var(--danger)';
                    } else {
                        downloadedModels.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.model_id;
                            // Say when only the CTranslate2 conversion is on disk:
                            // it runs, but the original weights are gone, so an
                            // engine that needs them would fail and the operator
                            // should know why before picking one.
                            const converted = model.converted_only && (model.converted || []).length
                                ? ` (converted, ${model.converted.join(', ')})`
                                : '';
                            option.textContent = (model.name || model.model_id) + converted;
                            modelSelect.appendChild(option);
                        });
                        modelHint.textContent = 'Select from downloaded ' + label + ' models';
                        modelHint.style.color = 'var(--text-muted)';
                        // Re-select the saved model if it's in this engine's list.
                        if (selectModelId && modelSelect.querySelector('option[value="' + CSS.escape(selectModelId) + '"]')) {
                            modelSelect.value = selectModelId;
                        }
                    }
                } else {
                    // Fallback if API fails
                    const option = document.createElement('option');
                    option.value = isMadlad ? 'google/madlad400-3b-mt' : 'facebook/nllb-200-distilled-600M';
                    option.textContent = isMadlad ? 'MADLAD-400 3B' : 'NLLB-200 Distilled 600M';
                    modelSelect.appendChild(option);
                }
            } catch (error) {
                console.error('Error loading ' + label + ' models:', error);
                // Fallback
                const modelSelect = document.getElementById('translation_model');
                modelSelect.innerHTML = isMadlad
                    ? '<option value="google/madlad400-3b-mt">MADLAD-400 3B</option>'
                    : '<option value="facebook/nllb-200-distilled-600M">NLLB-200 Distilled 600M</option>';
            }
        }
