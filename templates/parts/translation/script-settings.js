
        async function loadSettings() {
            try {
                const response = await fetch('/api/translation/settings');
                const data = await response.json();

                if (data.success) {
                    currentSettings = data.settings;
                    // Each engine offers a different language set (NLLB ~200,
                    // MADLAD ~400). Keep both; the picker shows the active one.
                    availableLanguagesByMethod = data.available_languages_by_method
                        || { nllb: data.available_languages || {}, madlad: data.available_languages || {} };
                    availableLanguages = languagesForMethod(currentSettings.translation_method || 'nllb');

                    // Populate language dropdowns
                    populateLanguageDropdowns();

                    // Set form values
                    document.getElementById('trans_enabled').checked = currentSettings.enabled || false;
                    document.getElementById('target_language').value = currentSettings.target_language || 'en';
                    updateTargetLanguageLabel();
                    document.getElementById('source_language').value = currentSettings.source_language || 'auto';
                    document.getElementById('translate_in_progress').checked = currentSettings.translate_in_progress || false;
                    document.getElementById('translation_use_gpu').checked = currentSettings.use_gpu !== false;
                    document.getElementById('translation_use_fp16').checked = currentSettings.use_fp16 === true;
                    document.getElementById('translation_use_ctranslate2').checked = currentSettings.use_ctranslate2 === true;
                    syncCt2Fp16();

                    // Remote translation settings
                    const remoteCfg = currentSettings.remote || {};
                    document.getElementById('remote_translation_enabled').checked = remoteCfg.enabled || false;
                    document.getElementById('remote_translation_endpoint').value = remoteCfg.endpoint || '';
                    document.getElementById('remote_translation_fallback').value = remoteCfg.fallback || 'skip';
                    document.getElementById('remote_sync_dictionary').checked = remoteCfg.sync_dictionary_on_edit !== false;
                    toggleRemoteFields();

                    applyLlmSettings(currentSettings.llm);

                    // Translation method first, then load THAT engine's model list
                    // and re-select the saved model within it.
                    const translationMethod = currentSettings.translation_method || 'nllb';
                    document.getElementById('translation_method').value = translationMethod;
                    // '' means "None — no fallback model"; only an ABSENT key takes the default.
                const modelValue = currentSettings.translation_model === undefined
                    ? 'facebook/nllb-200-distilled-600M' : currentSettings.translation_model;
                    await loadNLLBModels(translationMethod, modelValue);
                    onTranslationMethodChange();

                    // Translation quality settings
                    const genParams = currentSettings.generation_params || {};
                    const numBeams = genParams.num_beams ?? 2;
                    document.getElementById('num_beams').value = numBeams;
                    document.getElementById('numBeamsValue').textContent = numBeams;

                    const lengthPenalty = genParams.length_penalty ?? 1.0;
                    document.getElementById('length_penalty').value = lengthPenalty;
                    document.getElementById('lengthPenaltyValue').textContent = parseFloat(lengthPenalty).toFixed(1);

                    const noRepeat = genParams.no_repeat_ngram_size ?? 0;
                    document.getElementById('no_repeat_ngram_size').value = noRepeat;
                    document.getElementById('noRepeatValue').textContent = noRepeat;

                    const repPenalty = genParams.repetition_penalty ?? 1.0;
                    document.getElementById('repetition_penalty').value = repPenalty;
                    document.getElementById('repPenaltyValue').textContent = parseFloat(repPenalty).toFixed(1);

                    showContextWindowFor(currentSettings.translation_method || 'nllb');

                    // Translation alternatives
                    const altCount = data.translation_count ?? 3;
                    document.getElementById('translation_alternatives').value = altCount;
                    document.getElementById('translationAltsValue').textContent = altCount;

                    // Update language grid selection
                    updateLanguageGrid();
                } else {
                    showAlert('Error loading settings: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error loading settings: ' + error.message, 'error');
            }
        }

        // The language set the given engine offers. Whisper/remote methods reuse
        // the NLLB list (they resolve through the same catalog server-side).
        function languagesForMethod(method) {
            return availableLanguagesByMethod[method]
                || availableLanguagesByMethod.nllb
                || {};
        }

        // Swap the offered languages when the engine changes, preserving the
        // current target/source when the new engine still supports them.
        function switchLanguageSet(method) {
            const newSet = languagesForMethod(method);
            if (newSet === availableLanguages) return;  // no-op when unchanged
            const prevTarget = document.getElementById('target_language').value;
            const prevSource = document.getElementById('source_language').value;
            availableLanguages = newSet;
            populateLanguageDropdowns();

            const targetSelect = document.getElementById('target_language');
            if (newSet[prevTarget]) {
                targetSelect.value = prevTarget;
            } else {
                targetSelect.value = 'en';  // English is in every engine's set
                showAlert("That target language isn't available for this engine — switched to English.", 'warning');
            }
            const sourceSelect = document.getElementById('source_language');
            sourceSelect.value = newSet[prevSource] ? prevSource : 'auto';

            updateTargetLanguageLabel();
            updateLanguageGrid();
        }

        function populateLanguageDropdowns() {
            const targetSelect = document.getElementById('target_language');
            const sourceSelect = document.getElementById('source_language');
            const languageGrid = document.getElementById('language_grid');

            // Clear existing options (except auto for source)
            targetSelect.innerHTML = '';
            sourceSelect.innerHTML = '<option value="auto">Auto (use audio language setting)</option>';
            languageGrid.innerHTML = '';

            // Sort languages alphabetically by name
            const sortedLangs = Object.entries(availableLanguages).sort((a, b) => a[1].localeCompare(b[1]));

            for (const [code, name] of sortedLangs) {
                // Target language dropdown
                const targetOption = document.createElement('option');
                targetOption.value = code;
                targetOption.textContent = name;
                targetSelect.appendChild(targetOption);

                // Source language dropdown
                const sourceOption = document.createElement('option');
                sourceOption.value = code;
                sourceOption.textContent = name;
                sourceSelect.appendChild(sourceOption);

                // Language grid item
                const gridItem = document.createElement('div');
                gridItem.className = 'language-item';
                gridItem.dataset.code = code;
                gridItem.textContent = name;
                gridItem.onclick = () => quickSelectLanguage(code);
                languageGrid.appendChild(gridItem);
            }

            updateLanguageCount(sortedLangs.length);
            filterLanguageGrid();  // re-apply any active search after a rebuild
        }

        // Client-side filter over the (up to ~400) grid items — no server call.
        function filterLanguageGrid() {
            const input = document.getElementById('language_search');
            const q = (input ? input.value : '').trim().toLowerCase();
            let shown = 0;
            document.querySelectorAll('#language_grid .language-item').forEach(item => {
                const hay = (item.textContent + ' ' + (item.dataset.code || '')).toLowerCase();
                const match = !q || hay.includes(q);
                item.style.display = match ? '' : 'none';
                if (match) shown++;
            });
            const empty = document.getElementById('language_grid_empty');
            if (empty) empty.style.display = shown ? 'none' : '';
        }

        function updateLanguageCount(n) {
            const el = document.getElementById('language_count');
            if (el) el.textContent = n ? `${n} languages` : '';
        }

        function updateTargetLanguageLabel() {
            const code = document.getElementById('target_language').value;
            const name = availableLanguages[code] || code;
            const label = document.getElementById('target_language_label');
            if (label) label.textContent = name;
        }

        function updateLanguageGrid() {
            const currentLang = document.getElementById('target_language').value;
            const items = document.querySelectorAll('.language-item');
            items.forEach(item => {
                if (item.dataset.code === currentLang) {
                    item.classList.add('selected');
                } else {
                    item.classList.remove('selected');
                }
            });
        }

        async function quickSelectLanguage(code) {
            document.getElementById('target_language').value = code;
            updateTargetLanguageLabel();
            updateLanguageGrid();

            // If whisper_translate is selected but target changed away from English, revert to NLLB
            const method = document.getElementById('translation_method').value;
            if (method === 'whisper_translate' && code !== 'en') {
                document.getElementById('translation_method').value = 'nllb';
                onTranslationMethodChange();
                showAlert('Switched to NLLB — Whisper Translate only supports English target.', 'warning');
            }

            // If translation is enabled, do a hot switch
            if (document.getElementById('trans_enabled').checked) {
                await hotSwitchLanguage();
            }
        }

        async function saveSettings(quiet) {
            const loading = document.getElementById('loading');
            loading.style.display = 'block';

            const settings = {
                enabled: document.getElementById('trans_enabled').checked,
                target_language: document.getElementById('target_language').value,
                source_language: document.getElementById('source_language').value,
                translate_in_progress: document.getElementById('translate_in_progress').checked,
                translation_method: document.getElementById('translation_method').value,
                translation_model: document.getElementById('translation_model').value,
                use_gpu: document.getElementById('translation_use_gpu').checked,
                use_fp16: document.getElementById('translation_use_fp16').checked,
                use_ctranslate2: document.getElementById('translation_use_ctranslate2').checked,
                generation_params: {
                    num_beams: parseInt(document.getElementById('num_beams').value),
                    length_penalty: parseFloat(document.getElementById('length_penalty').value),
                    no_repeat_ngram_size: parseInt(document.getElementById('no_repeat_ngram_size').value),
                    repetition_penalty: parseFloat(document.getElementById('repetition_penalty').value),
                },
                // One slider, two settings: the LLM keeps its own (llm.context_window).
                ...(document.getElementById('translation_method').value === 'llm'
                    ? {} : {context_window: parseInt(document.getElementById('context_window').value)}),
                llm: collectLlmSettings(),
                remote: {
                    enabled: document.getElementById('remote_translation_enabled').checked,
                    endpoint: document.getElementById('remote_translation_endpoint').value.trim(),
                    fallback: document.getElementById('remote_translation_fallback').value,
                    sync_dictionary_on_edit: document.getElementById('remote_sync_dictionary').checked,
                },
                translation_count: parseInt(document.getElementById('translation_alternatives').value),
            };

            try {
                const response = await fetch('/api/translation/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(settings)
                });

                const data = await response.json();
                if (data.success) {
                    if (!quiet) showAlert('Translation settings saved successfully!', 'success');
                    markSectionClean('translation');
                    checkStatus();
                    if (window.refreshSysreqBanner) window.refreshSysreqBanner();
                    // Machine B may have been reconfigured on its own side while
                    // this page was open; re-read what it reports it is running.
                    if (document.getElementById('remote_translation_enabled').checked) {
                        refreshRemoteBStatus();
                        setTimeout(refreshRemoteBStatus, 2500);
                    }
                } else {
                    showAlert('Error saving settings: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error saving settings: ' + error.message, 'error');
            } finally {
                loading.style.display = 'none';
            }
        }

        async function toggleTranslation() {
            // Just save settings when toggle changes
            await saveSettings();
        }

        async function hotSwitchLanguage() {
            const newLanguage = document.getElementById('target_language').value;

            try {
                const response = await fetch('/api/translation/language', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ target_language: newLanguage })
                });

                const data = await response.json();
                if (data.success) {
                    showAlert(`Switched to ${data.language_name}. Translations will update shortly.`, 'success');
                    checkStatus();
                    updateLanguageGrid();

                    // Update TTS voice/model if auto-switched
                    if (data.tts_voice) {
                        if (data.tts_backend === 'edge') {
                            document.getElementById('tts_edge_lang_filter').value = newLanguage;
                            await loadEdgeVoices(data.tts_voice);
                        } else if (data.tts_backend === 'piper') {
                            await loadPiperModels();
                            const piperSel = document.getElementById('tts_piper_model');
                            if (piperSel) piperSel.value = data.tts_voice;
                        }
                    }
                } else {
                    showAlert('Error switching language: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error switching language: ' + error.message, 'error');
            }
        }
