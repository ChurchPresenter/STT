
        async function loadConfigGgufModels(selectRepo, selectFile) {
            const repoSel = document.getElementById('config_llm_gguf_repo');
            const hint = document.getElementById('config_llm_gguf_hint');
            if (!repoSel) return;
            try {
                const data = await (await fetch('/api/models/gguf-list')).json();
                _ggufModels = {};
                (data.models || []).forEach(m => { _ggufModels[m.repo] = m.files || []; });
                const repos = Object.keys(_ggufModels);
                repoSel.innerHTML = repos.length
                    ? repos.map(r => `<option value="${escapeHtml(r)}">${escapeHtml(r)}</option>`).join('')
                    : '<option value="">No GGUF models downloaded</option>';
                // A configured model that isn't on disk still has to show, or the
                // panel would claim a different model than the one in config.
                if (selectRepo && !repos.includes(selectRepo)) {
                    const missing = document.createElement('option');
                    missing.value = selectRepo;
                    missing.textContent = selectRepo + ' (not downloaded)';
                    repoSel.insertBefore(missing, repoSel.firstChild);
                }
                if (selectRepo) repoSel.value = selectRepo;
                if (hint) {
                    hint.textContent = repos.length
                        ? 'Downloaded on this machine. Get more under 🧠 LLM Translation Models (GGUF) below.'
                        : 'None downloaded yet — get one under 🧠 LLM Translation Models (GGUF) below.';
                    hint.style.color = repos.length ? '' : 'var(--warning)';
                }
                onConfigLlmRepoChange(selectFile);
            } catch (e) {
                console.error('Failed to load GGUF models:', e);
            }
        }

        function onConfigLlmRepoChange(selectFile) {
            const repo = document.getElementById('config_llm_gguf_repo').value;
            const fileSel = document.getElementById('config_llm_gguf_file');
            const files = _ggufModels[repo] || [];
            fileSel.innerHTML = files.length
                ? files.map(f => `<option value="${escapeHtml(f.name)}">${escapeHtml(f.name)}` +
                    (f.size_bytes ? ` — ${(f.size_bytes / 1e9).toFixed(1)} GB` : '') + '</option>').join('')
                : '<option value="">—</option>';
            if (selectFile && !files.some(f => f.name === selectFile)) {
                const missing = document.createElement('option');
                missing.value = selectFile;
                missing.textContent = selectFile + ' (not downloaded)';
                fileSel.insertBefore(missing, fileSel.firstChild);
            }
            if (selectFile) fileSel.value = selectFile;
        }

        function onConfigLlmProviderChange() {
            const local = document.getElementById('config_llm_provider').value === 'local';
            document.getElementById('config_llm_local_group').style.display = local ? '' : 'none';
            document.getElementById('config_llm_endpoint_group').style.display = local ? 'none' : '';
        }

        // How to name the configured LLM. A local provider runs a GGUF file, so
        // the file (not the repo) is what identifies it; an endpoint provider is
        // named by whatever the server calls the model.
        function describeLlm(llm) {
            const local = (llm.provider || 'endpoint') === 'local';
            return {
                name: local ? (llm.gguf_file || llm.gguf_repo || 'no GGUF selected')
                            : (llm.model || 'no model set'),
                // For the summary card's Precision line, which names the runtime...
                backend: local ? 'llama.cpp (GGUF)' : 'remote endpoint',
                // ...and a short form for the in-use row, where the model name is
                // already a .gguf and "(llama.cpp (GGUF))" nests parentheses.
                where: local ? 'local' : 'remote endpoint',
            };
        }

        async function populateTranslationModelDropdown(selectedModel) {
            // updateConfigUI() rebuilds this list on every switch to the
            // Translation context and passes nothing. Without a default, the
            // re-selection below was skipped and the control silently fell to
            // whichever model sorted first — displaying nllb-200-distilled-1.3B
            // on a box configured for madlad400-3b-mt. Saving from that screen
            // then wrote the wrong model into the config.
            if (selectedModel === undefined) {
                const current = document.getElementById('config_translation_model').value;
                selectedModel = current || _configuredTranslationModel;
            }
            try {
                // Both engines' downloaded models are selectable here.
                const [nllbData, madladData] = await Promise.all([
                    fetch('/api/models/nllb-list').then(r => r.json()).catch(() => ({})),
                    fetch('/api/models/madlad-list').then(r => r.json()).catch(() => ({})),
                ]);
                const data = { success: (nllbData.success || madladData.success),
                               models: [...(nllbData.models || []), ...(madladData.models || [])] };
                const select = document.getElementById('config_translation_model');
                select.innerHTML = '';

                // "None" is a real choice, not the absence of one. On an LLM box
                // this model is only a fallback for captions the LLM declines,
                // and it is several GB resident — which on a memory-bound machine
                // is the room a larger LLM needs. Listed first so it is reachable
                // even when models are downloaded.
                const none = document.createElement('option');
                none.value = '';
                none.textContent = 'None — no fallback model';
                select.appendChild(none);

                if (data.success && data.models) {
                    const downloaded = data.models.filter(m => m.downloaded);
                    if (downloaded.length === 0) {
                        none.textContent = 'None — no translation models downloaded';
                    } else {
                        downloaded.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.model_id;
                            option.textContent = model.name || model.model_id;
                            select.appendChild(option);
                        });
                    }
                    // The configured model may not be downloaded on this machine —
                    // an offload box translates elsewhere and keeps no weights. It
                    // still has to appear, and stay selected: dropping it meant the
                    // next Save quietly replaced it with a model that happened to
                    // be present.
                    if (selectedModel && !select.querySelector(`option[value="${selectedModel}"]`)) {  // never for "" — that is the None option
                        const missing = document.createElement('option');
                        missing.value = selectedModel;
                        missing.textContent = (selectedModel.split('/').pop() || selectedModel) + ' (not downloaded)';
                        select.insertBefore(missing, select.firstChild);
                    }
                    if (selectedModel) select.value = selectedModel;
                }
            } catch (error) {
                console.error('Error loading NLLB models:', error);
                document.getElementById('config_translation_model').innerHTML =
                    '<option value="facebook/nllb-200-distilled-600M">NLLB-200 Distilled 600M</option>';
            }
        }

        // CTranslate2 uses its own int8 quantization, so fp16 is ignored when it's
        // on — keep the two mutually exclusive in the UI (int8 xor fp16).
        function syncCt2Fp16(ct2Id, fp16Id) {
            const ct2 = document.getElementById(ct2Id), fp16 = document.getElementById(fp16Id);
            if (!ct2 || !fp16) return;
            if (ct2.checked) { fp16.checked = false; fp16.disabled = true; }
            else { fp16.disabled = false; }
        }

        async function loadTranslationConfig() {
            try {
                const settingsResp = await fetch('/api/translation/settings');
                const settings = await settingsResp.json();

                if (settings.success) {
                    // '' is a deliberate "no fallback model", so only an ABSENT key falls back to
                    // the default — ||-defaulting here wrote the model straight back on the next save.
                    const model = settings.settings.translation_model === undefined
                        ? 'facebook/nllb-200-distilled-600M' : settings.settings.translation_model;
                    _configuredTranslationModel = model;
                    await populateTranslationModelDropdown(model);
                    const s = settings.settings || {};
                    // Derived before the handler runs: it renders the LLM block
                    // from this, and must not re-fetch to do so when the operator
                    // merely flips the method select.
                    const llmCfg = s.llm || {};
                    _activeLlm = describeLlm(llmCfg);
                    document.getElementById('config_llm_provider').value = llmCfg.provider || 'endpoint';
                    document.getElementById('config_llm_endpoint_text').textContent = llmCfg.endpoint || 'not set';
                    document.getElementById('config_llm_endpoint_model').textContent = llmCfg.model || 'not set';
                    // Unrecognised (or absent) resolves to 'nmt', matching resolve_fallback()
                    // server-side; retry defaults to on, so only an explicit false unticks it.
                    document.getElementById('config_llm_fallback').value = llmCfg.fallback === 'skip' ? 'skip' : 'nmt';
                    document.getElementById('config_llm_retry_on_reject').checked = llmCfg.retry_on_reject !== false;
                    onConfigLlmProviderChange();
                    loadConfigGgufModels(llmCfg.gguf_repo || '', llmCfg.gguf_file || '');
                    document.getElementById('config_translation_method').value = s.translation_method || 'nllb';
                    document.getElementById('config_translation_use_gpu').checked = s.use_gpu !== false;
                    document.getElementById('config_use_fp16').checked = s.use_fp16 === true;
                    document.getElementById('config_use_ctranslate2').checked = s.use_ctranslate2 === true;
                    syncCt2Fp16('config_use_ctranslate2', 'config_use_fp16');
                    onConfigTranslationMethodChange();

                    // Update summary — model + precision/backend (the 8/16 state).
                    // On an LLM session none of that applies: the engine is
                    // llama.cpp and the model is a GGUF, so reporting the standby
                    // NMT model's precision here would describe something that is
                    // not running.
                    let modelName, backend;
                    if (s.translation_method === 'llm') {
                        modelName = _activeLlm.name;
                        backend = _activeLlm.backend;
                    } else {
                        modelName = model.split('/').pop() || model;
                        if (s.use_ctranslate2) backend = 'CTranslate2 (' + (s.ct2_compute_type && s.ct2_compute_type !== 'auto' ? s.ct2_compute_type : 'int8') + ')';
                        else backend = s.use_fp16 ? 'fp16' : 'fp32';
                    }
                    document.getElementById('translation_model_summary').innerHTML =
                        `<strong>Model:</strong> ${escapeHtml(modelName)}<br><strong>Precision:</strong> ${escapeHtml(backend)}`;
                }
            } catch (error) {
                console.error('Error loading translation config:', error);
            }
        }

        // The NMT model/precision controls describe NLLB and MADLAD. On any other
        // engine they are not what runs, so they are disabled and labelled rather
        // than left looking like the live configuration — the same mistake the
        // status endpoint made when it reported CTranslate2 for a llama.cpp session.
        function onConfigTranslationMethodChange() {
            const method = document.getElementById('config_translation_method').value;
            const isNmt = method === 'nllb' || method === 'madlad';
            // An LLM session still loads an NMT model: _translate_via_llm() returns
            // None on a timeout or a caption that fails validation, and the NLLB or
            // MADLAD model translates it instead. So these controls are live on an
            // LLM session — they choose the model that covers for it. They were
            // disabled here, which contradicted the very notice below telling the
            // operator that they configure the fallback.
            //
            // Whisper is the genuinely inert case: it reuses the transcription
            // model and loads no translation model at all.
            const loadsNmt = isNmt || method === 'llm';
            ['config_translation_model', 'config_translation_use_gpu',
             'config_use_fp16', 'config_use_ctranslate2'].forEach(id => {
                const el = document.getElementById(id);
                if (!el) return;
                el.disabled = !loadsNmt;
                el.closest('.form-group').style.opacity = loadsNmt ? '' : '0.55';
            });
            if (loadsNmt) syncCt2Fp16('config_use_ctranslate2', 'config_use_fp16');

            // Name the control for what it is on this engine. Left as
            // "Translation Model" on an LLM session, it read as the model doing
            // the translating, so a box captioning through a GGUF appeared to be
            // running MADLAD.
            const label = document.getElementById('config_translation_model_label');
            const hint = document.getElementById('config_translation_model_hint');
            if (method === 'llm') {
                label.textContent = 'Fallback model (NLLB/MADLAD)';
                hint.textContent = 'Runs only when the LLM times out or returns a caption that fails validation.';
            } else {
                label.textContent = 'Translation Model';
                hint.textContent = isNmt
                    ? 'Select from downloaded NLLB & MADLAD models'
                    : 'Not used — Whisper reuses the transcription model.';
            }

            // The LLM's own model selection, shown only on an LLM session — as is
            // the pair of controls saying when the fallback model is used at all.
            document.getElementById('config_llm_group').style.display =
                method === 'llm' ? '' : 'none';
            document.getElementById('config_llm_fallback_group').style.display =
                method === 'llm' ? '' : 'none';

            // Nothing left to say for an LLM session: the model is chosen right
            // below, its hint points at the GGUF downloads, the fallback control
            // is labelled as the fallback, and the note names what is still on
            // the Translation Settings page. Whisper still needs explaining —
            // it is the one engine that loads no translation model at all.
            const notice = document.getElementById('config_translation_not_nmt');
            const text = document.getElementById('config_translation_not_nmt_text');
            if (isNmt || method === 'llm') {
                notice.style.display = 'none';
            } else {
                notice.style.display = '';
                text.innerHTML = 'Translating with <strong>Whisper</strong>, which reuses the transcription model — no separate translation model is loaded, so the settings here are not in use.';
            }
        }

        // What this panel would POST. Split out from the save so it can be read
        // (and tested) without writing to a live server's config.
        function buildTranslationConfigPayload(method, model) {
            // Only the NMT engines need a model chosen here. Requiring one
            // unconditionally made this panel unsavable on a box that translates
            // with an LLM or Whisper and has no NMT model downloaded at all.
            if (!model && (method === 'nllb' || method === 'madlad')) {
                return { error: 'No translation model selected. Download one from the Model Library below.' };
            }
            const payload = {
                translation_method: method,
                use_gpu: document.getElementById('config_translation_use_gpu').checked,
                use_fp16: document.getElementById('config_use_fp16').checked,
                use_ctranslate2: document.getElementById('config_use_ctranslate2').checked
            };
            // Always sent, including "" — omitting it on a falsy value meant the
            // key could never be cleared, so choosing None was silently undone by
            // the next save from this panel.
            payload.translation_model = model || '';
            if (method === 'llm') {
                // The model selection plus the fallback behaviour shown alongside it.
                // The server merges the llm block, so the prompt, token budget,
                // timeouts and API key set on the Translation Settings page survive
                // a save from here.
                const provider = document.getElementById('config_llm_provider').value;
                payload.llm = {
                    provider,
                    fallback: document.getElementById('config_llm_fallback').value,
                    retry_on_reject: document.getElementById('config_llm_retry_on_reject').checked
                };
                if (provider === 'local') {
                    payload.llm.gguf_repo = document.getElementById('config_llm_gguf_repo').value;
                    payload.llm.gguf_file = document.getElementById('config_llm_gguf_file').value;
                }
            }
            return payload;
        }

        async function saveTranslationConfig() {
            const method = document.getElementById('config_translation_method').value;
            const model = document.getElementById('config_translation_model').value;
            const payload = buildTranslationConfigPayload(method, model);
            if (payload.error) {
                showAlert(payload.error, 'error');
                return;
            }
            try {
                const response = await fetch('/api/translation/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await response.json();
                if (data.success) {
                    showAlert('Translation model configuration saved!', 'success');
                    markClean();
                    loadTranslationConfig();
                } else {
                    showAlert('Error saving translation config: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error saving translation config: ' + error.message, 'error');
            }
        }

        function showLoading(show) {
            const loading = document.getElementById('loading');
            const cards = document.querySelectorAll('.settings-card, .model-card');

            if (show) {
                loading.style.display = 'block';
                cards.forEach(card => {
                    card.style.opacity = '0.5';
                    card.style.pointerEvents = 'none';
                });
            } else {
                loading.style.display = 'none';
                cards.forEach(card => {
                    card.style.opacity = '1';
                    card.style.pointerEvents = 'auto';
                });
            }
        }

        function showAlert(message, type) {
            const alert = document.getElementById('alert_message');
            alert.textContent = message;
            alert.className = `alert ${type} show`;
            setTimeout(() => {
                alert.classList.remove('show');
            }, 5000);
        }

        // Model Library Functions
        // Library search + language filter. Works on whatever the active list
        // renders, so no renderer needs to know about it.
        (function () {
            var lang = 'all';
            var box = document.getElementById('lib_search');
            if (!box) return;
            function apply() {
                var q = box.value.trim().toLowerCase();
                document.querySelectorAll('.model-library .model-list .model-item').forEach(function (it) {
                    if (it.classList.contains('model-item--header')) return;
                    var t = (it.textContent || '').toLowerCase();
                    var ok = !q || t.indexOf(q) !== -1;
                    if (ok && lang === 'english') ok = t.indexOf('english') !== -1 && t.indexOf('multilingual') === -1;
                    if (ok && lang === 'multi') ok = t.indexOf('multilingual') !== -1;
                    if (ok) it.removeAttribute('data-filtered-out'); else it.setAttribute('data-filtered-out', '1');
                });
            }
            var busy = false;
            function schedule() {
                if (busy) return;
                busy = true;
                setTimeout(function () { busy = false; apply(); }, 50);
            }
            box.addEventListener('input', apply);
            document.querySelectorAll('[data-lang-filter]').forEach(function (b) {
                b.addEventListener('click', function () {
                    lang = b.getAttribute('data-lang-filter');
                    document.querySelectorAll('[data-lang-filter]').forEach(function (x) {
                        var on = x === b;
                        x.classList.toggle('active', on);
                        x.setAttribute('aria-pressed', on ? 'true' : 'false');
                    });
                    apply();
                });
            });
            // Lists re-render after downloads/refreshes; re-apply (attribute
            // changes from apply() itself are not observed, so no loop).
            var lib = document.querySelector('.model-library');
            if (lib) new MutationObserver(schedule).observe(lib, { childList: true, subtree: true });
        })();
