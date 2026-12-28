
        // Which engine is named in the status card. Whisper only when a Whisper
        // method is actually selected — the previous test was "not NLLB", which
        // labelled every MADLAD session "Whisper Model".
        function modelLabelForMethod(method, remoteActive) {
            if (method === 'whisper_translate' || method === 'whisper_forced_lang') return 'Whisper Model';
            if (method === 'llm') return remoteActive ? 'Local LLM' : 'LLM Model';
            if (method === 'madlad') return remoteActive ? 'Local Model' : 'MADLAD Model';
            if (method === 'nllb') return remoteActive ? 'Local Model' : 'NLLB Model';
            return remoteActive ? 'Local Model' : 'Model';
        }

        // The endpoint is stored host:port ("192.168.2.52:8080"); a bare host:port
        // is treated as a path by the browser, so it needs a scheme. Opens the
        // remote's translation page rather than its root: the reason to go there
        // is its model, prompt and translation status, not its caption view.
        function normaliseRemoteUrl(endpoint) {
            const ep = String(endpoint || '').trim();
            if (!ep) return '';
            const base = (/^https?:\/\//i.test(ep) ? ep : 'http://' + ep).replace(/\/+$/, '');
            return base + '/translation';
        }

        function openRemoteUI() {
            if (!remoteEndpointUrl) {
                showAlert('No remote translation endpoint is configured.', 'warning');
                return;
            }
            window.open(remoteEndpointUrl, '_blank', 'noopener');
        }

        // ---- LLM translation -------------------------------------------------

        // Cached GGUF listing: {repo: [file, ...]}, so changing repo repopulates the
        // quantisation dropdown without another round trip.
        let llmGgufModels = {};
        let llmLocalAvailable = null;   // null = not probed yet

        function onLlmProviderChange() {
            const local = document.getElementById('llm_provider').value === 'local';
            document.getElementById('llm_local_fields').style.display = local ? '' : 'none';
            document.getElementById('llm_endpoint_fields').style.display = local ? 'none' : '';
            // Absent llama-cpp-python is not an error — it degrades to the NMT
            // model — but the operator has to be told, or a service silently
            // captions with the wrong engine.
            document.getElementById('llm_unavailable_notice').style.display =
                (local && llmLocalAvailable === false) ? '' : 'none';
            refreshLlmPromptStyleNotice();  // the name "auto" reads differs per provider
        }

        function onLlmGgufRepoChange(selectFile) {
            const repo = document.getElementById('llm_gguf_repo').value;
            const sel = document.getElementById('llm_gguf_file');
            const files = llmGgufModels[repo] || [];
            // /api/models/gguf-list returns {name, size_bytes} objects, not
            // strings. Rendering the object put "[object Object]" in the option
            // VALUE as well as its label, so saving wrote that into
            // llm.gguf_file and the local model silently stopped resolving.
            sel.innerHTML = files.length
                ? files.map(f => `<option value="${escapeHtml(f.name)}">${escapeHtml(f.name)}` +
                    (f.size_bytes ? ` — ${(f.size_bytes / 1e9).toFixed(1)} GB` : '') + '</option>').join('')
                : '<option value="">No files found</option>';
            // Keep a configured file visible even when it isn't in this repo, so
            // a stale or broken setting is named on screen instead of silently
            // switching to whatever happens to be first.
            if (selectFile && !files.some(f => f.name === selectFile)) {
                const missing = document.createElement('option');
                missing.value = selectFile;
                missing.textContent = selectFile + ' (not downloaded)';
                sel.insertBefore(missing, sel.firstChild);
            }
            if (selectFile) sel.value = selectFile;
            refreshLlmPromptStyleNotice();  // "auto" reads the repo/file name
        }

        async function loadLlmModels(selectRepo, selectFile) {
            try {
                const r = await fetch('/api/models/gguf-list');
                const data = await r.json();
                llmLocalAvailable = data.runtime_available === true;
                llmGgufModels = {};
                (data.models || []).forEach(m => { llmGgufModels[m.repo] = m.files || []; });
                const repos = Object.keys(llmGgufModels);
                const sel = document.getElementById('llm_gguf_repo');
                sel.innerHTML = repos.length
                    ? repos.map(r2 => `<option value="${escapeHtml(r2)}">${escapeHtml(r2)}</option>`).join('')
                    : '<option value="">No GGUF models downloaded</option>';
                if (selectRepo && repos.includes(selectRepo)) sel.value = selectRepo;
                onLlmGgufRepoChange(selectFile);
                onLlmProviderChange();
            } catch (e) {
                console.error('Failed to load GGUF models:', e);
            }
        }

        // Translating one real sentence is the only check that means anything: it
        // catches an unreachable endpoint, a wrong model name, and — the failure
        // that cost a service — a reasoning model that narrates instead of
        // answering, which no connectivity probe would reveal.
        async function testLlmConnection() {
            const btn = document.getElementById('llm_test_btn');
            const out = document.getElementById('llm_test_result');
            btn.disabled = true;
            btn.textContent = 'Testing...';
            out.style.display = 'block';
            out.style.background = 'var(--bg-tertiary)';
            out.style.border = '1px solid var(--border)';
            out.innerHTML = 'Loading the model and translating a test caption. A cold start can take a minute.';
            try {
                const r = await fetch('/api/translate/llm-test', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(collectLlmSettings())
                });
                const data = await r.json();
                const ok = data.success && data.accepted;
                out.style.background = ok ? 'var(--success-bg, var(--bg-tertiary))' : 'var(--warning-bg)';
                out.style.border = '1px solid ' + (ok ? 'var(--success, var(--border))' : 'var(--warning)');
                let html = '';
                if (!data.success) {
                    html = `<strong>Failed:</strong> ${escapeHtml(data.error || 'unknown error')}`;
                } else {
                    html = `<strong>${escapeHtml(data.source || '')}</strong><br>` +
                           `→ ${escapeHtml(data.translation || data.raw || '(no output)')}`;
                    if (data.elapsed_ms != null) html += `<br><span style="color: var(--text-secondary);">${data.elapsed_ms} ms</span>`;
                    if (!data.accepted) {
                        html += `<br><span style="color: #ffcc00;">Rejected by validation (${escapeHtml(data.reason || 'unusable output')}) — captions would fall back to the NMT model.</span>`;
                    }
                    if (data.reasoning_model) {
                        html += `<br><span style="color: #ffcc00;">This model appears to emit its reasoning. Measured against a real service, such a model returned "Okay, let's tackle this translation request…" for every caption. Choose a non-reasoning instruct model.</span>`;
                    }
                }
                out.innerHTML = html;
            } catch (e) {
                out.style.background = 'var(--warning-bg)';
                out.innerHTML = `<strong>Failed:</strong> ${escapeHtml(e.message || String(e))}`;
            } finally {
                btn.disabled = false;
                btn.textContent = 'Test Translation';
            }
        }

        // ---- system prompt ---------------------------------------------------

        // The box holds the real prompt. An empty stored value means "use the
        // built-in one", so the built-in text is loaded into the field instead of
        // leaving the operator to tune a prompt they cannot see. Only the
        // "Translate into <language>." line is added at send time, because it is
        // derived from the target language rather than typed.
        let llmDefaultPrompt = '';

        async function loadDefaultPrompt() {
            if (llmDefaultPrompt) return llmDefaultPrompt;
            try {
                const data = await fetch('/api/translate/llm-prompt').then(r => r.json());
                llmDefaultPrompt = data.default_template || '';
            } catch (e) { /* leave empty; the backend falls back to the built-in */ }
            return llmDefaultPrompt;
        }

        async function resetLlmPrompt() {
            const text = await loadDefaultPrompt();
            if (!text) {
                showAlert('Could not load the default prompt.', 'error');
                return;
            }
            document.getElementById('llm_system_prompt').value = text;
            markDirty();
            showAlert('Default prompt restored — Save Settings to apply it.', 'success');
        }

        function clearLlmPrompt() {
            document.getElementById('llm_system_prompt').value = '';
            markDirty();
            showAlert('Prompt cleared — the built-in prompt will be used. Save Settings to apply.', 'success');
        }

        // Which format the caption will actually be sent in, resolving "auto" the way
        // the server does. Only a hint — stt/llm_translate.resolve_prompt_style is the
        // one that decides — but the operator has to see that picking a TranslateGemma
        // silenced the prompt box, and seeing it after a save is too late.
        function resolvedLlmPromptStyle() {
            const style = document.getElementById('llm_prompt_style').value;
            if (style === 'chat' || style === 'translategemma') return style;
            const local = document.getElementById('llm_provider').value === 'local';
            const name = (local
                ? document.getElementById('llm_gguf_repo').value + ' ' + document.getElementById('llm_gguf_file').value
                : document.getElementById('llm_model').value).toLowerCase().replace(/[\s_/.]+/g, '-');
            return name.includes('translategemma') || name.includes('translate-gemma')
                ? 'translategemma' : 'chat';
        }

        // Split from the handler because applyLlmSettings() calls it while loading the
        // saved settings, and marking the form dirty there would offer to save a
        // change the operator never made.
        function refreshLlmPromptStyleNotice() {
            const inert = resolvedLlmPromptStyle() === 'translategemma';
            document.getElementById('llm_prompt_inert_notice').style.display = inert ? '' : 'none';
            document.getElementById('llm_system_prompt').style.opacity = inert ? '0.5' : '';
        }

        function onLlmPromptStyleChange() {
            refreshLlmPromptStyleNotice();
            markDirty();
        }

        // The Context Window slider edits whichever engine is selected: the LLM has its
        // own setting (default 1), the NLLB/MADLAD models keep the top-level one.
        function showContextWindowFor(method) {
            const llm = (currentSettings && currentSettings.llm) || {};
            const value = method === 'llm'
                ? (llm.context_window ?? 1)
                : ((currentSettings && currentSettings.context_window) ?? 1);
            document.getElementById('context_window').value = value;
            document.getElementById('contextWindowValue').textContent = value;
        }

        function collectLlmSettings() {
            const llmContext = document.getElementById('translation_method').value === 'llm'
                ? {context_window: parseInt(document.getElementById('context_window').value, 10)} : {};
            return {
                ...llmContext,
                provider: document.getElementById('llm_provider').value,
                prompt_style: document.getElementById('llm_prompt_style').value,
                endpoint: document.getElementById('llm_endpoint').value.trim(),
                model: document.getElementById('llm_model').value.trim(),
                api_key: document.getElementById('llm_api_key').value,
                gguf_repo: document.getElementById('llm_gguf_repo').value,
                gguf_file: document.getElementById('llm_gguf_file').value,
                n_gpu_layers: document.getElementById('llm_n_gpu_layers').value.trim() || 'auto',
                n_ctx: parseInt(document.getElementById('llm_n_ctx').value, 10),
                system_prompt: document.getElementById('llm_system_prompt').value,
                max_tokens: parseInt(document.getElementById('llm_max_tokens').value, 10),
                timeout_ms: parseInt(document.getElementById('llm_timeout_ms').value, 10),
                fallback: document.getElementById('llm_fallback').value,
                retry_on_reject: document.getElementById('llm_retry_on_reject').checked
            };
        }

        function applyLlmSettings(llm) {
            if (!llm) llm = {};
            document.getElementById('llm_provider').value = llm.provider === 'endpoint' ? 'endpoint' : 'local';
            document.getElementById('llm_prompt_style').value =
                ['chat', 'translategemma'].includes(llm.prompt_style) ? llm.prompt_style : 'auto';
            document.getElementById('llm_endpoint').value = llm.endpoint || '';
            document.getElementById('llm_model').value = llm.model || '';
            document.getElementById('llm_api_key').value = llm.api_key || '';
            document.getElementById('llm_n_gpu_layers').value = (llm.n_gpu_layers === undefined || llm.n_gpu_layers === '') ? 'auto' : llm.n_gpu_layers;
            document.getElementById('llm_system_prompt').value = llm.system_prompt || '';
            // Unrecognised (or absent) resolves to 'nmt', matching resolve_fallback()
            // server-side — the reading under which a declined caption still translates.
            document.getElementById('llm_fallback').value = llm.fallback === 'skip' ? 'skip' : 'nmt';
            // Absent means on: the default is true, so only an explicit false unticks it.
            document.getElementById('llm_retry_on_reject').checked = llm.retry_on_reject !== false;
            const setRange = (id, labelId, value, fallback) => {
                const v = (value === undefined || value === null || value === '') ? fallback : value;
                document.getElementById(id).value = v;
                document.getElementById(labelId).textContent = v;
            };
            setRange('llm_n_ctx', 'llmNCtxValue', llm.n_ctx, 2048);
            setRange('llm_max_tokens', 'llmMaxTokensValue', llm.max_tokens, 160);
            setRange('llm_timeout_ms', 'llmTimeoutValue', llm.timeout_ms, 8000);
            const promptEl = document.getElementById('llm_system_prompt');
            if (!(llm.system_prompt || '').trim()) {
                // Nothing stored means the built-in prompt is in use — show it,
                // rather than an empty box that hides what the model is told.
                loadDefaultPrompt().then(text => {
                    if (!promptEl.value.trim()) promptEl.value = text;
                });
            }
            loadLlmModels(llm.gguf_repo, llm.gguf_file);
        }

        // CTranslate2 uses its own int8 quantization, so fp16 is ignored when it's
        // on — keep them mutually exclusive (int8 xor fp16).
        function syncCt2Fp16() {
            const ct2 = document.getElementById('translation_use_ctranslate2');
            const fp16 = document.getElementById('translation_use_fp16');
            if (!ct2 || !fp16) return;
            if (ct2.checked) { fp16.checked = false; fp16.disabled = true; }
            else { fp16.disabled = false; }
        }
