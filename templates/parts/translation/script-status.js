
        async function clearCache() {
            try {
                const response = await fetch('/api/translation/clear-cache', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();
                if (data.success) {
                    showAlert('Translation cache cleared!', 'success');
                    checkStatus();
                } else {
                    showAlert('Error clearing cache: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error clearing cache: ' + error.message, 'error');
            }
        }

        async function checkStatus() {
            try {
                const response = await pollFetch('/api/translation/status');
                const data = await response.json();

                if (data.success) {
                    // Surface any still-pending pairing request even if this tab
                    // wasn't open (or was on a different page) when the live
                    // socket event fired — the socket emit is fire-and-forget,
                    // so a page opened afterward would otherwise never learn
                    // about it until it expires. Server state is the source of
                    // truth; this poll (every 3s) catches up within one cycle.
                    const pending = (data.pending_pairs && data.pending_pairs[0]) || null;
                    if (pending && _currentPairIP !== pending.ip) {
                        _currentPairIP = pending.ip;
                        document.getElementById('pair_request_ip').textContent = pending.ip;
                        document.getElementById('pair_request_code').textContent = pending.code;
                        document.getElementById('pair_request_banner').style.display = '';
                    } else if (!pending && _currentPairIP) {
                        // No longer pending (expired, confirmed, or denied elsewhere)
                        document.getElementById('pair_request_banner').style.display = 'none';
                        _currentPairIP = null;
                    }

                    // Update status indicator with loading state
                    const indicator = document.getElementById('status_indicator');
                    const statusDot = document.getElementById('status_dot');
                    const statusText = document.getElementById('status_text');

                    if (data.model_loading) {
                        indicator.className = 'status-indicator loading';
                        statusDot.className = 'status-dot loading';
                        statusText.textContent = 'Loading Model...';
                    } else if (data.enabled && data.model_loaded) {
                        indicator.className = 'status-indicator enabled';
                        statusDot.className = 'status-dot';
                        statusText.textContent = 'Enabled';
                    } else if (data.enabled && !data.model_loaded && !data.translation_model
                               && (data.translation_method === 'nllb' || data.translation_method === 'madlad')) {
                        // No model chosen, on an engine that needs one. That is a
                        // configuration to finish, not a load to wait for — the pill
                        // sat at "Initializing..." forever.
                        indicator.className = 'status-indicator disabled';
                        statusDot.className = 'status-dot';
                        statusText.textContent = 'No model selected';
                    } else if (data.enabled && !data.model_loaded) {
                        indicator.className = 'status-indicator loading';
                        statusDot.className = 'status-dot loading';
                        statusText.textContent = 'Initializing...';
                    } else {
                        indicator.className = 'status-indicator disabled';
                        statusDot.className = 'status-dot';
                        statusText.textContent = 'Disabled';
                    }

                    // Update other status info
                    document.getElementById('current_language').textContent = data.target_language_name || '-';
                    // An empty model is a choice ("None"), not a missing answer, so it
                    // is named rather than shown as a dash.
                    const modelId = data.translation_model || '';
                    document.getElementById('current_model').textContent =
                        modelId ? (modelId.split('/').pop() || modelId) : 'None (no fallback)';
                    // Label the engine that is actually running. This read
                    // "anything that isn't NLLB is Whisper", so MADLAD sessions
                    // have been labelled "Whisper Model", and an LLM session
                    // would inherit the same wrong name.
                    document.getElementById('model_label').textContent =
                        modelLabelForMethod(data.translation_method, data.remote_active);
                    document.getElementById('model_loaded_label').textContent = data.remote_active ? 'Remote Model' : 'Model Loaded';

                    // Offering a way through to the machine that is doing the work:
                    // when translation is offloaded, its settings, model and logs
                    // all live over there, and the endpoint was previously only
                    // readable as text.
                    const remoteOpenRow = document.getElementById('remote_open_row');
                    if (data.remote_active && data.remote_endpoint) {
                        remoteEndpointUrl = normaliseRemoteUrl(data.remote_endpoint);
                        document.getElementById('remote_endpoint_text').textContent = data.remote_endpoint;
                        remoteOpenRow.style.display = '';
                    } else {
                        remoteOpenRow.style.display = 'none';
                    }
                    // "Fall back to local translation" silently becomes "skip" when
                    // no local model is on disk, and both look the same on screen.
                    const lfw = document.getElementById('local_fallback_warning');
                    if (lfw) {
                        if (data.local_fallback_ready === false) {
                            lfw.textContent = data.translation_model
                                ? '⚠️ The local translation model is not downloaded, so this would show the ' +
                                  'original text instead. Download it in the Model Manager, or choose ' +
                                  '"Skip translation" so the behaviour matches the setting.'
                                : 'ℹ️ No fallback model is selected, so this behaves the same as ' +
                                  '"Skip translation" — captions stay in the source language while ' +
                                  'Machine B is unreachable.';
                            lfw.style.display = 'block';
                        } else {
                            lfw.style.display = 'none';
                        }
                    }

                    if (data.remote_active && data.remote_reachable === false) {
                        // Known unreachable — skip the proxied round-trips, which would just
                        // time out and misleadingly report "not paired".
                        lastRemoteModel = '';
                        const modelEl = document.getElementById('model_loaded');
                        modelEl.textContent = 'Remote (unreachable — ' +
                            (data.remote_fallback === 'local' ? 'using local fallback' : 'skipping translation') + ')';
                        modelEl.style.color = 'var(--danger)';
                        document.getElementById('pair_status_text').innerHTML =
                            '<span style="color: var(--danger);">Paired, but unreachable</span>';
                    } else if (data.remote_active) {
                        // Only fetch Machine B's status if we're actually paired
                        checkPairedStatus().then(paired => {
                            if (paired) {
                                const modelEl = document.getElementById('model_loaded');
                                if (!lastRemoteModel) {
                                    modelEl.textContent = 'Remote (fetching...)';
                                }
                                modelEl.style.color = 'var(--success)';
                                fetchRemoteModel();
                            } else {
                                lastRemoteModel = '';
                                document.getElementById('model_loaded').textContent = 'Remote (not paired)';
                                document.getElementById('model_loaded').style.color = 'var(--warning)';
                            }
                        });
                    } else {
                        document.getElementById('model_loaded').textContent = data.model_loaded ? 'Yes' : (data.model_loading ? 'Loading...' : 'No');
                        document.getElementById('model_loaded').style.color = '';
                    }
                    document.getElementById('cache_size').textContent = data.cache_size || 0;
                    document.getElementById('transcription_status').textContent =
                        data.is_transcription_running ? 'Running' : 'Stopped';

                    // Grey out local-only settings only when they can never apply
                    // (remote active with fallback="skip"). When fallback="local", keep them
                    // editable at all times so the fallback model can be configured ahead of
                    // an outage, not just discovered missing after one starts.
                    const localRelevant = !data.remote_active || data.remote_fallback === 'local';
                    let tip = '';
                    if (data.remote_active) {
                        tip = data.remote_fallback === 'local'
                            ? (data.remote_reachable === false
                                ? 'Currently in use — remote is unreachable, falling back to local translation'
                                : 'Standing by as fallback — used if remote becomes unreachable')
                            : 'Not used when remote translation is active';
                    }
                    for (const id of ['local_translation_settings', 'local_model_settings']) {
                        const el = document.getElementById(id);
                        if (el) {
                            el.style.opacity = localRelevant ? '' : '0.4';
                            el.style.pointerEvents = localRelevant ? '' : 'none';
                            el.title = tip;
                        }
                    }

                    // Update currentSettings for use in updateOriginalPreview
                    currentSettings.enabled = data.enabled;

                    // Remote clients (Machine B view)
                    const remoteClients = data.remote_clients || [];
                    const remoteRow = document.getElementById('remote_clients_row');
                    if (remoteClients.length > 0) {
                        remoteRow.style.display = '';
                        // Machine B links back to the machines it translates for.
                        // Their port arrives on the heartbeat; before the first one
                        // lands we fall back to 80, which is the default the
                        // installers use.
                        const detail = data.remote_clients_detail || [];
                        const portFor = ip => (detail.find(d => d.ip === ip) || {}).port;
                        document.getElementById('remote_clients_list').innerHTML =
                            remoteClients.map(ip => {
                                const p = portFor(ip);
                                const url = 'http://' + ip + (p && p !== 80 ? ':' + p : '') + '/translation';
                                return `${escapeHtml(ip)} <button type="button" onclick="window.open('${escapeHtml(url)}', '_blank', 'noopener')" title="Open ${escapeHtml(url)}" style="margin-left:6px; padding:1px 8px; font-size:0.75em; background:var(--bg-tertiary); border:1px solid var(--border); border-radius:3px; color:var(--text-primary); cursor:pointer;">Open</button>`;
                            }).join(' ');
                    } else {
                        remoteRow.style.display = 'none';
                    }

                    const trustedClients = data.trusted_clients || [];
                    const trustedRow = document.getElementById('trusted_clients_row');
                    if (trustedClients.length > 0) {
                        trustedRow.style.display = '';
                        const listEl = document.getElementById('trusted_clients_list');
                        // Open sits here as well as on "Translating for", because
                        // this row is the persistent one: a paired machine is
                        // listed whether or not it is currently sending traffic,
                        // and its port is now known durably from pairing.
                        const trustedPorts = data.trusted_client_ports || {};
                        // A machine that has claimed its pairing token can no
                        // longer be impersonated by whatever holds its address —
                        // worth showing, because the upgrade happens on its own.
                        const withToken = data.token_authenticated_clients || [];
                        listEl.innerHTML = trustedClients.map(ip => {
                            const p = trustedPorts[ip];
                            const url = 'http://' + ip + (p && p !== 80 ? ':' + p : '') + '/translation';
                            const lock = withToken.indexOf(ip) >= 0
                                ? ` <span title="Authenticates with a pairing token — its address alone no longer grants access" style="color: var(--success); font-size: 0.8em;">&#128274;</span>`
                                : ` <span title="Recognised by IP address only; it will claim a token the next time it connects" style="color: var(--text-muted); font-size: 0.8em;">&#9679;</span>`;
                            return `${escapeHtml(ip)}${lock} ` +
                                `<button type="button" onclick="window.open('${escapeHtml(url)}', '_blank', 'noopener')" title="Open ${escapeHtml(url)}" style="margin-left:6px; padding:1px 8px; font-size:0.75em; background:var(--bg-tertiary); border:1px solid var(--border); border-radius:3px; color:var(--text-primary); cursor:pointer;">Open</button> ` +
                                `<button type="button" onclick="unpairClient('${escapeHtml(ip)}')" style="margin-left:2px; padding:1px 6px; font-size:0.75em; background:var(--danger-bg); border:1px solid var(--danger); border-radius:3px; color:var(--danger); cursor:pointer;">Unpair</button>`;
                        }).join(' ');
                    } else {
                        trustedRow.style.display = 'none';
                    }

                    // Grey out remote offload if this machine is serving clients (Machine B)
                    const remoteCheckbox = document.getElementById('remote_translation_enabled');
                    const remoteHint = document.getElementById('remote_offload_hint');
                    if (trustedClients.length > 0) {
                        remoteCheckbox.disabled = true;
                        remoteCheckbox.checked = false;
                        document.getElementById('remote_translation_fields').style.display = 'none';
                        if (remoteHint) remoteHint.style.display = '';
                    } else {
                        remoteCheckbox.disabled = false;
                        if (remoteHint) remoteHint.style.display = 'none';
                    }

                    // Paired status is now checked inside the remote_active block above
                }
            } catch (error) {
                console.error('Error checking status:', error);
            }
        }

        // On an LLM session this model does not translate — it covers captions the
        // LLM declines. Left as "Translation Model" it read as the model doing the
        // work, so a box captioning through a GGUF appeared to be running NLLB.
        // Same wording as the Model Manager, so the two pages agree.
        function setModelLabel(method) {
            const label = document.getElementById('translation_model_label');
            const hint = document.getElementById('model_hint');
            if (!label) return;
            if (method === 'llm') {
                label.textContent = 'Fallback model (NLLB/MADLAD)';
                if (hint) {
                    hint.textContent = 'Runs only when the LLM times out or returns a caption that ' +
                        'fails validation. Choose None to keep no fallback weights in memory — those ' +
                        'captions then stay in the source language, and the memory is free for a larger LLM.';
                    hint.style.color = 'var(--text-muted)';
                }
            } else {
                label.textContent = 'Translation Model';
            }
        }

        function onTranslationMethodChange() {
            const method = document.getElementById('translation_method').value;
            // Show the engine's own language set (NLLB ~200, MADLAD ~400, LLM ~28).
            switchLanguageSet(method);
            showContextWindowFor(method);
            const whisperTransWarn = document.getElementById('whisper_translate_warning');
            const whisperForcedWarn = document.getElementById('whisper_forced_warning');
            const nllbRemoteSection = document.getElementById('nllb_remote_section');
            const nllbSettingsGroup = document.getElementById('nllb_settings_group');
            const llmSettingsGroup = document.getElementById('llm_settings_group');

            // The LLM keeps the offload section: this box may translate locally with
            // an LLM, or hand captions to a paired machine that does.
            llmSettingsGroup.style.display = method === 'llm' ? '' : 'none';

            if (method === 'llm') {
                nllbRemoteSection.style.display = '';
                // Shown, not hidden. An LLM session still loads this model — it
                // covers captions the LLM declines — and hiding it meant a box had
                // a fallback model resident that could not be seen or changed from
                // this page, including to switch it off.
                nllbSettingsGroup.style.display = '';
                whisperTransWarn.style.display = 'none';
                whisperForcedWarn.style.display = 'none';
                loadNLLBModels('nllb', document.getElementById('translation_model').value);
                setModelLabel('llm');
                onLlmProviderChange();
            } else if (method === 'nllb' || method === 'madlad') {
                nllbRemoteSection.style.display = '';
                nllbSettingsGroup.style.display = '';
                whisperTransWarn.style.display = 'none';
                whisperForcedWarn.style.display = 'none';
                // Repopulate the model dropdown for the selected engine, keeping
                // the current selection if it exists in the new engine's list.
                loadNLLBModels(method, document.getElementById('translation_model').value);
                setModelLabel(method);
                // MADLAD can loop: reflect its anti-repetition defaults in the
                // sliders when they're left neutral (matches what the backend
                // applies). Programmatic value set → no spurious "unsaved" flag.
                if (method === 'madlad') {
                    const rp = document.getElementById('repetition_penalty');
                    if (parseFloat(rp.value) === 1.0) { rp.value = 1.1; document.getElementById('repPenaltyValue').textContent = '1.1'; }
                    const nr = document.getElementById('no_repeat_ngram_size');
                    if (parseInt(nr.value, 10) === 0) { nr.value = 4; document.getElementById('noRepeatValue').textContent = '4'; }
                }
            } else {
                nllbRemoteSection.style.display = 'none';
                nllbSettingsGroup.style.display = 'none';
                whisperTransWarn.style.display = method === 'whisper_translate' ? '' : 'none';
                whisperForcedWarn.style.display = method === 'whisper_forced_lang' ? '' : 'none';
            }

            // Validate whisper_translate requires English target
            if (method === 'whisper_translate') {
                const targetLang = document.getElementById('target_language').value;
                if (targetLang !== 'en') {
                    document.getElementById('target_language').value = 'en';
                    updateTargetLanguageLabel();
                    updateLanguageGrid();
                    showAlert('Whisper Translate only supports English. Target language set to English.', 'warning');
                }
            }
        }

        // ---- Translation status card ----------------------------------------

        let remoteEndpointUrl = '';
