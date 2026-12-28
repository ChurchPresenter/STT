
        function showAlert(message, type) {
            const alert = document.getElementById('alert_message');
            alert.textContent = message;
            alert.className = `alert ${type} show`;
            setTimeout(() => {
                alert.classList.remove('show');
            }, 5000);
        }

        // =====================================================================
        // TTS Settings
        // =====================================================================

        const TTS_BACKENDS = ['edge', 'piper', 'supertonic'];

        // `skipLoad` is for the settings poll, which loads the panel itself
        // with the server payload in hand; the dropdown's onchange has no
        // payload and relies on us to fill it.
        function toggleTTSBackendUI(skipLoad) {
            const backend = document.getElementById('tts_backend').value;
            for (const id of TTS_BACKENDS) {
                const el = document.getElementById('tts_' + id + '_options');
                if (el) el.style.display = id === backend ? '' : 'none';
            }
            // Fill the panel we just revealed. Without this, switching to a
            // backend the server hasn't saved shows its static placeholder
            // ("No models downloaded") forever, because the only other caller
            // branches on the SAVED backend and so never loads this one.
            if (!skipLoad) loadBackendOptions(backend);
        }

        // One place that knows how to populate each backend's controls, shared
        // by the dropdown's onchange and the settings poll. They used to be
        // separate, which is exactly how they drifted apart.
        // `data` is the /api/tts/status payload when we have it; on a manual
        // switch there is no saved selection for that backend yet.
        async function loadBackendOptions(backend, data) {
            data = data || {};
            if (backend === 'edge') {
                if (!_edgeVoicesLoaded) {
                    await loadEdgeVoices(data.edge_voice || 'en-US-AriaNeural');
                }
            } else if (backend === 'piper') {
                if (!_piperModelsLoaded) await loadPiperModels();
                if (data.piper_model) {
                    document.getElementById('tts_piper_model').value = data.piper_model;
                }
            } else if (backend === 'supertonic') {
                if (!_supertonicVoicesLoaded) await loadSupertonicVoices(data.supertonic_voice);
                const steps = data.supertonic_steps;
                if (typeof steps === 'number') {
                    document.getElementById('tts_supertonic_steps').value = steps;
                    document.getElementById('tts_supertonic_steps_value').textContent = steps + ' steps';
                }
                const warn = document.getElementById('tts_supertonic_lang_warning');
                if (data.supertonic_language_supported === false) {
                    warn.textContent = 'This model was not trained on the current target language — it will be read phonetically, which may sound wrong. Piper has a local voice for Chinese.';
                    warn.style.display = '';
                } else {
                    warn.style.display = 'none';
                }
            }
        }

        let _edgeVoicesLoaded = false;
        let _piperModelsLoaded = false;
        let _supertonicVoicesLoaded = false;
        // Last values the server reported, so the poll can tell "unchanged" from
        // "the operator just picked something and hasn't saved yet".
        let _lastServerTts = null;

        async function loadEdgeVoices(selectedVoice) {
            const langFilter = (document.getElementById('tts_edge_lang_filter')?.value || '').trim();
            const sel = document.getElementById('tts_edge_voice');
            try {
                const url = '/api/tts/voices' + (langFilter ? '?language=' + encodeURIComponent(langFilter) : '');
                const resp = await fetch(url);
                const data = await resp.json();
                if (data.success && data.voices && data.voices.length > 0) {
                    const currentVal = selectedVoice || sel.value;
                    sel.innerHTML = '';
                    for (const v of data.voices) {
                        const opt = document.createElement('option');
                        opt.value = v.id;
                        opt.textContent = `${v.name} (${v.locale}, ${v.gender})`;
                        sel.appendChild(opt);
                    }
                    // Restore selection if still available
                    if (currentVal) {
                        for (const opt of sel.options) {
                            if (opt.value === currentVal) { sel.value = currentVal; break; }
                        }
                    }
                    _edgeVoicesLoaded = true;
                } else if (data.error) {
                    sel.innerHTML = '<option value="">Error: ' + data.error + '</option>';
                } else {
                    sel.innerHTML = '<option value="">No voices found (edge-tts not installed?)</option>';
                }
            } catch (e) {
                console.error('Error loading edge voices:', e);
                sel.innerHTML = '<option value="">Failed to load voices</option>';
            }
        }

        async function loadPiperModels() {
            try {
                const resp = await fetch('/api/models/tts-list');
                const data = await resp.json();
                if (data.success) {
                    const sel = document.getElementById('tts_piper_model');
                    sel.innerHTML = '';
                    const downloaded = data.models.filter(m => m.downloaded && m.backend === 'piper');
                    _piperModelsLoaded = true;
                    if (downloaded.length === 0) {
                        sel.innerHTML = '<option value="">No models downloaded - visit Model Manager</option>';
                    } else {
                        for (const m of downloaded) {
                            const opt = document.createElement('option');
                            opt.value = m.id;
                            opt.textContent = m.name + ' (' + m.language + ')';
                            sel.appendChild(opt);
                        }
                    }
                }
            } catch (e) {
                console.error('Error loading piper models:', e);
            }
        }

        async function loadSupertonicVoices(selectedVoice) {
            const sel = document.getElementById('tts_supertonic_voice');
            try {
                // Ask for supertonic explicitly: the endpoint otherwise answers
                // for the SAVED backend, which is the wrong list when the operator
                // has just switched and not saved yet.
                const resp = await fetch('/api/tts/models?backend=supertonic');
                const data = await resp.json();
                sel.innerHTML = '';
                _supertonicVoicesLoaded = true;
                if (data.success && data.models && data.models.length > 0) {
                    for (const id of data.models) {
                        const opt = document.createElement('option');
                        opt.value = id;
                        opt.textContent = id + (id[0] === 'F' ? ' (female)' : ' (male)');
                        sel.appendChild(opt);
                    }
                    if (selectedVoice) sel.value = selectedVoice;
                } else {
                    sel.innerHTML = '<option value="">Model not downloaded - visit Model Manager</option>';
                }
            } catch (e) {
                console.error('Error loading supertonic voices:', e);
                sel.innerHTML = '<option value="">Failed to load voices</option>';
            }
        }

        async function loadTTSSettings() {
            try {
                const response = await fetch('/api/tts/status');
                const data = await response.json();
                if (data.success) {
                    const backendSel = document.getElementById('tts_backend');
                    const saved = data.backend || 'edge';

                    // This runs every 15s. Only adopt the server's values for
                    // controls the operator hasn't touched since the last poll —
                    // otherwise a selection made and not yet saved is silently
                    // reverted mid-edit, which looks like the page ignoring you.
                    const untouched = _lastServerTts === null
                        || backendSel.value === _lastServerTts.backend;

                    if (untouched) {
                        document.getElementById('tts_enabled').checked = data.enabled || false;
                        document.getElementById('tts_speed').value = data.speed || 1.0;
                        document.getElementById('tts_speed_value').textContent = (data.speed || 1.0) + 'x';
                        backendSel.value = saved;
                    }
                    _lastServerTts = { backend: saved };

                    const backend = backendSel.value;
                    toggleTTSBackendUI(true);

                    await loadBackendOptions(backend, data);

                    // Update status
                    const statusEl = document.getElementById('tts_status_text');
                    if (data.downloading) {
                        statusEl.textContent = 'Downloading model...';
                        statusEl.style.color = 'var(--warning)';
                    } else if (data.model_loading) {
                        statusEl.textContent = 'Loading model...';
                        statusEl.style.color = 'var(--warning)';
                    } else if (!data.enabled) {
                        statusEl.textContent = 'Disabled';
                        statusEl.style.color = 'var(--text-muted)';
                    } else if (backend === 'edge') {
                        statusEl.textContent = 'Edge TTS ready (cloud)';
                        statusEl.style.color = 'var(--success)';
                    } else if (backend === 'supertonic' && data.supertonic_downloaded === false) {
                        statusEl.textContent = 'Model not downloaded - visit Model Manager';
                        statusEl.style.color = 'var(--warning)';
                    } else if (data.model_loaded) {
                        statusEl.textContent = (backend === 'piper' ? 'Piper' : 'Supertonic') + ' model loaded';
                        statusEl.style.color = 'var(--success)';
                    } else {
                        statusEl.textContent = 'Enabled (model loads on first use)';
                        statusEl.style.color = 'var(--info)';
                    }
                }
            } catch (e) {
                console.error('Error loading TTS settings:', e);
            }
        }

        async function saveTTSSettings(quiet) {
            const backend = document.getElementById('tts_backend').value;
            const settings = {
                enabled: document.getElementById('tts_enabled').checked,
                backend: backend,
                speed: parseFloat(document.getElementById('tts_speed').value),
            };

            if (backend === 'edge') {
                settings.edge_voice = document.getElementById('tts_edge_voice').value;
            } else if (backend === 'piper') {
                settings.piper_model = document.getElementById('tts_piper_model').value;
            } else if (backend === 'supertonic') {
                settings.supertonic_voice = document.getElementById('tts_supertonic_voice').value;
                settings.supertonic_steps = parseInt(document.getElementById('tts_supertonic_steps').value, 10);
            }

            try {
                const response = await fetch('/api/tts/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(settings)
                });
                const data = await response.json();
                if (data.success) {
                    if (!quiet) showAlert('TTS settings saved!', 'success');
                    markSectionClean('tts');
                    // The operator's choice is now the server's, so let the next
                    // poll re-sync everything rather than treating it as unsaved.
                    _lastServerTts = null;
                    setTimeout(loadTTSSettings, 1000);
                } else {
                    showAlert('Error saving TTS settings: ' + data.error, 'error');
                }
            } catch (e) {
                showAlert('Error saving TTS settings: ' + e.message, 'error');
            }
        }

        // Load TTS settings on page load
        document.addEventListener('DOMContentLoaded', loadTTSSettings);
        // Refresh TTS status periodically
        setInterval(loadTTSSettings, 15000);
