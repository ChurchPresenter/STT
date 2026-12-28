
        function toggleRemoteFields() {
            const enabled = document.getElementById('remote_translation_enabled').checked;
            document.getElementById('remote_translation_fields').style.display = enabled ? '' : 'none';
            if (enabled) refreshRemoteBStatus();  // what B is actually running
        }

        // Show what Machine B will actually run with (model / engine / backend /
        // device) — read-only, since B owns its precision/backend.
        async function refreshRemoteBStatus() {
            const el = document.getElementById('remote_b_status');
            if (!el) return;
            el.textContent = 'Checking Machine B…';
            try {
                const resp = await fetch('/api/remote-translation/status');
                const d = await resp.json();
                if (!d || d.success === false) {
                    el.innerHTML = '⚠️ Machine B unreachable' + (d && d.error ? ' — ' + escapeHtml(String(d.error)) : '');
                    return;
                }
                const model = (d.translation_model || '').split('/').pop() || '(unknown)';
                const engine = { madlad: 'MADLAD', nllb: 'NLLB', llm: 'LLM',
                                 whisper_translate: 'Whisper', whisper_forced_lang: 'Whisper'
                               }[d.translation_method] || (d.translation_method || '');
                // Precision/backend (the "8/16" question). When B's model is
                // loaded, show what it ACTUALLY loaded (is_ctranslate2/model_dtype);
                // when it isn't loaded yet, show B's CONFIGURED intent (use_ctranslate2/
                // use_fp16) — otherwise an idle B looks like fp32 even with int8 set.
                const isLoaded = d.model_loaded === true;
                const isLlm = d.translation_method === 'llm';
                // An LLM session loads no torch or CTranslate2 model, so fp16 and
                // int8 describe nothing that is running. B's status reports them
                // as null for exactly that reason, and this fell through to its
                // "fp32" default — announcing a precision for a GGUF.
                let backendLabel = 'Precision/backend', backend;
                if (isLlm) {
                    backendLabel = 'Runtime';
                    const host = String(d.llm_endpoint || '').replace(/^https?:\/\//i, '').split('/')[0];
                    backend = d.llm_provider === 'local'
                        ? 'llama.cpp (GGUF)'
                        : ('OpenAI-compatible endpoint' + (host ? ' — ' + host : ''));
                } else {
                    const usingCt2 = isLoaded ? (d.is_ctranslate2 === true) : (d.use_ctranslate2 === true);
                    if (usingCt2) {
                        const ct = (d.ct2_compute_type && d.ct2_compute_type !== 'auto') ? d.ct2_compute_type : 'int8';
                        backend = 'CTranslate2 (' + ct + ')';
                    } else if (isLoaded && d.model_dtype) {
                        let dt = d.model_dtype;                 // float16 / float32
                        backend = (dt === 'float16') ? 'fp16' : (dt === 'float32') ? 'fp32' : dt;
                    } else {
                        backend = d.use_fp16 ? 'fp16' : 'fp32';
                    }
                }
                const device = d.model_device ? String(d.model_device).toUpperCase() : '—';
                const state = isLoaded ? '' : ' (configured — not loaded yet)';
                el.innerHTML = '🖥️ Machine B ' + (isLoaded ? 'is running' : 'will run') + ': <strong>' + escapeHtml(model) + '</strong>' +
                    '<br>Engine: ' + escapeHtml(engine) +
                    ' · ' + backendLabel + ': <strong>' + escapeHtml(backend) + '</strong>' +
                    ' · Device: ' + escapeHtml(device) + escapeHtml(state);
            } catch (e) {
                el.innerHTML = '⚠️ Machine B unreachable — ' + escapeHtml(e.message || String(e));
            }
        }

        document.addEventListener('DOMContentLoaded', () => {
            document.getElementById('remote_translation_enabled').addEventListener('change', toggleRemoteFields);
        });

        let _currentPairIP = null;

        async function requestPairing() {
            const endpoint = document.getElementById('remote_translation_endpoint').value.trim();
            if (!endpoint) {
                showAlert('Enter Machine B URL first', 'error');
                return;
            }
            // Save endpoint to config first so proxy knows where to forward
            await saveSettings();
            document.getElementById('pair_status_text').textContent = 'Requesting...';
            try {
                const resp = await fetch('/api/remote-translation/pair/request', {method: 'POST'});
                const data = await resp.json();
                if (data.status === 'pending') {
                    document.getElementById('pair_code_entry').style.display = '';
                    document.getElementById('pair_status_text').textContent = "Check Machine B's Translations tab for the code";
                } else {
                    document.getElementById('pair_status_text').textContent = data.message || data.error || 'Error';
                }
            } catch (e) {
                document.getElementById('pair_status_text').textContent = 'Could not reach Machine B: ' + e.message;
            }
        }

        async function confirmPairing() {
            const code = document.getElementById('pair_code_input').value.trim();
            if (!code || code.length !== 6) {
                showAlert('Enter the 6-digit code from Machine B', 'error');
                return;
            }
            try {
                const resp = await fetch('/api/remote-translation/pair/confirm', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({code}),
                });
                const data = await resp.json();
                if (data.status === 'paired') {
                    document.getElementById('pair_code_entry').style.display = 'none';
                    document.getElementById('pair_code_input').value = '';
                    document.getElementById('pair_status_text').textContent = 'Paired ✓';
                    document.getElementById('request_pairing_btn').style.display = 'none';
                } else {
                    document.getElementById('pair_status_text').textContent = (data.error || 'Wrong code') + ' — try again';
                }
            } catch (e) {
                document.getElementById('pair_status_text').textContent = 'Error: ' + e.message;
            }
        }

        async function fetchRemoteModel() {
            try {
                const resp = await fetch('/api/remote-translation/status');
                const data = await resp.json();
                if (data.success) {
                    const model = data.translation_model || 'unknown';
                    const loaded = data.model_loaded ? '✓' : (data.model_loading ? 'loading...' : '✗ not loaded');
                    lastRemoteModel = model + ' (' + loaded + ')';
                    document.getElementById('model_loaded').textContent = lastRemoteModel;
                }
            } catch (_) {
                lastRemoteModel = '';
                document.getElementById('model_loaded').textContent = 'Remote (unreachable)';
                document.getElementById('model_loaded').style.color = 'var(--danger)';
            }
        }

        async function checkPairedStatus() {
            try {
                const resp = await fetch('/api/remote-translation/pair/status');
                const data = await resp.json();
                const statusEl = document.getElementById('pair_status_text');
                if (data.paired) {
                    if (!statusEl.innerHTML.includes('Paired')) {
                        statusEl.innerHTML = '<span style="color: var(--success);">Paired ✓</span> ' +
                            '<button onclick="syncDictionaryToRemote()" style="margin-left:6px; padding:2px 8px; font-size:0.75em; background:var(--info-bg); border:1px solid var(--info); border-radius:4px; color:var(--info); cursor:pointer;">Sync Dictionary</button>' +
                            '<button onclick="unpairFromMachineB()" style="margin-left:6px; padding:2px 8px; font-size:0.75em; background:var(--danger-bg); border:1px solid var(--danger); border-radius:4px; color:var(--danger); cursor:pointer;">Unpair</button>';
                    }
                    document.getElementById('pair_code_entry').style.display = 'none';
                    document.getElementById('request_pairing_btn').style.display = 'none';
                    return true;
                } else {
                    if (statusEl.innerHTML.includes('Paired')) {
                        statusEl.textContent = 'Not paired';
                    }
                    document.getElementById('request_pairing_btn').style.display = '';
                    return false;
                }
            } catch (_) { return false; }
        }

        async function syncDictionaryToRemote() {
            try {
                const resp = await fetch('/api/remote-translation/sync-dictionary', {method: 'POST'});
                const data = await resp.json();
                if (data.success) {
                    showAlert('Dictionary synced to Machine B (this session only)', 'success');
                } else {
                    showAlert('Sync failed: ' + (data.error || data.message), 'error');
                }
            } catch (e) {
                showAlert('Error: ' + e.message, 'error');
            }
        }

        async function unpairFromMachineB() {
            if (!confirm('Unpair from Machine B?')) return;
            try {
                const resp = await fetch('/api/remote-translation/unpair', {method: 'POST'});
                const data = await resp.json();
                if (data.success) {
                    document.getElementById('pair_status_text').textContent = 'Unpaired';
                    document.getElementById('request_pairing_btn').style.display = '';
                    showAlert('Unpaired from Machine B', 'success');
                } else {
                    showAlert('Unpair failed: ' + (data.error || data.message), 'error');
                }
            } catch (e) {
                showAlert('Error: ' + e.message, 'error');
            }
        }

        async function unpairClient(ip) {
            if (!confirm('Remove pairing with ' + ip + '?')) return;
            try {
                await fetch('/api/translate/pair/unpair', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ip}),
                });
                checkStatus();
            } catch (e) {
                showAlert('Error unpairing: ' + e.message, 'error');
            }
        }

        async function respondToPairing(allow) {
            try {
                await fetch('/api/translate/pair/respond', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ip: _currentPairIP, allow}),
                });
                document.getElementById('pair_request_banner').style.display = 'none';
                _currentPairIP = null;
            } catch (e) {
                console.error('Error responding to pairing:', e);
            }
        }

        // SocketIO events for pairing (Machine B receives these)
        if (typeof socket !== 'undefined') {
            socket.on('translation_pair_request', ({ip, code}) => {
                _currentPairIP = ip;
                document.getElementById('pair_request_ip').textContent = ip;
                document.getElementById('pair_request_code').textContent = code;
                document.getElementById('pair_request_banner').style.display = '';
            });

            socket.on('translation_pair_confirmed', ({ip}) => {
                if (ip === _currentPairIP) {
                    document.getElementById('pair_request_banner').style.display = 'none';
                    _currentPairIP = null;
                }
                checkStatus();
            });

            socket.on('translation_pair_denied', ({ip}) => {
                if (ip === _currentPairIP) {
                    document.getElementById('pair_request_banner').style.display = 'none';
                    _currentPairIP = null;
                }
            });
        }
