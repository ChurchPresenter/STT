        // --- Streaming speech models (experimental) ---
        let streamingEngines = null;

        function setText(parent, tag, className, text, color) {
            const el = document.createElement(tag);
            if (className) el.className = className;
            el.textContent = text;
            if (color) el.style.color = color;
            parent.appendChild(el);
            return el;
        }

        function languageNames(codes) {
            try {
                const names = new Intl.DisplayNames(['en'], { type: 'language' });
                return codes.map(c => names.of(c)).sort().join(', ');
            } catch (e) {
                return codes.join(', ');
            }
        }

        // The notice above the Whisper choice, which is only a stand-in while one of these is chosen.
        function updateStreamingNotice() {
            const chosen = modelData.live_engine;
            const live = document.getElementById('config_context').value === 'live';
            document.getElementById('config_streaming_notice').style.display = chosen && live ? 'block' : 'none';
            document.getElementById('config_streaming_name').textContent = chosen ? chosen.label : '';
        }

        async function loadEngines() {
            const list = document.getElementById('streaming_models_list');
            try {
                const response = await fetch('/api/models/engines');
                const data = await response.json();
                if (!data.success) throw new Error(data.error || data.message || 'not available');
                streamingEngines = data;
                list.textContent = '';
                data.engines.forEach(engine => list.appendChild(engineRow(engine, data)));
            } catch (error) {
                list.textContent = '';
                const item = setText(list, 'div', 'model-item', '');
                setText(item, 'div', 'model-info', 'Streaming models could not be listed: ' + error.message, 'var(--text-secondary)');
            }
        }

        function engineRow(engine, data) {
            const ready = engine.state === 'complete';
            const chosen = data.selected === engine.id;
            const item = document.createElement('div');
            item.className = 'model-item';
            const info = setText(item, 'div', 'model-info', '');
            const name = setText(info, 'div', 'model-name', engine.label);
            const state = chosen ? 'In use' : engine.downloading ? 'Downloading' : ready ? '✓ Downloaded'
                : engine.state === 'incomplete' ? 'Incomplete' : 'Not downloaded';
            const badge = setText(name, 'span', '', state, chosen || ready ? 'var(--success)' : 'var(--text-secondary)');
            badge.style.cssText += 'background: var(--bg-elevated); padding: 2px 8px; border-radius: 12px; font-size: 0.75em; margin-left: 8px;';
            setText(info, 'div', 'model-details', engine.note);
            setText(info, 'div', 'model-details',
                `Download: ${engine.download_text} including its libraries. Free on this computer: ${data.free_text}. `
                + `Needs an NVIDIA card with about ${(engine.gpu_memory_mb / 1000).toFixed(1)} GB free.`);
            setText(info, 'div', 'model-details', 'Languages: ' + languageNames(engine.languages));
            const problem = engine.machine_problem || engine.space_problem;
            if (problem) setText(info, 'div', 'model-details', problem, 'var(--warning)');
            if (engine.state === 'incomplete' && !engine.downloading) {
                setText(info, 'div', 'model-details', `${engine.have_text} downloaded so far. Continue finishes it; Remove deletes it.`, 'var(--warning)');
            }

            const actions = setText(item, 'div', 'model-actions', '');
            const button = (text, className, disabled, action) => {
                const b = setText(actions, 'button', 'model-btn ' + className, text);
                b.type = 'button';
                b.disabled = disabled;
                b.addEventListener('click', action);
            };
            if (ready) {
                button(chosen ? 'Use Whisper' : 'Use', 'download', !chosen && !!engine.machine_problem,
                    () => selectEngine(chosen ? 'whisper' : engine.id));
            } else {
                button(engine.state === 'incomplete' ? 'Continue' : 'Download', 'download',
                    engine.downloading || !!problem || isTranscriptionRunning, () => downloadEngine(engine));
            }
            button('Remove', 'remove', engine.state === 'absent' || engine.downloading || isTranscriptionRunning,
                () => removeEngine(engine));
            return item;
        }

        async function postEngine(action, id) {
            const response = await fetch('/api/models/engines/' + action, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: id })
            });
            const data = await response.json();
            if (!data.success) throw new Error(data.error || data.message || 'unknown error');
            return data;
        }

        async function selectEngine(id) {
            try {
                const data = await postEngine('select', id);
                const engine = streamingEngines && streamingEngines.engines.find(e => e.id === id);
                showAlert(`✅ ${engine ? engine.label : 'Whisper'} will listen to live audio`
                    + (data.takes_effect_next_start ? ' from the next Start.' : '.'), 'success');
            } catch (error) {
                showAlert('❌ ' + error.message, 'error');
            }
            loadModelManager();
            await loadEngines();
        }

        async function downloadEngine(engine) {
            startDownloadProgress(engine.id);
            try {
                const request = postEngine('download', engine.id);
                loadEngines();
                await request;
                showAlert(`✅ ${engine.label} is downloaded. Press Use to choose it.`, 'success');
            } catch (error) {
                showAlert('❌ ' + error.message, 'error');
            } finally {
                stopDownloadProgress(engine.id);
                await loadEngines();
                loadDiskSpace();
            }
        }

        async function removeEngine(engine) {
            if (!confirm(`Remove ${engine.label}? This deletes ${engine.have_text}, including its libraries.`)) return;
            try {
                const data = await postEngine('remove', engine.id);
                showAlert('✅ ' + data.message + (data.now_using_whisper ? '. Live audio uses Whisper again.' : ''), 'success');
            } catch (error) {
                showAlert('❌ ' + error.message, 'error');
            }
            loadModelManager();
            await loadEngines();
            loadDiskSpace();
        }

