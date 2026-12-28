
        // Notification system
        function showNotification(message, type = 'success') {
            const notification = document.createElement('div');
            notification.className = `notification ${type}`;
            notification.textContent = message;
            document.body.appendChild(notification);

            const announce = document.getElementById('fm-announce');
            if (announce) announce.textContent = message;

            setTimeout(() => { notification.remove(); }, 3000);
        }

        // Modal close on outside click
        document.getElementById('renameModal').addEventListener('click', (e) => {
            if (e.target.id === 'renameModal') {
                closeRenameModal();
            }
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape'
                && document.getElementById('devWavModal').classList.contains('active')) {
                devCloseWavEditor();
            }
        });

        // The waveform is drawn to a fixed pixel buffer, so it has to be redrawn
        // at the new width or it stretches.
        window.addEventListener('resize', () => {
            if (document.getElementById('devWavModal').classList.contains('active')) {
                devSyncScrollbar();
                devDrawWave();
            }
        });

        document.getElementById('createFolderModal').addEventListener('click', (e) => {
            if (e.target.id === 'createFolderModal') {
                closeCreateFolderModal();
            }
        });

        document.getElementById('sessionEditModal').addEventListener('click', (e) => {
            // Goes through closeSessionEditor so a stray click outside the dialog
            // still asks before throwing away unsaved edits.
            if (e.target.id === 'sessionEditModal') closeSessionEditor();
        });

        document.getElementById('previewModal').addEventListener('click', (e) => {
            if (e.target.id === 'previewModal') {
                closePreviewModal();
            }
        });

        // Enter key support for modals
        document.getElementById('newNameInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                confirmRename();
            }
        });

        document.getElementById('folderNameInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                confirmCreateFolder();
            }
        });

        // Download file functionality
        function downloadFile(path, name) {
            // Create a download link
            const encodedPath = encodeURIComponent(path);
            const downloadUrl = `/api/file-manager/download?path=${encodedPath}`;

            // Create a temporary anchor element and trigger download
            const link = document.createElement('a');
            link.href = downloadUrl;
            link.download = name;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);

            showNotification(`Downloading ${name}...`, 'success');
        }

        // Preview file functionality
        // Session provenance — which models and settings produced this transcript.
        // Grouped by stage so "was this a transcription or a translation problem?"
        // is answerable at a glance. Settings changed mid-session arrive as
        // "<key>@<timestamp>" rows and are shown as a timeline under their key,
        // because a session that switched language reads very differently from one
        // that started in its final configuration.
        const SESSION_META_GROUPS = [
            { label: 'Transcription', prefix: 'asr.' },
            { label: 'Translation', prefix: 'mt.' },
            { label: 'Filters', prefix: 'filter.' },
            { label: 'Glossary', prefix: 'glossary.' },
            { label: 'Build &amp; host', prefix: null },
        ];

        function renderSessionMeta(payload) {
            // "Couldn't read it" must never be shown as "nothing was recorded" —
            // that sends you looking for a missing feature instead of a broken read.
            if (payload && payload.success && payload.read_error) {
                return `<div style="margin-bottom:10px;padding:8px 12px;border:1px solid var(--warning);border-radius:var(--radius-sm);color:var(--warning);font-size:0.85em;">
                    Recorded settings could not be read from this file: <code>${escapeHtml(payload.read_error)}</code>
                </div>`;
            }
            if (!payload || !payload.success || !payload.recorded) {
                // Sessions recorded before provenance existed have no such table.
                return `<div style="margin-bottom:10px;padding:8px 12px;border:1px dashed var(--border);border-radius:var(--radius-sm);color:var(--text-secondary);font-size:0.85em;">
                    No recorded settings — this session predates provenance recording, or it was disabled.
                </div>`;
            }
            const meta = payload.meta || {};
            // Split base keys from "<key>@<timestamp>" change rows.
            const base = {}, history = {};
            Object.keys(meta).forEach(k => {
                const at = k.indexOf('@');
                if (at > 0) {
                    const root = k.slice(0, at);
                    (history[root] = history[root] || []).push([k.slice(at + 1), meta[k]]);
                } else {
                    base[k] = meta[k];
                }
            });
            Object.values(history).forEach(list => list.sort((a, b) => a[0].localeCompare(b[0])));
            // A key may only ever have appeared as a change (e.g. a switch that
            // landed before the base write) — don't drop it.
            Object.keys(history).forEach(k => { if (!(k in base)) base[k] = ''; });

            const used = new Set();
            const sections = SESSION_META_GROUPS.map(group => {
                const keys = Object.keys(base).filter(k =>
                    group.prefix ? k.startsWith(group.prefix) : !used.has(k)).sort();
                keys.forEach(k => used.add(k));
                if (!keys.length) return '';
                const rows = keys.map(k => {
                    const changes = (history[k] || []).map(([when, value]) =>
                        `<div style="color:var(--warning);font-size:0.9em;padding-left:12px;">→ ${escapeHtml(value)} <span style="color:var(--text-secondary);">at ${escapeHtml(when)}</span></div>`
                    ).join('');
                    const shown = base[k] === '' ? '—' : base[k];
                    return `<tr>
                        <td style="padding:3px 12px 3px 0;color:var(--text-secondary);white-space:nowrap;vertical-align:top;">${escapeHtml(k)}</td>
                        <td style="padding:3px 0;vertical-align:top;max-width:420px;overflow-wrap:anywhere;">${escapeHtml(shown)}${changes}</td>
                    </tr>`;
                }).join('');
                return `<div style="min-width:280px;flex:1;">
                    <div style="font-weight:600;margin-bottom:4px;">${group.label}</div>
                    <table style="border-collapse:collapse;font-size:0.85em;font-family:var(--font-mono,monospace);">${rows}</table>
                </div>`;
            }).join('');

            const changedCount = Object.keys(history).length;
            const summary = changedCount
                ? `Recorded settings — ${changedCount} changed mid-session`
                : 'Recorded settings';
            return `<details style="margin-bottom:12px;border:1px solid var(--border);border-radius:var(--radius-sm);padding:8px 12px;">
                <summary style="cursor:pointer;font-size:0.9em;">${summary}</summary>
                <div style="display:flex;flex-wrap:wrap;gap:20px;margin-top:10px;">${sections}</div>
            </details>`;
        }

        async function previewFile(path, name) {
            const previewModal = document.getElementById('previewModal');
            const previewContent = document.getElementById('previewContent');
            const previewFileName = document.getElementById('previewFileName');

            previewFileName.textContent = name;
            previewContent.style.maxHeight = '';  // reset any per-type override (e.g. HTML)
            previewContent.innerHTML = '<div class="loading">Loading preview...</div>';
            previewModal.classList.add('active');

            // Get file extension
            const ext = name.split('.').pop().toLowerCase();

            // Determine file type and create appropriate preview
            const encodedPath = encodeURIComponent(path);

            // Image files
            if (['jpg', 'jpeg', 'png', 'gif', 'bmp', 'svg', 'webp', 'ico'].includes(ext)) {
                previewContent.innerHTML = `<img src="/api/file-manager/download?path=${encodedPath}" alt="${name}" style="max-width: 100%; border-radius: var(--radius-sm);">`;
            }
            // Video files
            else if (['mp4', 'webm', 'ogg', 'avi', 'mov', 'mkv'].includes(ext)) {
                previewContent.innerHTML = `
                    <video controls style="max-width: 100%; border-radius: var(--radius-sm);">
                        <source src="/api/file-manager/download?path=${encodedPath}" type="video/${ext === 'mkv' ? 'webm' : ext}">
                        Your browser does not support the video tag.
                    </video>
                `;
            }
            // Audio files
            else if (['mp3', 'wav', 'ogg', 'flac', 'm4a', 'aac'].includes(ext)) {
                previewContent.innerHTML = `
                    <audio controls style="width: 100%;">
                        <source src="/api/file-manager/download?path=${encodedPath}" type="audio/${ext}">
                        Your browser does not support the audio tag.
                    </audio>
                `;
            }
            // PDF files
            else if (ext === 'pdf') {
                previewContent.innerHTML = `<iframe src="/api/file-manager/download?path=${encodedPath}" title="PDF Preview" style="width: 100%; height: 70vh; border-radius: var(--radius-sm); border: 0;"></iframe>`;
            }
            // HTML files — render the page (not the source). Loaded via srcdoc into
            // a sandboxed iframe so any embedded scripts can't run / touch the app.
            else if (['html', 'htm'].includes(ext)) {
                try {
                    const response = await fetch(`/api/file-manager/download?path=${encodedPath}`);
                    const html = await response.text();
                    // allow-scripts (without allow-same-origin) lets the page's own
                    // scripts run in an isolated origin — they render the content but
                    // can't reach this app (DOM/cookies/same-origin APIs).
                    // Cap to 75vh so the modal (header + this + Close ≈ 88vh) stays
                    // within its 90vh max and never scrolls — the iframe's OWN content
                    // scrolls instead, and the Close button stays visible.
                    previewContent.style.maxHeight = '75vh';
                    previewContent.innerHTML = `<iframe title="HTML Preview" sandbox="allow-scripts" style="width: 85vw; max-width: 1100px; height: 75vh; border-radius: var(--radius-sm); border: 0; background: #fff;"></iframe>`;
                    previewContent.querySelector('iframe').srcdoc = html;
                } catch (error) {
                    previewContent.innerHTML = `<div class="empty-state"><p>Failed to load HTML preview: ${error.message}</p></div>`;
                }
            }
            // Text files and code (including subtitle files)
            else if (['txt', 'log', 'json', 'xml', 'css', 'js', 'py', 'java', 'c', 'cpp', 'h', 'cs', 'php', 'rb', 'go', 'rs', 'swift', 'kt', 'md', 'yaml', 'yml', 'ini', 'cfg', 'conf', 'sh', 'bash', 'sql', 'csv', 'srt', 'vtt'].includes(ext)) {
                try {
                    const response = await fetch(`/api/file-manager/download?path=${encodedPath}`);
                    const text = await response.text();
                    previewContent.innerHTML = `<pre>${escapeHtml(text)}</pre>`;
                } catch (error) {
                    previewContent.innerHTML = `<div class="empty-state"><p>Failed to load text preview: ${error.message}</p></div>`;
                }
            }
            // SQLite sidecars (WAL/shared-memory/rollback journal) — not standalone
            // databases; their contents are already merged when you preview the .db.
            else if (/\.(db|sqlite|sqlite3)-(wal|shm|journal)$/i.test(name) || /-journal$/i.test(name)) {
                const base = name.replace(/-(wal|shm|journal)$/i, '');
                previewContent.innerHTML = `
                    <div class="empty-state">
                        <div style="font-size: 3em; margin-bottom: 16px;">🗄️</div>
                        <h3>SQLite sidecar file</h3>
                        <p>This is a companion file of <code>${escapeHtml(base)}</code>, not a database on its own. Preview <code>${escapeHtml(base)}</code> instead — its contents are already included there.</p>
                    </div>`;
            }
            // Database files — generic, future-proof SQLite dump: every column,
            // every row (capped). Columns come from the live schema, so new
            // migrations show up here automatically.
            else if (ext === 'db' || ext === 'sqlite' || ext === 'sqlite3') {
                try {
                    // Provenance and rows load together — one round trip each, in
                    // parallel, so opening a preview isn't slower than before.
                    const [response, metaResponse] = await Promise.all([
                        fetch(`/api/file-manager/preview-db?path=${encodedPath}`),
                        fetch(`/api/file-manager/session-meta?path=${encodedPath}`),
                    ]);
                    const data = await response.json();
                    const metaPanel = renderSessionMeta(await metaResponse.json().catch(() => null));
                    if (!data.success) {
                        previewContent.innerHTML = `
                            <div class="empty-state">
                                <div style="font-size: 3em; margin-bottom: 20px;">🗄️</div>
                                <h3>Database File</h3>
                                <p>${escapeHtml(data.error || 'This database cannot be previewed.')}</p>
                                <p>Use the download button to save the file.</p>
                            </div>`;
                    } else if (!data.rows.length) {
                        previewContent.innerHTML = metaPanel +
                            `<div class="empty-state"><p>Table <code>${escapeHtml(data.table)}</code> has no rows.</p></div>`;
                    } else {
                        const th = 'text-align:left;padding:6px 10px;position:sticky;top:0;background:var(--bg-base);border-bottom:1px solid var(--border);white-space:nowrap;';
                        const head = `<tr>${data.columns.map(c =>
                            `<th style="${th}">${escapeHtml(c)}</th>`).join('')}</tr>`;
                        // One line per cell with an ellipsis (full value on hover)
                        // so blob columns like words_json stay a clean grid column
                        // instead of a tall skinny one; wide content scrolls sideways.
                        const body = data.rows.map(r => `<tr>${r.map(v =>
                            `<td title="${escapeHtml(v)}" style="padding:5px 10px;vertical-align:top;border-bottom:1px solid var(--border);max-width:480px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-variant-numeric:tabular-nums;">${escapeHtml(v)}</td>`
                        ).join('')}</tr>`).join('');
                        const note = data.truncated
                            ? `<div style="margin-bottom:8px;color:var(--warning);font-size:0.85em;"><code>${escapeHtml(data.table)}</code> — showing first ${data.rows.length} of ${data.total} rows. Download the file for everything.</div>`
                            : `<div style="margin-bottom:8px;color:var(--text-secondary);font-size:0.85em;"><code>${escapeHtml(data.table)}</code> — ${data.total} rows</div>`;
                        // Wide + scrollable (both axes) inside the modal; the table
                        // scrolls, not the page, so the Close button stays visible.
                        // width:max-content is what makes the sideways scroll work:
                        // an auto-width table compresses its columns to whatever the
                        // wrapper offers (the clipped cells let it squeeze without
                        // limit), so a 20-column transcript rendered as ellipses with
                        // nothing to scroll to. Sizing to content lets it overflow,
                        // which is what overflow:auto then picks up; min-width keeps a
                        // narrow table filling the wrapper instead of floating in it.
                        previewContent.style.maxHeight = '75vh';
                        previewContent.innerHTML = metaPanel + note +
                            `<div style="width:85vw;max-width:1200px;max-height:68vh;overflow:auto;border:1px solid var(--border);border-radius:var(--radius-sm);">
                                <table style="border-collapse:collapse;font-size:0.85em;font-family:var(--font-mono,monospace);width:max-content;min-width:100%;">${head}${body}</table>
                            </div>`;
                    }
                } catch (error) {
                    previewContent.innerHTML = `<div class="empty-state"><p>Failed to load database preview: ${escapeHtml(error.message)}</p></div>`;
                }
            }
            // MPEG-TS recordings (the audio-capture backup) — browsers can't play
            // them, so explain what they are and offer an MP3 conversion.
            else if (['ts', 'm2ts', 'mts'].includes(ext)) {
                previewContent.innerHTML = `
                    <div class="empty-state">
                        <div style="font-size: 3em; margin-bottom: 16px;">🎙️</div>
                        <h3>MPEG-TS recording</h3>
                        <p>This is the raw audio-capture backup (MPEG transport stream), which browsers can't play directly. Download it in a playable format:</p>
                        <p style="margin-top: 14px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap;">
                            <a class="btn btn-primary" href="/api/file-manager/convert-download?path=${encodedPath}&format=mp3">Download as MP3</a>
                            <a class="btn btn-secondary" href="/api/file-manager/convert-download?path=${encodedPath}&format=wav">Download as WAV</a>
                            <a class="btn btn-secondary" href="/api/file-manager/download?path=${encodedPath}">Download original (.ts)</a>
                        </p>
                        <p style="margin-top: 10px; color: var(--text-secondary); font-size: 0.85em;">
                            MP3 = small &amp; playable · WAV = lossless · original = raw capture (VLC/ffmpeg).
                        </p>
                    </div>
                `;
            }
            // Unsupported file types
            else {
                previewContent.innerHTML = `
                    <div class="empty-state">
                        <div style="font-size: 3em; margin-bottom: 20px;">📄</div>
                        <h3>Preview Not Available</h3>
                        <p>This file type (${ext}) cannot be previewed in the browser.</p>
                        <p>Use the download button to save the file.</p>
                    </div>
                `;
            }
        }

        // --- session editor ------------------------------------------------
        //
        // Edits are collected in memory and sent as one batch, so a save is all or
        // nothing: a half-applied transcript is one nobody can reason about, and the
        // operator's screen is the only record of what they meant.
        let sessionEdit = { path: '', name: '', rows: [], columns: [], dirty: new Map(),
                            added: [], removed: new Set(), nextTempId: -1 };

        const SESSION_EDIT_LABELS = {
            text: 'Caption', translated_text: 'Translation',
            start_time: 'Start (s)', end_time: 'End (s)', ts_ms: 'Position (ms)',
        };

        async function openSessionEditor(path, name) {
            sessionEdit = { path, name, rows: [], columns: [], dirty: new Map(),
                            added: [], removed: new Set(), nextTempId: -1 };
            document.getElementById('sessionEditName').textContent = 'Edit — ' + name;
            const content = document.getElementById('sessionEditContent');
            content.innerHTML = '<div class="loading">Loading session…</div>';
            document.getElementById('sessionEditStatus').textContent = '';
            document.getElementById('sessionEditModal').classList.add('active');

            try {
                const response = await fetch('/api/file-manager/db-rows?path=' + encodeURIComponent(path));
                const data = await response.json();
                if (!data.success) {
                    content.innerHTML = `<div class="empty-state"><p>${escapeHtml(data.error || 'Could not open this database.')}</p></div>`;
                    return;
                }
                if (data.live) {
                    content.innerHTML = '<div class="empty-state"><h3>This service is recording right now</h3>' +
                        '<p>Stop transcription first, or correct captions live on the Corrections page.</p></div>';
                    return;
                }
                sessionEdit.rows = data.rows;
                sessionEdit.columns = data.columns;
                renderSessionEditor();
            } catch (error) {
                content.innerHTML = `<div class="empty-state"><p>Failed to load: ${escapeHtml(error.message)}</p></div>`;
            }
        }

        function renderSessionEditor() {
            const content = document.getElementById('sessionEditContent');
            const cols = sessionEdit.columns;
            const all = sessionEdit.rows.concat(sessionEdit.added);
            if (!all.length) {
                content.innerHTML = '<div class="empty-state"><p>This session has no captions. Use “Add line” to write one.</p></div>';
                return;
            }
            const th = 'text-align:left;padding:6px 10px;position:sticky;top:0;background:var(--bg-base);border-bottom:1px solid var(--border);white-space:nowrap;';
            const head = `<tr><th style="${th}">#</th>` +
                cols.map(c => `<th style="${th}">${escapeHtml(SESSION_EDIT_LABELS[c] || c)}</th>`).join('') +
                `<th style="${th}"></th></tr>`;

            const body = all.map(row => {
                const gone = sessionEdit.removed.has(row.id);
                const wide = (c) => c === 'text' || c === 'translated_text';
                const cells = cols.map(c => {
                    const value = row[c] === null || row[c] === undefined ? '' : row[c];
                    return `<td style="padding:4px 6px;border-bottom:1px solid var(--border);vertical-align:top;">
                        <input value="${escapeHtml(String(value))}" data-row="${row.id}" data-col="${c}"
                               oninput="markSessionCell(this)" ${gone ? 'disabled' : ''}
                               style="width:${wide(c) ? '32ch' : '11ch'};padding:4px 6px;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--bg-input,var(--bg-base));color:var(--text-primary);font-size:0.9em;${gone ? 'opacity:0.4;text-decoration:line-through;' : ''}"></td>`;
                }).join('');
                return `<tr><td style="padding:4px 10px;border-bottom:1px solid var(--border);color:var(--text-secondary);font-variant-numeric:tabular-nums;">${row.id > 0 ? row.id : 'new'}</td>${cells}
                    <td style="padding:4px 6px;border-bottom:1px solid var(--border);white-space:nowrap;">
                        <button class="action-btn ${gone ? '' : 'action-delete'}" onclick="toggleSessionRowDeleted(${row.id})">${gone ? 'Keep' : 'Delete'}</button>
                    </td></tr>`;
            }).join('');

            content.innerHTML =
                `<div style="margin-bottom:8px;color:var(--text-secondary);font-size:0.85em;">${all.length} lines — edit a cell, then Save changes. Nothing is written until you save.</div>
                 <div style="width:85vw;max-width:1200px;max-height:60vh;overflow:auto;border:1px solid var(--border);border-radius:var(--radius-sm);">
                    <table style="border-collapse:collapse;font-size:0.85em;width:max-content;min-width:100%;">${head}${body}</table>
                 </div>`;
            updateSessionEditStatus();
        }

        function markSessionCell(input) {
            const id = Number(input.dataset.row);
            const added = sessionEdit.added.find(r => r.id === id);
            if (added) {
                added[input.dataset.col] = input.value;
            } else {
                if (!sessionEdit.dirty.has(id)) sessionEdit.dirty.set(id, {});
                sessionEdit.dirty.get(id)[input.dataset.col] = input.value;
            }
            updateSessionEditStatus();
        }

        function toggleSessionRowDeleted(id) {
            if (id < 0) {
                sessionEdit.added = sessionEdit.added.filter(r => r.id !== id);
            } else if (sessionEdit.removed.has(id)) {
                sessionEdit.removed.delete(id);
            } else {
                sessionEdit.removed.add(id);
                sessionEdit.dirty.delete(id);
            }
            renderSessionEditor();
        }

        function addSessionRow() {
            if (!sessionEdit.path) return;
            // Positioned after the last existing line by default; the server works
            // out a ts_ms between that row and the next one.
            const existing = sessionEdit.rows[sessionEdit.rows.length - 1];
            const row = { id: sessionEdit.nextTempId--, after_id: existing ? existing.id : null };
            sessionEdit.columns.forEach(c => { row[c] = ''; });
            sessionEdit.added.push(row);
            renderSessionEditor();
            const content = document.getElementById('sessionEditContent');
            const inputs = content.querySelectorAll(`input[data-row="${row.id}"]`);
            if (inputs.length) inputs[0].focus();
        }

        function collectSessionEdits() {
            const edits = [];
            sessionEdit.removed.forEach(id => edits.push({ op: 'delete', id }));
            sessionEdit.dirty.forEach((values, id) => {
                if (!sessionEdit.removed.has(id) && Object.keys(values).length) {
                    edits.push({ op: 'update', id, values });
                }
            });
            sessionEdit.added.forEach(row => {
                const values = {};
                sessionEdit.columns.forEach(c => {
                    if (String(row[c] ?? '') !== '') values[c] = row[c];
                });
                if (Object.keys(values).length) {
                    edits.push({ op: 'insert', values, after_id: row.after_id });
                }
            });
            return edits;
        }

        function updateSessionEditStatus() {
            const n = collectSessionEdits().length;
            document.getElementById('sessionEditStatus').textContent =
                n ? `${n} unsaved change${n === 1 ? '' : 's'}` : 'No changes';
        }

        async function saveSessionEdits() {
            const edits = collectSessionEdits();
            if (!edits.length) { showNotification('Nothing to save', 'error'); return; }

            // The backup choice is asked every time rather than remembered: a
            // recorded service is verbatim speech, and "yes, overwrite it" should
            // not be a setting somebody ticked once and forgot.
            const keep = confirm(
                `Save ${edits.length} change${edits.length === 1 ? '' : 's'} to ${sessionEdit.name}?\n\n` +
                'OK — keep a dated copy of the file first (recommended).\n' +
                'Cancel — choose again; nothing is written yet.');
            if (!keep) {
                const overwrite = confirm(
                    'Write the changes without keeping a copy?\n\n' +
                    'OK — edit the file in place. This cannot be undone.\n' +
                    'Cancel — do nothing.');
                if (!overwrite) return;
            }

            const button = document.getElementById('sessionEditSave');
            button.disabled = true;
            try {
                const response = await fetch('/api/file-manager/db-edit', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: sessionEdit.path, edits,
                                           backup: keep ? 'keep' : 'none' }),
                });
                const data = await response.json();
                if (!data.success) { showNotification(data.error || 'Could not save', 'error'); return; }
                const c = data.counts || {};
                showNotification(
                    `Saved — ${c.updated || 0} changed, ${c.inserted || 0} added, ${c.deleted || 0} removed` +
                    (data.backup ? `; copy kept as ${data.backup}` : ''));
                await openSessionEditor(sessionEdit.path, sessionEdit.name);
                loadFiles(currentPath);
            } catch (error) {
                showNotification('Could not save: ' + error.message, 'error');
            } finally {
                button.disabled = false;
            }
        }

        unsavedGuard.add({ dirty: () => collectSessionEdits().length > 0, save: () => saveSessionEdits() });

        function closeSessionEditor() {
            if (collectSessionEdits().length &&
                !confirm('Discard your unsaved changes?')) return;
            document.getElementById('sessionEditModal').classList.remove('active');
            sessionEdit = { path: '', name: '', rows: [], columns: [], dirty: new Map(),
                            added: [], removed: new Set(), nextTempId: -1 };
        }

        function closePreviewModal() {
            const previewContent = document.getElementById('previewContent');

            // Stop all audio/video playback
            const audioElements = previewContent.querySelectorAll('audio');
            const videoElements = previewContent.querySelectorAll('video');

            audioElements.forEach(audio => {
                audio.pause();
                audio.currentTime = 0;
            });

            videoElements.forEach(video => {
                video.pause();
                video.currentTime = 0;
            });

            // Clear the preview content completely
            previewContent.innerHTML = '';

            // Close the modal
            document.getElementById('previewModal').classList.remove('active');
        }
