
        function devModeOn() {
            return localStorage.getItem('fmDevMode') === '1';
        }

        function toggleDevMode() {
            const on = !devModeOn();
            localStorage.setItem('fmDevMode', on ? '1' : '0');
            applyDevMode();
            // The Trim action is rendered per row, so the listing has to be
            // redrawn for it to appear or disappear with the toggle.
            loadFiles(currentPath);
            if (on) devScan();
        }

        function applyDevMode() {
            const on = devModeOn();
            const btn = document.getElementById('devModeBtn');
            document.getElementById('devPanel').style.display = on ? 'block' : 'none';
            btn.classList.toggle('btn-primary', on);
            btn.classList.toggle('btn-secondary', !on);
            if (!on) {
                devCloseWavEditor();
                devSessions = [];
                document.getElementById('devResults').innerHTML = '';
                document.getElementById('devSummary').textContent = '';
                document.getElementById('devActions').style.display = 'none';
            }
        }

        function devBytes(n) {
            if (n < 1024) return n + ' B';
            const units = ['KB', 'MB', 'GB', 'TB'];
            let v = n / 1024, i = 0;
            while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
            return v.toFixed(v >= 10 ? 0 : 1) + ' ' + units[i];
        }

        // Colour carries the same meaning as the server's guard: red cannot be
        // deleted, amber is the operator's call, green is the safe sweep.
        const DEV_COLOURS = {
            'service': 'var(--danger)',
            'in progress': 'var(--danger)',
            'fragment': 'var(--warning)',
            'unusual': 'var(--warning)',
            'orphan': 'var(--text-secondary)',
            'test': 'var(--success)',
        };

        async function devScan() {
            const results = document.getElementById('devResults');
            results.innerHTML = '<p style="color: var(--text-muted);">Scanning…</p>';
            try {
                const params = new URLSearchParams({
                    path: currentPath,
                    service_minutes: document.getElementById('devServiceMinutes').value,
                    substantial_rows: document.getElementById('devSubstantialRows').value,
                });
                const data = await (await fetch('/api/file-manager/dev-scan?' + params)).json();
                if (!data.success) {
                    results.innerHTML = `<p style="color: var(--danger);">${data.error}</p>`;
                    return;
                }
                // Orphans join the same table as rows of their own. They are
                // files a session sweep can never reach — the leftovers of a
                // database that is already gone — so listing them separately
                // would just be a second thing to remember to clear.
                devSessions = data.sessions.concat((data.orphans || []).map(o => ({
                    db_path: null, orphan_path: o.path, name: o.name,
                    verdict: o.verdict, why: o.why, deletable: o.deletable,
                    bytes: o.bytes, minutes: '—', rows: '—', file_count: 1,
                    recording: /\.(wav|ts)$/i.test(o.name) ? o.path : null,
                })));
                renderDevResults(data);
            } catch (e) {
                results.innerHTML = `<p style="color: var(--danger);">Scan failed: ${e.message}</p>`;
            }
        }

        function renderDevResults(data) {
            const results = document.getElementById('devResults');
            document.getElementById('devSummary').textContent =
                `${data.small_file_count} small files found` +
                (data.small_session_count
                    ? ` — ${data.small_session_count} sessions, ${devBytes(data.small_bytes)}`
                    : '');

            if (!devSessions.length) {
                results.innerHTML = '<p style="color: var(--text-muted);">No sessions in this folder.</p>';
                document.getElementById('devActions').style.display = 'none';
                return;
            }

            const rows = devSessions.map((s, i) => {
                const colour = DEV_COLOURS[s.verdict] || 'var(--text-secondary)';
                // Disabled here for the same reason the server refuses it; the
                // checkbox is a convenience, not the protection.
                const box = s.deletable
                    ? `<input type="checkbox" class="devPick" data-index="${i}" onchange="devSelectionChanged()">`
                    : `<input type="checkbox" disabled title="${s.verdict} — never swept">`;
                const copy = s.recording
                    ? `<button class="btn btn-secondary" style="padding: 2px 8px; font-size: 0.8em;"
                         onclick="devCopyToRoot(${i})">📋 Copy to root</button>`
                    : '';
                // Trimming lives in the file listing's Actions column, not here:
                // it applies to a file, not to a session, and wanting to trim a
                // recording should not mean running a scan first.
                const edit = '';
                return `<tr>
                    <td style="padding: 4px 8px;">${box}</td>
                    <td style="padding: 4px 8px; color: ${colour}; font-weight: 600;">${s.verdict}</td>
                    <td style="padding: 4px 8px; font-family: monospace; font-size: 0.85em;">${s.name}</td>
                    <td style="padding: 4px 8px; text-align: right;">${s.minutes} min</td>
                    <td style="padding: 4px 8px; text-align: right;">${s.rows} lines</td>
                    <td style="padding: 4px 8px; text-align: right;">${devBytes(s.bytes)}</td>
                    <td style="padding: 4px 8px; text-align: right;">${s.file_count} files</td>
                    <td style="padding: 4px 8px; color: var(--text-muted); font-size: 0.8em;">${s.why}</td>
                    <td style="padding: 4px 8px; white-space: nowrap;">${copy} ${edit}</td>
                </tr>`;
            }).join('');

            results.innerHTML = `<div style="overflow-x: auto;"><table style="width: 100%; border-collapse: collapse; font-size: 0.9em;">
                <thead><tr style="border-bottom: 1px solid var(--border); color: var(--text-secondary); font-size: 0.8em;">
                    <th></th><th style="text-align: left; padding: 4px 8px;">Verdict</th>
                    <th style="text-align: left; padding: 4px 8px;">Session</th>
                    <th style="text-align: right; padding: 4px 8px;">Length</th>
                    <th style="text-align: right; padding: 4px 8px;">Lines</th>
                    <th style="text-align: right; padding: 4px 8px;">Size</th>
                    <th style="text-align: right; padding: 4px 8px;">Files</th>
                    <th style="text-align: left; padding: 4px 8px;">Why</th><th></th>
                </tr></thead><tbody>${rows}</tbody></table></div>`;
            document.getElementById('devActions').style.display = 'flex';
            devUpdateVerdictButtons();
            devSelectionChanged();
        }

        function devPicked() {
            return Array.from(document.querySelectorAll('.devPick:checked'))
                .map(cb => devSessions[parseInt(cb.dataset.index, 10)]);
        }

        // Adds to the selection rather than replacing it, so the three buttons
        // compose — and only ever ticks rows that are not disabled, which are
        // exactly the ones the server would accept.
        function devSelectVerdict(verdict) {
            document.querySelectorAll('.devPick').forEach(cb => {
                const s = devSessions[parseInt(cb.dataset.index, 10)];
                if (s && s.verdict === verdict) cb.checked = true;
            });
            devSelectionChanged();
        }

        function devClearSelection() {
            document.querySelectorAll('.devPick').forEach(cb => { cb.checked = false; });
            devSelectionChanged();
        }

        // Count on each button, and greyed out when the scan found none of that
        // kind — otherwise a button that does nothing looks like a broken one.
        function devUpdateVerdictButtons() {
            [['test', 'devPickTest', 'Test'],
             ['fragment', 'devPickFragment', 'Fragment'],
             ['unusual', 'devPickUnusual', 'Unusual'],
             ['orphan', 'devPickOrphan', 'Orphan'],
             ['service', 'devPickService', 'Service']].forEach(([verdict, id, label]) => {
                const n = devSessions.filter(s => s.verdict === verdict && s.deletable).length;
                const btn = document.getElementById(id);
                btn.textContent = n ? `☑ ${label} (${n})` : `☑ ${label}`;
                btn.disabled = n === 0;
                btn.style.opacity = n ? '' : '0.5';
            });
        }

        function devSelectionChanged() {
            const picked = devPicked();
            const bytes = picked.reduce((n, s) => n + s.bytes, 0);
            document.getElementById('devSelectionInfo').textContent = picked.length
                ? `${picked.length} sessions, ${devBytes(bytes)} to free`
                : 'Nothing selected';
        }

        async function devDelete() {
            const picked = devPicked();
            if (!picked.length) return;
            const bytes = picked.reduce((n, s) => n + s.bytes, 0);
            const names = picked.map(s => '  • ' + s.name + ' (' + s.verdict + ')').join('\n');
            if (!confirm(`Delete ${picked.length} sessions and everything belonging to them — `
                + `${devBytes(bytes)}?\n\n${names}\n\nThis cannot be undone.`)) return;
            // Services are selectable on purpose, but they are the one thing here
            // that cannot be recovered or re-recorded, so they get named again.
            const services = picked.filter(s => s.verdict === 'service');
            if (services.length && !confirm(
                    `${services.length} of these are real services:\n\n`
                    + services.map(s => '  • ' + s.name).join('\n')
                    + `\n\nDeleting a service loses the recording permanently. Continue?`)) return;
            try {
                const resp = await fetch('/api/file-manager/dev-delete', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        path: currentPath,
                        db_paths: picked.filter(s => s.db_path).map(s => s.db_path),
                        orphan_paths: picked.filter(s => s.orphan_path).map(s => s.orphan_path),
                        service_minutes: document.getElementById('devServiceMinutes').value,
                        substantial_rows: document.getElementById('devSubstantialRows').value,
                    }),
                });
                const data = await resp.json();
                if (!data.success) { showNotification(data.error, 'error'); return; }
                showNotification(`Deleted ${data.deleted} files, freed ${devBytes(data.bytes_freed)}`);
                // Refusals and failures are shown, not swallowed: the server
                // re-judges every session, so a refusal is real information.
                (data.refused || []).forEach(r =>
                    showNotification(`Kept ${r.path}: ${r.reason}`, 'error'));
                (data.failed || []).forEach(f =>
                    showNotification(`Failed ${f.path}: ${f.error}`, 'error'));
                refreshFiles();
                devScan();
            } catch (e) {
                showNotification('Delete failed: ' + e.message, 'error');
            }
        }

        // --- Trim editor ----------------------------------------------------
        //
        // Deliberately small: the two cuts that are actually wanted on a service
        // recording are "drop the silence before anyone spoke" and "keep this
        // stretch". Both write a new file beside the original — a recording is
        // not something to edit in place.

        let devWavPath = null;
        // The stretch the waveform is currently showing. Zooming changes this
        // and re-asks the server, so detail is real at every depth rather than
        // a stretched picture of the first draw.
        let devWavView = { start: 0, end: 0 };
        let devWavPeaks = [];
        let devWavDrag = null;
