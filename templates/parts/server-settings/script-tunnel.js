
        // Briefly flash a copy button to a checkmark — inline feedback where the
        // user clicked, instead of a top-right toast that's easy to miss.
        function flashCopied(btn, label) {
            if (!btn || btn.dataset.copying) return;
            const original = btn.textContent;
            btn.dataset.copying = '1';
            // A word, not a glyph: this page is read on a phone through the
            // tunnel, where a bare ✅ renders as an empty box.
            btn.textContent = label || 'Copied!';
            setTimeout(() => {
                btn.textContent = original;
                delete btn.dataset.copying;
            }, 1500);
        }

        // =====================================================================
        // Cloudflare Tunnel
        // =====================================================================

        let _tunnelUrl = null;
        let _tunnelAutoStopSaving = false;

        async function saveTunnelAutoStop() {
            const box = document.getElementById('tunnel_auto_stop_enabled');
            const wanted = box.checked;
            _tunnelAutoStopSaving = true;
            try {
                const resp = await fetch('/api/tunnel/settings', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ auto_stop_enabled: wanted })
                });
                const data = await resp.json();
                if (!data.success) throw new Error(data.error || 'save failed');
                _tunnelAutoStopSaving = false;
                renderTunnel(data);
                showAlert(wanted
                    ? '✅ Tunnel will close automatically after transcription ends'
                    : '⚠️ Tunnel will stay open until you press Stop', wanted ? 'success' : 'info');
            } catch (e) {
                // Put the checkbox back: leaving it showing a setting that
                // didn't save is how a tunnel gets left open by accident.
                box.checked = !wanted;
                _tunnelAutoStopSaving = false;
                showAlert('❌ Could not save auto-stop setting: ' + e.message, 'error');
            }
        }

        function renderTunnel(data) {
            const badge = document.getElementById('tunnel-status-badge');
            const startBtn = document.getElementById('tunnel-start-btn');
            const stopBtn = document.getElementById('tunnel-stop-btn');
            const copyBtn = document.getElementById('tunnel-copy-btn');
            const urlRow = document.getElementById('tunnel-url-row');
            const urlEl = document.getElementById('tunnel-url');
            const errEl = document.getElementById('tunnel-error');
            const autoEl = document.getElementById('tunnel-autostop');

            const status = data.status || 'stopped';
            const busy = status === 'starting';
            _tunnelUrl = data.url || null;

            const labels = {
                stopped: ['Stopped', 'var(--text-secondary)', 'var(--bg-elevated)'],
                starting: ['Starting…', 'var(--warning)', 'rgba(245,158,11,0.15)'],
                running: ['Running', 'var(--success)', 'rgba(34,197,94,0.15)'],
                error: ['Error', 'var(--danger)', 'rgba(239,68,68,0.15)'],
            };
            const [text, color, bg] = labels[status] || labels.stopped;
            badge.textContent = text;
            badge.style.color = color;
            badge.style.background = bg;

            startBtn.disabled = busy || status === 'running';
            stopBtn.disabled = status === 'stopped' || busy;
            copyBtn.disabled = !_tunnelUrl;

            if (_tunnelUrl) {
                urlEl.textContent = _tunnelUrl;
                urlEl.href = _tunnelUrl;
                urlRow.style.display = 'flex';
            } else {
                urlRow.style.display = 'none';
            }
            renderTunnelProfiles();

            if (data.error) {
                errEl.textContent = data.error;
                errEl.style.display = '';
            } else {
                errEl.style.display = 'none';
            }

            // cloudflared's own startup complaints, translated into something
            // actionable. Buried in log_tail nobody would ever see them.
            const warnEl = document.getElementById('tunnel-startup-warning');
            if (data.startup_warning) {
                warnEl.textContent = '⚠️ ' + data.startup_warning;
                warnEl.style.display = '';
            } else {
                warnEl.style.display = 'none';
            }

            if (typeof data.auto_stop_seconds === 'number') {
                document.getElementById('tunnel-delay-label').textContent = data.auto_stop_seconds;
            }

            // Don't fight the operator mid-click: only sync the checkbox from
            // the server when a save isn't in flight.
            const autoBox = document.getElementById('tunnel_auto_stop_enabled');
            if (typeof data.auto_stop_enabled === 'boolean' && !_tunnelAutoStopSaving) {
                autoBox.checked = data.auto_stop_enabled;
            }
            document.getElementById('tunnel-mode-hint').style.display =
                autoBox.checked ? '' : 'none';

            if (typeof data.password_auth_enabled === 'boolean') {
                document.getElementById('tunnel-noauth-warning').style.display =
                    data.password_auth_enabled ? 'none' : '';
            }

            // Count the pending auto-stop down rather than letting the tunnel
            // vanish without warning while someone is using the link.
            autoEl.textContent = (data.auto_stop_in !== null && data.auto_stop_in !== undefined)
                ? `closing in ${data.auto_stop_in}s`
                : (autoBox.checked ? '' : 'stays open until stopped');
        }

        async function loadTunnelStatus() {
            try {
                const resp = await fetch('/api/tunnel/status');
                const data = await resp.json();
                if (data.success) renderTunnel(data);
            } catch (e) {
                console.error('Error loading tunnel status:', e);
            }
        }

        async function startTunnel() {
            const btn = document.getElementById('tunnel-start-btn');
            btn.disabled = true;
            renderTunnel({ status: 'starting' });
            // First press on a box without cloudflared downloads ~40MB first,
            // so say so rather than leaving "Starting…" sitting there.
            document.getElementById('tunnel-autostop').textContent =
                'starting (first run downloads cloudflared, ~40MB)';
            try {
                // cloudflared takes a few seconds to be assigned a URL, and the
                // server waits for it so the response carries a usable link.
                const resp = await fetch('/api/tunnel/start', { method: 'POST' });
                const data = await resp.json();
                renderTunnel(data);
                if (data.url) {
                    showAlert('✅ Tunnel is up: ' + data.url, 'success');
                } else {
                    showAlert('❌ ' + (data.error || 'Tunnel failed to start'), 'error');
                }
            } catch (e) {
                showAlert('❌ Failed to start tunnel: ' + e.message, 'error');
                loadTunnelStatus();
            }
        }

        async function stopTunnel() {
            const btn = document.getElementById('tunnel-stop-btn');
            btn.disabled = true;
            try {
                const resp = await fetch('/api/tunnel/stop', { method: 'POST' });
                renderTunnel(await resp.json());
                showAlert('✅ Tunnel stopped', 'success');
            } catch (e) {
                showAlert('❌ Failed to stop tunnel: ' + e.message, 'error');
                loadTunnelStatus();
            }
        }

        // ---- Remote support ----
        let _supportCode = null;
        let _supportUrl = null;
        let _supportPoll = null;
