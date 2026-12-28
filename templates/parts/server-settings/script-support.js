
        function updateSupportLevelHint() {
            const full = document.getElementById('support-level').value === 'full';
            document.getElementById('support-level-hint').textContent = full
                ? 'They could change any setting, including ones that hold passwords.'
                : 'They can look at status and the diagnostic report, nothing else.';
        }

        function supportError(msg) {
            const el = document.getElementById('support-error');
            el.textContent = msg || '';
            el.style.display = msg ? '' : 'none';
        }

        function renderSupport(st) {
            const live = !!st.active;
            document.getElementById('support-setup').style.display = live ? 'none' : '';
            document.getElementById('support-live').style.display = live ? '' : 'none';
            const badge = document.getElementById('support-badge');
            badge.textContent = !live ? 'Off' : (st.connected ? 'Connected' : 'Waiting');
            document.getElementById('support-timer').textContent = live
                ? `${st.level === 'full' ? 'full access' : 'read-only'} · ${Math.floor(st.seconds_left / 60)}m ${st.seconds_left % 60}s left` : '';
            if (!live) {
                _supportCode = null;
                if (_supportPoll) { clearInterval(_supportPoll); _supportPoll = null; }
                return;
            }
            document.getElementById('support-code').textContent = _supportCode || '••••-••••';
            document.getElementById('support-code-gone').style.display = _supportCode ? 'none' : '';
            const urlEl = document.getElementById('support-url');
            urlEl.textContent = _supportUrl || '';
            urlEl.href = _supportUrl || '#';

            const pend = document.getElementById('support-pending');
            pend.innerHTML = '';
            (st.pending || []).forEach(p => {
                const row = document.createElement('div');
                row.className = 'danger-box';
                row.style.marginBottom = '6px';
                row.append(`Someone at ${p.ip} is asking to connect. `);
                const yes = document.createElement('button');
                yes.type = 'button'; yes.textContent = 'Accept';
                yes.className = 'btn-save'; yes.style.cssText = 'background: var(--success-solid); width: auto; margin: 0 6px 0 0; padding: 4px 12px;';
                yes.onclick = () => decideSupport(p.id, 'accept');
                const no = document.createElement('button');
                no.type = 'button'; no.textContent = 'Deny';
                no.className = 'btn-save'; no.style.cssText = 'background: var(--danger-solid); width: auto; margin: 0; padding: 4px 12px;';
                no.onclick = () => decideSupport(p.id, 'deny');
                row.append(yes, no);
                pend.appendChild(row);
            });
            pend.style.display = (st.pending || []).length ? '' : 'none';
            const con = document.getElementById('support-connected');
            con.textContent = st.connected ? `Connected: ${st.connected_ip}. Press Stop to cut them off at any time.` : '';
            con.style.display = st.connected ? '' : 'none';
        }

        async function loadSupportStatus() {
            try {
                const st = await fetch('/api/support/status').then(r => r.json());
                if (st.success === false) return;
                renderSupport(st);
                if (st.active && !_supportPoll) _supportPoll = setInterval(loadSupportStatus, 3000);
            } catch (e) { /* the card is advisory; a failed poll leaves it as it was */ }
        }

        async function startSupport() {
            const btn = document.getElementById('support-start-btn');
            btn.disabled = true;
            supportError('');
            btn.textContent = '⏳ Starting the tunnel...';
            try {
                const resp = await fetch('/api/support/start', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        level: document.getElementById('support-level').value,
                        minutes: parseInt(document.getElementById('support-minutes').value, 10),
                    }),
                });
                const data = await resp.json();
                if (!resp.ok || !data.success) throw new Error(data.error || 'Could not start');
                _supportCode = data.code;
                _supportUrl = data.url;
                await loadSupportStatus();
            } catch (e) {
                supportError('Could not start support: ' + e.message);
            } finally {
                btn.disabled = false;
                btn.textContent = '▶️ Start support session';
            }
        }

        async function decideSupport(id, decision) {
            await fetch(`/api/support/requests/${encodeURIComponent(id)}/${decision}`, { method: 'POST' });
            loadSupportStatus();
        }

        async function stopSupport() {
            await fetch('/api/support/stop', { method: 'POST' });
            _supportCode = null;
            await loadSupportStatus();
            if (typeof loadTunnelStatus === 'function') loadTunnelStatus();
        }

        function copySupport(btn) {
            if (!_supportUrl || !_supportCode) return;
            copyEndpoint(`${_supportUrl}\nCode: ${_supportCode}`, btn);
        }

        updateSupportLevelHint();
        loadSupportStatus();
