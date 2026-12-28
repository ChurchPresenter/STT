
        function copyTunnelUrl(btn) {
            if (!_tunnelUrl) return;
            copyEndpoint(_tunnelUrl, btn);
        }

        let _urlProfiles = null;

        // Share links use /profile/<name> rather than the bare URL with a query
        // string: short enough to paste into a message, ungated so the recipient
        // needs no login, and it keeps working if the profile's parameters are
        // edited later — a captured query string would not.
        function profileShareUrl(name) {
            return _tunnelUrl + '/profile/' + encodeURIComponent(name);
        }

        function copyProfileLink(name, btn) {
            if (!_tunnelUrl) return;
            copyEndpoint(profileShareUrl(name), btn);
        }

        async function loadUrlProfiles() {
            if (_urlProfiles) return _urlProfiles;
            try {
                const resp = await fetch('/api/url-builder/profiles');
                const data = await resp.json();
                if (data.success) {
                    _urlProfiles = { profiles: data.profiles || [], active: data.active || '' };
                }
            } catch (e) {
                console.error('Error loading URL profiles:', e);
            }
            return _urlProfiles;
        }

        async function renderTunnelProfiles() {
            const wrap = document.getElementById('tunnel-profiles');
            const list = document.getElementById('tunnel-profiles-list');
            // No tunnel, no links — never offer a link to something that is gone.
            if (!_tunnelUrl) { wrap.style.display = 'none'; return; }

            const data = await loadUrlProfiles();
            if (!data) { wrap.style.display = 'none'; return; }

            wrap.style.display = '';
            if (!data.profiles.length) {
                list.innerHTML = '<div style="font-size: 0.8em; color: var(--text-muted);">'
                    + 'No saved views yet — create one in the '
                    + '<a href="/url-builder" style="color: var(--accent);">URL Builder</a>.</div>';
                return;
            }

            list.innerHTML = '';
            for (const p of data.profiles) {
                const row = document.createElement('div');
                row.style.cssText = 'display: flex; align-items: center; gap: 8px; flex-wrap: wrap;';

                const name = document.createElement('span');
                name.textContent = p.name;
                name.style.cssText = 'font-size: 0.85em; color: var(--text-primary);';
                row.appendChild(name);

                if (p.name === data.active) {
                    // The bare URL resolves here, so say which one it is —
                    // otherwise it is easy to share the same view twice.
                    const badge = document.createElement('span');
                    badge.textContent = 'default';
                    badge.style.cssText = 'font-size: 0.7em; background: var(--bg-elevated); '
                        + 'color: var(--text-secondary); padding: 1px 6px; border-radius: var(--radius-sm);';
                    row.appendChild(badge);
                }

                const btn = document.createElement('button');
                btn.type = 'button';
                btn.textContent = 'Copy link';
                btn.className = 'btn-save';
                btn.style.cssText = 'background: var(--bg-elevated); color: var(--text-primary); '
                    + 'flex: 0 0 auto; width: auto; margin: 0 0 0 auto; padding: 3px 10px; font-size: 0.8em;';
                btn.addEventListener('click', () => copyProfileLink(p.name, btn));
                row.appendChild(btn);

                list.appendChild(row);
            }
        }

        // Copy endpoint URL to clipboard
        function copyEndpoint(url, btn) {
            // Use clipboard API if available, otherwise fallback
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(url).then(() => {
                    flashCopied(btn);
                }).catch(() => {
                    fallbackCopyEndpoint(url, btn);
                });
            } else {
                fallbackCopyEndpoint(url, btn);
            }
        }

        // Fallback copy for non-HTTPS or older browsers
        function fallbackCopyEndpoint(url, btn) {
            const textarea = document.createElement('textarea');
            textarea.value = url;
            textarea.style.position = 'fixed';
            textarea.style.opacity = '0';
            document.body.appendChild(textarea);
            textarea.select();
            try {
                document.execCommand('copy');
                flashCopied(btn);
            } catch (err) {
                showAlert('❌ Failed to copy URL', 'error');
            }
            document.body.removeChild(textarea);
        }

        // Load settings on page load
        document.addEventListener('DOMContentLoaded', () => {
            loadSettings();
            loadDiskSpace(); // Load disk space information
            loadApiEndpoints(); // Load API endpoints
            checkTranscriptionStatus(); // Check if transcription is running
            // Poll transcription status every 2 seconds
            setInterval(checkTranscriptionStatus, 2000);

            loadTunnelStatus(); // Cloudflare tunnel state
            // Poll often enough that the auto-stop countdown reads sensibly
            setInterval(loadTunnelStatus, 3000);

            // Initialize and update current date/time
            updateCurrentDateTime();
            setInterval(updateCurrentDateTime, 1000);
        });
