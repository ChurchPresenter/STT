
        async function updateCurrentDateTime() {
            try {
                const response = await fetch('/api/server/time');
                const data = await response.json();

                if (data.success) {
                    // Display server time
                    document.getElementById('current_datetime').textContent = data.formatted;

                    // Display server-process uptime (ticks each second via this 1 Hz poll)
                    if (typeof data.uptime_seconds === 'number') {
                        document.getElementById('server_uptime').textContent = formatUptime(data.uptime_seconds);
                    }

                    // Display running version (static for this process).
                    // Prefer git describe (tag + commits since + commit) — the
                    // VERSION file only changes on releases; fall back to it
                    // for frozen builds with no .git.
                    if (data.version) {
                        document.getElementById('server_version').textContent =
                            data.display_version || data.describe || (data.commit ? `${data.version} (${data.commit})` : data.version);
                    }

                    // Check for timezone/date mismatch using explicit server values
                    const browserDate = new Date();

                    // Compare date components directly from server response
                    const serverDateStr = `${data.year}-${data.month}-${data.day}`;
                    const browserDateStr = `${browserDate.getFullYear()}-${browserDate.getMonth() + 1}-${browserDate.getDate()}`;
                    const dateDiff = serverDateStr !== browserDateStr;

                    // Compare hour and minute from server response
                    let hourDiff = Math.abs(data.hour - browserDate.getHours());
                    if (hourDiff > 12) hourDiff = 24 - hourDiff;

                    // Calculate minute difference (accounting for hour boundaries)
                    const serverTotalMinutes = data.hour * 60 + data.minute;
                    const browserTotalMinutes = browserDate.getHours() * 60 + browserDate.getMinutes();
                    let minuteDiff = Math.abs(serverTotalMinutes - browserTotalMinutes);
                    // Handle day boundary (e.g., 23:55 vs 00:05 = 10 minutes, not 1430)
                    if (minuteDiff > 720) minuteDiff = 1440 - minuteDiff;

                    const warningDiv = document.getElementById('timezone_warning');
                    // Trigger warning if: date differs, OR hour differs, OR minute differs by > 2 minutes
                    if (dateDiff || hourDiff >= 1 || minuteDiff > 2) {
                        let diffText = '';
                        if (dateDiff && hourDiff >= 1) {
                            diffText = `different date and ${hourDiff} hour(s)`;
                        } else if (dateDiff && minuteDiff > 2) {
                            diffText = `different date and ${minuteDiff} minute(s)`;
                        } else if (dateDiff) {
                            diffText = 'different date';
                        } else if (hourDiff >= 1) {
                            diffText = `${hourDiff} hour(s)`;
                        } else {
                            diffText = `${minuteDiff} minute(s)`;
                        }
                        document.getElementById('time_diff').textContent = diffText;
                        warningDiv.style.display = 'block';
                    } else {
                        warningDiv.style.display = 'none';
                    }

                    // Store server time for preview updates
                    window.serverTime = new Date(data.timestamp * 1000);
                    updatePreview();
                }
            } catch (error) {
                // Fallback to browser time if API fails
                const now = new Date();
                const options = {
                    weekday: 'long', year: 'numeric', month: 'long', day: 'numeric',
                    hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true
                };
                document.getElementById('current_datetime').textContent = now.toLocaleString('en-US', options) + ' (browser time)';
                document.getElementById('server_uptime').textContent = '—';
                window.serverTime = now;
                // leave version as-is (last known); it's static per process
            }
        }

        function formatUptime(total) {
            const s = Math.max(0, Math.floor(total));
            const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600),
                  m = Math.floor((s % 3600) / 60), sec = s % 60;
            const p = [];
            if (d) p.push(d + 'd');
            if (d || h) p.push(h + 'h');
            if (d || h || m) p.push(m + 'm');
            p.push(sec + 's');
            return p.join(' ');
        }

        async function loadSettings() {
            try {
                const response = await fetch('/api/config');
                const data = await response.json();

                if (data.success) {
                    const config = data.config;
                    currentConfig = config;  // keep latest config for the reset dialog

                    // Diagnostics: absent key = enabled (matches the server default)
                    document.getElementById('sentry_enabled').checked = config.crash_reporting?.sentry_enabled !== false;

                    // Network settings
                    document.getElementById('host').value = config.web_server?.host || '0.0.0.0';
                    document.getElementById('port').value = config.web_server?.port || 8080;
                    document.getElementById('update_interval').value = config.web_server?.update_interval || 0.5;

                    // IP Whitelist
                    const whitelist = config.web_server?.settings_ip_whitelist || ['127.0.0.1', '::1', '192.168.2.0/24'];
                    document.getElementById('ip_whitelist').value = Array.isArray(whitelist) ? whitelist.join('\n') : whitelist;
                    document.getElementById('access_token').value = config.web_server?.access_token || '';
                    document.getElementById('server_password').value = '';
                    document.getElementById('default-password-warning').style.display = data.default_password ? '' : 'none';
                    updateAccessTokenExample();

                    // Database settings
                    document.getElementById('database_path').value = config.database?.path || '';
                    document.getElementById('database_path_format').value = config.database?.path_format || '%Y/%m';
                    document.getElementById('database_filename_format').value = config.database?.filename_format || '%Y-%m-%d_%H%M%S';
                    document.getElementById('database_filename_prefix').value = config.database?.filename_prefix || '';
                    document.getElementById('audio_autostart_enabled').checked = config.audio?.autostart === true;
                    document.getElementById('srt_generation_enabled').checked = config.database?.srt_enabled !== false;
                    document.getElementById('html_generation_enabled').checked = config.database?.html_enabled !== false;
                    document.getElementById('translation_srt_enabled').checked = config.live_translation?.srt_enabled !== false;
                    document.getElementById('translation_html_enabled').checked = config.live_translation?.html_enabled !== false;

                    // Audio backup settings
                    // Support both old "enabled" and new "wav_enabled" for backward compatibility
                    document.getElementById('audio_backup_wav_enabled').checked = config.audio_backup?.wav_enabled ?? config.audio_backup?.enabled ?? true;
                    document.getElementById('audio_backup_ts_enabled').checked = config.audio_backup?.ts_enabled !== false;
                    document.getElementById('audio_backup_path').value = config.audio_backup?.base_directory || '';
                    document.getElementById('audio_backup_path_format').value = config.audio_backup?.path_format || '%Y/%m';
                    document.getElementById('audio_backup_filename_format').value = config.audio_backup?.filename_format || '%Y-%m-%d_%H%M%S';
                    document.getElementById('audio_filename_prefix').value = config.audio_backup?.filename_prefix || '';

                    // Update previews after loading settings
                    updatePreview();
                } else {
                    showAlert('Error loading settings: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error loading settings: ' + error.message, 'error');
            }
        }

        async function saveSettings(event) {
            if (event) event.preventDefault();

            // Parse IP whitelist from textarea (one per line)
            const ipWhitelistText = document.getElementById('ip_whitelist').value;
            const ipWhitelist = ipWhitelistText.split('\n')
                .map(line => line.trim())
                .filter(line => line.length > 0);

            const settings = {
                web_server: {
                    host: document.getElementById('host').value,
                    port: parseInt(document.getElementById('port').value),
                    update_interval: parseFloat(document.getElementById('update_interval').value),
                    settings_ip_whitelist: ipWhitelist,
                    access_token: document.getElementById('access_token').value.trim()
                },
                database: {
                    path: document.getElementById('database_path').value.trim(),
                    path_format: document.getElementById('database_path_format').value.trim(),
                    filename_format: document.getElementById('database_filename_format').value.trim(),
                    filename_prefix: document.getElementById('database_filename_prefix').value.trim(),
                    srt_enabled: document.getElementById('srt_generation_enabled').checked,
                    html_enabled: document.getElementById('html_generation_enabled').checked
                },
                audio: {
                    // /api/config deep-merges, so the other audio.* keys are untouched
                    autostart: document.getElementById('audio_autostart_enabled').checked
                },
                live_translation: {
                    srt_enabled: document.getElementById('translation_srt_enabled').checked,
                    html_enabled: document.getElementById('translation_html_enabled').checked
                },
                crash_reporting: {
                    // /api/config deep-merges, so the DSN/sampling keys are untouched
                    sentry_enabled: document.getElementById('sentry_enabled').checked
                },
                audio_backup: {
                    wav_enabled: document.getElementById('audio_backup_wav_enabled').checked,
                    ts_enabled: document.getElementById('audio_backup_ts_enabled').checked,
                    base_directory: document.getElementById('audio_backup_path').value.trim(),
                    path_format: document.getElementById('audio_backup_path_format').value.trim(),
                    filename_format: document.getElementById('audio_backup_filename_format').value.trim(),
                    filename_prefix: document.getElementById('audio_filename_prefix').value.trim()
                }
            };

            const newPassword = document.getElementById('server_password').value.trim();
            if (newPassword) settings.web_server.password_auth = { password: newPassword };

            try {
                const response = await fetch('/api/config', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(settings)
                });

                const data = await response.json();
                if (data.success) {
                    if (newPassword) {
                        document.getElementById('server_password').value = '';
                        document.getElementById('default-password-warning').style.display =
                            newPassword.toLowerCase() === 'admin' ? '' : 'none';
                    }
                    showAlert('✅ Settings saved successfully!\n\n⚠️ Please restart the application for changes to take effect.', 'success');
                    markClean();
                    if (window.refreshSysreqBanner) window.refreshSysreqBanner();
                } else {
                    showAlert('❌ Error saving settings: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error saving settings: ' + error.message, 'error');
            }
        }

        // Unsaved changes detection
        let unsavedChanges = false;

        function markDirty() {
            if (!unsavedChanges) {
                unsavedChanges = true;
                document.getElementById('unsaved-bar').classList.add('is-visible');
            }
        }

        function markClean() {
            unsavedChanges = false;
            document.getElementById('unsaved-bar').classList.remove('is-visible');
        }
        unsavedGuard.add({
            dirty: () => unsavedChanges,
            save: async () => {
                if (document.getElementById('serverForm').reportValidity()) await saveSettings();
            },
            note: 'Changes here take effect after STT is restarted.',
        });

        (function() {
            const panel = document.querySelector('.settings-panel');
            panel.addEventListener('input', markDirty);
            panel.addEventListener('change', markDirty);
        })();

        // Nuclear reset - resets ALL settings to defaults with backup
        async function resetAllToDefaults() {
            const confirmation1 = confirm(
                '⚠️ WARNING: NUCLEAR RESET ⚠️\n\n' +
                'This will reset EVERYTHING to defaults:\n\n' +
                '• Live transcription settings\n' +
                '• Database paths and settings\n' +
                '• Audio backup settings\n' +
                '• Web server settings\n' +
                '• Microphone selection\n' +
                '• IP whitelist\n' +
                '• Timezone settings\n' +
                '• Word highlighting\n' +
                '• File manager settings\n' +
                '• ALL custom configurations\n\n' +
                'A backup will be created automatically before resetting.\n\n' +
                'Are you ABSOLUTELY SURE?'
            );

            if (!confirmation1) return;

            const currentMic = currentConfig.audio?.default_microphone_name
                || currentConfig.audio?.default_microphone
                || 'default';
            const confirmation2 = confirm(
                '⚠️ FINAL WARNING ⚠️\n\n' +
                'You will lose ALL custom settings including:\n' +
                '• Your sliding window parameters\n' +
                '• Your microphone (' + currentMic + ')\n' +
                '• Your IP whitelist\n\n' +
                'A backup will be saved as config.json.backup.[timestamp]\n\n' +
                'Type "RESET" in the next prompt to confirm.'
            );

            if (!confirmation2) return;

            const userInput = prompt('Type "RESET" to confirm complete reset:');
            if (userInput !== 'RESET') {
                showAlert('❌ Reset cancelled. Settings unchanged.', 'error');
                return;
            }

            try {
                showAlert('🔄 Creating backup and resetting to defaults...', 'success');

                const response = await fetch('/api/config/reset', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ create_backup: true })
                });

                const data = await response.json();
                if (data.success) {
                    let message = '✅ ' + data.message;
                    if (data.backup_path) {
                        message += '\n\n💾 Backup saved: ' + data.backup_path;
                    }
                    message += '\n\n⚠️ The page will reload to apply changes.';
                    showAlert(message, 'success');
                    markClean();  // what was typed is reset as well
                    // Reload page after delay
                    setTimeout(() => location.reload(), 3000);
                } else {
                    showAlert('❌ Failed to reset: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        // Update live preview for path and filename formats (using Python strftime format)
        function updatePreview() {
            // Use server time if available, otherwise fallback to browser time
            const now = window.serverTime || new Date();

            // Helper function to format using Python strftime codes
            const strftimeFormat = (format) => {
                if (!format) return '';

                const dayNames = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
                const monthNames = ['January', 'February', 'March', 'April', 'May', 'June',
                                   'July', 'August', 'September', 'October', 'November', 'December'];

                // Calculate week number
                const startOfYear = new Date(now.getFullYear(), 0, 1);
                const days = Math.floor((now - startOfYear) / (24 * 60 * 60 * 1000));
                const weekNum = Math.ceil((days + startOfYear.getDay() + 1) / 7);

                return format
                    .replace(/%Y/g, now.getFullYear())
                    .replace(/%m/g, String(now.getMonth() + 1).padStart(2, '0'))
                    .replace(/%d/g, String(now.getDate()).padStart(2, '0'))
                    .replace(/%H/g, String(now.getHours()).padStart(2, '0'))
                    .replace(/%M/g, String(now.getMinutes()).padStart(2, '0'))
                    .replace(/%S/g, String(now.getSeconds()).padStart(2, '0'))
                    .replace(/%A/g, dayNames[now.getDay()])
                    .replace(/%B/g, monthNames[now.getMonth()])
                    .replace(/%W/g, String(weekNum).padStart(2, '0'));
            };

            // Database previews - show FULL path including filename
            const dbPath = document.getElementById('database_path').value.trim() || '_AUTOMATIC_BACKUP';
            const dbPathFormat = document.getElementById('database_path_format').value.trim() || '%Y/%m';
            const dbFilenameFormat = document.getElementById('database_filename_format').value.trim() || '%Y-%m-%d_%H%M%S';
            const dbPrefix = document.getElementById('database_filename_prefix').value.trim();

            const formattedDbPath = strftimeFormat(dbPathFormat);
            const formattedDbFilename = strftimeFormat(dbFilenameFormat);
            const dbFilenameWithPrefix = dbPrefix ? `${formattedDbFilename}_${dbPrefix}` : formattedDbFilename;
            const fullDbPath = `${dbPath}/${formattedDbPath}/${dbFilenameWithPrefix}.db`;

            document.getElementById('database_path_preview').textContent = fullDbPath;

            // Audio backup previews - show FULL path including filename
            // Use same base path and path format as database for consistency
            const audioPath = document.getElementById('audio_backup_path').value.trim() || dbPath;
            const audioPathFormat = document.getElementById('audio_backup_path_format').value.trim() || dbPathFormat;
            const audioFilenameFormat = document.getElementById('audio_backup_filename_format').value.trim() || '%Y-%m-%d_%H%M%S';
            const audioPrefix = document.getElementById('audio_filename_prefix').value.trim();

            const formattedAudioPath = strftimeFormat(audioPathFormat);
            const formattedAudioFilename = strftimeFormat(audioFilenameFormat);
            const audioFilenameWithPrefix = audioPrefix ? `${formattedAudioFilename}_${audioPrefix}` : formattedAudioFilename;
            const basePath = `${audioPath}/${formattedAudioPath}/${audioFilenameWithPrefix}`;

            document.getElementById('audio_path_preview_wav').textContent = `.wav: ${basePath}.wav`;
            document.getElementById('audio_path_preview_ts').textContent = `.ts: ${basePath}.ts`;
        }

        // Show alert message
        function showAlert(message, type) {
            const alert = document.getElementById('alert_message');
            alert.textContent = message;
            alert.className = `alert ${type} show`;
            setTimeout(() => {
                alert.classList.remove('show');
            }, 5000);
        }

        // Check transcription status and lock/unlock fields
        async function checkTranscriptionStatus() {
            try {
                const response = await pollFetch('/api/transcription/status');
                const data = await response.json();

                if (data.success) {
                    const isRunning = data.state?.running || false;
                    lockDatabaseFields(isRunning);
                }
            } catch (error) {
                console.error('Error checking transcription status:', error);
            }
        }

        // Lock or unlock database and audio backup fields
        function lockDatabaseFields(lock) {
            const fields = [
                'database_path',
                'database_path_format',
                'database_filename_format',
                'database_filename_prefix',
                'srt_generation_enabled',
                'html_generation_enabled',
                'translation_srt_enabled',
                'translation_html_enabled',
                'audio_backup_wav_enabled',
                'audio_backup_ts_enabled',
                'audio_backup_path',
                'audio_backup_path_format',
                'audio_backup_filename_format',
                'audio_backup_filename_prefix'
            ];

            fields.forEach(fieldId => {
                const field = document.getElementById(fieldId);
                if (field) {
                    field.disabled = lock;
                    if (lock) {
                        field.style.opacity = '0.6';
                        field.style.cursor = 'not-allowed';
                        field.title = 'Stop live transcription before changing this setting';
                    } else {
                        field.style.opacity = '1';
                        field.style.cursor = '';
                        field.title = '';
                    }
                }
            });

            // Show/hide warning banner
            const warningBanner = document.getElementById('transcription_lock_warning');
            if (warningBanner) {
                warningBanner.style.display = lock ? 'block' : 'none';
            }

            // Also disable the save button if transcription is running
            const saveBtn = document.querySelector('button[type="submit"]');
            if (saveBtn) {
                if (lock) {
                    saveBtn.disabled = true;
                    saveBtn.style.opacity = '0.6';
                    saveBtn.style.cursor = 'not-allowed';
                    saveBtn.title = 'Stop live transcription before saving settings';
                } else {
                    saveBtn.disabled = false;
                    saveBtn.style.opacity = '1';
                    saveBtn.style.cursor = 'pointer';
                    saveBtn.title = '';
                }
            }
        }

        // Restart server
        async function downloadDiagnosticReport() {
            // Fetched rather than linked so an auth failure surfaces as a message
            // instead of a browser download containing an error page.
            const status = document.getElementById('diagnostic-status');
            status.textContent = 'Collecting…';
            try {
                const response = await fetch('/api/diagnostics/report?format=text');
                if (!response.ok) {
                    status.textContent = response.status === 403
                        ? 'Access denied — log in or use a whitelisted IP.'
                        : 'Could not build the report (HTTP ' + response.status + ').';
                    return;
                }
                const text = await response.text();
                const match = (response.headers.get('Content-Disposition') || '')
                    .match(/filename="([^"]+)"/);
                const blob = new Blob([text], {type: 'text/plain'});
                const url = URL.createObjectURL(blob);
                const link = document.createElement('a');
                link.href = url;
                link.download = match ? match[1] : 'stt-diagnostic.txt';
                document.body.appendChild(link);
                link.click();
                document.body.removeChild(link);
                URL.revokeObjectURL(url);
                status.textContent = 'Downloaded. Please read it before sharing it.';
            } catch (e) {
                status.textContent = 'Could not build the report: ' + e.message;
            }
        }

        async function restartServer() {
            if (!confirm('Are you sure you want to restart the server? This will temporarily disconnect all users.')) {
                return;
            }

            try {
                showAlert('Restarting server... Please wait 10-15 seconds and refresh the page.', 'info');

                const response = await fetch('/api/server/restart', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.success) {
                    showAlert('Server is restarting... Page will reload automatically.', 'success');

                    // Auto-reload page after 12 seconds
                    setTimeout(() => {
                        window.location.reload();
                    }, 12000);
                } else {
                    showAlert('Failed to restart server: ' + data.error, 'error');
                }
            } catch (error) {
                // This is expected - server is restarting
                showAlert('Server is restarting... Page will reload automatically.', 'success');
                setTimeout(() => {
                    window.location.reload();
                }, 12000);
            }
        }

        function updateAccessTokenExample() {
            const el = document.getElementById('access_token_example');
            if (!el) return;
            const t = document.getElementById('access_token').value.trim();
            el.textContent = t
                ? ('Example URL: ' + window.location.origin + '/?key=' + encodeURIComponent(t))
                : 'Enter or generate a token to enable ?key= URL access.';
        }

        async function generateAccessToken() {
            try {
                const response = await fetch('/api/server/access-token', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                const data = await response.json();
                if (data.success && data.token) {
                    document.getElementById('access_token').value = data.token;
                    updateAccessTokenExample();
                    showAlert('Token generated — click 💾 Save Settings to apply it.', 'info');
                } else {
                    showAlert('Failed to generate token: ' + (data.error || 'unknown error'), 'error');
                }
            } catch (error) {
                showAlert('Failed to generate token: ' + error.message, 'error');
            }
        }

        async function updateServer() {
            if (!confirm('Pull the latest code and restart the server? This applies updates now instead of waiting for the nightly check, and briefly disconnects all users.')) {
                return;
            }

            try {
                showAlert('Checking for updates...', 'info');

                const response = await fetch('/api/server/update', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                const data = await response.json();

                if (data.updated) {
                    // New code pulled -> server is restarting; reload like restartServer().
                    showAlert('Updated — restarting... Page will reload automatically.', 'success');
                    setTimeout(() => {
                        window.location.reload();
                    }, 12000);
                } else {
                    // Nothing changed (up-to-date / dirty / diverged / not a checkout).
                    showAlert(data.message || (data.error ? ('Update failed: ' + data.error) : 'No update applied.'),
                              data.success ? 'info' : 'error');
                }
            } catch (error) {
                // Connection dropped mid-restart -> treat as a successful restart.
                showAlert('Updated — restarting... Page will reload automatically.', 'success');
                setTimeout(() => {
                    window.location.reload();
                }, 12000);
            }
        }

        async function logout() {
            if (!confirm('Are you sure you want to logout? You will need to authenticate again to access settings.')) {
                return;
            }

            try {
                showAlert('Logging out...', 'info');

                const response = await fetch('/api/auth/logout', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    }
                });

                // Parse only if it claims to be JSON: a proxy or tunnel error
                // page would otherwise be reported as a network failure, which
                // sends anyone debugging it in the wrong direction.
                const contentType = (response.headers.get('Content-Type') || '').toLowerCase();
                const data = contentType.includes('application/json') ? await response.json() : null;

                if (data === null) {
                    showAlert(`Unexpected response from the server (HTTP ${response.status}).`, 'error');
                } else if (data.success) {
                    showAlert('Logged out successfully. Redirecting...', 'success');

                    // Clear localStorage backup
                    localStorage.removeItem('auth_session');

                    // Redirect to home page after short delay
                    setTimeout(() => {
                        window.location.href = '/';
                    }, 1000);
                } else {
                    showAlert('Logout failed: ' + (data.error || `HTTP ${response.status}`), 'error');
                }
            } catch (error) {
                console.error('Logout error:', error);
                showAlert('Could not reach the server to log out. Check the connection and try again.', 'error');
            }
        }

        // Lightweight tooltip for [data-tip] elements. Delegated on document so it
        // covers dynamically-rendered content (the endpoint badges), body-anchored
        // (position:fixed) so the scrollable endpoints list can't clip it, and it
        // triggers on hover, keyboard focus, and tap (native title does none of
        // these reliably — nothing at all on touch).
        (function initAppTooltip() {
            const tip = document.createElement('div');
            tip.id = 'app-tooltip';
            document.body.appendChild(tip);
            let current = null;

            function show(el) {
                const text = el.getAttribute('data-tip');
                if (!text) return;
                tip.textContent = text;
                tip.classList.add('show');
                const r = el.getBoundingClientRect();
                const tw = tip.offsetWidth, th = tip.offsetHeight;
                let left = r.left + r.width / 2 - tw / 2;
                let top = r.top - th - 8;                 // prefer above
                if (top < 4) top = r.bottom + 8;          // flip below if no room
                left = Math.max(4, Math.min(left, window.innerWidth - tw - 4));
                tip.style.left = left + 'px';
                tip.style.top = top + 'px';
                current = el;
            }
            function hide() { tip.classList.remove('show'); current = null; }

            document.addEventListener('mouseover', e => {
                const el = e.target.closest('[data-tip]');
                if (el) show(el);
            });
            document.addEventListener('mouseout', e => {
                if (current && e.target.closest('[data-tip]') === current) hide();
            });
            document.addEventListener('focusin', e => {
                const el = e.target.closest('[data-tip]');
                if (el) show(el);
            });
            document.addEventListener('focusout', hide);
            document.addEventListener('click', e => {   // touch: tap toggles
                const el = e.target.closest('[data-tip]');
                if (el) { current === el ? hide() : show(el); }
                else hide();
            });
            window.addEventListener('scroll', hide, true);
        })();
