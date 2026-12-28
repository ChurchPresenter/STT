
        // Current builder settings as a plain {param: value} object (from the generated URL).
        function getCurrentParams() {
            const params = new URLSearchParams(document.getElementById('customURL').value.split('?')[1]);
            const obj = {};
            for (const [key, value] of params.entries()) obj[key] = value;
            return obj;
        }

        // Backup recall: load settings from whatever URL is in the Generated URL field
        // (paste any generated /?... URL and click Recall).
        function paramsFromLink(val) {
            const qi = val.indexOf('?');
            return Object.fromEntries(new URLSearchParams(qi !== -1 ? val.slice(qi + 1) : val));
        }

        // The controls follow the link box as it is pasted into or edited. The box
        // itself is left exactly as typed (and the cursor where it was): rewriting
        // it mid-edit would fight the person typing.
        function followTypedURL() {
            const field = document.getElementById('customURL');
            const typed = field.value;
            if (!typed.includes('?')) return;  // half-typed or cleared: keep the settings
            const params = paramsFromLink(typed.trim());
            if (!Object.keys(params).length) return;
            const start = field.selectionStart;
            const end = field.selectionEnd;
            applyParametersToForm(params);
            field.value = typed;
            field.setSelectionRange(start, end);
            checkTtsEnabled();
        }

        function recallFromURL() {
            const obj = paramsFromLink(document.getElementById('customURL').value.trim());
            if (!Object.keys(obj).length) {
                showNotification('❌ No settings found in that URL', 'error');
                return;
            }
            applyParametersToForm(obj);   // applies params + regenerates the URL
            showNotification('📥 Loaded settings from URL', 'success');
        }

        function updateProfiles(data) {
            profilesData = { profiles: data.profiles || [], active: data.active || '' };
            renderProfiles();
        }

        function renderProfiles() {
            const list = document.getElementById('profilesList');
            if (!profilesData.profiles.length) {
                list.innerHTML = '<div style="color:#999;padding:8px 0;">No saved profiles yet.</div>';
                return;
            }
            list.innerHTML = profilesData.profiles.map(p => {
                const isActive = p.name === profilesData.active;
                const enc = encodeURIComponent(p.name);
                return `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:6px 0;border-bottom:1px solid var(--border);">
                    <span style="font-weight:600;">${escapeHtml(p.name)}${isActive ? ' <span style="color:var(--accent);">★ root</span>' : ''}</span>
                    <code style="flex:1;min-width:120px;color:#999;font-size:0.8em;">/profile/${escapeHtml(p.name)}</code>
                    <button onclick="recallProfile('${enc}')">📂 Recall</button>
                    <button onclick="copyProfileURL('${enc}', this)" title="Copy display URL">📋 Copy</button>
                    <button onclick="openProfileURL('${enc}')" title="Open display URL">🚀 Open</button>
                    <button onclick="setAsRoot('${enc}')">🏠 Set as Root</button>
                    <button onclick="deleteProfile('${enc}')" title="Delete">🗑</button>
                </div>`;
            }).join('');
        }

        // Clipboard copy that works on plain-HTTP LAN origins (no navigator.clipboard).
        function copyText(text) {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            let ok = false;
            try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
            document.body.removeChild(ta);
            if (!ok && navigator.clipboard) navigator.clipboard.writeText(text).catch(() => {});
        }

        function copyProfileURL(enc, btn) {
            const url = location.origin + '/profile/' + decodeURIComponent(enc);
            copyText(url);
            flashCopied(btn);
        }

        function openProfileURL(enc) {
            window.open(location.origin + '/profile/' + decodeURIComponent(enc), '_blank');
        }

        function loadProfiles() {
            fetch('/api/url-builder/profiles')
                .then(r => r.json())
                .then(d => { if (d.success) updateProfiles(d); })
                .catch(() => {});
        }

        function saveProfile() {
            const name = document.getElementById('profileName').value.trim();
            if (!name) { showNotification('❌ Enter a profile name first', 'error'); return; }
            if (!/^[A-Za-z0-9_-]+$/.test(name)) {
                showNotification('❌ Profile names can only use letters, numbers, - and _ (no spaces) for clean /profile URLs', 'error');
                return;
            }
            fetch('/api/url-builder/profiles', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, params: getCurrentParams() })
            })
            .then(r => r.json())
            .then(d => {
                if (d.success) { updateProfiles(d); showNotification('✅ Saved profile "' + name + '"', 'success'); }
                else showNotification('❌ ' + d.error, 'error');
            })
            .catch(e => showNotification('❌ ' + e.message, 'error'));
        }

        function recallProfile(enc) {
            const name = decodeURIComponent(enc);
            const p = profilesData.profiles.find(x => x.name === name);
            if (!p) return;
            applyParametersToForm(p.params);   // loads params into the form + refreshes URL
            document.getElementById('profileName').value = name;
            showNotification('📂 Recalled "' + name + '"', 'success');
        }

        function setAsRoot(enc) {
            const name = decodeURIComponent(enc);
            fetch('/api/url-builder/profiles/activate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name })
            })
            .then(r => r.json())
            .then(d => {
                if (d.success) { profilesData.active = d.active; renderProfiles(); showNotification('🏠 "' + name + '" is now the root page', 'success'); }
                else showNotification('❌ ' + d.error, 'error');
            })
            .catch(e => showNotification('❌ ' + e.message, 'error'));
        }

        function deleteProfile(enc) {
            const name = decodeURIComponent(enc);
            if (!confirm('Delete profile "' + name + '"?')) return;
            fetch('/api/url-builder/profiles/' + encodeURIComponent(name), { method: 'DELETE' })
            .then(r => r.json())
            .then(d => {
                if (d.success) { updateProfiles(d); showNotification('🗑 Deleted "' + name + '"', 'success'); }
                else showNotification('❌ ' + d.error, 'error');
            })
            .catch(e => showNotification('❌ ' + e.message, 'error'));
        }


        // Apply URL parameters to form. Any field absent from `params` falls back to
        // its value in DEFAULTS, so a partial saved-defaults blob never leaves a field
        // showing a stale value from a previous load.
        function applyParametersToForm(params) {
            // Colors are stored without the leading '#' in params; DEFAULTS keeps it.
            const bgColor = params.bgColor ? '#' + params.bgColor : DEFAULTS.bgColor;
            document.getElementById('url_bgColor').value = bgColor;
            document.getElementById('url_bgColor_text').value = bgColor;
            const textColor = params.textColor ? '#' + params.textColor : DEFAULTS.textColor;
            document.getElementById('url_textColor').value = textColor;
            document.getElementById('url_textColor_text').value = textColor;

            document.getElementById('url_fontSize').value = params.fontSize ?? DEFAULTS.fontSize;
            document.getElementById('url_alignment').value = params.alignment ?? DEFAULTS.alignment;
            document.getElementById('url_verticalAlign').value = params.verticalAlign ?? DEFAULTS.verticalAlign;
            document.getElementById('url_fontFamily').value = params.fontFamily ?? DEFAULTS.fontFamily;
            document.getElementById('url_fontWeight').value = params.fontWeight ?? DEFAULTS.fontWeight;
            document.getElementById('url_lineHeight').value = params.lineHeight ?? DEFAULTS.lineHeight;
            // Padding - support both old single value and new individual values
            const paddingDefault = params.padding ?? DEFAULTS.paddingTop;
            document.getElementById('url_paddingTop').value = params.paddingTop ?? paddingDefault;
            document.getElementById('url_paddingBottom').value = params.paddingBottom ?? paddingDefault;
            document.getElementById('url_paddingLeft').value = params.paddingLeft ?? paddingDefault;
            document.getElementById('url_paddingRight').value = params.paddingRight ?? paddingDefault;
            document.getElementById('url_maxWidth').value = params.maxWidth ?? DEFAULTS.maxWidth;

            // Apply checkboxes (string params parsed to booleans; defaults match DEFAULTS)
            document.getElementById('url_showMenu').checked = params.showMenu !== 'false';
            document.getElementById('url_uppercase').checked = params.uppercase === 'true';
            document.getElementById('url_keepAwake').value = ['true', 'false'].includes(params.keepAwake) ? params.keepAwake : '';
            document.getElementById('url_enableWordHighlight').checked = params.disableWordHighlight !== 'true';
            document.getElementById('url_transparentBg').checked = params.transparentBg === 'true';

            document.getElementById('url_inProgressStyle').value = params.inProgressStyle ?? DEFAULTS.inProgressStyle;
            document.getElementById('url_inProgressOpacity').value = params.inProgressOpacity ?? DEFAULTS.inProgressOpacity;
            updateOpacityLabel();

            // Apply word highlight color override
            if (params.wordHighlightColor) {
                document.getElementById('url_enableWordColorOverride').checked = true;
                document.getElementById('url_wordHighlightColor').value = '#' + params.wordHighlightColor;
                document.getElementById('url_wordHighlightColor_text').value = '#' + params.wordHighlightColor;
                toggleWordColorPicker();
            } else {
                document.getElementById('url_enableWordColorOverride').checked = false;
                toggleWordColorPicker();
            }

            document.getElementById('url_maxLines').value = params.maxLines ?? DEFAULTS.maxLines;

            // Apply translation display parameters
            document.getElementById('url_translationMode').value = params.mode ?? DEFAULTS.translationMode;
            // Reconstruct full layout value from layout + inverse params
            let layoutValue = params.layout || 'stacked';
            if (params.inverse === 'true') {
                layoutValue += '_inverse';
            }
            document.getElementById('url_translationLayout').value = layoutValue;
            document.getElementById('url_hideInProgress').checked = params.hideInProgress === 'true';
            document.getElementById('url_hideTranslateInProgress').checked = params.hideTranslateInProgress === 'true';
            document.getElementById('url_dripSpeed').value = params.dripSpeed ?? DEFAULTS.dripSpeed;
            document.getElementById('url_showAll').checked = params.showAll === 'true';
            document.getElementById('url_hideMusicSegments').checked = params.hideMusicSegments === 'true';
            document.getElementById('url_audioStream').checked = params.audioStream === 'true';
            document.getElementById('url_audioQualityHq').checked = params.audioQuality === 'hq';
            document.getElementById('url_ttsAudio').checked = params.ttsAudio === 'true';

            // Update URL with loaded defaults
            updateCustomURL();
        }

        function showNotification(message, type) {
            const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            const notification = document.createElement('div');
            notification.style.cssText = `
                position: fixed;
                top: 20px;
                right: 20px;
                padding: 15px 20px;
                border-radius: 8px;
                color: white;
                font-weight: 500;
                z-index: 1000;
                max-width: 400px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.15);
                ${reduceMotion ? '' : 'animation: slideIn 0.3s ease;'}
            `;
            notification.style.background = type === 'success' ? 'var(--success)' : 'var(--danger)';
            notification.textContent = message;
            document.body.appendChild(notification);

            const announce = document.getElementById('url-builder-announce');
            if (announce) announce.textContent = message;

            setTimeout(() => {
                if (!reduceMotion) notification.style.animation = 'slideOut 0.3s ease';
                setTimeout(() => {
                    if (notification.parentNode) document.body.removeChild(notification);
                }, reduceMotion ? 0 : 300);
            }, 3000);
        }

        // Add animations
        const style = document.createElement('style');
        style.textContent = `
            @keyframes slideIn {
                from {
                    transform: translateX(100%);
                    opacity: 0;
                }
                to {
                    transform: translateX(0);
                    opacity: 1;
                }
            }
            @keyframes slideOut {
                from {
                    transform: translateX(0);
                    opacity: 1;
                }
                to {
                    transform: translateX(100%);
                    opacity: 0;
                }
            }
        `;
        document.head.appendChild(style);

        // Check transcription status and switch between iframe/placeholder
        function checkPreviewTranscriptionStatus() {
            pollFetch('/api/transcription/status')
                .then(response => response.json())
                .then(data => {
                    const iframe = document.getElementById('live-iframe');
                    const placeholder = document.getElementById('preview-placeholder');
                    const wasRunning = isTranscriptionRunning;
                    isTranscriptionRunning = data.state?.running || false;

                    if (isTranscriptionRunning) {
                        // Show iframe with live transcription
                        iframe.style.display = 'block';
                        placeholder.style.display = 'none';

                        // Set iframe src if just started running or not set yet
                        if (!wasRunning || !iframe.src || iframe.src === 'about:blank') {
                            const url = document.getElementById('customURL').value;
                            if (url) {
                                iframe.src = url;
                            }
                        }
                    } else {
                        // Show styled sample text placeholder
                        iframe.style.display = 'none';
                        iframe.src = 'about:blank'; // Clear iframe
                        placeholder.style.display = 'block';
                    }
                })
                .catch(error => {
                    console.error('Error checking transcription status:', error);
                    // On error, show placeholder
                    const iframe = document.getElementById('live-iframe');
                    const placeholder = document.getElementById('preview-placeholder');
                    iframe.style.display = 'none';
                    placeholder.style.display = 'block';
                    isTranscriptionRunning = false;
                });
        }

        // ttsAudio=true only subscribes the display to the audio room — it cannot
        // turn TTS on. Say so here rather than letting the operator discover it as
        // silence during a service. Advisory only: the checkbox stays usable, since
        // building the URL before enabling TTS is a reasonable order of operations.
        function checkTtsEnabled() {
            fetch('/api/tts/status')
                .then(r => r.json())
                .then(data => {
                    const notice = document.getElementById('tts_disabled_notice');
                    if (!notice) return;
                    notice.style.display = (data && data.success && data.enabled) ? 'none' : 'block';
                })
                .catch(() => {});  // advisory — a failed probe just leaves it hidden
        }

        function checkTranslateInProgressEnabled() {
            fetch('/api/translation/settings')
                .then(r => r.json())
                .then(data => {
                    const enabled = data.success && data.settings && data.settings.translate_in_progress;
                    const checkbox = document.getElementById('url_hideTranslateInProgress');
                    const group = document.getElementById('hideTranslateInProgressGroup');
                    checkbox.disabled = !enabled;
                    group.style.opacity = enabled ? '' : '0.4';
                    group.title = enabled ? '' : 'In-progress translation is disabled — hiding it is always on';
                    // When in-progress is disabled, force-check so hideTranslateInProgress=true
                    // is still added to the URL (required for drip feed to work)
                    if (!enabled) {
                        checkbox.checked = true;
                        updateCustomURL();
                    }
                })
                .catch(() => {});
        }

        // Initialize on page load
        document.addEventListener('DOMContentLoaded', () => {
            // The builder always opens at code defaults (DEFAULTS / the HTML field
            // defaults). The saved url_builder_defaults blob is intentionally NOT loaded
            // here — it only drives the root "/" redirect (see the index route). This
            // keeps "Save as Default" a one-way action: it sets what "/" shows, without
            // turning the builder into an editor of its own last-saved state.
            checkTranslateInProgressEnabled();
            checkTtsEnabled();
            loadProfiles();

            updateCustomURL();
            updatePreview();

            // Check transcription status periodically (switches between iframe/placeholder)
            checkPreviewTranscriptionStatus();
            setInterval(checkPreviewTranscriptionStatus, 3000);
        });
