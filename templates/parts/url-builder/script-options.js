        // Single source of truth for every form field's default value.
        // NOTE: the HTML value=/checked/selected attributes are the fresh-load
        // fallback and must be kept in sync with these values.
        const DEFAULTS = {
            fontSize: '32',
            bgColor: '#000000',
            textColor: '#FFFFFF',
            wordHighlightColor: '#ffff00',
            alignment: 'left',
            verticalAlign: 'bottom',
            fontFamily: 'Arial',
            fontWeight: '400',
            lineHeight: '1.5',
            paddingTop: '20', paddingBottom: '20', paddingLeft: '20', paddingRight: '20',
            maxWidth: '100',
            showMenu: true,
            uppercase: false,
            enableWordHighlight: true,
            transparentBg: false,
            enableWordColorOverride: false,
            inProgressStyle: 'italic',
            inProgressOpacity: '0.7',
            maxLines: '0',
            translationMode: 'transcribe',
            translationLayout: 'stacked',   // full select value, incl. any _inverse suffix
            hideInProgress: false,
            hideTranslateInProgress: false,
            dripSpeed: '30',
            showAll: false,
            hideMusicSegments: false,
            audioStream: false,
            audioQualityHq: false,
            ttsAudio: false,
        };

        // Preset configurations
        function applyPreset(presetName) {
            const presets = {
                dark: {
                    bgColor: '#1a202c',
                    textColor: '#f7fafc'
                },
                light: {
                    bgColor: '#f7fafc',
                    textColor: '#1a202c'
                },
                highContrast: {
                    bgColor: '#000000',
                    textColor: '#ffff00'
                },
                blue: {
                    bgColor: '#1e3a8a',
                    textColor: '#dbeafe'
                },
                green: {
                    bgColor: '#064e3b',
                    textColor: '#d1fae5'
                },
                gradient: {
                    bgColor: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
                    textColor: '#ffffff'
                },
                transparent: {
                    bgColor: '#000000',
                    textColor: '#000000'
                }
            };

            const preset = presets[presetName];
            if (preset) {
                document.getElementById('url_bgColor').value = preset.bgColor.startsWith('#') ? preset.bgColor : '#667eea';
                document.getElementById('url_bgColor_text').value = preset.bgColor;
                document.getElementById('url_textColor').value = preset.textColor;
                document.getElementById('url_textColor_text').value = preset.textColor;

                // Handle transparent preset
                if (presetName === 'transparent') {
                    document.getElementById('url_transparentBg').checked = true;
                } else {
                    document.getElementById('url_transparentBg').checked = false;
                }

                updateCustomURL();
                updatePreview();
                showNotification(`✅ Applied ${presetName} preset`, 'success');
            }
        }

        // Reset all settings to default values
        function resetToDefaults() {
            // Reset all form fields to their original default values (from DEFAULTS)
            document.getElementById('url_fontSize').value = DEFAULTS.fontSize;
            document.getElementById('url_bgColor').value = DEFAULTS.bgColor;
            document.getElementById('url_bgColor_text').value = DEFAULTS.bgColor;
            document.getElementById('url_textColor').value = DEFAULTS.textColor;
            document.getElementById('url_textColor_text').value = DEFAULTS.textColor;
            document.getElementById('url_wordHighlightColor').value = DEFAULTS.wordHighlightColor;
            document.getElementById('url_wordHighlightColor_text').value = DEFAULTS.wordHighlightColor;
            document.getElementById('url_alignment').value = DEFAULTS.alignment;
            document.getElementById('url_verticalAlign').value = DEFAULTS.verticalAlign;
            document.getElementById('url_fontFamily').value = DEFAULTS.fontFamily;
            document.getElementById('url_fontWeight').value = DEFAULTS.fontWeight;
            document.getElementById('url_lineHeight').value = DEFAULTS.lineHeight;
            document.getElementById('url_paddingTop').value = DEFAULTS.paddingTop;
            document.getElementById('url_paddingBottom').value = DEFAULTS.paddingBottom;
            document.getElementById('url_paddingLeft').value = DEFAULTS.paddingLeft;
            document.getElementById('url_paddingRight').value = DEFAULTS.paddingRight;
            document.getElementById('url_maxWidth').value = DEFAULTS.maxWidth;
            document.getElementById('url_showMenu').checked = DEFAULTS.showMenu;
            document.getElementById('url_uppercase').checked = DEFAULTS.uppercase;
            document.getElementById('url_keepAwake').value = '';
            document.getElementById('url_enableWordHighlight').checked = DEFAULTS.enableWordHighlight;
            document.getElementById('url_transparentBg').checked = DEFAULTS.transparentBg;
            document.getElementById('url_enableWordColorOverride').checked = DEFAULTS.enableWordColorOverride;
            document.getElementById('url_inProgressStyle').value = DEFAULTS.inProgressStyle;
            document.getElementById('url_inProgressOpacity').value = DEFAULTS.inProgressOpacity;
            document.getElementById('url_maxLines').value = DEFAULTS.maxLines;
            document.getElementById('url_translationMode').value = DEFAULTS.translationMode;
            document.getElementById('url_translationLayout').value = DEFAULTS.translationLayout;
            document.getElementById('url_hideInProgress').checked = DEFAULTS.hideInProgress;
            document.getElementById('url_hideTranslateInProgress').checked = DEFAULTS.hideTranslateInProgress;
            document.getElementById('url_dripSpeed').value = DEFAULTS.dripSpeed;
            document.getElementById('url_showAll').checked = DEFAULTS.showAll;
            document.getElementById('url_hideMusicSegments').checked = DEFAULTS.hideMusicSegments;
            document.getElementById('url_audioStream').checked = DEFAULTS.audioStream;
            document.getElementById('url_audioQualityHq').checked = DEFAULTS.audioQualityHq;
            document.getElementById('url_ttsAudio').checked = DEFAULTS.ttsAudio;
            toggleWordColorPicker();
            updateOpacityLabel();

            updateCustomURL();
            updatePreview();
            showNotification('✅ Reset to default settings', 'success');
        }

        // Toggle word color picker visibility
        function toggleWordColorPicker() {
            const enabled = document.getElementById('url_enableWordColorOverride').checked;
            document.getElementById('wordColorPickerGroup').style.display = enabled ? 'block' : 'none';
        }

        // Update opacity label
        function updateOpacityLabel() {
            const opacity = parseFloat(document.getElementById('url_inProgressOpacity').value);
            const percent = Math.round(opacity * 100);
            let description = '';
            if (percent === 100) {
                description = '100% (matches normal text)';
            } else if (percent >= 70) {
                description = percent + '% (slightly faded)';
            } else if (percent >= 40) {
                description = percent + '% (clearly faded)';
            } else {
                description = percent + '% (very faint)';
            }
            document.getElementById('opacityLabel').textContent = description;
        }

        // Update custom URL
        function updateCustomURL() {
            const fontSize = document.getElementById('url_fontSize').value;
            const bgColor = document.getElementById('url_bgColor').value;
            const textColor = document.getElementById('url_textColor').value;
            const alignment = document.getElementById('url_alignment').value;
            const verticalAlign = document.getElementById('url_verticalAlign').value;
            const fontFamily = document.getElementById('url_fontFamily').value;
            const fontWeight = document.getElementById('url_fontWeight').value;
            const lineHeight = document.getElementById('url_lineHeight').value;
            const paddingTop = document.getElementById('url_paddingTop').value;
            const paddingBottom = document.getElementById('url_paddingBottom').value;
            const paddingLeft = document.getElementById('url_paddingLeft').value;
            const paddingRight = document.getElementById('url_paddingRight').value;
            const maxWidth = document.getElementById('url_maxWidth').value;
            const showMenu = document.getElementById('url_showMenu').checked;
            const uppercase = document.getElementById('url_uppercase').checked;
            const enableWordHighlight = document.getElementById('url_enableWordHighlight').checked;
            const transparentBg = document.getElementById('url_transparentBg').checked;
            const inProgressStyle = document.getElementById('url_inProgressStyle').value;
            const inProgressOpacity = document.getElementById('url_inProgressOpacity').value;

            // Update color text inputs to match color pickers
            document.getElementById('url_bgColor_text').value = bgColor;
            document.getElementById('url_textColor_text').value = textColor;
            document.getElementById('url_wordHighlightColor_text').value = document.getElementById('url_wordHighlightColor').value;

            const baseURL = window.location.origin;
            const params = new URLSearchParams();

            // Add style parameters
            params.append('fontSize', fontSize);
            if (!transparentBg) {
                params.append('bgColor', bgColor.replace('#', ''));
            }
            params.append('textColor', textColor.replace('#', ''));
            params.append('alignment', alignment);
            // Always emit verticalAlign: the builder default (bottom) differs from the
            // player's default (top, see index.html), so it must be explicit.
            params.append('verticalAlign', verticalAlign);
            params.append('fontFamily', fontFamily);
            params.append('fontWeight', fontWeight);
            params.append('lineHeight', lineHeight);
            params.append('paddingTop', paddingTop);
            params.append('paddingBottom', paddingBottom);
            params.append('paddingLeft', paddingLeft);
            params.append('paddingRight', paddingRight);
            params.append('maxWidth', maxWidth);

            // Add parameters (only add when non-default to reduce URL length)
            if (!showMenu) params.append('showMenu', 'false');
            if (uppercase) params.append('uppercase', 'true');
            const keepAwake = document.getElementById('url_keepAwake').value;
            if (keepAwake) params.append('keepAwake', keepAwake);
            if (!enableWordHighlight) params.append('disableWordHighlight', 'true');
            if (transparentBg) params.append('transparentBg', 'true');
            if (inProgressStyle !== DEFAULTS.inProgressStyle) params.append('inProgressStyle', inProgressStyle);
            if (inProgressOpacity !== DEFAULTS.inProgressOpacity) params.append('inProgressOpacity', inProgressOpacity);

            // Add word highlight color override if enabled
            const enableWordColorOverride = document.getElementById('url_enableWordColorOverride').checked;
            if (enableWordColorOverride) {
                const wordHighlightColor = document.getElementById('url_wordHighlightColor').value.replace('#', '');
                params.append('wordHighlightColor', wordHighlightColor);
            }

            // Add maxLines for caption mode (only if > 0)
            const maxLines = parseInt(document.getElementById('url_maxLines').value) || 0;
            if (maxLines > 0) {
                params.append('maxLines', maxLines);
            }

            // Add translation display parameters
            const translationMode = document.getElementById('url_translationMode').value;
            const translationLayoutFull = document.getElementById('url_translationLayout').value;
            // Parse layout value - extract base layout and inverse flag
            const isInverse = translationLayoutFull.endsWith('_inverse');
            const translationLayout = isInverse ? translationLayoutFull.replace('_inverse', '') : translationLayoutFull;

            if (translationMode !== DEFAULTS.translationMode) {
                params.append('mode', translationMode);
            }
            if (translationLayout !== DEFAULTS.translationLayout) {
                params.append('layout', translationLayout);
            }
            if (isInverse) {
                params.append('inverse', 'true');
            }
            if (document.getElementById('url_hideInProgress').checked) {
                params.append('hideInProgress', 'true');
            }
            if (document.getElementById('url_hideTranslateInProgress').checked) {
                params.append('hideTranslateInProgress', 'true');
            }
            const dripSpeed = parseInt(document.getElementById('url_dripSpeed').value) || 0;
            if (dripSpeed !== parseInt(DEFAULTS.dripSpeed)) {
                params.append('dripSpeed', dripSpeed.toString());
            }
            if (document.getElementById('url_showAll').checked) {
                params.append('showAll', 'true');
            }
            if (document.getElementById('url_hideMusicSegments').checked) {
                params.append('hideMusicSegments', 'true');
            }

            // Audio streaming parameters
            if (document.getElementById('url_audioStream').checked) {
                params.append('audioStream', 'true');
                if (document.getElementById('url_audioQualityHq').checked) {
                    params.append('audioQuality', 'hq');
                }
            }
            if (document.getElementById('url_ttsAudio').checked) {
                params.append('ttsAudio', 'true');
            }

            const customURL = `${baseURL}/?${params.toString()}`;
            document.getElementById('customURL').value = customURL;

            updatePreview();
        }

        // Track transcription running state
        let isTranscriptionRunning = false;
        let iframeRefreshTimeout = null;

        // Update live preview (sample text styling when not running)
        function updatePreview() {
            const placeholder = document.getElementById('preview-placeholder');
            const bgColor = document.getElementById('url_bgColor_text').value;
            const textColor = document.getElementById('url_textColor').value;
            const fontSize = document.getElementById('url_fontSize').value;
            const fontFamily = document.getElementById('url_fontFamily').value;
            const fontWeight = document.getElementById('url_fontWeight').value;
            const lineHeight = document.getElementById('url_lineHeight').value;
            const paddingTop = document.getElementById('url_paddingTop').value;
            const paddingBottom = document.getElementById('url_paddingBottom').value;
            const paddingLeft = document.getElementById('url_paddingLeft').value;
            const paddingRight = document.getElementById('url_paddingRight').value;
            const alignment = document.getElementById('url_alignment').value;
            const uppercase = document.getElementById('url_uppercase').checked;
            const transparentBg = document.getElementById('url_transparentBg').checked;

            placeholder.style.background = transparentBg ? 'transparent' : bgColor;
            placeholder.style.color = textColor;
            placeholder.style.fontSize = fontSize + 'px';
            placeholder.style.fontFamily = fontFamily;
            placeholder.style.fontWeight = fontWeight;
            placeholder.style.lineHeight = lineHeight;
            placeholder.style.paddingTop = paddingTop + 'px';
            placeholder.style.paddingBottom = paddingBottom + 'px';
            placeholder.style.paddingLeft = paddingLeft + 'px';
            placeholder.style.paddingRight = paddingRight + 'px';
            placeholder.style.textAlign = alignment;
            placeholder.style.textTransform = uppercase ? 'uppercase' : 'none';

            // The in-progress sample is the only way to judge opacity and style
            // without a live session running behind the preview.
            const inProgressSample = document.getElementById('preview-in-progress');
            inProgressSample.style.opacity = document.getElementById('url_inProgressOpacity').value;
            inProgressSample.style.fontStyle =
                document.getElementById('url_inProgressStyle').value === 'normal' ? 'normal' : 'italic';
            inProgressSample.style.display =
                document.getElementById('url_hideInProgress').checked ? 'none' : 'inline';

            // Add a border to show preview bounds when transparent
            if (transparentBg) {
                placeholder.style.border = '2px dashed var(--border-hover)';
            } else {
                placeholder.style.border = '2px solid var(--border)';
            }

            // If transcription is running, update iframe with debounce
            if (isTranscriptionRunning) {
                updateIframeDebounced();
            }
        }

        // Debounced iframe update to avoid too many reloads
        function updateIframeDebounced() {
            if (iframeRefreshTimeout) {
                clearTimeout(iframeRefreshTimeout);
            }
            iframeRefreshTimeout = setTimeout(() => {
                const iframe = document.getElementById('live-iframe');
                const url = document.getElementById('customURL').value;
                if (iframe && url) {
                    iframe.src = url;
                }
            }, 500);
        }

        // Briefly flash a copy button to "✅ Copied!" — inline feedback right
        // where the user clicked, instead of a top-right toast that's easy to miss.
        function flashCopied(btn) {
            if (!btn || btn.dataset.copying) return;
            const original = btn.textContent;
            btn.dataset.copying = '1';
            btn.textContent = '✅ Copied!';
            setTimeout(() => {
                btn.textContent = original;
                delete btn.dataset.copying;
            }, 1500);
        }

        // Copy URL to clipboard
        function copyURL(btn) {
            const urlInput = document.getElementById('customURL');
            urlInput.select();

            try {
                document.execCommand('copy');
                flashCopied(btn);
            } catch (err) {
                // Fallback for modern browsers
                navigator.clipboard.writeText(urlInput.value).then(() => {
                    flashCopied(btn);
                }).catch(() => {
                    showNotification('❌ Failed to copy URL', 'error');
                });
            }
        }

        // Open URL in new tab
        function openURL() {
            const url = document.getElementById('customURL').value;
            window.open(url, '_blank');
        }

        // ---- Profiles: save / recall / activate (root) / delete ----
        let profilesData = { profiles: [], active: '' };
