       // Declare socket globally so it can be used across all functions
       var socket;
       
       // Auto-scroll enabled by default
       var autoScrollEnabled = true;

       // A numeric URL parameter, or the default when it is absent or unparseable.
       // Not "|| fallback": several of these settings use 0 as a real value (0 ms
       // drip = disabled, 0 opacity = invisible), and || turned that 0 straight
       // back into the default — so the URL Builder's "disable drip" setting
       // produced a URL the display quietly ignored.
       function numParam(params, name, fallback) {
         const value = parseFloat(params.get(name));
         return Number.isFinite(value) ? value : fallback;
       }

       // A colour URL parameter, accepted only as 3/6/8 hex digits (no leading
       // "#" — the callers add it). Colours from the URL end up inside style
       // attributes, and an unvalidated one can close the attribute and open a
       // tag of its own.
       function hexColorParam(params, name) {
         const raw = params.get(name);
         return /^[0-9a-fA-F]{3}$|^[0-9a-fA-F]{6}$|^[0-9a-fA-F]{8}$/.test(raw || '') ? raw : null;
       }

       // This page's settings: the profile's when opened by its short link (/ or
       // /profile/<name>), otherwise the address's own.
       const viewerParams = new URLSearchParams(window.profilePage ? window.profilePage.query : window.location.search);

       // A font size tapped on the screen outlasts a reload: in the address, or for
       // a short link, which stays short, in this tab, until the profile changes.
       const tappedSizeKey = window.profilePage && `fontSize ${window.profilePage.follow} ${window.profilePage.rev}`;
       if (tappedSizeKey) {
         try {
           const tapped = sessionStorage.getItem(tappedSizeKey);
           if (tapped) viewerParams.set('fontSize', tapped);
         } catch (e) { /* storage is blocked: the profile's own size */ }
       }
       function rememberFontSize(size) {
         viewerParams.set('fontSize', size);
         if (tappedSizeKey) {
           try { sessionStorage.setItem(tappedSizeKey, size); } catch (e) { /* lasts until a reload */ }
         } else {
           const url = new URL(window.location);
           url.searchParams.set('fontSize', size);
           window.history.replaceState({}, '', url);
         }
       }

       $(document).ready(function () {
        const urlParams = viewerParams;

         // Extract all parameters with defaults
         const fontSize = numParam(urlParams, 'fontSize', 32);
         const transparentBg = urlParams.get('transparentBg') === 'true';
         const bgColor = transparentBg ? 'transparent' : '#' + (hexColorParam(urlParams, 'bgColor') || '000000'); // default black
         const textColor = '#' + (hexColorParam(urlParams, 'textColor') || 'ffffff'); // default white
         const alignment = urlParams.get('alignment') || 'left';
         const fontFamily = urlParams.get('fontFamily') || 'Arial';
         const fontWeight = urlParams.get('fontWeight') || '400';
         const lineHeight = urlParams.get('lineHeight') || '1.5';
         // Backwards compatible: use single 'padding' as fallback if individual values not set
         const paddingFallback = urlParams.get('padding') || '20';
         const paddingTop = urlParams.get('paddingTop') || paddingFallback;
         const paddingBottom = urlParams.get('paddingBottom') || paddingFallback;
         const paddingLeft = urlParams.get('paddingLeft') || paddingFallback;
         const paddingRight = urlParams.get('paddingRight') || paddingFallback;
         const maxWidth = urlParams.get('maxWidth') || '100';
         const verticalAlign = urlParams.get('verticalAlign') || 'top';  // top, middle, bottom
         const showMenu = urlParams.get('showMenu') !== 'false';
         // "both" mode builds its panes with showMenu=false, but those panes are
         // the only scrollable surfaces on the page, so the pill has to be allowed
         // through to them. The parent sets jumpPill only when it has chrome of
         // its own — a bare projected/OBS parent stays bare all the way down.
         const allowJumpPill = showMenu || urlParams.get('jumpPill') === 'true';
         const uppercase = urlParams.get('uppercase') === 'true';
         const inProgressStyle = urlParams.get('inProgressStyle') || 'italic';
         const inProgressOpacity = numParam(urlParams, 'inProgressOpacity', 0.7);
         const dripSpeed = numParam(urlParams, 'dripSpeed', 30);  // ms per character drip-feed when in-progress is hidden (0 = disabled)
         const maxLines = numParam(urlParams, 'maxLines', 0);  // 0 = unlimited, 1-10 = caption mode

         // Translation mode: 'transcribe' (default), 'translate', 'both'
         const translationMode = urlParams.get('mode') || 'transcribe';
         // Display layout for 'both' mode: 'stacked', 'side_by_side'
         const translationLayout = urlParams.get('layout') || 'stacked';
         // Inverse order: swap original and translated positions
         const inverseLayout = urlParams.get('inverse') === 'true';
         // Hide in-progress text for this URL (even if enabled globally)
         const hideInProgress = urlParams.get('hideInProgress') === 'true';
         const hideTranslateInProgress = urlParams.get('hideTranslateInProgress') === 'true';
         const hideMusicSegments = urlParams.get('hideMusicSegments') === 'true';

         // Audio streaming URL params
         const audioStream = urlParams.get('audioStream') === 'true';
         // 'hq' = the full-quality stream (48 kHz stereo by default) instead of the 16 kHz mono feed
         const audioQuality = urlParams.get('audioQuality') === 'hq' ? 'hq' : 'standard';
         const ttsAudio = urlParams.get('ttsAudio') === 'true';

         // Store in global scope for use in other functions
         // Note: showTimestamp is always false for clean book-like flow
         const showAll = urlParams.get('showAll') === 'true';

         window.displayConfig = {
           showTimestamp: false,
           fontFamily,
           inProgressStyle,
           inProgressOpacity,
           maxLines,
           fontSize,
           lineHeight: parseFloat(lineHeight),
           translationMode,
           translationLayout,
           showMenu,
           allowJumpPill,
           hideInProgress,
           hideTranslateInProgress,
           hideMusicSegments,
           showAll,
           audioStream,
           audioQuality,
           ttsAudio,
           dripSpeed
         };

        // Empty-state wording reflects the active mode and whether transcription is running
        updateEmptyStateMessage();

        // Load word highlighting configuration
        let wordHighlightingConfig = { enabled: false, words: [], disabled_colors: [] };

        // Check if word highlighting is disabled via URL parameter
        const disableWordHighlight = urlParams.get('disableWordHighlight') === 'true';

        if (!disableWordHighlight) {
          fetch('/api/word-highlighting/words')
            .then(response => response.json())
            .then(data => {
              if (data.success) {
                wordHighlightingConfig = {
                  enabled: data.enabled,
                  disabled_colors: (data.disabled_colors || []).map(c => c.toLowerCase()),
                  words: data.words.map(w => {
                    // Check for global word highlight color override. Hex digits
                    // only: this value is interpolated into a style attribute when
                    // a word is highlighted, so anything else in it would be
                    // markup on every screen showing this URL.
                    const globalColorOverride = hexColorParam(urlParams, 'wordHighlightColor');
                    return {
                      word: w.word,
                      color: globalColorOverride ? '#' + globalColorOverride : w.color,
                      case_sensitive: w.case_sensitive,
                      is_regex: w.is_regex
                    };
                  })
                };
                // Set window config after successful load
                window.wordHighlightingConfig = wordHighlightingConfig;
                // Force re-render to apply highlighting to any existing transcription
                // This handles the race condition where transcription loads before config
                if (typeof forceHighlightRerender === 'function') {
                  forceHighlightRerender();
                }
              }
            })
            .catch(error => {
              console.error('Error loading word highlighting:', error);
              // Set default config on error
              window.wordHighlightingConfig = wordHighlightingConfig;
            });
        } else {
          // Set config if highlighting is disabled via URL parameter
          window.wordHighlightingConfig = wordHighlightingConfig;
        }

        // Apply styles to body
        if (transparentBg) {
          $("body").addClass("transparent-bg");
          $("body").css({
            "font-size": fontSize + "px",
            "background": "transparent",
            "color": textColor,
            "text-align": alignment,
            "font-family": fontFamily,
            "font-weight": fontWeight,
            "line-height": lineHeight
          });
        } else {
          $("body").removeClass("transparent-bg");
          $("body").css({
            "font-size": fontSize + "px",
            "background": bgColor,
            "color": textColor,
            "text-align": alignment,
            "font-family": fontFamily,
            "font-weight": fontWeight,
            "line-height": lineHeight
          });
        }

        // Hide every piece of chrome when the URL asks for a bare output surface
        // (OBS captures, projected screens, and the child iframes of "both" mode,
        // which are always built with showMenu=false).
        if (!showMenu) {
          $('.status-container').hide();
        }
        mountKeepAwake(urlParams.get('keepAwake'), showMenu);

        // Handle "both" mode - use iframes for side-by-side or stacked view
        if (translationMode === 'both') {
          // Hide normal transcription display
          document.querySelector('.main-container').style.display = 'none';

          // Show and configure iframe container
          const bothContainer = document.getElementById('both-mode-container');
          bothContainer.style.display = 'flex';
          bothContainer.className = translationLayout === 'side_by_side' ? 'side-by-side' : 'stacked';

          // Build iframe URLs with all current params except mode, layout, and inverse
          const baseParams = new URLSearchParams(viewerParams);
          baseParams.delete('mode');
          baseParams.delete('layout');
          baseParams.delete('inverse');
          baseParams.set('showMenu', 'false'); // Hide menu in iframes
          // Each pane scrolls on its own, so each pane carries its own pill.
          baseParams.delete('jumpPill');
          if (showMenu) baseParams.set('jumpPill', 'true');
          baseParams.delete('audioStream');  // Parent handles audio — don't duplicate in iframes
          baseParams.delete('ttsAudio');
          baseParams.set('keepAwake', 'false');  // Parent holds the screen on
          baseParams.delete('follow');           // Parent follows the profile
          baseParams.delete('rev');

          // Original transcription iframe
          const transcribeParams = new URLSearchParams(baseParams);
          transcribeParams.set('mode', 'transcribe');

          // Translated text iframe
          const translateParams = new URLSearchParams(baseParams);
          translateParams.set('mode', 'translate');

          // Assign sources based on inverse setting
          // Normal: original first, translated second
          // Inverse: translated first, original second
          const iframeFirst = document.getElementById('iframe-original');
          const iframeSecond = document.getElementById('iframe-translated');

          if (inverseLayout) {
            iframeFirst.src = '/?' + translateParams.toString();
            iframeSecond.src = '/?' + transcribeParams.toString();
          } else {
            iframeFirst.src = '/?' + transcribeParams.toString();
            iframeSecond.src = '/?' + translateParams.toString();
          }
        }

        // Apply container styles with individual padding values
        $("#table-container").css({
          "margin-top": paddingTop + "px",
          "margin-left": "auto",
          "margin-right": "auto",
          "padding-bottom": paddingBottom + "px",
          "padding-left": paddingLeft + "px",
          "padding-right": paddingRight + "px",
          "max-width": maxWidth + "%"
        });

        // Apply vertical alignment using flex-direction
        // column-reverse makes content stack from bottom to top (subtitle-style)
        if (verticalAlign === 'bottom') {
          $("#table-container").css({
            "display": "flex",
            "flex-direction": "column-reverse"
          });
        } else if (verticalAlign === 'middle') {
          $("#table-container").css({
            "display": "flex",
            "flex-direction": "column",
            "justify-content": "center"
          });
        }

        // Apply uppercase transform if enabled
        if (uppercase) {
          $("body").css("text-transform", "uppercase");
        }

        // Apply caption mode if maxLines is set
        if (maxLines > 0) {
          $("body").addClass("caption-mode");

          // First set padding so measurement is accurate
          $("#table-container").css({
            "padding": "0 20px"
          });

          // Measure actual rendered line height using a temporary table structure
          // This ensures we get the responsive font-size from td (28px at ≤800px, 24px at ≤480px)
          const measureTable = $('<table style="visibility: hidden; position: absolute;"><tbody><tr><td><div class="transcription-text"><span>Xg</span></div></td></tr></tbody></table>');
          measureTable.find('.transcription-text').css({
            'line-height': lineHeight,
            'font-family': fontFamily
          });
          $("#table-container").append(measureTable);
          const actualLineHeight = measureTable.find('.transcription-text').height();
          measureTable.remove();

          // Store line height globally for scroll alignment
          window.captionLineHeight = actualLineHeight;

          // Use exact line height - floor to prevent any partial line showing above
          const captionMaxHeight = Math.floor(maxLines * actualLineHeight);
          $("#table-container").css({
            "max-height": captionMaxHeight + "px"
          });

          // Hide empty state icon if it would be cropped in caption mode
          const emptyState = document.getElementById('empty-state');
          const emptyIcon = emptyState ? emptyState.querySelector('i') : null;
          if (emptyIcon && emptyState.scrollHeight > captionMaxHeight) {
              emptyIcon.style.display = 'none';
          }
        }

        socket = io.connect({
          reconnection: true,
          reconnectionDelay: 500,
          reconnectionDelayMax: 3000,
          reconnectionAttempts: Infinity,
          timeout: 5000
        });

        // Force reconnect when page becomes visible again (mobile wake / tab switch)
        document.addEventListener('visibilitychange', function() {
          if (document.visibilityState === 'visible') {
            if (!socket.connected) {
              socket.connect();
            }
            // Resume AudioContext if it was suspended by the browser
            if (typeof audioStreamCtx !== 'undefined' && audioStreamCtx && audioStreamCtx.state === 'suspended') {
              audioStreamCtx.resume();
            }
          }
        });

        // A screen opened from a profile link picks up the admin's changes.
        if (window.parent === window) followProfile(socket);

        // Client-side heartbeat — detect stale connections and force reconnect
        // iOS Safari can silently kill WebSockets without firing disconnect events
        let _lastDataReceived = Date.now();
        socket.onAny(function() { _lastDataReceived = Date.now(); });
        setInterval(function() {
          const staleSec = (Date.now() - _lastDataReceived) / 1000;
          if (staleSec > 10 && socket.connected) {
            console.warn('[HEARTBEAT] No data for ' + Math.round(staleSec) + 's, forcing reconnect');
            socket.disconnect();
            socket.connect();
          }
        }, 5000);

        // Initialize socket monitoring for dual status indicators
        initializeSocketMonitoring();

        // Unified transcription update (segments with temporal data)
        socket.on("transcription_update", function (data) {
          // console.log("[UPDATE] segments:", data.segments?.length || 0,
          //             "in_progress:", data.in_progress_segment?.text?.substring(0, 40) || "none");
          const mode = window.displayConfig?.translationMode || 'transcribe';
          // Only update if NOT in translate/both mode - those modes are handled by translation_update
          if (mode === 'transcribe') {
            updateTranscriptionDisplay(data);
            reportDrawnCaptions(socket, data, false);
          }
        });

        // Listen for word highlighting config updates (real-time sync)
        socket.on("word_highlighting_update", function (data) {
          window.wordHighlightingConfig = {
            enabled: data.enabled,
            words: data.words,
            disabled_colors: (data.disabled_colors || []).map(c => c.toLowerCase())
          };
          // Re-render transcription with updated highlighting
          if (typeof forceHighlightRerender === 'function') {
            forceHighlightRerender();
          }
        });

        // Listen for translation updates (live translation feature)
        socket.on("translation_update", function (data) {
          // Status badge updates regardless of display mode
          updateTranslationStatus(data);
          const mode = window.displayConfig?.translationMode || 'transcribe';
          if (mode === 'translate' || mode === 'both') {
            updateTranslationDisplay(data);
            if (mode === 'translate' && data.enabled) reportDrawnCaptions(socket, data, true);
          }
        });

        // Handle language switch — no display reset, new segments simply append
        socket.on("language_switched", function (data) {
          // Nothing to reset — old text stays, new segments append in the new language
        });

        // Handle correction applied (update display with corrected text)
        socket.on("correction_applied", function (data) {
          if (data.segment_id) {
            const seg = allSegments.find(s => s.id === data.segment_id);
            if (seg) {
              seg.text = data.new_text;
              if (typeof forceHighlightRerender === 'function') forceHighlightRerender();
            }
          }
        });

        // Handle deny/restore toggle — hide (or re-show) the segment's text in the output.
        // Broadcast from the corrections page; updates every connected display live.
        socket.on("segment_denied", function (data) {
          const ids = (data && data.segment_ids) || [];
          const denied = !!(data && data.denied);
          ids.forEach(function (id) {
            const a = allSegments.find(s => s.id === id);
            if (a) a.denied = denied;
            const t = allTranslatedSegments.find(s => s.id === id);
            if (t) t.denied = denied;
          });
          // Instant transcription refresh (which invalidates its own view's cached
          // nodes); the translation view is rebuilt on the next periodic update.
          if (typeof forceHighlightRerender === 'function') forceHighlightRerender();
          _translationStructureBuilt = false; _lastTranslationFinalizedHTML = ''; lastTranslatedSegmentCount = -1;
          resetDripState(true);
        });

      });
