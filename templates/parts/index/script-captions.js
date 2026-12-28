
       // Force re-render of transcription to apply word highlighting
       // Called when word highlighting config loads after transcription is already displayed
       function forceHighlightRerender() {
         // Only re-render if there's content to display
         if (allSegments.length === 0 && !lastIncompleteSegment) {
           return;
         }

         const tableBody = $("#transcription-table-body");

         // Build display text from existing segments
         const _rerenderSegs = allSegments.filter(s =>
           !s.denied && (!window.displayConfig?.hideMusicSegments || s.speech_type !== 'Music'));
         let displayText = _rerenderSegs.map(s => s.text).join(' ');
         let inProgressHTML = '';

         if (lastIncompleteSegment && lastIncompleteSegment.text && !window.displayConfig?.hideInProgress) {
           if (displayText) {
             displayText += ' ';
           }
           const highlightedInProgress = applyWordHighlighting(lastIncompleteSegment.text);
           const styleClass = (window.displayConfig?.inProgressStyle === 'normal') ? 'in-progress-text normal-style' : 'in-progress-text';
           const opacity = window.displayConfig?.inProgressOpacity ?? 0.7;
           inProgressHTML = '<span class="' + styleClass + '" style="opacity: ' + opacity + '">' + highlightedInProgress + '</span>';
         }

         // Apply word highlighting with now-loaded config
         const highlightedText = applyWordHighlighting(displayText);

         // Re-render
         tableBody.empty();
         const row = $("<tr>");
         const cellHTML = '<div class="transcription-flow"><div class="transcription-text">' +
                          highlightedText + inProgressHTML + '</div></div>';
         const textCell = $("<td>").html(cellHTML).css({"font-family": "inherit"});
         row.append(textCell);
         tableBody.append(row);

         // The rebuild above threw away the structure updateTranscriptionDisplay()
         // caches element references into, so #finalized-text and #in-progress-text
         // now exist only as detached nodes. Without invalidating the cache, every
         // later update writes into a node that is no longer in the document and
         // the display silently freezes until the session stops or the page is
         // reloaded — during a service, that is every update after a correction is
         // applied or word highlighting is edited. The segment_denied handler used
         // to do this at its own call site; it belongs here, where all four callers
         // get it.
         _transcriptionStructureBuilt = false;
         _finalizedTextEl = null;
         _inProgressTextEl = null;
         _lastFinalizedHTML = '';
         lastSegmentCount = -1;
         resetDripState(false);
       }

       // Escape HTML special characters. Transcript/translation/correction text
       // is arbitrary content (spoken word, machine translation, or a manually
       // typed correction) and is rendered via innerHTML below — without this,
       // a correction like "<img src=x onerror=...>" would execute as live HTML
       // on every screen displaying this page.
       function escapeHtml(str) {
         return String(str)
           .replace(/&/g, '&amp;')
           .replace(/</g, '&lt;')
           .replace(/>/g, '&gt;')
           .replace(/"/g, '&quot;')
           .replace(/'/g, '&#39;');
       }

       // Function to apply word highlighting to text
       function applyWordHighlighting(text) {
         const config = window.wordHighlightingConfig || { enabled: false, words: [], disabled_colors: [] };
         const escapedText = escapeHtml(text);

         if (!config.enabled || config.words.length === 0) {
           return escapedText;
         }

         let highlightedText = escapedText;
         const disabledColors = config.disabled_colors || [];

         config.words.forEach(function (wordConfig) {
           const word = wordConfig.word;
           const color = wordConfig.color;
           const caseSensitive = wordConfig.case_sensitive;
           const isRegex = wordConfig.is_regex;

           // Skip words whose color group is disabled
           if (disabledColors.includes(color.toLowerCase())) {
             return;
           }

           // Create regex pattern with Unicode support
           const flags = caseSensitive ? 'gu' : 'giu';

           let pattern;
           if (isRegex) {
             // Use pattern with Unicode word boundaries to match whole words only
             try {
               pattern = new RegExp('(?<![\\p{L}\\p{N}])(' + word + ')(?![\\p{L}\\p{N}])', flags);
             } catch (e) {
               console.error('Invalid regex pattern:', word, e);
               return; // Skip invalid patterns
             }
           } else {
             // Escape special regex characters and add word boundaries
             const escapedWord = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
             // Match whole words only - use Unicode-aware word boundaries
             // \p{L} matches any Unicode letter, \p{N} matches any Unicode number
             pattern = new RegExp('(?<![\\p{L}\\p{N}])(' + escapedWord + ')(?![\\p{L}\\p{N}])', flags);
           }

           // Replace with colored text version
           highlightedText = highlightedText.replace(pattern, function(match) {
             return '<span style="color: ' + color + ';">' + match + '</span>';
           });
         });

         return highlightedText;
       }

       // Segment-based transcription tracking (Whisper-Live pattern)
       // Only completed segments that pass temporal validation are stored
       let allSegments = [];  // [{id, text, start, end}, ...]
       let lastIncompleteSegment = null;  // Current in-progress segment
       let lastEndTime = 0;  // Track the end time of the last added segment
       let lastSegmentCount = 0;  // Track segment count for change detection
       let lastInProgressText = '';  // Track in-progress text for change detection

       // Drip-feed state for transcription
       let _dripTimer = null;
       let _dripRevealedHTML = '';
       let _dripPending = null;   // {element, fullHTML} while a reveal is in flight

       // Drip-feed state for translation
       let _transDripTimer = null;
       let _transDripRevealedHTML = '';
       let _transDripPending = null;

       // Finish any in-flight reveal at once, jumping to the full text.
       //
       // Browsers clamp setInterval to roughly one tick per second in a hidden
       // tab, so a 30ms-per-character reveal crawls at ~1 char/s and each update
       // leaves more unrevealed than the last. Bringing the tab back un-throttles
       // the timer and the viewer watches that whole backlog type itself out
       // instead of seeing the current text. Nobody is reading a hidden tab, so
       // there is nothing to animate for: skip the animation while hidden (below,
       // in dripFeedText) and flush what was pending the moment it returns.
       function finishDripsImmediately() {
         if (_transDripTimer) { clearInterval(_transDripTimer); _transDripTimer = null; }
         if (_transDripPending) {
           _transDripPending.element.innerHTML = _transDripPending.fullHTML;
           _transDripRevealedHTML = _transDripPending.fullHTML;
           _transDripPending = null;
         }
         if (_dripTimer) { clearInterval(_dripTimer); _dripTimer = null; }
         if (_dripPending) {
           _dripPending.element.innerHTML = _dripPending.fullHTML;
           _dripRevealedHTML = _dripPending.fullHTML;
           _dripPending = null;
         }
       }

       document.addEventListener('visibilitychange', function () {
         if (document.visibilityState === 'visible') { finishDripsImmediately(); }
       });

       // Invalidate a stream's drip-feed baseline: cancels any in-flight reveal
       // and clears the "actually displayed" tracker. Must be called anywhere
       // finalized/segment state is invalidated (reconnect, corrections, a new
       // session) — otherwise a stale baseline survives into the next reveal
       // and dripFeedText glues old text in front of unrelated new content
       // until that reveal finishes.
       function resetDripState(isTranslation) {
         if (isTranslation) {
           if (_transDripTimer) { clearInterval(_transDripTimer); _transDripTimer = null; }
           _transDripRevealedHTML = '';
           _transDripPending = null;
         } else {
           if (_dripTimer) { clearInterval(_dripTimer); _dripTimer = null; }
           _dripRevealedHTML = '';
           _dripPending = null;
         }
       }

       function dripFeedText(newFullHTML, prevFullHTML, element, isTranslation) {
         const dripSpeed = window.displayConfig?.dripSpeed ?? 30;

         // Baseline off what's ACTUALLY on screen right now, not prevFullHTML
         // (the previous call's target). If a prior drip was interrupted
         // mid-reveal by this update arriving early, prevFullHTML may be
         // further along than what the viewer currently sees — using it as
         // the baseline would snap the unrevealed remainder in instantly
         // before dripping the new portion. The tracked _*RevealedHTML is
         // updated on every tick, so it always reflects the true current state
         // (and equals prevFullHTML whenever the previous drip did finish).
         const actualPrevHTML = (isTranslation ? _transDripRevealedHTML : _dripRevealedHTML) || prevFullHTML;

         // Reveal instantly when the animation is disabled, or when the tab is
         // hidden — a throttled timer there would crawl at ~1 char/s and build a
         // backlog that replays on return (see finishDripsImmediately).
         if (!dripSpeed || dripSpeed <= 0 || document.hidden) {
           if (isTranslation && _transDripTimer) { clearInterval(_transDripTimer); _transDripTimer = null; _transDripPending = null; }
           else if (!isTranslation && _dripTimer) { clearInterval(_dripTimer); _dripTimer = null; _dripPending = null; }
           element.innerHTML = newFullHTML;
           if (isTranslation) { _transDripRevealedHTML = newFullHTML; }
           else { _dripRevealedHTML = newFullHTML; }
           return;
         }

         // Extract plain text to find new words
         const tempDiv = document.createElement('div');
         tempDiv.innerHTML = actualPrevHTML;
         const oldText = tempDiv.textContent || '';
         tempDiv.innerHTML = newFullHTML;
         const newText = tempDiv.textContent || '';

         // Find the new portion. baseText is what stays on screen; the drip
         // reveals newPortion after it, and their concatenation must equal
         // newText — never oldText + newText, or every divergence (e.g. a
         // segment retranslated with different phrasing) appends a full
         // duplicate of the transcript after the stale reveal.
         let baseText;
         let newPortion = '';
         if (newText.startsWith(oldText)) {
           baseText = oldText;
           // Keep the raw remainder (incl. its leading space) so baseText +
           // newPortion === newText exactly and the space drips in naturally.
           newPortion = newText.slice(oldText.length);
         } else {
           // Revealed text diverged from the new state (a correction or a
           // retranslation changed characters already on screen). Fix the
           // changed text IN PLACE instantly — never re-animate text the viewer
           // has already read — and drip only the net-new tail: re-base on the
           // revealed character COUNT, not the common prefix.
           if (newText.length <= oldText.length) {
             // Same length or shrank: pure in-place correction, nothing to
             // drip. Stop any mid-flight drip first so its timer can't
             // overwrite the corrected text with stale partials.
             if (isTranslation && _transDripTimer) { clearInterval(_transDripTimer); _transDripTimer = null; _transDripPending = null; }
             else if (!isTranslation && _dripTimer) { clearInterval(_dripTimer); _dripTimer = null; _dripPending = null; }
             element.innerHTML = newFullHTML;
             if (isTranslation) { _transDripRevealedHTML = newFullHTML; }
             else { _dripRevealedHTML = newFullHTML; }
             return;
           }
           baseText = newText.slice(0, oldText.length);
           newPortion = newText.slice(oldText.length);
         }

         if (!newPortion.trim()) {
           // Only whitespace to add — reveal instantly rather than tick on it.
           element.innerHTML = newFullHTML;
           if (isTranslation) { _transDripRevealedHTML = newFullHTML; }
           else { _dripRevealedHTML = newFullHTML; }
           return;
         }

         // HTML for the base: on the prefix path it's exactly what's on screen;
         // after a divergence re-base it must be rebuilt from baseText.
         const baseHTML = baseText === oldText ? actualPrevHTML : applyWordHighlighting(baseText);

         // Flush any existing timer
         if (isTranslation && _transDripTimer) {
           clearInterval(_transDripTimer);
           _transDripTimer = null;
           _transDripPending = null;
         } else if (!isTranslation && _dripTimer) {
           clearInterval(_dripTimer);
           _dripTimer = null;
           _dripPending = null;
         }

         // Show base (retained revealed text) immediately
         element.innerHTML = baseHTML;
         if (isTranslation) { _transDripRevealedHTML = baseHTML; }
         else { _dripRevealedHTML = baseHTML; }

         let charIndex = 0;
         const timer = setInterval(() => {
           if (charIndex >= newPortion.length) {
             clearInterval(timer);
             if (isTranslation) { _transDripTimer = null; _transDripPending = null; _transDripRevealedHTML = newFullHTML; }
             else { _dripTimer = null; _dripPending = null; _dripRevealedHTML = newFullHTML; }
             element.innerHTML = newFullHTML;
             return;
           }
           charIndex++;
           // newPortion carries its own leading space, so no separator needed.
           const partialNewText = baseText + newPortion.slice(0, charIndex);
           const partialHTML = applyWordHighlighting(partialNewText);
           element.innerHTML = partialHTML;
           if (isTranslation) { _transDripRevealedHTML = partialHTML; }
           else { _dripRevealedHTML = partialHTML; }
         }, dripSpeed);

         // Remember the reveal target so finishDripsImmediately() can complete it
         // if the tab is hidden and later returns mid-reveal.
         if (isTranslation) { _transDripTimer = timer; _transDripPending = { element, fullHTML: newFullHTML }; }
         else { _dripTimer = timer; _dripPending = { element, fullHTML: newFullHTML }; }
       }

       // Unified transcription display - uses Whisper-Live's temporal validation pattern
       // Persistent DOM references for incremental updates (created once, updated in-place)
       let _transcriptionStructureBuilt = false;
       let _finalizedTextEl = null;
       let _inProgressTextEl = null;
       let _lastFinalizedHTML = '';

       // A server restart (or a new Start) mints a new session id. If the
       // socket transport recovered without a clean reconnect,
       // resetSessionState() never ran and stale segments would collide with
       // the new session's ids (segments merge by numeric id) — the
       // repeated-text display bug. Reset whenever the server's session
       // identity changes, not only on the socket lifecycle.
       let _lastKnownSessionId = null;
       // Rebound by initializeSocketMonitoring(): the real implementation
       // closes over socket/audio state local to that function. Until then a
       // session change has no state to clear, so the no-op is correct.
       let resetSessionState = function () {};
       // "Clear all screens" (POST /api/transcription/clear-display) keeps the
       // session but bumps display_epoch, so the identity compared here is both.
       function checkSessionChanged(sessionId, displayEpoch) {
         if (sessionId === undefined || sessionId === null) return;
         const key = sessionId + '#' + (displayEpoch || 0);
         if (_lastKnownSessionId !== null && key !== _lastKnownSessionId) {
           resetSessionState();
         }
         _lastKnownSessionId = key;
       }

       function updateTranscriptionDisplay(data) {
         checkSessionChanged(data.session_id, data.display_epoch);
         // Measured against what is on screen now, before this render adds to it.
         if (window.refreshAutoScrollFromPosition) window.refreshAutoScrollFromPosition();
         const tableBody = $("#transcription-table-body");
         const table = document.getElementById('transcription-table');
         const emptyState = document.getElementById('empty-state');

         const segments = data.segments || [];
         const inProgressSegment = data.in_progress_segment;

         // Handle empty state
         const hasSegments = segments && segments.length > 0;
         const hasInProgress = inProgressSegment && inProgressSegment.text && inProgressSegment.text.trim();

         if (!hasSegments && !hasInProgress) {
           // If transcription is actively running and we already have segments, a brief
           // silence shouldn't wipe them — wait for the next update with real data.
           if (data.is_running !== false && allSegments.length > 0) {
             return;
           }
           allSegments = [];
           lastIncompleteSegment = null;
           lastEndTime = 0;
           lastSegmentCount = 0;
           lastInProgressText = '';
           _lastFinalizedHTML = '';
           _transcriptionStructureBuilt = false;
           _finalizedTextEl = null;
           _inProgressTextEl = null;
           resetDripState(false);
           tableBody.empty();
           // Reflect live running state in the empty-state wording (socket-driven,
           // works regardless of showMenu/iframe mode)
           if (typeof data.is_running !== 'undefined') window.transcriptionIsRunning = data.is_running;
           updateEmptyStateMessage();
           emptyState.style.display = 'block';
           table.classList.remove('has-content');
           // Nothing left to scroll back to, so resume following and drop the pill
           // rather than leaving it pointing at a display that was just cleared.
           autoScrollEnabled = true;
           if (window.updateJumpButton) window.updateJumpButton();
           return;
         } else {
           emptyState.style.display = 'none';
           table.classList.add('has-content');
         }

         // Process completed segments - use ID for ordering (chronological from DB)
         let segmentsChanged = false;
         segments.forEach(function(seg) {
           if (seg.completed === true) {
             // Check for duplicate by ID only - no temporal validation
             // ID ordering from database is already chronological
             const existingIdx = allSegments.findIndex(s => s.id === seg.id);
             if (existingIdx === -1) {
               allSegments.push({
                 id: seg.id,
                 text: seg.text,
                 start: parseFloat(seg.start) || 0,
                 end: parseFloat(seg.end) || 0,
                 speech_type: seg.speech_type || null,
                 denied: !!seg.denied,
               });
               segmentsChanged = true;
             } else {
               if (allSegments[existingIdx].text !== seg.text) {
                 // Update text if it changed (e.g., after correction)
                 allSegments[existingIdx].text = seg.text;
                 segmentsChanged = true;
               }
               if (seg.denied !== undefined && allSegments[existingIdx].denied !== !!seg.denied) {
                 // Deny/restore toggled — re-render so the text is hidden/shown
                 allSegments[existingIdx].denied = !!seg.denied;
                 segmentsChanged = true;
               }
             }
           }
         });
         // Sort by ID to ensure correct order
         allSegments.sort((a, b) => a.id - b.id);

         // Track the incomplete segment separately
         const inProgressText = hasInProgress ? inProgressSegment.text : '';

         // Check if anything changed
         if (!segmentsChanged && inProgressText === lastInProgressText && allSegments.length === lastSegmentCount) {
           return;  // Nothing changed, skip DOM update
         }

         lastInProgressText = inProgressText;
         lastSegmentCount = allSegments.length;
         lastIncompleteSegment = hasInProgress ? inProgressSegment : null;

         // Build the persistent DOM structure once, then update in-place
         if (!_transcriptionStructureBuilt) {
           tableBody.empty();
           const row = $("<tr>");
           const cell = $("<td>").css({ "font-family": "inherit" });
           const flowDiv = $('<div class="transcription-flow"><div class="transcription-text"><span id="finalized-text"></span> <span id="in-progress-text"></span></div></div>');
           cell.append(flowDiv);
           row.append(cell);
           tableBody.append(row);
           _finalizedTextEl = document.getElementById('finalized-text');
           _inProgressTextEl = document.getElementById('in-progress-text');
           _transcriptionStructureBuilt = true;
         }

         // Update finalized text only when segments changed
         if (segmentsChanged || !_lastFinalizedHTML) {
           const _visibleSegs = allSegments.filter(s =>
             !s.denied && (!window.displayConfig?.hideMusicSegments || s.speech_type !== 'Music'));
           const fullText = _visibleSegs.map(s => s.text).join(' ');
           const highlightedText = applyWordHighlighting(fullText);
           if (highlightedText !== _lastFinalizedHTML) {
             const prevHTML = _lastFinalizedHTML;
             _lastFinalizedHTML = highlightedText;
             // Drip-feed when in-progress is hidden; on first load show existing text instantly
             if (window.displayConfig?.hideInProgress) {
               if (!prevHTML) {
                 _finalizedTextEl.innerHTML = highlightedText;
                 _dripRevealedHTML = highlightedText;
               } else {
                 dripFeedText(highlightedText, prevHTML, _finalizedTextEl, false);
               }
             } else {
               _finalizedTextEl.innerHTML = highlightedText;
               _dripRevealedHTML = highlightedText;
             }
           }
         }

         // Always update in-progress text (changes frequently)
         if (hasInProgress && !window.displayConfig?.hideInProgress) {
           const highlightedInProgress = applyWordHighlighting(inProgressSegment.text);
           const styleClass = (window.displayConfig?.inProgressStyle === 'normal') ? 'in-progress-text normal-style' : 'in-progress-text';
           const opacity = window.displayConfig?.inProgressOpacity ?? 0.7;
           _inProgressTextEl.className = styleClass;
           _inProgressTextEl.style.opacity = opacity;
           _inProgressTextEl.innerHTML = highlightedInProgress;
         } else {
           _inProgressTextEl.innerHTML = '';
         }

         // Auto-scroll to show latest content (including in caption mode)
         if (autoScrollEnabled) {
           const container = document.getElementById('table-container');
           if (window.setProgrammaticScroll) {
             window.setProgrammaticScroll(true);
           }
           // Use requestAnimationFrame to ensure DOM is rendered before scrolling
           requestAnimationFrame(() => {
             let targetScroll = container.scrollHeight;
             // In caption mode, snap scroll to line boundary to avoid partial line cutoff
             if (window.captionLineHeight) {
               const lineHeight = window.captionLineHeight;
               const hiddenAbove = container.scrollHeight - container.clientHeight;
               const snappedHidden = Math.ceil(hiddenAbove / lineHeight) * lineHeight;
               targetScroll = snappedHidden;
             }
             container.scrollTo({ top: targetScroll, behavior: 'smooth' });
             setTimeout(() => {
               if (window.setProgrammaticScroll) {
                 window.setProgrammaticScroll(false);
               }
             }, 300);
           });
         }
       }

       // Translation display state
       let allTranslatedSegments = [];
       let lastTranslationInProgress = null;
       let lastTranslatedSegmentCount = 0;
       let lastTranslatedInProgressText = '';

       // Update translation display - handles translated content
       // Persistent DOM references for translation incremental updates
       let _translationStructureBuilt = false;
       let _translationFinalizedEl = null;
       let _translationInProgressEl = null;
       let _lastTranslationFinalizedHTML = '';

       function updateTranslationDisplay(data) {
         checkSessionChanged(data.session_id, data.display_epoch);
         // Measured against what is on screen now, before this render adds to it.
         if (window.refreshAutoScrollFromPosition) window.refreshAutoScrollFromPosition();
         const mode = window.displayConfig?.translationMode || 'transcribe';
         const layout = window.displayConfig?.translationLayout || 'stacked';

         // Track whether translation is enabled so the empty state can reflect it
         if (typeof data.enabled !== 'undefined') window.translationEnabled = data.enabled;

         // If translation is off, show the empty state (translate mode) and stop
         if (!data.enabled) {
           if (mode === 'translate') {
             const tableBody = $("#transcription-table-body");
             const emptyState = document.getElementById('empty-state');
             tableBody.empty();
             if (typeof data.is_running !== 'undefined') window.transcriptionIsRunning = data.is_running;
             updateEmptyStateMessage();
             emptyState.style.display = 'block';
           }
           return;
         }

         const segments = data.segments || [];
         const inProgress = window.displayConfig?.hideTranslateInProgress ? null : data.in_progress;
         // In translate mode, suppress in-progress text that hasn't been translated yet
         // (is_translated=false means it's still in the source language — would flicker).
         const effectiveInProgress = (mode === 'translate' && inProgress && !inProgress.is_translated)
             ? null : inProgress;

         // Handle empty state
         const hasSegments = segments && segments.length > 0;
         const hasInProgress = effectiveInProgress && effectiveInProgress.translated_text && effectiveInProgress.translated_text.trim();

         if (!hasSegments && !hasInProgress) {
           allTranslatedSegments = [];
           lastTranslationInProgress = null;
           lastTranslatedSegmentCount = 0;
           lastTranslatedInProgressText = '';
           _lastTranslationFinalizedHTML = '';
           _translationStructureBuilt = false;
           _translationFinalizedEl = null;
           _translationInProgressEl = null;
           resetDripState(true);

           // Clear translation display if in translate-only mode
           if (mode === 'translate') {
             const tableBody = $("#transcription-table-body");
             const emptyState = document.getElementById('empty-state');
             tableBody.empty();
             // Reflect live running state in the empty-state wording (socket-driven)
             if (typeof data.is_running !== 'undefined') window.transcriptionIsRunning = data.is_running;
             updateEmptyStateMessage();
             emptyState.style.display = 'block';
             // Nothing left to scroll back to (see the transcription path).
             autoScrollEnabled = true;
             if (window.updateJumpButton) window.updateJumpButton();
           }
           return;
         }

         // Process translated segments
         let segmentsChanged = false;
         segments.forEach(function(seg) {
           const exists = allTranslatedSegments.some(s => s.id === seg.id);
           if (!exists) {
             allTranslatedSegments.push({
               id: seg.id,
               original_text: seg.original_text,
               translated_text: seg.translated_text,
               start: parseFloat(seg.start) || 0,
               end: parseFloat(seg.end) || 0,
               denied: !!seg.denied
             });
             segmentsChanged = true;
           } else {
             // Update existing segment if translation or denied state changed
             const existingIdx = allTranslatedSegments.findIndex(s => s.id === seg.id);
             if (existingIdx >= 0 && allTranslatedSegments[existingIdx].translated_text !== seg.translated_text) {
               allTranslatedSegments[existingIdx].translated_text = seg.translated_text;
               segmentsChanged = true;
             }
             if (existingIdx >= 0 && seg.denied !== undefined && allTranslatedSegments[existingIdx].denied !== !!seg.denied) {
               allTranslatedSegments[existingIdx].denied = !!seg.denied;
               segmentsChanged = true;
             }
           }
         });

         // Sort by ID
         allTranslatedSegments.sort((a, b) => a.id - b.id);

         const inProgressText = hasInProgress ? effectiveInProgress.translated_text : '';

         // Check if anything changed
         if (!segmentsChanged && inProgressText === lastTranslatedInProgressText &&
             allTranslatedSegments.length === lastTranslatedSegmentCount) {
           return;
         }

         lastTranslatedInProgressText = inProgressText;
         lastTranslatedSegmentCount = allTranslatedSegments.length;
         lastTranslationInProgress = hasInProgress ? effectiveInProgress : null;

         const tableBody = $("#transcription-table-body");
         const table = document.getElementById('transcription-table');
         const emptyState = document.getElementById('empty-state');

         emptyState.style.display = 'none';
         table.classList.add('has-content');

         if (mode === 'translate') {
           // Build persistent DOM structure once
           if (!_translationStructureBuilt) {
             tableBody.empty();
             const row = $("<tr>");
             const cell = $("<td>").css({ "font-family": "inherit" });
             const flowDiv = $('<div class="transcription-flow"><div class="transcription-text"><span id="translation-finalized-text"></span> <span id="translation-in-progress-text"></span></div></div>');
             cell.append(flowDiv);
             row.append(cell);
             tableBody.append(row);
             _translationFinalizedEl = document.getElementById('translation-finalized-text');
             _translationInProgressEl = document.getElementById('translation-in-progress-text');
             _translationStructureBuilt = true;
           }

           // Update finalized text only when segments changed
           if (segmentsChanged || !_lastTranslationFinalizedHTML) {
             const fullText = allTranslatedSegments.filter(s => !s.denied).map(s => s.translated_text).join(' ');
             const highlightedText = applyWordHighlighting(fullText);
             if (highlightedText !== _lastTranslationFinalizedHTML) {
               const prevHTML = _lastTranslationFinalizedHTML;
               _lastTranslationFinalizedHTML = highlightedText;
               // Drip-feed when in-progress translation is hidden; on first load show existing text instantly
               if (window.displayConfig?.hideTranslateInProgress) {
                 if (!prevHTML) {
                   _translationFinalizedEl.innerHTML = highlightedText;
                   _transDripRevealedHTML = highlightedText;
                 } else {
                   dripFeedText(highlightedText, prevHTML, _translationFinalizedEl, true);
                 }
               } else {
                 _translationFinalizedEl.innerHTML = highlightedText;
                 _transDripRevealedHTML = highlightedText;
               }
             }
           }

           // Always update in-progress text
           if (hasInProgress) {
             const highlightedInProgress = applyWordHighlighting(effectiveInProgress.translated_text);
             const styleClass = (window.displayConfig?.inProgressStyle === 'normal') ? 'in-progress-text normal-style' : 'in-progress-text';
             const opacity = window.displayConfig?.inProgressOpacity ?? 0.7;
             _translationInProgressEl.className = styleClass;
             _translationInProgressEl.style.opacity = opacity;
             _translationInProgressEl.innerHTML = highlightedInProgress;
           } else {
             _translationInProgressEl.innerHTML = '';
           }
         }
         // Note: 'both' mode is handled by iframes, not here

         // Auto-scroll to show latest content (including in caption mode)
         if (autoScrollEnabled) {
           const container = document.getElementById('table-container');
           if (window.setProgrammaticScroll) {
             window.setProgrammaticScroll(true);
           }
           requestAnimationFrame(() => {
             let targetScroll = container.scrollHeight;
             if (window.captionLineHeight) {
               const lineHeight = window.captionLineHeight;
               const hiddenAbove = container.scrollHeight - container.clientHeight;
               const snappedHidden = Math.ceil(hiddenAbove / lineHeight) * lineHeight;
               targetScroll = snappedHidden;
             }
             container.scrollTo({ top: targetScroll, behavior: 'smooth' });
             setTimeout(() => {
               if (window.setProgrammaticScroll) {
                 window.setProgrammaticScroll(false);
               }
             }, 300);
           });
         }
       }
