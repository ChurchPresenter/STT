       // Tells the server when a caption, or live text, is completely on this screen, for the latency
       // figures on the Health page (stt/caption_latency.py). Only that it is: the server
       // takes the time. What was there before this page opened is never reported.
       let _drawnSession;
       let _drawnKnown = new Set();
       let _drawnWaiting = [];   // {id, length, since}: drawn once this much text is revealed
       let _drawnTimer = null;

       function reportDrawnCaptions(socket, data, isTranslation) {
         const ids = (data.segments || []).filter(s => !s.denied).map(s => s.id);
         if (_drawnSession !== data.session_id) {
           _drawnSession = data.session_id;
           _drawnKnown = new Set(ids);
           _drawnWaiting = [];
           return;
         }
         const length = (isTranslation ? _lastTranslationFinalizedHTML : _lastFinalizedHTML).length;
         ids.forEach(id => {
           if (_drawnKnown.has(id)) return;
           _drawnKnown.add(id);
           if (!document.hidden) _drawnWaiting.push({ id: id, length: length, since: Date.now() });
         });
         // Live text is drawn at once, unless this page hides it.
         const live = isTranslation ? lastTranslatedInProgressText : lastInProgressText;
         const hidden = isTranslation ? window.displayConfig?.hideTranslateInProgress : window.displayConfig?.hideInProgress;
         if (data.latency_mark && live && !hidden && !document.hidden) {
           requestAnimationFrame(() => socket.emit('caption_shown', { mark: data.latency_mark, translated: isTranslation }));
         }
         if (_drawnWaiting.length && !_drawnTimer) _checkDrawnCaptions(socket, isTranslation);
       }

       function _checkDrawnCaptions(socket, isTranslation) {
         _drawnTimer = null;
         const revealed = (isTranslation ? _transDripRevealedHTML : _dripRevealedHTML).length;
         const drawn = _drawnWaiting.filter(w => revealed >= w.length).map(w => w.id);
         _drawnWaiting = _drawnWaiting.filter(w => revealed < w.length && Date.now() - w.since < 60000);
         if (drawn.length) {
           // The next frame is when it is really on the screen; a hidden page gets none.
           requestAnimationFrame(() => socket.emit('caption_shown', { ids: drawn, translated: isTranslation }));
         }
         if (_drawnWaiting.length) {
           _drawnTimer = setTimeout(() => _checkDrawnCaptions(socket, isTranslation), 100);
         }
       }
