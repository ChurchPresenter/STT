
        async function devOpenWavEditorFor(path) {
            devWavPath = path;
            document.getElementById('devWavModal').classList.add('active');
            document.getElementById('devWavName').textContent = path.split(/[\\/]/).pop();
            document.getElementById('devWavInfo').textContent = 'Analysing…';
            document.getElementById('devWavStart').value = '';
            document.getElementById('devWavEnd').value = '';
            try {
                const resp = await fetch('/api/file-manager/wav-analyze', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        path: devWavPath,
                        threshold_db: parseFloat(document.getElementById('devWavGate').value),
                    }),
                });
                const d = await resp.json();
                if (!d.success) {
                    document.getElementById('devWavInfo').textContent = d.error;
                    return;
                }
                devWavAnalysis = d;
                const lead = d.speech_start, tail = d.seconds - d.speech_end;
                // The header claim is worth showing when it disagrees: these
                // captures never patch their size fields, so players routinely
                // report a two-hour recording as a few seconds long.
                const stale = d.header_is_stale
                    ? `  ⚠ header claims ${devClock(d.header_seconds)}` : '';
                document.getElementById('devWavInfo').textContent =
                    `${devClock(d.seconds)} · ${d.sample_rate} Hz · ${devBytes(d.bytes)}`
                    + `  |  speech ${devClock(d.speech_start)} → ${devClock(d.speech_end)}`
                    + `  (${devClock(lead)} silent at the start, ${devClock(tail)} at the end)`
                    + `  |  gate ${d.threshold_db} dB`
                    + stale;
                document.getElementById('devWavStart').value = d.speech_start.toFixed(1);
                document.getElementById('devWavEnd').value = d.speech_end.toFixed(1);
                devWavView = { start: 0, end: d.seconds };
                await devLoadPeaks();
            } catch (e) {
                document.getElementById('devWavInfo').textContent = 'Analyse failed: ' + e.message;
            }
        }

        // Changing the gate changes where speech is judged to start and stop, so
        // the bounds and the suggested range are recomputed — but the zoom is
        // left alone, because the operator is usually watching one edge closely
        // while they tune it.
        async function devReanalyse() {
            if (!devWavPath) return;
            const view = { start: devWavView.start, end: devWavView.end };
            await devOpenWavEditorFor(devWavPath);
            devWavView = view;
            await devLoadPeaks();
        }

        // --- Waveform -------------------------------------------------------
        //
        // The canvas always shows one window of the recording and is redrawn at
        // the container's width. Zoom narrows the window; the scrollbar under it
        // moves the window along. Neither ever draws more pixels than the screen
        // has, which is what keeps a two-hour file usable.

        const DEV_RULER_H = 22;          // ruler band, in CSS pixels
        const DEV_HANDLE_GRAB = 7;       // how near an edge counts as grabbing it

        async function devLoadPeaks() {
            const canvas = document.getElementById('devWavCanvas');
            const buckets = Math.max(64, Math.min(2000, canvas.clientWidth || 900));
            try {
                const resp = await fetch('/api/file-manager/wav-peaks', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: devWavPath, buckets: buckets,
                                           start: devWavView.start, end: devWavView.end }),
                });
                const d = await resp.json();
                devWavPeaks = d.success ? d.peaks : [];
            } catch (e) {
                devWavPeaks = [];
            }
            devSyncScrollbar();
            devDrawWave();
        }

        function devTotal() {
            return devWavAnalysis ? devWavAnalysis.seconds : (devWavView.end || 1);
        }

        // --- scrollbar ------------------------------------------------------

        let devScrollLock = false;       // set while we drive scrollLeft ourselves
        let devScrollTimer = null;

        function devSyncScrollbar() {
            const scroller = document.getElementById('devWavScroller');
            const inner = document.getElementById('devWavScrollInner');
            const span = devWavView.end - devWavView.start;
            const total = devTotal();
            const width = scroller.clientWidth || 900;
            // Inner width scales with the zoom, so the thumb's size is the
            // fraction of the recording currently on screen.
            const factor = span > 0 ? total / span : 1;
            inner.style.width = Math.round(width * factor) + 'px';
            devScrollLock = true;
            scroller.scrollLeft = total > 0 ? (devWavView.start / total) * width * factor : 0;
            // Released after the scroll event this assignment queues.
            setTimeout(() => { devScrollLock = false; }, 0);
        }

        function devOnScroll() {
            if (devScrollLock || !devWavAnalysis) return;
            const scroller = document.getElementById('devWavScroller');
            const inner = document.getElementById('devWavScrollInner');
            const innerWidth = inner.offsetWidth || 1;
            const span = devWavView.end - devWavView.start;
            const total = devTotal();
            let start = (scroller.scrollLeft / innerWidth) * total;
            start = Math.max(0, Math.min(Math.max(0, total - span), start));
            devWavView = { start: start, end: start + span };
            devDrawWave();                       // move now, refine when it settles
            clearTimeout(devScrollTimer);
            devScrollTimer = setTimeout(() => {
                // Peaks are only re-fetched once scrolling stops: asking per
                // scroll event would be a request every few pixels.
                fetch('/api/file-manager/wav-peaks', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: devWavPath,
                                           buckets: Math.max(64, document.getElementById('devWavCanvas').clientWidth || 900),
                                           start: devWavView.start, end: devWavView.end }),
                }).then(r => r.json()).then(d => {
                    if (d.success) { devWavPeaks = d.peaks; devDrawWave(); }
                }).catch(() => {});
            }, 120);
        }

        // --- geometry -------------------------------------------------------

        function devWaveX(seconds) {
            const canvas = document.getElementById('devWavCanvas');
            const span = devWavView.end - devWavView.start;
            if (span <= 0) return 0;
            return ((seconds - devWavView.start) / span) * canvas.width;
        }

        function devWaveTime(x) {
            const canvas = document.getElementById('devWavCanvas');
            const span = devWavView.end - devWavView.start;
            return devWavView.start + (x / canvas.width) * span;
        }

        function devClockTick(seconds) {
            const s = Math.max(0, seconds);
            const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
            const sec = s % 60;
            const frac = sec < 10 && (devWavView.end - devWavView.start) < 20;
            const ss = frac ? sec.toFixed(1) : String(Math.round(sec)).padStart(2, '0');
            return h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`;
        }

        // Ticks land on values a person reads without decoding them — 15s, 1m,
        // 5m — rather than on whatever the span divided by ten happens to be.
        const DEV_TICK_STEPS = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30,
                                60, 120, 300, 600, 900, 1800, 3600, 7200];

        function devTickStep(span, width) {
            const target = span / Math.max(2, Math.floor(width / 90));
            return DEV_TICK_STEPS.find(v => v >= target) || DEV_TICK_STEPS[DEV_TICK_STEPS.length - 1];
        }

        // --- drawing --------------------------------------------------------

        function devDrawWave() {
            const canvas = document.getElementById('devWavCanvas');
            const css = getComputedStyle(document.body);
            const ratio = window.devicePixelRatio || 1;
            canvas.width = (canvas.clientWidth || 900) * ratio;
            canvas.height = (canvas.clientHeight || 170) * ratio;
            const ctx = canvas.getContext('2d');
            const w = canvas.width, h = canvas.height;
            const ruler = DEV_RULER_H * ratio;
            const waveTop = ruler, waveH = h - ruler, mid = waveTop + waveH / 2;

            const text = css.getPropertyValue('--text-muted') || '#888';
            const border = css.getPropertyValue('--border') || '#333';

            ctx.clearRect(0, 0, w, h);
            ctx.fillStyle = css.getPropertyValue('--bg-elevated') || '#1a1a1a';
            ctx.fillRect(0, 0, w, h);

            // Ruler: without it the waveform is a shape with no idea where in
            // the recording it sits, which is useless once zoomed in.
            ctx.fillStyle = css.getPropertyValue('--bg-base') || '#111';
            ctx.fillRect(0, 0, w, ruler);
            const span = devWavView.end - devWavView.start;
            const step = devTickStep(span, canvas.clientWidth || 900);
            ctx.font = `${11 * ratio}px system-ui, sans-serif`;
            ctx.textBaseline = 'middle';
            ctx.strokeStyle = border;
            ctx.lineWidth = ratio;
            for (let t = Math.ceil(devWavView.start / step) * step; t <= devWavView.end; t += step) {
                const x = devWaveX(t);
                ctx.beginPath(); ctx.moveTo(x, ruler - 6 * ratio); ctx.lineTo(x, ruler); ctx.stroke();
                ctx.fillStyle = text;
                ctx.fillText(devClockTick(t), x + 3 * ratio, ruler / 2);
                ctx.strokeStyle = 'rgba(128,128,128,0.12)';
                ctx.beginPath(); ctx.moveTo(x, ruler); ctx.lineTo(x, h); ctx.stroke();
                ctx.strokeStyle = border;
            }

            const start = parseFloat(document.getElementById('devWavStart').value);
            const end = parseFloat(document.getElementById('devWavEnd').value);
            const hasSel = !isNaN(start) && !isNaN(end) && end > start;
            if (hasSel) {
                const x1 = devWaveX(start), x2 = devWaveX(end);
                ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
                ctx.fillRect(x1, waveTop, x2 - x1, waveH);
            }

            // Gate, so the dB box has a visible referent.
            if (devWavAnalysis && devWavAnalysis.threshold_amplitude) {
                const gate = devWavAnalysis.threshold_amplitude * (waveH / 2);
                ctx.strokeStyle = css.getPropertyValue('--danger') || '#ef4444';
                ctx.lineWidth = Math.max(1, ratio);
                ctx.setLineDash([4 * ratio, 4 * ratio]);
                [mid - gate, mid + gate].forEach(y => {
                    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
                });
                ctx.setLineDash([]);
            }

            if (devWavPeaks.length) {
                ctx.fillStyle = css.getPropertyValue('--accent') || '#3b82f6';
                const bw = w / devWavPeaks.length;
                devWavPeaks.forEach((p, i) => {
                    const height = Math.max(1, p * (waveH / 2));
                    ctx.fillRect(i * bw, mid - height, Math.max(1, bw), height * 2);
                });
            }

            // Edges last, and with grips: a line you are meant to grab should
            // look like one.
            if (hasSel) {
                const warning = css.getPropertyValue('--warning') || '#f59e0b';
                [devWaveX(start), devWaveX(end)].forEach(x => {
                    ctx.strokeStyle = warning;
                    ctx.lineWidth = 2 * ratio;
                    ctx.beginPath(); ctx.moveTo(x, waveTop); ctx.lineTo(x, h); ctx.stroke();
                    ctx.fillStyle = warning;
                    ctx.fillRect(x - 4 * ratio, waveTop, 8 * ratio, 16 * ratio);
                    ctx.strokeStyle = css.getPropertyValue('--bg-base') || '#111';
                    ctx.lineWidth = ratio;
                    [-1.5, 1.5].forEach(o => {
                        ctx.beginPath();
                        ctx.moveTo(x + o * ratio, waveTop + 4 * ratio);
                        ctx.lineTo(x + o * ratio, waveTop + 12 * ratio);
                        ctx.stroke();
                    });
                });
            }
        }

        // --- pointer --------------------------------------------------------

        function devWaveMouse(e) {
            const canvas = document.getElementById('devWavCanvas');
            const rect = canvas.getBoundingClientRect();
            const ratio = window.devicePixelRatio || 1;
            return devWaveTime((e.clientX - rect.left) * ratio);
        }

        function devEdgeUnder(e) {
            const canvas = document.getElementById('devWavCanvas');
            const rect = canvas.getBoundingClientRect();
            const x = e.clientX - rect.left;                 // CSS pixels
            const ratio = window.devicePixelRatio || 1;
            const start = parseFloat(document.getElementById('devWavStart').value);
            const end = parseFloat(document.getElementById('devWavEnd').value);
            if (isNaN(start) || isNaN(end)) return null;
            if (Math.abs(x - devWaveX(start) / ratio) <= DEV_HANDLE_GRAB) return 'start';
            if (Math.abs(x - devWaveX(end) / ratio) <= DEV_HANDLE_GRAB) return 'end';
            return null;
        }

        function devWaveDown(e) {
            const edge = devEdgeUnder(e);
            if (edge) {
                devWavDrag = { mode: edge };
            } else {
                devWavDrag = { mode: 'new', anchor: devWaveMouse(e) };
            }
        }

        function devWaveMove(e) {
            const canvas = document.getElementById('devWavCanvas');
            if (!devWavDrag) {
                canvas.style.cursor = devEdgeUnder(e) ? 'ew-resize' : 'crosshair';
                return;
            }
            const now = Math.max(0, Math.min(devTotal(), devWaveMouse(e)));
            const startBox = document.getElementById('devWavStart');
            const endBox = document.getElementById('devWavEnd');
            if (devWavDrag.mode === 'new') {
                startBox.value = Math.min(devWavDrag.anchor, now).toFixed(2);
                endBox.value = Math.max(devWavDrag.anchor, now).toFixed(2);
            } else if (devWavDrag.mode === 'start') {
                // Dragging one edge past the other swaps which is being moved,
                // rather than inverting the range into nothing.
                if (now >= parseFloat(endBox.value)) {
                    startBox.value = endBox.value; endBox.value = now.toFixed(2);
                    devWavDrag.mode = 'end';
                } else { startBox.value = now.toFixed(2); }
            } else {
                if (now <= parseFloat(startBox.value)) {
                    endBox.value = startBox.value; startBox.value = now.toFixed(2);
                    devWavDrag.mode = 'start';
                } else { endBox.value = now.toFixed(2); }
            }
            devDrawWave();
        }

        function devWaveUp() { devWavDrag = null; }

        function devWaveLeave() {
            devWavDrag = null;
            document.getElementById('devWavCanvas').style.cursor = 'crosshair';
        }

        // --- zoom -----------------------------------------------------------

        async function devZoomSelection() {
            const start = parseFloat(document.getElementById('devWavStart').value);
            const end = parseFloat(document.getElementById('devWavEnd').value);
            if (isNaN(start) || isNaN(end) || end <= start) return;
            devWavView = { start: start, end: end };
            await devLoadPeaks();
        }

        async function devZoom(factor) {
            const span = devWavView.end - devWavView.start;
            const centre = devWavView.start + span / 2;
            const total = devTotal();
            const next = Math.max(0.25, Math.min(total, span * factor));
            let start = Math.max(0, centre - next / 2);
            const end = Math.min(total, start + next);
            start = Math.max(0, end - next);
            devWavView = { start: start, end: end };
            await devLoadPeaks();
        }

        async function devZoomFit() {
            devWavView = { start: 0, end: devTotal() };
            await devLoadPeaks();
        }

        // Re-run detection at the current gate and take its answer as the range.
        // Separate from changing the gate: after dragging the edges by hand,
        // this is how to get back to what the detector says.
        async function devRecalculate() {
            if (!devWavPath) return;
            const view = { start: devWavView.start, end: devWavView.end };
            await devOpenWavEditorFor(devWavPath);
            devWavView = view;
            await devLoadPeaks();
            showNotification('Re-detected the speech bounds');
        }

        function devClock(seconds) {
            const s = Math.max(0, Math.round(seconds));
            const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
            return h ? `${h}h ${m}m ${sec}s` : (m ? `${m}m ${sec}s` : `${sec}s`);
        }

        function devCloseWavEditor() {
            document.getElementById('devWavModal').classList.remove('active');
            devWavPath = null;
            devWavAnalysis = null;
            devWavPeaks = [];
            devWavDrag = null;
        }

        // Keep everything between the first and last sound above the gate. The
        // pauses inside a service are untouched — only the dead air either side.
        function devTrimSilence() {
            if (!devWavAnalysis) return;
            devDoTrim(devWavAnalysis.speech_start, devWavAnalysis.speech_end,
                      'Cut the quiet ends');
        }

        function devTrimRange() {
            const start = parseFloat(document.getElementById('devWavStart').value);
            const end = parseFloat(document.getElementById('devWavEnd').value);
            if (isNaN(start) || isNaN(end)) {
                showNotification('Enter a start and end in seconds', 'error');
                return;
            }
            devDoTrim(start, end, 'Keep only the selection');
        }

        async function devDoTrim(start, end, what) {
            if (!devWavPath) return;
            if (end <= start) { showNotification('End must be after start', 'error'); return; }
            if (!confirm(`${what}: keep ${devClock(start)} → ${devClock(end)}`
                + ` (${devClock(end - start)}).\n\nWrites a new file beside the original;`
                + ` the recording itself is not changed.`)) return;
            const btns = document.querySelectorAll('#devWavModal button');
            btns.forEach(b => { b.disabled = true; });
            document.getElementById('devWavInfo').textContent = 'Trimming…';
            try {
                const resp = await fetch('/api/file-manager/wav-trim', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: devWavPath, start: start, end: end }),
                });
                const d = await resp.json();
                if (d.success) {
                    showNotification(`Wrote ${d.name} — ${devClock(d.seconds)},`
                        + ` ${devClock(d.removed_seconds)} removed`);
                    devCloseWavEditor();
                    refreshFiles();
                } else {
                    showNotification(d.error, 'error');
                    document.getElementById('devWavInfo').textContent = d.error;
                }
            } catch (e) {
                showNotification('Trim failed: ' + e.message, 'error');
            } finally {
                btns.forEach(b => { b.disabled = false; });
            }
        }

        async function devCopyToRoot(index) {
            const s = devSessions[index];
            if (!s || !s.recording) return;
            try {
                const resp = await fetch('/api/file-manager/copy-to-root', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: s.recording }),
                });
                const data = await resp.json();
                if (data.success) {
                    showNotification(`Copied ${data.name} to root (${devBytes(data.bytes)})`);
                } else {
                    showNotification(data.error, 'error');
                }
            } catch (e) {
                showNotification('Copy failed: ' + e.message, 'error');
            }
        }
