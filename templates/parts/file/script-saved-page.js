
        /**
         * Generate standalone HTML document with transcription
         */
        function generateHtmlOutput(segments) {
            const now = new Date();
            const titleDate = now.toISOString().slice(0, 16).replace('T', ' ');
            const duration = segments.length > 0 ? segments[segments.length - 1].end : 0;
            const filename = currentFilename || 'Transcription';

            // Generate segments HTML
            const segmentsHtml = segments.map(seg => {
                const elapsed = formatElapsedTime(seg.start);
                const text = applyWordHighlightingClient(seg.text);
                return `<div class="segment"><span class="timestamp" data-elapsed="${elapsed}">[${elapsed}]</span><span class="text">${text}</span></div>`;
            }).join('\n');

            return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Transcription - ${escapeHtml(filename)}</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: sans-serif;
            background: #1a1a1a;
            color: #e0e0e0;
            padding: 20px;
            line-height: 1.6;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: var(--bg-card);
            border-radius: 10px;
            padding: 30px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        h1 {
            color: var(--accent);
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 2px solid var(--accent);
        }
        .meta {
            color: #888;
            font-size: 0.9em;
            margin-bottom: 25px;
        }
        /* Literal colours, not var(--...): this block is a standalone exported
           HTML file that ships without the app's stylesheet, so a custom
           property here resolves to nothing and the rule is dropped. */
        .segment {
            margin: 12px 0;
            padding: 10px 15px;
            background: #242424;
            border-radius: 6px;
            border: 1px solid #3a3a3a;
        }
        .segment:hover { border-color: #2979FF; }
        .timestamp {
            color: #888;
            font-size: 0.9em;
            margin-right: 12px;
            font-family: monospace;
        }
        .controls {
            position: sticky;
            top: 0;
            z-index: 100;
            background: var(--bg-elevated);
            padding: 15px 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            align-items: center;
        }
        .controls label {
            display: flex;
            align-items: center;
            gap: 8px;
            cursor: pointer;
            font-size: 0.9em;
        }
        .controls input[type="checkbox"] { width: 18px; height: 18px; cursor: pointer; }
        .controls input[type="text"] {
            background: #1a1a1a;
            border: 1px solid #3a3a3a;
            border-radius: 6px;
            padding: 8px 12px;
            color: #e0e0e0;
            font-size: 0.9em;
            width: 200px;
        }
        .controls input[type="text"]:focus { outline: none; border-color: var(--accent); }
        .controls button {
            background: var(--accent);
            color: #1a1a1a;
            border: none;
            padding: 8px 16px;
            border-radius: 6px;
            cursor: pointer;
            font-weight: 600;
        }
        .controls button:hover { background: #9a67ea; }
        .controls button.secondary { background: #3a3a3a; color: #e0e0e0; }
        .controls button.secondary:hover { background: #4a4a4a; }
        .font-controls { display: flex; gap: 8px; align-items: center; }
        .hide-timestamps .timestamp { display: none; }
        .no-rows .segment {
            display: inline;
            background: none;
            padding: 0;
            margin: 0;
            border: none;
        }
        .no-rows .segment:hover { border: none; }
        .highlight { background: #ffeb3b; color: #000; padding: 1px 3px; border-radius: 2px; }
        .highlight-active { background: #ff6d00; color: #fff; padding: 1px 3px; border-radius: 2px; }
        .printer-mode { background: #fff !important; color: #000 !important; }
        .printer-mode .container { background: #fff !important; box-shadow: none; }
        .printer-mode .segment { background: #f5f5f5 !important; border-left-color: #ccc !important; }
        .printer-mode .segment:hover { border-left-color: var(--accent) !important; }
        .printer-mode h1 { color: #6200ea; border-color: #6200ea; }
        .printer-mode .controls { background: #f0f0f0 !important; }
        .printer-mode .timestamp { color: #666; }
        @media print {
            .controls { display: none !important; }
            body { background: #fff; color: #000; }
            .container { box-shadow: none; }
            .segment { background: #f5f5f5; border-left-color: #ccc; }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Transcription</h1>
        <div class="controls no-print">
            <label><input type="checkbox" id="showTimestamps" checked onchange="toggleTimestamps()"> Timestamps</label>
            <label><input type="checkbox" id="showRows" checked onchange="toggleRows()"> Row Separators</label>
            <label><input type="checkbox" id="printerMode" onchange="togglePrinterMode()"> Printer Mode</label>
            <div class="font-controls">
                <button onclick="changeFontSize(-1)">A-</button>
                <span id="fontSizeDisplay">100%</span>
                <button onclick="changeFontSize(1)">A+</button>
            </div>
            <input type="text" id="searchInput" placeholder="Search text..." onkeyup="if(event.key==='Enter')doSearch(); else if(event.key==='ArrowDown'){event.preventDefault();nextMatch();} else if(event.key==='ArrowUp'){event.preventDefault();prevMatch();}">
            <button onclick="doSearch()">Search</button>
            <button class="secondary" onclick="prevMatch()">&#8593; Prev</button>
            <button class="secondary" onclick="nextMatch()">&#8595; Next</button>
            <span id="searchCount" style="font-size:0.9em;color:#aaa;"></span>
            <button class="secondary" onclick="clearSearch()">Clear</button>
            <button onclick="copyText()">Copy All</button>
        </div>
        <div class="meta">
            <p>File: ${escapeHtml(filename)}</p>
            <p>Date: ${titleDate}</p>
            <p>Duration: ${formatElapsedTime(duration)}</p>
            <p>Segments: ${segments.length}</p>
        </div>
        <div id="content">
${segmentsHtml}
        </div>
    </div>
    <scr` + `ipt>
        let currentFontSize = 100;

        function toggleTimestamps() {
            const show = document.getElementById('showTimestamps').checked;
            document.getElementById('content').classList.toggle('hide-timestamps', !show);
        }

        function toggleRows() {
            const show = document.getElementById('showRows').checked;
            document.getElementById('content').classList.toggle('no-rows', !show);
        }

        function togglePrinterMode() {
            const enabled = document.getElementById('printerMode').checked;
            document.body.classList.toggle('printer-mode', enabled);
        }

        function changeFontSize(delta) {
            currentFontSize = Math.max(50, Math.min(200, currentFontSize + delta * 10));
            document.getElementById('content').style.fontSize = currentFontSize + '%';
            document.getElementById('fontSizeDisplay').textContent = currentFontSize + '%';
        }

        let searchMatches = [];
        let currentMatchIndex = -1;

        function doSearch() {
            const query = document.getElementById('searchInput').value.trim().toLowerCase();
            clearSearch();
            if (!query) return;

            const segments = document.querySelectorAll('.segment');
            segments.forEach(seg => {
                const text = seg.textContent.toLowerCase();
                if (text.includes(query)) {
                    const html = seg.innerHTML;
                    const regex = new RegExp('(' + query.replace(/[.*+?^` + '$' + `{}()|[\\]\\\\]/g, '\\\\` + '$' + `&') + ')', 'gi');
                    seg.innerHTML = html.replace(regex, '<span class="highlight">` + '$' + `1</span>');
                }
            });
            searchMatches = Array.from(document.querySelectorAll('.highlight'));
            currentMatchIndex = searchMatches.length > 0 ? 0 : -1;
            updateActiveMatch();
        }

        function updateActiveMatch() {
            searchMatches.forEach((el, i) => {
                el.className = i === currentMatchIndex ? 'highlight-active' : 'highlight';
            });
            const counter = document.getElementById('searchCount');
            if (searchMatches.length === 0) {
                counter.textContent = 'No matches';
            } else {
                counter.textContent = (currentMatchIndex + 1) + ' / ' + searchMatches.length;
                searchMatches[currentMatchIndex].scrollIntoView({ behavior: 'smooth', block: 'center' });
            }
        }

        function nextMatch() {
            if (searchMatches.length === 0) return;
            currentMatchIndex = (currentMatchIndex + 1) % searchMatches.length;
            updateActiveMatch();
        }

        function prevMatch() {
            if (searchMatches.length === 0) return;
            currentMatchIndex = (currentMatchIndex - 1 + searchMatches.length) % searchMatches.length;
            updateActiveMatch();
        }

        function clearSearch() {
            document.querySelectorAll('.highlight, .highlight-active').forEach(el => {
                el.outerHTML = el.textContent;
            });
            searchMatches = [];
            currentMatchIndex = -1;
            const counter = document.getElementById('searchCount');
            if (counter) counter.textContent = '';
        }

        function copyText() {
            const showTimestamps = document.getElementById('showTimestamps').checked;
            const segments = document.querySelectorAll('.segment');
            let text = '';
            segments.forEach(seg => {
                if (showTimestamps) {
                    const ts = seg.querySelector('.timestamp');
                    if (ts) text += ts.textContent + ' ';
                }
                // Get text content without timestamp
                const clone = seg.cloneNode(true);
                const tsClone = clone.querySelector('.timestamp');
                if (tsClone) tsClone.remove();
                text += clone.textContent.trim() + '\\n';
            });
            navigator.clipboard.writeText(text).then(() => {
                alert('Copied to clipboard!');
            });
        }
    </scr` + `ipt>
</body>
</html>`;
        }

        /**
         * Format segments into requested output format
         * @param {Array} segments - Array of {text, start, end} objects
         * @param {string} format - One of: 'txt', 'srt', 'vtt', 'json', 'html'
         * @returns {string} Formatted transcription text
         */
        function formatSegments(segments, format) {
            if (!segments || segments.length === 0) {
                return '';
            }

            switch(format) {
                case 'txt':
                    // Remove timestamps, just concatenate text
                    return segments.map(seg => seg.text).join('\n');

                case 'srt':
                    // SubRip format: index, timestamps (HH:MM:SS,mmm), text
                    return segments.map((seg, idx) => {
                        const start = formatTimeSRT(seg.start);
                        const end = formatTimeSRT(seg.end);
                        return `${idx + 1}\n${start} --> ${end}\n${seg.text}\n`;
                    }).join('\n');

                case 'vtt':
                    // WebVTT format: WEBVTT header, timestamps (HH:MM:SS.mmm), text
                    const vttSegments = segments.map(seg => {
                        const start = formatTimeVTT(seg.start);
                        const end = formatTimeVTT(seg.end);
                        return `${start} --> ${end}\n${seg.text}\n`;
                    }).join('\n');
                    return `WEBVTT\n\n${vttSegments}`;

                case 'json':
                    // JSON format with full metadata
                    return JSON.stringify({
                        segments: segments,
                        segment_count: segments.length
                    }, null, 2);

                case 'html':
                    // HTML format with styling and word highlighting
                    return generateHtmlOutput(segments);

                default:
                    return segments.map(seg => seg.text).join('\n');
            }
        }

        // Socket.IO
        socket.on('file_progress', (data) => {
            if (data.session_id === currentSessionId) {
                updateProgress(data.percent, data.status);
            }
        });

        socket.on('file_complete', (data) => {
            if (data.session_id === currentSessionId) {
                showResults(data);
            }
        });

        socket.on('file_error', (data) => {
            if (data.session_id === currentSessionId) {
                showError(data.error);
            }
        });
