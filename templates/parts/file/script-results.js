
        function showProgressSection() {
            document.getElementById('uploadSection').style.display = 'none';
            document.getElementById('progressSection').style.display = 'block';
            document.getElementById('resultsSection').style.display = 'none';
            document.getElementById('errorSection').style.display = 'none';
            // Enable cancel button during processing, disable upload button
            document.getElementById('cancelBtn').disabled = false;
            document.getElementById('transcribeBtn').disabled = true;
            document.getElementById('progressText').textContent = 'Starting transcription...';
        }

        function updateProgress(percent, status) {
            document.getElementById('progressFill').style.transform = 'scaleX(' + (percent / 100) + ')';
            document.getElementById('progressPercent').textContent = Math.round(percent) + '%';
            document.getElementById('progressText').textContent = status;
            document.getElementById('progressBar').setAttribute('aria-valuenow', Math.round(percent));
        }

        function showResults(data) {
            // Store segments for format switching
            currentSegments = data.segments;
            currentFormat = selectedFormat;

            // Store filename from server response if available
            if (data.filename) {
                currentFilename = data.filename;
            }

            // Format and display the transcription (handles HTML preview automatically)
            transcriptionText = updateFormatDisplay(
                currentFormat,
                currentSegments,
                'transcriptionOutput',
                'htmlPreview',
                'toggleViewBtn'
            );
            document.getElementById('duration').textContent = formatDuration(data.duration);
            document.getElementById('chunks').textContent = data.total_segments || data.chunks;
            document.getElementById('format').textContent = currentFormat.toUpperCase();

            // Show source language if available
            if (data.source_language) {
                const langNames = {
                    'auto': 'Auto-detected', 'en': 'English', 'es': 'Spanish', 'fr': 'French',
                    'de': 'German', 'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch',
                    'pl': 'Polish', 'ru': 'Russian', 'ja': 'Japanese', 'ko': 'Korean', 'zh': 'Chinese'
                };
                document.getElementById('sourceLanguageLabel').textContent = langNames[data.source_language] || data.source_language;
            } else {
                document.getElementById('sourceLanguageLabel').textContent = '';
            }

            // Handle translation results
            if (data.translated_segments && data.translated_segments.length > 0) {
                currentTranslatedSegments = data.translated_segments;
                translationText = updateFormatDisplay(
                    currentFormat,
                    currentTranslatedSegments,
                    'translationOutput',
                    'translationHtmlPreview',
                    'toggleTranslationViewBtn'
                );
                document.getElementById('targetLanguageLabel').textContent = data.target_language_name || data.target_language;
                document.getElementById('translationContainer').style.display = 'block';
            } else {
                currentTranslatedSegments = null;
                translationText = '';
                document.getElementById('translationContainer').style.display = 'none';
                // Hide translation iframe if switching to non-HTML format
                document.getElementById('translationHtmlPreview').style.display = 'none';
                document.getElementById('toggleTranslationViewBtn').style.display = 'none';
            }

            // Sync unified format buttons with current format
            document.querySelectorAll('.format-btn').forEach(btn => {
                if (btn.dataset.format === currentFormat) {
                    btn.classList.add('active');
                } else {
                    btn.classList.remove('active');
                }
            });

            document.getElementById('uploadSection').style.display = 'block';
            document.getElementById('progressSection').style.display = 'none';
            document.getElementById('resultsSection').style.display = 'block';
            document.getElementById('errorSection').style.display = 'none';
            // Disable cancel button when complete, enable upload for new file
            document.getElementById('cancelBtn').disabled = true;
            document.getElementById('transcribeBtn').disabled = true; // Will be enabled when new file is selected
            document.getElementById('progressText').textContent = 'Transcription complete';
        }

        function showError(message) {
            document.getElementById('errorMessage').textContent = message;
            document.getElementById('errorSection').style.display = 'block';
            document.getElementById('progressSection').style.display = 'none';
            // Disable cancel button on error, enable upload for retry
            document.getElementById('cancelBtn').disabled = true;
            document.getElementById('transcribeBtn').disabled = false; // Allow retry with same file
            document.getElementById('progressText').textContent = 'Error occurred';
        }

        function formatDuration(seconds) {
            const mins = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            return `${mins}:${secs.toString().padStart(2, '0')}`;
        }

        // Copy
        // Briefly flash a copy button to "✅ Copied!" — inline feedback where the
        // user clicked, instead of a blocking alert() popup.
        function flashCopied(btn, label) {
            if (!btn || btn.dataset.copying) return;
            const original = btn.textContent;
            btn.dataset.copying = '1';
            btn.textContent = label || '✅ Copied!';
            setTimeout(() => {
                btn.textContent = original;
                delete btn.dataset.copying;
            }, 1500);
        }

        document.getElementById('copyBtn').addEventListener('click', (e) => {
            const btn = e.currentTarget;
            const text = transcriptionText;
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(text).then(() => {
                    flashCopied(btn);
                }).catch(() => {
                    fallbackCopy(text, btn);
                });
            } else {
                fallbackCopy(text, btn);
            }
        });

        function fallbackCopy(text, btn) {
            const textarea = document.createElement('textarea');
            textarea.value = text;
            textarea.style.position = 'fixed';
            textarea.style.opacity = '0';
            document.body.appendChild(textarea);
            textarea.select();
            try {
                document.execCommand('copy');
                flashCopied(btn);
            } catch (err) {
                alert('❌ Failed to copy. Please select the text manually and use Ctrl+C.');
            }
            document.body.removeChild(textarea);
        }

        // Download
        document.getElementById('downloadBtn').addEventListener('click', () => {
            if (!currentSegments) {
                alert('No transcription data to download');
                return;
            }

            // Generate fresh formatted output for download using current format
            const formattedText = formatSegments(currentSegments, currentFormat);

            // Determine file extension and MIME type based on current format
            let extension, mimeType;
            switch(currentFormat) {
                case 'srt':
                    extension = 'srt';
                    mimeType = 'text/srt';
                    break;
                case 'vtt':
                    extension = 'vtt';
                    mimeType = 'text/vtt';
                    break;
                case 'json':
                    extension = 'json';
                    mimeType = 'application/json';
                    break;
                case 'html':
                    extension = 'html';
                    mimeType = 'text/html';
                    break;
                default:
                    extension = 'txt';
                    mimeType = 'text/plain';
            }

            // Create and trigger download
            const blob = new Blob([formattedText], { type: mimeType });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            const baseName = currentFilename ? currentFilename.replace(/\.[^/.]+$/, '') : 'transcription';
            a.download = `${baseName}.${extension}`;
            a.click();
            URL.revokeObjectURL(url);
        });

        // Copy Translation
        document.getElementById('copyTranslationBtn').addEventListener('click', (e) => {
            const btn = e.currentTarget;
            if (!translationText) {
                alert('No translation to copy');
                return;
            }
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(translationText).then(() => {
                    flashCopied(btn);
                }).catch(() => {
                    fallbackCopy(translationText, btn);
                });
            } else {
                fallbackCopy(translationText, btn);
            }
        });

        // Download Translation
        document.getElementById('downloadTranslationBtn').addEventListener('click', () => {
            if (!currentTranslatedSegments) {
                alert('No translation data to download');
                return;
            }

            // Generate fresh formatted output for download using current format
            const formattedText = formatSegments(currentTranslatedSegments, currentFormat);

            // Determine file extension and MIME type based on current format
            let extension, mimeType;
            switch(currentFormat) {
                case 'srt':
                    extension = 'srt';
                    mimeType = 'text/srt';
                    break;
                case 'vtt':
                    extension = 'vtt';
                    mimeType = 'text/vtt';
                    break;
                case 'json':
                    extension = 'json';
                    mimeType = 'application/json';
                    break;
                case 'html':
                    extension = 'html';
                    mimeType = 'text/html';
                    break;
                default:
                    extension = 'txt';
                    mimeType = 'text/plain';
            }

            // Create and trigger download
            const blob = new Blob([formattedText], { type: mimeType });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            const baseName = currentFilename ? currentFilename.replace(/\.[^/.]+$/, '') : 'translation';
            a.download = `${baseName}_translated.${extension}`;
            a.click();
            URL.revokeObjectURL(url);
        });

        // New file
        document.getElementById('newFileBtn').addEventListener('click', () => {
            selectedFile = null;
            transcriptionText = '';
            translationText = '';  // Clear translation
            currentSegments = null;  // Clear segments
            currentTranslatedSegments = null;  // Clear translated segments
            currentFormat = 'txt';   // Reset format
            fileInput.value = '';
            fileInfo.style.display = 'none';
            document.getElementById('translationContainer').style.display = 'none';  // Hide translation container
            document.getElementById('transcribeBtn').disabled = true;
            document.getElementById('cancelBtn').disabled = true;
            document.getElementById('uploadSection').style.display = 'block';
            document.getElementById('resultsSection').style.display = 'none';
            document.getElementById('errorSection').style.display = 'none';
        });

        // Cancel
        document.getElementById('cancelBtn').addEventListener('click', () => {
            // Reset all states to initial
            selectedFile = null;
            fileInput.value = '';
            fileInfo.style.display = 'none';
            document.getElementById('transcribeBtn').disabled = true;
            document.getElementById('cancelBtn').disabled = true;
            document.getElementById('uploadSection').style.display = 'block';
            document.getElementById('progressSection').style.display = 'none';
            document.getElementById('resultsSection').style.display = 'none';
            document.getElementById('errorSection').style.display = 'none';
            document.getElementById('progressText').textContent = 'Ready to transcribe file';
        });

        // ========================================
        // File Model Configuration Functions
        // ========================================
