
        // Update display for format (handles HTML preview vs text)
        function updateFormatDisplay(format, segments, outputId, previewId, toggleBtnId) {
            const textOutput = document.getElementById(outputId);
            const preview = document.getElementById(previewId);
            const toggleBtn = document.getElementById(toggleBtnId);

            if (format === 'html' && segments) {
                const formattedText = formatSegments(segments, format);

                // Show preview by default for HTML
                if (outputId === 'transcriptionOutput') {
                    showingHtmlPreview = true;
                } else {
                    showingTranslationHtmlPreview = true;
                }

                // Load HTML into iframe
                preview.srcdoc = formattedText;
                preview.style.display = 'block';
                textOutput.style.display = 'none';
                toggleBtn.style.display = 'inline-block';
                toggleBtn.textContent = '👁️ View Source';

                return formattedText;
            } else {
                // Hide preview, show text output
                preview.style.display = 'none';
                textOutput.style.display = 'block';
                toggleBtn.style.display = 'none';

                if (segments) {
                    const formattedText = formatSegments(segments, format);
                    textOutput.textContent = formattedText;
                    return formattedText;
                }
                return '';
            }
        }

        // Toggle between HTML preview and source view
        document.getElementById('toggleViewBtn').addEventListener('click', () => {
            const textOutput = document.getElementById('transcriptionOutput');
            const preview = document.getElementById('htmlPreview');
            const btn = document.getElementById('toggleViewBtn');

            showingHtmlPreview = !showingHtmlPreview;

            if (showingHtmlPreview) {
                preview.style.display = 'block';
                textOutput.style.display = 'none';
                btn.textContent = '👁️ View Source';
            } else {
                preview.style.display = 'none';
                textOutput.style.display = 'block';
                textOutput.textContent = transcriptionText;
                btn.textContent = '🔍 Preview';
            }
        });

        // Toggle for translation HTML
        document.getElementById('toggleTranslationViewBtn').addEventListener('click', () => {
            const textOutput = document.getElementById('translationOutput');
            const preview = document.getElementById('translationHtmlPreview');
            const btn = document.getElementById('toggleTranslationViewBtn');

            showingTranslationHtmlPreview = !showingTranslationHtmlPreview;

            if (showingTranslationHtmlPreview) {
                preview.style.display = 'block';
                textOutput.style.display = 'none';
                btn.textContent = '👁️ View Source';
            } else {
                preview.style.display = 'none';
                textOutput.style.display = 'block';
                textOutput.textContent = translationText;
                btn.textContent = '🔍 Preview';
            }
        });

        // Unified format button handler (works before and after transcription)
        document.querySelectorAll('.format-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                // Update active button
                document.querySelectorAll('.format-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');

                // Update selected format
                const newFormat = btn.dataset.format;
                selectedFormat = newFormat;
                currentFormat = newFormat;

                // If transcription is complete and we have segments, reformat instantly
                if (currentSegments) {
                    transcriptionText = updateFormatDisplay(
                        newFormat,
                        currentSegments,
                        'transcriptionOutput',
                        'htmlPreview',
                        'toggleViewBtn'
                    );
                    document.getElementById('format').textContent = newFormat.toUpperCase();

                    // Also reformat translation if available
                    if (currentTranslatedSegments) {
                        translationText = updateFormatDisplay(
                            newFormat,
                            currentTranslatedSegments,
                            'translationOutput',
                            'translationHtmlPreview',
                            'toggleTranslationViewBtn'
                        );
                    }
                }
            });
        });

        // Re-generate HTML when word highlighting checkbox is toggled
        document.getElementById('applyWordHighlighting').addEventListener('change', () => {
            // Only regenerate if we're in HTML format and have segments
            if (currentFormat === 'html' && currentSegments) {
                transcriptionText = updateFormatDisplay(
                    'html',
                    currentSegments,
                    'transcriptionOutput',
                    'htmlPreview',
                    'toggleViewBtn'
                );

                if (currentTranslatedSegments) {
                    translationText = updateFormatDisplay(
                        'html',
                        currentTranslatedSegments,
                        'translationOutput',
                        'translationHtmlPreview',
                        'toggleTranslationViewBtn'
                    );
                }
            }
        });

        // Drag & Drop (file input is now a transparent overlay, no need for click handler)
        dropzone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        });
        dropzone.addEventListener('dragleave', () => {
            dropzone.classList.remove('dragover');
        });
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });

        function handleFileSelect(file) {
            selectedFile = file;
            currentFilename = file.name;  // Store filename for HTML output
            document.getElementById('fileName').textContent = file.name;
            document.getElementById('fileSize').textContent = formatFileSize(file.size);
            document.getElementById('fileType').textContent = file.type || 'Unknown';
            fileInfo.style.display = 'block';
            uploadBtn.disabled = false;
        }

        function formatFileSize(bytes) {
            if (bytes < 1024) return bytes + ' B';
            if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
            if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
            return (bytes / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
        }

        // File
        uploadBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('format', selectedFormat);
            formData.append('language', document.getElementById('ft_language').value);  // Add selected language

            // Add translation target if enabled
            const translateEnabled = document.getElementById('ft_translate').checked;
            if (translateEnabled) {
                formData.append('translate_to', document.getElementById('ft_translate_to').value);
            }

            try {
                const response = await fetch('/api/transcribe-file', {
                    method: 'POST',
                    body: formData
                });

                // Error responses may be HTML (e.g. 413 from the upload size
                // cap), which would otherwise surface as a JSON SyntaxError
                if (response.status === 413) {
                    showError('File too large (upload limit: 4GB).');
                    return;
                }
                if (!response.ok && !(response.headers.get('content-type') || '').includes('json')) {
                    showError('Upload failed: ' + response.status + ' ' + response.statusText);
                    return;
                }

                const data = await response.json();

                if (data.success) {
                    currentSessionId = data.session_id;
                    uploadGuard.clean();
                    showProgressSection();
                } else {
                    showError(data.error);
                }
            } catch (error) {
                showError('Failed to upload file: ' + error.message);
            }
        });

        // Client-side formatting functions
        /**
         * Pad number with leading zeros
         */
        function pad(num, size) {
            return String(num).padStart(size, '0');
        }

        /**
         * Format time for SRT (HH:MM:SS,mmm)
         */
        function formatTimeSRT(seconds) {
            const hours = Math.floor(seconds / 3600);
            const minutes = Math.floor((seconds % 3600) / 60);
            const secs = Math.floor(seconds % 60);
            const ms = Math.floor((seconds % 1) * 1000);
            return `${pad(hours, 2)}:${pad(minutes, 2)}:${pad(secs, 2)},${pad(ms, 3)}`;
        }

        /**
         * Format time for VTT (HH:MM:SS.mmm)
         */
        function formatTimeVTT(seconds) {
            const hours = Math.floor(seconds / 3600);
            const minutes = Math.floor((seconds % 3600) / 60);
            const secs = Math.floor(seconds % 60);
            const ms = Math.floor((seconds % 1) * 1000);
            return `${pad(hours, 2)}:${pad(minutes, 2)}:${pad(secs, 2)}.${pad(ms, 3)}`;
        }

        /**
         * Format elapsed time as HH:MM:SS
         */
        function formatElapsedTime(seconds) {
            const hours = Math.floor(seconds / 3600);
            const minutes = Math.floor((seconds % 3600) / 60);
            const secs = Math.floor(seconds % 60);
            return `${pad(hours, 2)}:${pad(minutes, 2)}:${pad(secs, 2)}`;
        }
