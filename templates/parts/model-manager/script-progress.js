
        // Verify active downloads after page reload
        async function verifyActiveDownloads() {
            isVerifyingDownloads = true;
            const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');

            try {
                // Fetch backend download status
                const statusResponse = await fetch('/api/models/download-status');
                const statusData = await statusResponse.json();

                // Get list of models backend is tracking (all statuses)
                const backendDownloads = statusData.active_downloads || [];

                // Fetch list of already downloaded models
                const response = await fetch('/api/models/list');
                const data = await response.json();

                if (data.success) {
                    const downloadedModelNames = (data.downloaded_models || []).map(m => m.name);
                    const downloadedWhisperNames = (data.whisper_models || [])
                        .filter(m => m.downloaded)
                        .map(m => m.name);

                    // 1. RESTORE/UPDATE downloads from backend
                    backendDownloads.forEach(backendDl => {
                        if (!downloads[backendDl.model]) {
                            // Download is in backend but not localStorage - restore it
                            const now = Date.now();
                            downloads[backendDl.model] = {
                                startTime: now - 10000, // Estimate (10 seconds ago)
                                status: backendDl.status || 'downloading',
                                progress: {
                                    downloaded: backendDl.downloaded,
                                    total: backendDl.total,
                                    percentage: backendDl.percentage
                                }
                            };
                            // Use backend's completion_time if available
                            if ((backendDl.status === 'completed' || backendDl.status === 'failed') && backendDl.completion_time) {
                                downloads[backendDl.model].completionTime = backendDl.completion_time * 1000; // Convert to ms
                            } else if (backendDl.status === 'completed' || backendDl.status === 'failed') {
                                // Fallback if completion_time not available (old data)
                                downloads[backendDl.model].completionTime = now;
                            }
                        } else {
                            // Update existing entry with latest status from backend
                            const previousStatus = downloads[backendDl.model].status;
                            downloads[backendDl.model].status = backendDl.status || 'downloading';
                            downloads[backendDl.model].progress = {
                                downloaded: backendDl.downloaded,
                                total: backendDl.total,
                                percentage: backendDl.percentage
                            };
                            if (backendDl.error) {
                                downloads[backendDl.model].error = backendDl.error;
                            }
                            // Capture completion time when status changes
                            if ((backendDl.status === 'completed' || backendDl.status === 'failed') &&
                                previousStatus === 'downloading' &&
                                !downloads[backendDl.model].completionTime) {
                                // Prefer backend's completion_time if available
                                if (backendDl.completion_time) {
                                    downloads[backendDl.model].completionTime = backendDl.completion_time * 1000;
                                } else {
                                    downloads[backendDl.model].completionTime = Date.now();
                                }
                            }
                        }
                    });

                    // 1.5. AUTO-DISMISS STALE COMPLETED DOWNLOADS
                    // After restoring downloads, check if any completed downloads are past their 5-second window
                    const AUTO_DISMISS_DELAY = 5000; // 5 seconds in milliseconds
                    const now2 = Date.now();

                    Object.keys(downloads).forEach(modelId => {
                        const download = downloads[modelId];

                        // Check if this is a completed download with a completion time
                        if (download.status === 'completed' && download.completionTime) {
                            const timeSinceCompletion = now2 - download.completionTime;

                            // If more than 5 seconds have passed since completion, remove immediately
                            if (timeSinceCompletion >= AUTO_DISMISS_DELAY) {
                                // Already past auto-dismiss window - remove immediately
                                delete downloads[modelId];
                            } else {
                                // Still within the 5-second window - schedule dismissal for remaining time
                                const remainingTime = AUTO_DISMISS_DELAY - timeSinceCompletion;
                                setTimeout(() => {
                                    const currentDownloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
                                    if (currentDownloads[modelId] && currentDownloads[modelId].status === 'completed') {
                                        delete currentDownloads[modelId];
                                        localStorage.setItem('activeDownloads', JSON.stringify(currentDownloads));
                                        updateDownloadUI();
                                    }
                                }, remainingTime);
                            }
                        }
                    });

                    // 2. REMOVE only downloads that are:
                    //    - Completed AND verified as downloaded
                    //    - No longer tracked by backend (grace period expired)
                    Object.keys(downloads).forEach(modelId => {
                        const localDownload = downloads[modelId];
                        const backendDownload = backendDownloads.find(d => d.model === modelId);

                        let shouldRemove = false;

                        if (!backendDownload) {
                            // Backend no longer tracking this download (grace period expired)
                            // Only remove if we can verify it actually completed

                            // Check if it's a Whisper model
                            if (modelId.startsWith('whisper-')) {
                                const whisperName = modelId.replace('whisper-', '');
                                if (downloadedWhisperNames.includes(whisperName)) {
                                    shouldRemove = true;  // Verified completed and grace period expired
                                }
                            } else {
                                // HuggingFace model
                                const isDownloaded = downloadedModelNames.some(name =>
                                    name.includes(modelId.replace('/', '--'))
                                );
                                if (isDownloaded) {
                                    shouldRemove = true;  // Verified completed and grace period expired
                                }
                            }

                            // If backend isn't tracking it, remove it
                            // This handles stale entries from previous server runs
                            if (!shouldRemove) {
                                // Check if it's been "downloading" for too long (> 2 minutes = likely stale)
                                const downloadAge = Date.now() - (localDownload.startTime || 0);
                                const MAX_STALE_AGE = 2 * 60 * 1000; // 2 minutes

                                if (localDownload.status !== 'downloading' || downloadAge > MAX_STALE_AGE) {
                                    shouldRemove = true;
                                }
                            }
                        }

                        if (shouldRemove) {
                            delete downloads[modelId];
                        }
                    });

                    // Update localStorage with verified/restored downloads
                    localStorage.setItem('activeDownloads', JSON.stringify(downloads));
                }
            } catch (error) {
                console.error('Error verifying active downloads:', error);
            } finally {
                isVerifyingDownloads = false;
            }
        }

        // Download progress tracking functions
        function startDownloadProgress(modelId) {
            // Store download state in localStorage for persistence
            const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
            downloads[modelId] = {
                startTime: Date.now(),
                status: 'downloading'
            };
            localStorage.setItem('activeDownloads', JSON.stringify(downloads));

            updateDownloadUI();
            startProgressPolling();
        }

        async function stopDownloadProgress(modelId, cancelOnServer = false) {
            // Only cancel on server if explicitly requested (user clicked cancel button)
            // For successful downloads completing, we just clean up UI state
            if (cancelOnServer) {
                try {
                    await fetch('/api/models/cancel-download', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ model_id: modelId })
                    });
                } catch (e) {
                    console.log('Cancel API call failed (may be stale entry):', e);
                }
            }

            // Always clear from localStorage
            const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
            delete downloads[modelId];
            localStorage.setItem('activeDownloads', JSON.stringify(downloads));

            // Stop polling if no more downloads
            if (Object.keys(downloads).length === 0) {
                stopProgressPolling();
            }

            updateDownloadUI();
        }

        function formatBytes(bytes) {
            if (bytes === 0 || bytes === null || bytes === undefined) return '0 B';
            const k = 1024;
            const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
        }

        function updateDownloadUI() {
            const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
            const downloadButtons = document.querySelectorAll('.model-btn.download');
            const progressContainer = document.getElementById('download_progress_container');
            const progressList = document.getElementById('download_progress_list');

            // Update button states
            downloadButtons.forEach(button => {
                const modelItem = button.closest('.model-item');
                if (!modelItem) return; // Skip if no parent item found

                const modelDetails = modelItem.querySelector('.model-details');
                if (!modelDetails) return; // Skip if no details element found

                const modelName = modelDetails.textContent.split('•')[0]?.trim();
                if (!modelName) return; // Skip if no model name found

                // Check if already downloaded (before any dynamic updates)
                const isAlreadyDownloaded = button.textContent.trim() === 'Downloaded';
                const downloadInfo = downloads[modelName];

                if (downloadInfo) {
                    const status = downloadInfo.status || 'downloading';

                    if (status === 'downloading') {
                        // Currently downloading
                        button.disabled = true;
                        button.textContent = 'Downloading...';
                        button.style.background = '#fbbf24';
                        button.style.cursor = 'not-allowed';
                    } else if (status === 'completed') {
                        // Just completed (within grace period)
                        button.disabled = true;
                        button.textContent = 'Download Complete';
                        button.style.background = 'var(--success)';
                        button.style.cursor = 'not-allowed';
                    } else if (status === 'failed') {
                        // Download failed
                        button.disabled = false;
                        button.textContent = 'Retry Download';
                        button.style.background = 'var(--danger)';
                        button.style.cursor = 'pointer';
                    }
                } else if (!isAlreadyDownloaded) {
                    // Available for download (not downloaded, not downloading)
                    button.disabled = false;
                    button.textContent = 'Download';
                    button.style.background = 'var(--success)';
                    button.style.cursor = 'pointer';
                } else {
                    // Already downloaded - preserve disabled state
                    button.disabled = true;
                    button.style.background = '#cbd5e0';
                    button.style.cursor = 'not-allowed';
                }
            });

            // Update progress display
            if (Object.keys(downloads).length > 0) {
                progressContainer.style.display = 'block';
                progressList.innerHTML = '';

                Object.entries(downloads).forEach(([modelName, downloadInfo]) => {
                    const status = downloadInfo.status || 'downloading';

                    // Calculate elapsed time
                    // For completed/failed, use completion time if available, otherwise use current time
                    let elapsed;
                    if ((status === 'completed' || status === 'failed') && downloadInfo.completionTime) {
                        elapsed = downloadInfo.completionTime - downloadInfo.startTime;
                    } else {
                        elapsed = Date.now() - downloadInfo.startTime;
                    }
                    const minutes = Math.floor(elapsed / 60000);
                    const seconds = Math.floor((elapsed % 60000) / 1000);

                    // Get progress data from downloadInfo (populated by API polling)
                    const progress = downloadInfo.progress || {};
                    const downloaded = progress.downloaded || 0;
                    const total = progress.total;
                    const percentage = progress.percentage;

                    let progressDisplay = '';
                    let progressBarScale = 0;
                    let progressBarAnimation = '';
                    let progressBarColor = 'var(--success)';
                    let statusIcon = '';

                    if (status === 'completed') {
                        progressDisplay = `✓ Download completed successfully`;
                        progressBarScale = 1;
                        progressBarColor = 'var(--success)';
                        statusIcon = '✓';
                    } else if (status === 'failed') {
                        progressDisplay = `✗ Download failed: ${downloadInfo.error || 'Unknown error'}`;
                        progressBarScale = 1;
                        progressBarColor = 'var(--danger)';
                        statusIcon = '✗';
                    } else {
                        // status === 'downloading'
                        statusIcon = '⬇';

                        // Determine if this is a Whisper model (starts with "whisper-")
                        const isWhisperModel = modelName.startsWith('whisper-');

                        if (total && percentage !== undefined) {
                            // We have total size and percentage - show detailed progress
                            progressDisplay = `${formatBytes(downloaded)} / ${formatBytes(total)} (${percentage}%)`;
                            progressBarScale = percentage / 100;
                        } else if (percentage !== undefined && percentage > 0) {
                            // We have percentage but no byte totals (e.g., NLLB downloads)
                            const message = progress.message || 'Downloading...';
                            progressDisplay = `${message} (${percentage}%)`;
                            progressBarScale = percentage / 100;
                        } else if (downloaded > 0 && total) {
                            // We have bytes but no percentage calculated - calculate it
                            const calcPercentage = Math.min(Math.floor((downloaded / total) * 100), 99);
                            progressDisplay = `${formatBytes(downloaded)} / ${formatBytes(total)} (${calcPercentage}%)`;
                            progressBarScale = calcPercentage / 100;
                        } else if (downloaded > 0) {
                            // We have bytes but no total - show downloaded amount with pulse
                            progressDisplay = `${formatBytes(downloaded)} downloaded`;
                            progressBarScale = 1;
                            progressBarAnimation = ' animation: pulse 2s infinite;';
                        } else {
                            // No progress data yet - differentiate between Whisper and HF
                            if (isWhisperModel) {
                                progressDisplay = 'Preparing download...';
                            } else {
                                progressDisplay = 'Starting download...';
                            }
                            progressBarScale = 1;
                            progressBarAnimation = ' animation: pulse 2s infinite;';
                        }
                        progressBarColor = '#fbbf24';
                    }

                    // Always show dismiss button so stuck downloads can be cleared.
                    // Only cancel server-side while in flight — dismissing a
                    // completed/failed notification must never delete files
                    const cancelOnServer = status === 'downloading';
                    const dismissBtn = `<button onclick="stopDownloadProgress('${modelName}', ${cancelOnServer})" style="position: absolute; top: 4px; right: 4px; background: transparent; border: none; color: var(--text-muted); cursor: pointer; font-size: 1.2em; padding: 2px 6px; line-height: 1;" title="${cancelOnServer ? 'Cancel download' : 'Dismiss'}">&times;</button>`;

                    progressList.innerHTML += `
                        <div style="margin-bottom: 8px; padding: 8px; background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-sm); position: relative;">
                            ${dismissBtn}
                            <div style="font-weight: 600; color: var(--text-primary); margin-bottom: 4px; padding-right: 20px;">
                                ${statusIcon} ${modelName}
                            </div>
                            <div style="font-size: 0.8em; color: var(--text-secondary); margin-bottom: 4px;">${progressDisplay}</div>
                            <div style="font-size: 0.75em; color: var(--text-muted);">Time: ${minutes}:${seconds.toString().padStart(2, '0')}</div>
                            <div style="background: var(--overlay-active); border-radius: 10px; height: 6px; overflow: hidden; margin-top: 4px;">
                                <div style="background: ${progressBarColor}; height: 100%; width: 100%; transform: scaleX(${progressBarScale}); transform-origin: left; transition: transform 0.3s;${progressBarAnimation}"></div>
                            </div>
                        </div>
                    `;
                });
            } else {
                progressContainer.style.display = 'none';
            }
        }

        let progressPollingInterval = null;

        function startProgressPolling() {
            if (progressPollingInterval) return;
            if (isVerifyingDownloads) {
                // Retry after verification completes
                setTimeout(startProgressPolling, 100);
                return;
            }

            let consecutivePollFailures = 0;

            progressPollingInterval = setInterval(async () => {
                const downloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');

                // Fetch real progress from API
                try {
                    const response = await fetch('/api/models/download-status');
                    const data = await response.json();

                    if (data.active_downloads && data.active_downloads.length > 0) {
                        // Re-read localStorage to avoid race condition with stopDownloadProgress
                        const currentDownloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');

                        // Update localStorage with progress data AND status
                        data.active_downloads.forEach(download => {
                            if (currentDownloads[download.model]) {
                                const previousStatus = currentDownloads[download.model].status;
                                const newStatus = download.status || 'downloading';

                                currentDownloads[download.model].status = newStatus;
                                currentDownloads[download.model].progress = {
                                    downloaded: download.downloaded,
                                    total: download.total,
                                    percentage: download.percentage
                                };
                                if (download.error) {
                                    currentDownloads[download.model].error = download.error;
                                }

                                // Capture completion time when status changes to completed or failed
                                if ((newStatus === 'completed' || newStatus === 'failed') &&
                                    previousStatus === 'downloading' &&
                                    !currentDownloads[download.model].completionTime) {

                                    // Prefer backend's completion_time if available, otherwise use current time
                                    if (download.completion_time) {
                                        currentDownloads[download.model].completionTime = download.completion_time * 1000; // Convert to ms
                                    } else {
                                        currentDownloads[download.model].completionTime = Date.now();
                                    }

                                    // Auto-dismiss completed downloads after 5 seconds
                                    if (newStatus === 'completed') {
                                        setTimeout(() => {
                                            const latestDownloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
                                            if (latestDownloads[download.model] && latestDownloads[download.model].status === 'completed') {
                                                delete latestDownloads[download.model];
                                                localStorage.setItem('activeDownloads', JSON.stringify(latestDownloads));
                                                updateDownloadUI();
                                            }
                                        }, 5000); // 5 seconds
                                    }
                                }
                            }
                        });
                        localStorage.setItem('activeDownloads', JSON.stringify(currentDownloads));
                    }
                    consecutivePollFailures = 0;
                } catch (error) {
                    console.error('Error fetching download status:', error);
                    consecutivePollFailures++;

                    // Server unreachable for ~10s: mark visible downloads as
                    // unknown and stop polling instead of hammering forever
                    if (consecutivePollFailures >= 10) {
                        const currentDownloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
                        Object.keys(currentDownloads).forEach(model => {
                            if (currentDownloads[model].status === 'downloading') {
                                currentDownloads[model].status = 'failed';
                                currentDownloads[model].error = 'Status unknown — server unreachable';
                            }
                        });
                        localStorage.setItem('activeDownloads', JSON.stringify(currentDownloads));
                        updateDownloadUI();
                        stopProgressPolling();
                        return;
                    }
                }

                // Update UI to refresh the timer and progress
                updateDownloadUI();

                // Only stop polling if NO downloads at all (including completed/failed in grace period)
                const remainingDownloads = JSON.parse(localStorage.getItem('activeDownloads') || '{}');
                if (Object.keys(remainingDownloads).length === 0) {
                    stopProgressPolling();
                }
            }, 1000); // Poll every second
        }

        function stopProgressPolling() {
            if (progressPollingInterval) {
                clearInterval(progressPollingInterval);
                progressPollingInterval = null;
            }
        }

        async function restartApplication() {
            if (!confirm('Are you sure you want to restart the application? This will stop all ongoing processes and reload the page.')) {
                return;
            }

            try {
                showLoading(true);
                showAlert('🔄 Restarting application...', 'success');

                // Call the restart endpoint
                const response = await fetch('/api/restart', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                if (response.ok) {
                    // Wait a moment for the server to start restarting
                    setTimeout(() => {
                        // Hard reload to bypass cache and get fresh HTML
                        window.location.reload(true);
                    }, 2000);
                } else {
                    showAlert('❌ Failed to restart application', 'error');
                    showLoading(false);
                }
            } catch (error) {
                showAlert('❌ Error restarting application: ' + error.message, 'error');
                showLoading(false);
            }
        }

        async function removeModel(modelName, modelType) {
            if (!confirm(`Are you sure you want to remove the model "${modelName}"? This action cannot be undone.`)) {
                return;
            }

            try {
                showLoading(true);

                const response = await fetch('/api/models/remove', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_name: modelName,
                        model_type: modelType
                    })
                });

                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ ${data.message}`, 'success');

                    // Refresh downloaded models list and dropdowns
                    loadDownloadedModels();
                    populateCustomModelDropdowns();
                } else {
                    showAlert('❌ Remove failed: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Remove error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }


        // Upload Modal Functions
        function openUploadModal() {
            document.getElementById('uploadModal').classList.add('show');
            // Reset form
            document.getElementById('upload_model_name').value = '';
            document.getElementById('upload_model_files').value = '';
            document.getElementById('upload_progress').style.display = 'none';
            document.getElementById('upload_progress_bar').style.transform = 'scaleX(0)';
            // Reset to files mode
            document.querySelector('input[name="upload_method"][value="files"]').checked = true;
            updateUploadMethod();
            // Focus first input
            setTimeout(() => document.getElementById('upload_model_name').focus(), 50);
        }

        function updateUploadMethod() {
            const method = document.querySelector('input[name="upload_method"]:checked').value;
            const fileInput = document.getElementById('upload_model_files');
            const hint = document.getElementById('upload_files_hint');

            if (method === 'folder') {
                fileInput.setAttribute('webkitdirectory', '');
                fileInput.setAttribute('directory', '');
                fileInput.removeAttribute('multiple');
                hint.textContent = 'Select the folder containing your model files';
            } else {
                fileInput.removeAttribute('webkitdirectory');
                fileInput.removeAttribute('directory');
                fileInput.setAttribute('multiple', '');
                hint.textContent = 'Select all model files (config.json, model weights, tokenizer files, etc.)';
            }

            // Reset file selection when changing method
            fileInput.value = '';
        }

        function closeUploadModal() {
            document.getElementById('uploadModal').classList.remove('show');
        }

        async function confirmUpload() {
            if (isTranscriptionRunning) {
                showAlert('Stop transcription before uploading models.', 'error');
                return;
            }

            const modelName = document.getElementById('upload_model_name').value.trim();
            const filesInput = document.getElementById('upload_model_files');
            const files = filesInput.files;

            // Validation
            if (!modelName) {
                showAlert('❌ Please enter a model name', 'error');
                return;
            }

            if (!files || files.length === 0) {
                showAlert('❌ Please select at least one file', 'error');
                return;
            }

            // Sanitize model name (remove special characters)
            const sanitizedName = modelName.replace(/[^a-zA-Z0-9-_]/g, '-');
            if (sanitizedName !== modelName) {
                showAlert(`⚠️ Model name sanitized to: ${sanitizedName}`, 'error');
                return;
            }

            try {
                // Disable upload button
                const uploadBtn = document.getElementById('upload_btn');
                uploadBtn.disabled = true;
                uploadBtn.textContent = 'Uploading...';

                // Show progress
                document.getElementById('upload_progress').style.display = 'block';
                document.getElementById('upload_status').textContent = `Preparing to upload ${files.length} file(s)...`;

                // Create FormData
                const formData = new FormData();
                formData.append('model_name', sanitizedName);

                // Add all files
                for (let i = 0; i < files.length; i++) {
                    formData.append('files[]', files[i]);
                }

                // Upload with progress tracking
                const xhr = new XMLHttpRequest();

                xhr.upload.addEventListener('progress', function(e) {
                    if (e.lengthComputable) {
                        const percentComplete = (e.loaded / e.total) * 100;
                        document.getElementById('upload_progress_bar').style.transform = 'scaleX(' + (percentComplete / 100) + ')';
                        document.getElementById('upload_status').textContent =
                            `Uploading: ${Math.round(percentComplete)}% (${Math.round(e.loaded / 1024 / 1024)}MB / ${Math.round(e.total / 1024 / 1024)}MB)`;
                    }
                });

                xhr.addEventListener('load', function() {
                    if (xhr.status === 200) {
                        const response = JSON.parse(xhr.responseText);
                        if (response.success) {
                            showAlert(`✅ ${response.message}`, 'success');
                            closeUploadModal();
                            // The uploaded model is a downloaded model like any
                            // other. This called loadLocalModels(), which does not
                            // exist — the ReferenceError skipped the dropdown
                            // refresh below and left the Upload button disabled
                            // and reading "Uploading..." after a successful upload.
                            loadDownloadedModels(); // Refresh local models list
                            populateCustomModelDropdowns(); // Refresh custom model dropdowns
                        } else {
                            showAlert(`❌ Upload failed: ${response.error}`, 'error');
                        }
                    } else {
                        showAlert(`❌ Upload failed with status: ${xhr.status}`, 'error');
                    }

                    // Re-enable upload button
                    uploadBtn.disabled = false;
                    uploadBtn.textContent = 'Upload';
                });

                xhr.addEventListener('error', function() {
                    showAlert('❌ Upload error: Network error', 'error');
                    uploadBtn.disabled = false;
                    uploadBtn.textContent = 'Upload';
                });

                xhr.open('POST', '/api/models/upload-local');
                xhr.send(formData);

            } catch (error) {
                showAlert('❌ Upload error: ' + error.message, 'error');
                const uploadBtn = document.getElementById('upload_btn');
                uploadBtn.disabled = false;
                uploadBtn.textContent = 'Upload';
            }
        }

        // Close upload modal when clicking outside
        document.getElementById('uploadModal').addEventListener('click', function(e) {
            if (e.target === this) {
                closeUploadModal();
            }
        });

        // Close upload modal on Escape key
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape' && document.getElementById('uploadModal').classList.contains('show')) {
                closeUploadModal();
            }
        });
