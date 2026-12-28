
        // Rename functionality
        function showRenameModal(path, currentName) {
            renameTargetPath = path;
            document.getElementById('newNameInput').value = currentName;
            document.getElementById('renameModal').classList.add('active');
        }

        function closeRenameModal() {
            document.getElementById('renameModal').classList.remove('active');
            renameTargetPath = '';
        }

        async function confirmRename() {
            const newName = document.getElementById('newNameInput').value.trim();
            if (!newName) {
                showNotification('Please enter a new name', 'error');
                return;
            }

            try {
                const response = await fetch('/api/file-manager/rename', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        old_path: renameTargetPath,
                        new_name: newName
                    })
                });

                const data = await response.json();
                if (data.success) {
                    showNotification('Renamed successfully', 'success');
                    closeRenameModal();
                    refreshFiles();
                } else {
                    showNotification(data.error || 'Failed to rename', 'error');
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
            }
        }

        // Delete functionality
        async function deleteFile(path, name) {
            if (!confirm(`Are you sure you want to delete "${name}"?`)) {
                return;
            }

            try {
                const response = await fetch('/api/file-manager/delete', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: path })
                });

                const data = await response.json();
                if (data.success) {
                    showNotification('Deleted successfully', 'success');
                    refreshFiles();
                } else {
                    showNotification(data.error || 'Failed to delete', 'error');
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
            }
        }

        // Create folder functionality
        function showCreateFolderModal() {
            document.getElementById('folderNameInput').value = '';
            document.getElementById('createFolderModal').classList.add('active');
        }

        function closeCreateFolderModal() {
            document.getElementById('createFolderModal').classList.remove('active');
        }

        async function confirmCreateFolder() {
            const folderName = document.getElementById('folderNameInput').value.trim();
            if (!folderName) {
                showNotification('Please enter a folder name', 'error');
                return;
            }

            try {
                const response = await fetch('/api/file-manager/create-folder', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        parent_path: currentPath,
                        folder_name: folderName
                    })
                });

                const data = await response.json();
                if (data.success) {
                    showNotification('Folder created successfully', 'success');
                    closeCreateFolderModal();
                    refreshFiles();
                } else {
                    showNotification(data.error || 'Failed to create folder', 'error');
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
            }
        }

        // Disk space loading
        let diskSpaceErrorLogged = false;
        async function loadDiskSpace() {
            // Skip if not served from a web server
            if (window.location.protocol === 'file:') return;

            try {
                const response = await pollFetch('/api/disk-space');
                const data = await response.json();

                if (data.success) {
                    const ds = data.disk_space;
                    document.getElementById('disk-space-path').textContent = ds.path;
                    document.getElementById('disk-space-total').textContent = ds.total_formatted;
                    document.getElementById('disk-space-free').textContent = ds.free_formatted;
                    document.getElementById('disk-space-used').textContent = ds.used_formatted;
                    document.getElementById('disk-space-percent').textContent = ds.percent_used + '%';

                    // Update progress bar
                    const bar = document.getElementById('disk-space-bar');
                    bar.style.transform = 'scaleX(' + (ds.percent_used / 100) + ')';

                    // Color code based on usage
                    if (ds.percent_used >= 90) {
                        bar.style.background = 'var(--danger)'; // Red
                    } else if (ds.percent_used >= 75) {
                        bar.style.background = 'var(--warning)'; // Orange
                    } else {
                        bar.style.background = 'var(--success)'; // Green
                    }
                }
                diskSpaceErrorLogged = false;
            } catch (error) {
                if (!diskSpaceErrorLogged) {
                    console.warn('Disk space unavailable - server may not be running');
                    diskSpaceErrorLogged = true;
                }
            }
        }

        // Hidden items management
        async function hideItem(path) {
            try {
                const response = await fetch('/api/file-manager/hide', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: path })
                });

                const data = await response.json();
                if (data.success) {
                    showNotification('Item hidden successfully', 'success');
                    refreshFiles();
                } else {
                    showNotification(data.error || 'Failed to hide item', 'error');
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
            }
        }

        async function unhideItem(path) {
            try {
                const response = await fetch('/api/file-manager/unhide', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path: path })
                });

                const data = await response.json();
                if (data.success) {
                    showNotification('Item unhidden successfully', 'success');
                    refreshFiles();
                } else {
                    showNotification(data.error || 'Failed to unhide item', 'error');
                }
            } catch (error) {
                showNotification('Error: ' + error.message, 'error');
            }
        }

        // Retire -wal/-shm files left beside finished session databases. They
        // survive when the process is stopped mid-session, and the startup sweep
        // is the usual cure — this is for clearing them without a restart.
        async function cleanupSidecars() {
            try {
                const r = await fetch('/api/file-manager/cleanup-sidecars', { method: 'POST' });
                const data = await r.json();
                if (!data.success) {
                    showNotification(data.error || 'Cleanup failed', 'error');
                    return;
                }
                if (!data.scanned) {
                    showNotification('No leftover database files found');
                } else {
                    const parts = [`${data.cleaned} cleaned`];
                    if (data.skipped_active) parts.push(`${data.skipped_active} in use`);
                    if (data.skipped_recent) parts.push(`${data.skipped_recent} too recent`);
                    if (data.failed) parts.push(`${data.failed} failed`);
                    showNotification(parts.join(', '), data.failed ? 'error' : 'success');
                }
                refreshFiles();
            } catch (e) {
                showNotification('Cleanup failed: ' + e.message, 'error');
            }
        }

        // --- Dev mode -------------------------------------------------------
        //
        // Finds the sessions in a folder and says which are test runs, so the
        // ones that accumulate from setting up and re-testing can be cleared
        // without SSH. The server re-classifies before it deletes anything, so
        // what is drawn here is a proposal, never the authority.

        let devSessions = [];
