        let currentPath = '';
        let rootPath = '';  // Store the working directory as root
        let showHidden = false;
        let renameTargetPath = '';
        let hiddenExtensions = [];
        let currentItems = [];       // Last local listing, pre-filter
        let currentParentPath = null;
        let filterType = '';         // '' = all; '.ts', '.wav', ... or 'noext'
        let filterDay = '';          // '' = all; 'YYYY-MM-DD'
        let selectMode = false;      // Bulk-select mode (checkbox column visible)
        let selectedPaths = new Set();
        // Load files and disk space on page load
        window.addEventListener('DOMContentLoaded', () => {
            loadFiles();
            loadDiskSpace();
            // Restore the dev-mode toggle, but don't scan on load: the scan opens
            // every session database in the folder, which is not what someone
            // opening the file manager asked for.
            applyDevMode();
            // Refresh disk space every 10 seconds
            setInterval(loadDiskSpace, 10000);
        });

        async function loadFiles(path = '') {
            try {
                const url = `/api/file-manager/browse?path=${encodeURIComponent(path || '')}&show_hidden=${showHidden}`;
                const response = await fetch(url);
                const data = await response.json();

                if (data.success) {
                    currentPath = data.current_path;

                    // Store root path on first load
                    if (!rootPath) {
                        rootPath = data.current_path;
                    }

                    renderBreadcrumb(currentPath);
                    currentItems = data.items;
                    currentParentPath = data.parent_path;
                    selectedPaths.clear();  // fresh listing, fresh selection
                    applyFilters();
                } else {
                    showNotification(data.error || 'Failed to load files', 'error');
                }
            } catch (error) {
                showNotification('Error loading files: ' + error.message, 'error');
            }
        }

        async function getFileMoverConfig() {
            const response = await pollFetch('/api/file-mover/status');
            const data = await response.json();
            return data.success ? data.config : {};
        }

        function renderBreadcrumb(path) {
            const breadcrumb = document.getElementById('breadcrumb');
            breadcrumb.innerHTML = '';

            // Add home button
            const homeBtn = document.createElement('button');
            homeBtn.className = 'btn';
            homeBtn.style.cssText = 'padding: 6px 12px; margin-right: 10px; background: var(--accent); color: white;';
            homeBtn.textContent = '🏠 Home';
            homeBtn.onclick = () => navigateToRoot();
            breadcrumb.appendChild(homeBtn);

            // Don't show anything if we don't have a root yet
            if (!rootPath) return;

            // Get path relative to root
            let relativePath = '';
            const separator = path.includes('\\') ? '\\' : '/';

            if (path === rootPath) {
                // We're at root, no additional breadcrumbs needed
                return;
            } else if (path.startsWith(rootPath)) {
                // Extract the relative part
                relativePath = path.substring(rootPath.length);
                // Remove leading separator if present
                if (relativePath.startsWith(separator)) {
                    relativePath = relativePath.substring(1);
                }
            } else {
                // Path is outside root - this shouldn't happen but handle it
                console.warn('Path is outside root directory:', path, 'Root:', rootPath);
                return;
            }

            // Split relative path into parts
            if (!relativePath) return;

            const parts = relativePath.split(separator).filter(p => p);

            // Add path parts
            for (let i = 0; i < parts.length; i++) {
                breadcrumb.appendChild(document.createTextNode(' ' + separator + ' '));
                const part = document.createElement('span');
                part.className = 'breadcrumb-part';
                part.textContent = parts[i];

                // Reconstruct absolute path from root
                const partPath = rootPath + separator + parts.slice(0, i + 1).join(separator);

                part.onclick = () => loadFiles(partPath);
                breadcrumb.appendChild(part);
            }
        }

        // ── Type / Day filters (local browse only) ─────────────────────────
        function fileDay(item) {
            // Backup filenames lead with the recording day (2026-07-10_181603.ts);
            // fall back to the modification date for everything else
            const m = item.name.match(/^(\d{4}-\d{2}-\d{2})/);
            return m ? m[1] : (item.modified || '').slice(0, 10);
        }

        function fileTypeKey(item) {
            return item.extension ? item.extension.toLowerCase() : 'noext';
        }

        function rebuildFilterOptions() {
            const files = currentItems.filter(i => i.type === 'file');
            const typeCounts = {};
            const dayCounts = {};
            files.forEach(i => {
                const t = fileTypeKey(i);
                typeCounts[t] = (typeCounts[t] || 0) + 1;
                const d = fileDay(i);
                if (d) dayCounts[d] = (dayCounts[d] || 0) + 1;
            });
            // Keep the selection while descending folders that still offer it
            if (filterType && !(filterType in typeCounts)) filterType = '';
            if (filterDay && !(filterDay in dayCounts)) filterDay = '';

            const typeLabel = t => t === 'noext' ? '(no ext)' : t;
            const typeSel = document.getElementById('typeFilter');
            typeSel.innerHTML = `<option value="">All (${files.length} file${files.length === 1 ? '' : 's'})</option>` +
                Object.keys(typeCounts).sort()
                    .map(t => `<option value="${t}">${typeLabel(t)} (${typeCounts[t]})</option>`).join('');
            typeSel.value = filterType;

            const daySel = document.getElementById('dayFilter');
            daySel.innerHTML = '<option value="">All days</option>' +
                Object.keys(dayCounts).sort().reverse()
                    .map(d => `<option value="${d}">${d} (${dayCounts[d]})</option>`).join('');
            daySel.value = filterDay;

            document.getElementById('clearFiltersBtn').style.display =
                (filterType || filterDay) ? '' : 'none';
        }

        function applyFilters() {
            rebuildFilterOptions();
            const filtered = currentItems.filter(i => {
                if (i.type === 'directory') return true; // folders stay for navigation
                if (filterType && fileTypeKey(i) !== filterType) return false;
                if (filterDay && fileDay(i) !== filterDay) return false;
                return true;
            });
            // Selections must never survive out of view
            if (selectedPaths.size) {
                const visible = new Set(filtered.map(i => i.path));
                [...selectedPaths].forEach(p => { if (!visible.has(p)) selectedPaths.delete(p); });
            }
            if (filtered.length === 0 && currentItems.length > 0 && (filterType || filterDay)) {
                document.getElementById('fileTableContainer').innerHTML = `
                    <div class="empty-state">
                        <div style="font-size: 4em; margin-bottom: 20px;">🔍</div>
                        <h3>No files match the current filters</h3>
                        <button class="btn btn-secondary" onclick="clearFilters()">Clear filters</button>
                    </div>
                `;
                lastRenderedItems = [];
                updateSelectionUI();
                return;
            }
            renderFileTable(filtered, currentParentPath);
            updateSelectionUI();
        }

        function onFilterChange() {
            filterType = document.getElementById('typeFilter').value;
            filterDay = document.getElementById('dayFilter').value;
            applyFilters();
        }

        function clearFilters() {
            filterType = '';
            filterDay = '';
            applyFilters();
        }

        // ── Bulk selection: Download / Delete / Hide on checked items ──────
        let lastRenderedItems = [];

        function toggleSelectMode() {
            selectMode = !selectMode;
            selectedPaths.clear();
            document.getElementById('selectModeBtn').textContent = selectMode ? '✕ Cancel' : '☑ Select';
            applyFilters();
        }

        function onRowCheck(event, path) {
            event.stopPropagation();
            if (event.target.checked) selectedPaths.add(path);
            else selectedPaths.delete(path);
            const tr = event.target.closest('tr');
            if (tr) tr.classList.toggle('row-selected', event.target.checked);
            updateSelectionUI();
        }

        function onSelectAll(event) {
            event.stopPropagation();
            if (event.target.checked) lastRenderedItems.forEach(i => selectedPaths.add(i.path));
            else selectedPaths.clear();
            applyFilters();
        }

        function updateSelectionUI() {
            const n = selectedPaths.size;
            document.getElementById('bulkBar').style.display = (selectMode && n > 0) ? '' : 'none';
            document.getElementById('bulkCount').textContent = `${n} selected`;
            const all = document.getElementById('selectAllCheckbox');
            if (all) all.checked = lastRenderedItems.length > 0
                && lastRenderedItems.every(i => selectedPaths.has(i.path));
        }

        function bulkDownload() {
            const items = lastRenderedItems.filter(i => selectedPaths.has(i.path));
            const files = items.filter(i => i.type === 'file');
            const skipped = items.length - files.length;
            if (!files.length) {
                showNotification('No files selected (folders cannot be downloaded)', 'error');
                return;
            }
            // Spaced out so the browser accepts them as one multi-download burst
            files.forEach((f, idx) => setTimeout(() => downloadFile(f.path, f.name), idx * 300));
            showNotification(`Downloading ${files.length} file(s)` + (skipped ? ` — skipped ${skipped} folder(s)` : ''), 'success');
        }

        async function _bulkPost(endpoint, paths) {
            let ok = 0, fail = 0;
            for (const p of paths) {
                try {
                    const r = await fetch(endpoint, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ path: p })
                    });
                    const d = await r.json();
                    if (d.success) ok++; else fail++;
                } catch (e) {
                    fail++;
                }
            }
            return { ok, fail };
        }

        async function bulkDelete() {
            const paths = [...selectedPaths];
            if (!paths.length) return;
            if (!confirm(`Delete ${paths.length} item(s)? This cannot be undone.`)) return;
            const { ok, fail } = await _bulkPost('/api/file-manager/delete', paths);
            showNotification(`Deleted ${ok} item(s)` + (fail ? `, ${fail} failed` : ''), fail ? 'error' : 'success');
            selectedPaths.clear();
            loadFiles(currentPath);
        }

        async function bulkHide() {
            const paths = [...selectedPaths];
            if (!paths.length) return;
            const { ok, fail } = await _bulkPost('/api/file-manager/hide', paths);
            showNotification(`Hid ${ok} item(s)` + (fail ? `, ${fail} failed` : ''), fail ? 'error' : 'success');
            selectedPaths.clear();
            loadFiles(currentPath);
        }

        function renderFileTable(items, parentPath, isRemote = false) {
            const container = document.getElementById('fileTableContainer');
            lastRenderedItems = isRemote ? [] : items;
            const showSelect = selectMode && !isRemote;

            if (!items || items.length === 0) {
                container.innerHTML = `
                    <div class="empty-state">
                        <div style="font-size: 4em; margin-bottom: 20px;">📁</div>
                        <h3>This folder is empty</h3>
                    </div>
                `;
                return;
            }

            let html = `
                <table class="file-table">
                    <thead>
                        <tr>
                            ${showSelect ? '<th scope="col" class="select-cell"><input type="checkbox" id="selectAllCheckbox" onclick="onSelectAll(event)"></th>' : ''}
                            <th scope="col">Name</th>
                            <th scope="col">Type</th>
                            <th scope="col">Size</th>
                            <th scope="col">Modified</th>
                            <th scope="col">Actions</th>
                        </tr>
                    </thead>
                    <tbody>
            `;

            items.forEach(item => {
                const icon = item.type === 'directory'
                    ? '<span class="file-icon folder-icon">📁</span>'
                    : '<span class="file-icon file-icon-default">📄</span>';

                const clickHandler = item.type === 'directory'
                    ? `loadFiles('${item.path.replace(/\\/g, '\\\\')}')`
                    : '';

                // Hide/Unhide button based on current state (only for local view)
                const hideButton = !isRemote && item.is_hidden
                    ? `<button class="action-btn" style="background: var(--success-solid); color: white;" onclick="unhideItem('${item.path.replace(/\\/g, '\\\\')}')">Unhide</button>`
                    : !isRemote ? `<button class="action-btn" style="background: var(--text-secondary); color: white;" onclick="hideItem('${item.path.replace(/\\/g, '\\\\')}')">Hide</button>` : '';

                // Download and Preview buttons (only for files, not folders)
                const downloadButton = item.type === 'file'
                    ? `<button class="action-btn action-download" onclick="downloadFile('${item.path.replace(/\\/g, '\\\\')}', '${item.name.replace(/'/g, "\\'")}')">Download</button>`
                    : '';

                const previewButton = item.type === 'file'
                    ? `<button class="action-btn action-preview" onclick="previewFile('${item.path.replace(/\\/g, '\\\\')}', '${item.name.replace(/'/g, "\\'")}')">Preview</button>`
                    : '';

                // Editing a session's captions. Databases only, and not on a remote
                // listing — the write route resolves a local managed path.
                const editButton = (!isRemote && item.type === 'file'
                                    && /\.(db|sqlite|sqlite3)$/i.test(item.name))
                    ? `<button class="action-btn" style="background: var(--accent, #2563eb); color: white;" onclick="openSessionEditor('${item.path.replace(/\\/g, '\\\\')}', '${item.name.replace(/'/g, "\\'")}')">Edit</button>`
                    : '';

                // Trimming sits with the other per-file actions rather than
                // behind a scan, so a recording can be trimmed straight from the
                // listing. Dev mode only: it writes files, and it is not
                // something an operator browsing the archive needs on screen.
                const trimButton = (devModeOn() && !isRemote && item.type === 'file'
                                    && /\.wav$/i.test(item.name))
                    ? `<button class="action-btn" style="background: var(--warning); color: var(--text-primary);" onclick="devOpenWavEditorFor('${item.path.replace(/\\/g, '\\\\')}')">✂ Trim</button>`
                    : '';

                const isChecked = selectedPaths.has(item.path);
                const selectCell = showSelect
                    ? `<td class="select-cell"><input type="checkbox" ${isChecked ? 'checked' : ''} onclick="onRowCheck(event, '${item.path.replace(/\\/g, '\\\\')}')"></td>`
                    : '';

                html += `
                    <tr${isChecked ? ' class="row-selected"' : ''}>
                        ${selectCell}
                        <td>
                            <span class="file-name" onclick="${clickHandler}">
                                ${icon}${item.name}
                            </span>
                        </td>
                        <td>${item.type === 'directory' ? 'Folder' : 'File'}</td>
                        <td>${item.size_formatted}</td>
                        <td>${item.modified}</td>
                        <td>
                            <div class="file-actions">
                                ${previewButton}
                                ${editButton}
                                ${trimButton}
                                ${downloadButton}
                                ${hideButton}
                                ${!isRemote ? `<button class="action-btn action-rename" onclick="showRenameModal('${item.path.replace(/\\/g, '\\\\')}', '${item.name.replace(/'/g, "\\'")}')">Rename</button>` : ''}
                                ${!isRemote ? `<button class="action-btn action-delete" onclick="deleteFile('${item.path.replace(/\\/g, '\\\\')}', '${item.name.replace(/'/g, "\\'")}')">Delete</button>` : ''}
                            </div>
                        </td>
                    </tr>
                `;
            });

            html += `
                    </tbody>
                </table>
            `;

            container.innerHTML = html;
        }

        function navigateUp() {
            // Don't allow navigation above root
            if (currentPath === rootPath || !rootPath) {
                return;
            }

            const separator = currentPath.includes('\\') ? '\\' : '/';

            // Get parent directory
            const parentPath = currentPath.substring(0, currentPath.lastIndexOf(separator));

            // Don't go above root
            if (parentPath.length < rootPath.length) {
                loadFiles(rootPath);
            } else {
                loadFiles(parentPath);
            }
        }

        function navigateToRoot() {
            // Navigate to the working directory (rootPath)
            loadFiles(rootPath || '');
        }

        function refreshFiles() {
            loadFiles(currentPath);
        }

        function toggleHiddenFiles() {
            showHidden = document.getElementById('showHiddenCheckbox').checked;
            loadFiles(currentPath);
        }
