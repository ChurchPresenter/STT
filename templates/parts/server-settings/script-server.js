        // Latest config loaded from /api/config; used to show real values in dialogs.
        let currentConfig = {};

        // Load disk space information
        async function loadDiskSpace() {
            try {
                const response = await pollFetch('/api/disk-space');
                const data = await response.json();

                if (data.success) {
                    const diskSpace = data.disk_space;

                    // Update the display
                    document.getElementById('disk_path').textContent = diskSpace.path;
                    document.getElementById('disk_total').textContent = diskSpace.total_formatted;
                    document.getElementById('disk_free').textContent = diskSpace.free_formatted;
                    document.getElementById('disk_used').textContent = diskSpace.used_formatted;
                    document.getElementById('disk_percentage').textContent = diskSpace.percent_used + '%';

                    // Update the progress bar
                    const progressBar = document.getElementById('disk_usage_bar');
                    progressBar.style.transform = 'scaleX(' + (diskSpace.percent_used / 100) + ')';

                    // Change color based on usage
                    if (diskSpace.percent_used >= 90) {
                        progressBar.style.background = 'var(--danger)';
                    } else if (diskSpace.percent_used >= 75) {
                        progressBar.style.background = 'var(--warning)';
                    } else {
                        progressBar.style.background = 'var(--success)';
                    }
                } else {
                    console.error('Error loading disk space:', data.error);
                    document.getElementById('disk_path').textContent = 'Error loading disk space';
                }
            } catch (error) {
                console.error('Error loading disk space:', error);
                document.getElementById('disk_path').textContent = 'Error loading disk space';
            }
        }

        // Load and display API endpoints
        async function loadApiEndpoints() {
            const container = document.getElementById('api-endpoints-list');
            try {
                const response = await fetch('/api/endpoints');
                const data = await response.json();

                if (data.success && data.endpoints) {
                    const baseUrl = window.location.origin;

                    // Group endpoints by category (first path segment after /api/)
                    const grouped = {};
                    data.endpoints.forEach(ep => {
                        if (ep.path.startsWith('/api/')) {
                            const parts = ep.path.split('/');
                            const category = parts[2] || 'general';
                            if (!grouped[category]) grouped[category] = [];
                            grouped[category].push(ep);
                        }
                    });

                    // Sort categories alphabetically
                    const sortedCategories = Object.keys(grouped).sort();

                    let html = '';
                    sortedCategories.forEach(category => {
                        const eps = grouped[category];
                        html += `<div class="endpoint-group">`;
                        html += `<div class="endpoint-category">${category}</div>`;
                        eps.forEach(ep => {
                            const methods = ep.methods.join(', ');
                            const fullUrl = baseUrl + ep.path;
                            const description = ep.description || '';
                            const examples = ep.examples || [];
                            const descriptionHtml = description ? `<div class="endpoint-description">${description}</div>` : '';
                            const examplesHtml = examples.length > 0 ? examples.map(ex => `<div class="endpoint-example">${ex}</div>`).join('') : '';
                            const authBadge = ep.auth_required
                                ? `<span tabindex="0" style="background:rgba(245,158,11,0.15);color:var(--warning);border-radius:var(--radius-sm);padding:1px 6px;font-size:0.75em;white-space:nowrap;" data-tip="Whitelisted IPs can call this freely. Other devices must log in with the password (/api/auth/login) or open a ?key=TOKEN URL first.">🔒 Auth</span>`
                                : `<span tabindex="0" style="background:var(--bg-elevated);color:var(--text-secondary);border-radius:var(--radius-sm);padding:1px 6px;font-size:0.75em;white-space:nowrap;" data-tip="No authentication required — any IP can call this endpoint.">Open</span>`;
                            html += `
                                <div class="endpoint-item">
                                    <span class="endpoint-methods">${methods}</span>
                                    <div class="endpoint-info">
                                        <span class="endpoint-path">${ep.path}</span>
                                        ${descriptionHtml}
                                        ${examplesHtml}
                                    </div>
                                    ${authBadge}
                                    <button class="endpoint-copy-btn" onclick="copyEndpoint('${fullUrl}', this)" title="Copy full URL">📋</button>
                                </div>`;
                        });
                        html += `</div>`;
                    });

                    container.innerHTML = html || '<div style="color: var(--text-secondary);">No API endpoints found.</div>';
                } else {
                    container.innerHTML = '<div style="color: var(--danger);">Failed to load endpoints.</div>';
                }
            } catch (error) {
                console.error('Error loading API endpoints:', error);
                container.innerHTML = '<div style="color: var(--danger);">Failed to load endpoints.</div>';
            }
        }
