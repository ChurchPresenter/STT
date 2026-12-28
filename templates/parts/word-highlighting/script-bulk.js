
        async function showBulkColorPicker(event, currentColor, wordIndices) {
            event.stopPropagation();

            // Remove any existing picker
            closeBulkColorPicker();

            // Get existing colors from the word list for quick select
            let existingColors = [];
            try {
                const response = await fetch('/api/word-highlighting/words');
                const data = await response.json();
                if (data.success) {
                    existingColors = [...new Set(data.words.map(w => w.color))].filter(c => c !== currentColor);
                }
            } catch (e) {
                console.error('Error fetching existing colors:', e);
            }

            // Build quick color selection HTML
            let quickColorsHtml = '';
            if (existingColors.length > 0) {
                quickColorsHtml = `
                    <div style="margin-bottom: 10px;">
                        <div style="color: #888; font-size: 0.75em; margin-bottom: 6px;">Quick select:</div>
                        <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                            ${existingColors.map(color => `
                                <button type="button" class="quick-color-box" onclick="selectBulkColor('${color}')"
                                     style="width: 28px; height: 28px; background: ${color}; border-radius: 4px; cursor: pointer; border: 2px solid var(--border); transition: transform 0.2s, box-shadow 0.2s; padding: 0;"
                                     onmouseover="this.style.transform='scale(1.15)'; this.style.boxShadow='0 0 8px ${color}';"
                                     onmouseout="this.style.transform='scale(1)'; this.style.boxShadow='none';"
                                     aria-label="${color.toUpperCase()}" title="${color.toUpperCase()}"></button>
                            `).join('')}
                        </div>
                    </div>
                `;
            }

            // Create picker element
            const picker = document.createElement('div');
            picker.className = 'bulk-color-picker';
            picker.setAttribute('role', 'dialog');
            picker.setAttribute('aria-modal', 'true');
            picker.setAttribute('aria-label', 'Change group color');
            picker.innerHTML = `
                <div style="color: var(--text-primary); font-size: 0.85em; margin-bottom: 8px;">
                    <strong>Change color for ${wordIndices.length} word(s)</strong>
                </div>
                ${quickColorsHtml}
                <div style="display: flex; align-items: center; gap: 8px;">
                    <input type="color" id="bulk-color-input" value="${currentColor}">
                    <input type="text" id="bulk-color-text" value="${currentColor.toUpperCase()}"
                           style="width: 80px; padding: 7px; background: var(--bg-base); border: 2px solid var(--border); color: var(--text-primary); border-radius: var(--radius-sm); font-size: 0.85em; font-family: monospace;">
                </div>
                <div class="picker-buttons">
                    <button class="btn btn-primary" onclick="applyBulkColorChange([${wordIndices.join(',')}])">Apply</button>
                    <button class="btn btn-danger" onclick="closeBulkColorPicker()">Cancel</button>
                </div>
            `;

            // Position picker near the clicked element
            const rect = event.target.getBoundingClientRect();
            picker.style.position = 'fixed';
            picker.style.left = `${rect.left}px`;
            picker.style.top = `${rect.bottom + 5}px`;

            document.body.appendChild(picker);
            currentBulkPicker = picker;

            // Sync color picker with text input
            const colorInput = document.getElementById('bulk-color-input');
            const textInput = document.getElementById('bulk-color-text');

            colorInput.addEventListener('input', function() {
                textInput.value = this.value.toUpperCase();
            });

            textInput.addEventListener('input', function() {
                const hexValue = this.value.trim();
                if (/^#[0-9A-F]{6}$/i.test(hexValue)) {
                    colorInput.value = hexValue;
                }
            });

            // Close picker when clicking outside
            setTimeout(() => {
                document.addEventListener('click', closeBulkColorPickerOnOutsideClick);
            }, 0);
        }

        function selectBulkColor(color) {
            const colorInput = document.getElementById('bulk-color-input');
            const textInput = document.getElementById('bulk-color-text');
            if (colorInput) colorInput.value = color;
            if (textInput) textInput.value = color.toUpperCase();
        }

        function closeBulkColorPickerOnOutsideClick(event) {
            if (currentBulkPicker && !currentBulkPicker.contains(event.target)) {
                closeBulkColorPicker();
            }
        }

        function closeBulkColorPicker() {
            if (currentBulkPicker) {
                currentBulkPicker.remove();
                currentBulkPicker = null;
                document.removeEventListener('click', closeBulkColorPickerOnOutsideClick);
            }
        }

        async function applyBulkColorChange(wordIndices) {
            const newColor = document.getElementById('bulk-color-input').value;

            closeBulkColorPicker();
            showLoading(true);

            let successCount = 0;
            let failCount = 0;

            // We need to get the current words first to preserve their other properties
            try {
                const response = await fetch('/api/word-highlighting/words');
                const data = await response.json();

                if (!data.success) {
                    showAlert('❌ Error loading words: ' + data.error, 'error');
                    showLoading(false);
                    return;
                }

                const words = data.words;

                // Update each word with the new color (in reverse order to maintain indices)
                const sortedIndices = [...wordIndices].sort((a, b) => b - a);

                for (const index of wordIndices) {
                    const word = words[index];
                    if (!word) continue;

                    try {
                        const updateResponse = await fetch(`/api/word-highlighting/words/${index}`, {
                            method: 'PUT',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({
                                word: word.word,
                                color: newColor,
                                case_sensitive: word.case_sensitive,
                                is_regex: word.is_regex || false
                            })
                        });
                        const updateData = await updateResponse.json();

                        if (updateData.success) {
                            successCount++;
                        } else {
                            failCount++;
                        }
                    } catch (error) {
                        failCount++;
                    }
                }

                showLoading(false);

                if (successCount > 0) {
                    showAlert(`✅ Updated color for ${successCount} word(s)${failCount > 0 ? `, ${failCount} failed` : ''}`, 'success');
                } else {
                    showAlert(`❌ Failed to update colors`, 'error');
                }

                // Reload word list
                loadHighlightedWords();

            } catch (error) {
                showLoading(false);
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        async function bulkDeleteColor(indices) {
            if (!confirm(`Delete all ${indices.length} word(s) in this color group?`)) {
                return;
            }

            showLoading(true);

            // Delete in reverse order to maintain index validity
            const sorted = [...indices].sort((a, b) => b - a);
            let deleted = 0;
            let failed = 0;

            for (const index of sorted) {
                try {
                    const response = await fetch(`/api/word-highlighting/words/${index}`, {
                        method: 'DELETE'
                    });
                    const data = await response.json();
                    if (data.success) {
                        deleted++;
                    } else {
                        failed++;
                    }
                } catch (e) {
                    failed++;
                }
            }

            showLoading(false);

            if (deleted > 0) {
                showAlert(`✅ Deleted ${deleted} word(s)${failed > 0 ? `, ${failed} failed` : ''}`, 'success');
            } else {
                showAlert('❌ Failed to delete words', 'error');
            }

            loadHighlightedWords();
        }

        async function toggleColorGroup(color) {
            showLoading(true);
            try {
                const response = await fetch('/api/word-highlighting/toggle-color', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ color: color })
                });
                const data = await response.json();

                if (data.success) {
                    window.disabledColors = data.disabled ?
                        [...(window.disabledColors || []), color.toLowerCase()] :
                        (window.disabledColors || []).filter(c => c !== color.toLowerCase());
                    loadHighlightedWords();
                    showAlert(data.disabled ? `Color group ${color} disabled` : `Color group ${color} enabled`, 'success');
                } else {
                    showAlert('Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('Error toggling color group: ' + error.message, 'error');
            }
            showLoading(false);
        }
