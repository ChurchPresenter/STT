
        async function loadHighlightedWords() {
            try {
                const response = await fetch('/api/word-highlighting/words');
                const data = await response.json();

                if (data.success) {
                    document.getElementById('word_highlighting_enabled').checked = data.enabled;
                    window.disabledColors = data.disabled_colors || [];
                    renderHighlightedWords(data.words);
                } else {
                    showAlert('Error loading highlighted words: ' + data.error, 'error');
                }
            } catch (error) {
                console.error('Error loading highlighted words:', error);
                showAlert('Error loading highlighted words: ' + error.message, 'error');
            }
        }

        function renderHighlightedWords(words) {
            const container = document.getElementById('highlighted_words_list');

            if (words.length === 0) {
                container.innerHTML = '<div class="empty-state">No highlighted words yet. Add one above!</div>';
                return;
            }

            // Find duplicate/overlapping words using expanded matches
            const matchToEntries = {};  // Maps each expanded match to list of entries that produce it

            words.forEach((word, index) => {
                let matches = [];
                if (word.is_regex) {
                    // Use getRegexExamples to expand regex patterns
                    matches = getRegexExamples(word.word);
                } else {
                    // Plain word - just use itself
                    matches = [word.word];
                }

                // For each match this pattern produces, track which entry it came from
                matches.forEach(match => {
                    const key = match.toLowerCase();
                    if (!matchToEntries[key]) {
                        matchToEntries[key] = [];
                    }
                    // Only add if this entry isn't already in the list for this match
                    if (!matchToEntries[key].some(e => e.originalIndex === index)) {
                        matchToEntries[key].push({ ...word, originalIndex: index, matchedWord: match });
                    }
                });
            });

            // Filter to only matches that appear in multiple entries (overlapping patterns)
            const duplicates = Object.entries(matchToEntries)
                .filter(([, items]) => items.length > 1)
                .sort((a, b) => a[0].localeCompare(b[0]));  // Sort alphabetically

            // Group words by color
            const colorGroups = {};
            words.forEach((word, index) => {
                const color = word.color;
                if (!colorGroups[color]) {
                    colorGroups[color] = [];
                }
                colorGroups[color].push({ ...word, originalIndex: index });
            });

            // Render duplicates section if any
            let html = '';
            if (duplicates.length > 0) {
                // Store duplicates data for dropdown functionality
                window.duplicatesData = {};

                html += `
                    <div class="duplicates-section">
                        <h5>⚠️ Overlapping Matches (${duplicates.length})</h5>
                        <div class="duplicate-list">
                `;
                duplicates.forEach(([matchedWord, items], idx) => {
                    // Store data for this duplicate
                    window.duplicatesData[idx] = items;

                    // Show the actual matched word and how many patterns match it
                    const displayWord = matchedWord.length > 20 ? matchedWord.substring(0, 20) + '...' : matchedWord;
                    html += `
                        <button type="button" class="duplicate-item" onclick="showDuplicateDropdown(event, ${idx}, '${matchedWord.replace(/'/g, "\\'")}')">
                            ${displayWord}<span class="count">(${items.length} patterns)</span>
                        </button>
                    `;
                });
                html += `
                        </div>
                    </div>
                `;
            }

            // Render color groups
            const disabledColors = window.disabledColors || [];
            for (const color in colorGroups) {
                const groupWords = colorGroups[color];
                const wordIndices = groupWords.map(w => w.originalIndex).join(',');
                const isDisabled = disabledColors.includes(color.toLowerCase());

                html += `
                    <div class="color-group${isDisabled ? ' disabled' : ''}">
                        <div class="color-group-header">
                            <button type="button" class="word-color-box" style="background: ${color}; border: none; cursor: pointer; padding: 0;" onclick="showBulkColorPicker(event, '${color}', [${wordIndices}])" aria-label="Change color ${color} for all ${groupWords.length} word(s)" title="Click to change color for all ${groupWords.length} word(s)"></button>
                            <span>${color.toUpperCase()} (${groupWords.length} word${groupWords.length !== 1 ? 's' : ''})</span>
                            <button class="btn-toggle-group${isDisabled ? ' disabled' : ''}" onclick="toggleColorGroup('${color}')" title="${isDisabled ? 'Enable' : 'Disable'} this color group">${isDisabled ? 'Disabled' : 'Enabled'}</button>
                            <button class="btn btn-danger" onclick="bulkDeleteColor([${wordIndices}])" style="font-size: 0.7em;" title="Delete all words in this group">Delete All</button>
                        </div>
                        <div class="color-group-words">
                `;

                groupWords.forEach(word => {
                    // Get regex examples if this is a regex pattern
                    let examplesHtml = '';
                    let matchesToggle = '';
                    if (word.is_regex) {
                        const examples = getRegexExamples(word.word);
                        if (examples.length > 0) {
                            matchesToggle = `<button class="btn-matches-toggle" onclick="toggleMatches(this)">▶ Show</button>`;
                            examplesHtml = `<div class="regex-examples" style="display: none;">Matches: ${examples.map(e => '<span>' + e + '</span>').join('')}</div>`;
                        }
                    }

                    html += `
                        <div class="word-item" id="word-item-${word.originalIndex}" style="${word.is_regex ? 'flex-direction: column; align-items: flex-start;' : ''}">
                            <div style="display: flex; align-items: center; gap: 6px; width: 100%;">
                                <div class="word-info" style="flex: 1;">
                                    <strong>${word.word}</strong>
                                    ${word.case_sensitive ? '<span class="case-sensitive">Aa</span>' : ''}
                                </div>
                                <div class="word-actions">
                                    ${word.is_regex ? '<span class="is-regex" style="background: var(--accent); color: white; padding: 1px 6px; border-radius: 3px; font-size: 0.7em;">regex</span>' : ''}
                                    ${matchesToggle}
                                    <button class="btn btn-primary" onclick="moveWordToColor(${word.originalIndex}, '${word.word.replace(/'/g, "\\'")}', '${word.color}', ${word.case_sensitive}, ${word.is_regex || false})" title="Move to different color">Move</button>
                                    <button class="btn btn-warning" onclick="editHighlightedWord(${word.originalIndex}, '${word.word.replace(/'/g, "\\'")}', '${word.color}', ${word.case_sensitive}, ${word.is_regex || false})">Edit</button>
                                    <button class="btn btn-danger" onclick="deleteHighlightedWord(${word.originalIndex})">Delete</button>
                                </div>
                            </div>
                            ${examplesHtml}
                        </div>
                    `;
                });

                html += `
                        </div>
                    </div>
                `;
            }

            container.innerHTML = html;
        }

        async function toggleWordHighlighting() {
            showLoading(true);

            try {
                const response = await fetch('/api/word-highlighting/toggle', {
                    method: 'POST'
                });
                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Word highlighting ${data.enabled ? 'enabled' : 'disabled'}`, 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }
