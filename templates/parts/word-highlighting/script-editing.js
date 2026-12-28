
        async function addHighlightedWords() {
            const wordsInput = document.getElementById('new_words').value.trim();
            const color = document.getElementById('new_word_color').value;
            const caseSensitive = document.getElementById('new_word_case_sensitive').checked;
            const isRegex = document.getElementById('new_word_is_regex').checked;

            if (!wordsInput) {
                showAlert('Please enter at least one word', 'error');
                return;
            }

            // If regex mode, treat the entire input as a single pattern (don't split by comma)
            // Otherwise, split by comma for multiple words
            const words = isRegex
                ? [wordsInput]  // Single regex pattern
                : wordsInput.split(',').map(w => w.trim()).filter(w => w.length > 0);

            if (words.length === 0) {
                showAlert('No valid words found', 'error');
                return;
            }

            // Check for duplicates
            try {
                const existingResponse = await fetch('/api/word-highlighting/words');
                const existingData = await existingResponse.json();
                if (existingData.success) {
                    const existingWords = existingData.words.map(w => w.word.toLowerCase());
                    const duplicates = words.filter(w => existingWords.includes(w.toLowerCase()));

                    if (duplicates.length > 0) {
                        const proceed = confirm(`The following word(s) already exist:\n\n${duplicates.join(', ')}\n\nDo you want to add them anyway (this will create duplicates)?`);
                        if (!proceed) {
                            // Remove duplicates from the list
                            const uniqueWords = words.filter(w => !existingWords.includes(w.toLowerCase()));
                            if (uniqueWords.length === 0) {
                                showAlert('All words already exist. No new words added.', 'error');
                                return;
                            }
                            words.length = 0;
                            words.push(...uniqueWords);
                        }
                    }
                }
            } catch (e) {
                console.error('Error checking duplicates:', e);
            }

            showLoading(true);

            let successCount = 0;
            let failCount = 0;
            let errors = [];

            // Add each word sequentially
            for (const word of words) {
                try {
                    const response = await fetch('/api/word-highlighting/words', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ word, color, case_sensitive: caseSensitive, is_regex: isRegex })
                    });
                    const data = await response.json();

                    if (data.success) {
                        successCount++;
                    } else {
                        failCount++;
                        errors.push(`"${word}": ${data.error}`);
                    }
                } catch (error) {
                    failCount++;
                    errors.push(`"${word}": ${error.message}`);
                }
            }

            showLoading(false);

            // Show summary
            if (successCount > 0) {
                showAlert(`✅ Added ${successCount} word(s) successfully${failCount > 0 ? `, ${failCount} failed` : ''}`, 'success');
            } else {
                showAlert(`❌ Failed to add words: ${errors.join(', ')}`, 'error');
            }

            // Reset form
            document.getElementById('new_words').value = '';
            document.getElementById('new_word_color').value = '#ffff00';
            document.getElementById('new_word_case_sensitive').checked = false;

            // Reload word list
            loadHighlightedWords();
        }

        async function deleteHighlightedWord(index) {
            if (!confirm('Are you sure you want to delete this highlighted word?')) {
                return;
            }

            showLoading(true);

            try {
                const response = await fetch(`/api/word-highlighting/words/${index}`, {
                    method: 'DELETE'
                });
                const data = await response.json();

                if (data.success) {
                    showAlert('✅ Word deleted successfully', 'success');
                    loadHighlightedWords();
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        async function editHighlightedWord(index, currentWord, currentColor, currentCaseSensitive, currentIsRegex = false) {
            const newWord = prompt('Edit word/pattern:', currentWord);
            if (newWord === null) return; // User cancelled

            const newColor = prompt('Edit color (hex with #):', currentColor);
            if (newColor === null) return;

            const newCaseSensitive = confirm('Case sensitive?');
            const newIsRegex = confirm('Use as regex pattern?');

            showLoading(true);

            try {
                const response = await fetch(`/api/word-highlighting/words/${index}`, {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        word: newWord,
                        color: newColor,
                        case_sensitive: newCaseSensitive,
                        is_regex: newIsRegex
                    })
                });
                const data = await response.json();

                if (data.success) {
                    showAlert('✅ Word updated successfully', 'success');
                    loadHighlightedWords();
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        function showLoading(show) {
            const loading = document.getElementById('loading');
            const cards = document.querySelectorAll('.settings-card, .info-box');

            if (show) {
                loading.style.display = 'block';
                cards.forEach(card => {
                    card.style.opacity = '0.5';
                    card.style.pointerEvents = 'none';
                });
            } else {
                loading.style.display = 'none';
                cards.forEach(card => {
                    card.style.opacity = '1';
                    card.style.pointerEvents = 'auto';
                });
            }
        }

        function showAlert(message, type) {
            const alert = document.getElementById('alert_message');
            alert.textContent = message;
            alert.className = `alert ${type} show`;
            const announce = document.getElementById('wh-announce');
            if (announce) announce.textContent = message;
            setTimeout(() => {
                alert.classList.remove('show');
            }, 3000);
        }

        // Move word to different color
        async function moveWordToColor(index, word, currentColor, caseSensitive, isRegex) {
            // Create a color picker popup similar to bulk picker
            closeBulkColorPicker();

            // Get existing colors from the word list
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
                                <button type="button" class="quick-color-box" onclick="selectMoveColor('${color}')"
                                     style="width: 28px; height: 28px; background: ${color}; border-radius: 4px; cursor: pointer; border: 2px solid var(--border); transition: transform 0.2s, box-shadow 0.2s; padding: 0;"
                                     onmouseover="this.style.transform='scale(1.15)'; this.style.boxShadow='0 0 8px ${color}';"
                                     onmouseout="this.style.transform='scale(1)'; this.style.boxShadow='none';"
                                     aria-label="${color.toUpperCase()}" title="${color.toUpperCase()}"></button>
                            `).join('')}
                        </div>
                    </div>
                `;
            }

            const picker = document.createElement('div');
            picker.className = 'bulk-color-picker';
            picker.setAttribute('role', 'dialog');
            picker.setAttribute('aria-modal', 'true');
            picker.setAttribute('aria-label', 'Move word to color');
            picker.innerHTML = `
                <div style="color: var(--text-primary); font-size: 0.85em; margin-bottom: 8px;">
                    <strong>Move "${word.substring(0, 30)}${word.length > 30 ? '...' : ''}" to color:</strong>
                </div>
                ${quickColorsHtml}
                <div style="display: flex; align-items: center; gap: 8px;">
                    <input type="color" id="move-color-input" value="${currentColor}">
                    <input type="text" id="move-color-text" value="${currentColor.toUpperCase()}"
                           style="width: 80px; padding: 7px; background: var(--bg-base); border: 2px solid var(--border); color: var(--text-primary); border-radius: var(--radius-sm); font-size: 0.85em; font-family: monospace;">
                </div>
                <div class="picker-buttons">
                    <button class="btn btn-primary" onclick="applyMoveWord(${index}, '${word.replace(/'/g, "\\'")}', ${caseSensitive}, ${isRegex})">Move</button>
                    <button class="btn btn-danger" onclick="closeBulkColorPicker()">Cancel</button>
                </div>
            `;

            // Position in center of screen
            picker.style.position = 'fixed';
            picker.style.left = '50%';
            picker.style.top = '50%';
            picker.style.transform = 'translate(-50%, -50%)';

            document.body.appendChild(picker);
            currentBulkPicker = picker;

            // Sync color picker with text input
            const colorInput = document.getElementById('move-color-input');
            const textInput = document.getElementById('move-color-text');

            colorInput.addEventListener('input', function() {
                textInput.value = this.value.toUpperCase();
            });

            textInput.addEventListener('input', function() {
                const hexValue = this.value.trim();
                if (/^#[0-9A-F]{6}$/i.test(hexValue)) {
                    colorInput.value = hexValue;
                }
            });

            setTimeout(() => {
                document.addEventListener('click', closeBulkColorPickerOnOutsideClick);
            }, 0);
        }

        function selectMoveColor(color) {
            const colorInput = document.getElementById('move-color-input');
            const textInput = document.getElementById('move-color-text');
            if (colorInput) colorInput.value = color;
            if (textInput) textInput.value = color.toUpperCase();
        }

        async function applyMoveWord(index, word, caseSensitive, isRegex) {
            const newColor = document.getElementById('move-color-input').value;

            closeBulkColorPicker();
            showLoading(true);

            try {
                const response = await fetch(`/api/word-highlighting/words/${index}`, {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        word: word,
                        color: newColor,
                        case_sensitive: caseSensitive,
                        is_regex: isRegex
                    })
                });
                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Moved word to ${newColor.toUpperCase()}`, 'success');
                    loadHighlightedWords();
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            } finally {
                showLoading(false);
            }
        }

        // Bulk color change functionality
        let currentBulkPicker = null;
