        // Load highlighted words on page load
        document.addEventListener('DOMContentLoaded', () => {
            loadHighlightedWords();
            loadHallucinationFilter();
            loadProfanityFilter();

            // Sync color picker with hex text input
            document.getElementById('new_word_color').addEventListener('input', function() {
                document.getElementById('new_word_color_text').value = this.value.toUpperCase();
            });

            document.getElementById('new_word_color_text').addEventListener('input', function() {
                const hexValue = this.value.trim();
                // Validate hex color format
                if (/^#[0-9A-F]{6}$/i.test(hexValue)) {
                    document.getElementById('new_word_color').value = hexValue;
                }
            });
        });

        // Expand a single pattern with character classes into multiple words
        function expandCharacterClasses(pattern) {
            // Handle \s* and \s+ first - replace with space
            let cleaned = pattern
                .replace(/\\s\*/g, ' ')
                .replace(/\\s\+/g, ' ')
                .replace(/\\s/g, ' ');

            // Find character class with optional quantifier: [abc]? or [abc]
            // Match the FIRST character class found
            const charClassMatch = cleaned.match(/^(.*?)\[([^\]]+)\](\?)?(.*)$/);

            if (!charClassMatch) {
                // No character class found - check for parentheses groups with alternation
                const groupMatch = cleaned.match(/^(.*?)\(([^)]+)\)(\?|\+|\*)?(.*)$/);

                if (groupMatch) {
                    const [, gPrefix, inner, gQuantifier, gSuffix] = groupMatch;
                    const alternatives = inner.split('|');
                    const results = [];

                    for (const alt of alternatives) {
                        const expanded = gPrefix + alt + gSuffix;
                        results.push(...expandCharacterClasses(expanded));
                    }

                    // If optional group, also include version without it
                    if (gQuantifier === '?') {
                        const withoutGroup = gPrefix + gSuffix;
                        results.push(...expandCharacterClasses(withoutGroup));
                    }

                    return results;
                }

                // No more groups - clean up remaining regex syntax
                return [cleaned
                    .replace(/\?/g, '')   // Remove optional markers
                    .replace(/\+/g, '')   // Remove one-or-more markers
                    .replace(/\*/g, '')   // Remove zero-or-more markers
                    .replace(/\\\\/g, '\\') // Unescape backslashes
                    .replace(/\s+/g, ' ')
                    .trim()
                ].filter(s => s.length > 0);
            }

            const [, prefix, chars, optional, suffix] = charClassMatch;
            const results = [];

            // Expand each character in the class
            for (const char of chars) {
                // Skip special chars like ^ at start of class
                if (char === '^') continue;

                const expanded = prefix + char + suffix;
                // Recursively expand any remaining character classes
                results.push(...expandCharacterClasses(expanded));
            }

            // If optional (?), also include version without the character
            if (optional) {
                const withoutChar = prefix + suffix;
                results.push(...expandCharacterClasses(withoutChar));
            }

            return results;
        }

        // Extract example matches from a regex pattern
        function getRegexExamples(pattern) {
            const alternatives = [];

            // Split by | at the top level (not inside groups or character classes)
            let depth = 0;
            let bracketDepth = 0;
            let current = '';

            for (let i = 0; i < pattern.length; i++) {
                const char = pattern[i];
                const prevChar = i > 0 ? pattern[i-1] : '';

                if (char === '(' && prevChar !== '\\') depth++;
                else if (char === ')' && prevChar !== '\\') depth--;
                else if (char === '[' && prevChar !== '\\') bracketDepth++;
                else if (char === ']' && prevChar !== '\\') bracketDepth--;
                else if (char === '|' && depth === 0 && bracketDepth === 0) {
                    if (current.trim()) alternatives.push(current.trim());
                    current = '';
                    continue;
                }
                current += char;
            }
            if (current.trim()) alternatives.push(current.trim());

            // Expand each alternative
            const allExamples = [];
            for (const alt of alternatives) {
                const expanded = expandCharacterClasses(alt);
                allExamples.push(...expanded);
            }

            // Remove duplicates and empty strings
            return [...new Set(allExamples)].filter(ex => ex.length > 0);
        }

        // Jump to a word item by index
        function jumpToWord(index) {
            const el = document.getElementById('word-item-' + index);
            if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                // Add flash animation
                el.classList.remove('flash');
                void el.offsetWidth; // Trigger reflow to restart animation
                el.classList.add('flash');
            }
        }

        // Toggle matches visibility for regex patterns
        function toggleMatches(btn) {
            const wordItem = btn.closest('.word-item');
            const examples = wordItem.querySelector('.regex-examples');
            if (examples) {
                if (examples.style.display === 'none') {
                    examples.style.display = 'block';
                    btn.textContent = '▼ Hide';
                } else {
                    examples.style.display = 'none';
                    btn.textContent = '▶ Show';
                }
            }
        }

        // Show dropdown for duplicate/overlapping matches
        let currentDuplicateDropdown = null;

        function showDuplicateDropdown(event, idx, matchedWord) {
            event.stopPropagation();
            closeDuplicateDropdown();

            const items = window.duplicatesData[idx];
            if (!items || items.length === 0) return;

            const dropdown = document.createElement('div');
            dropdown.className = 'duplicate-dropdown';
            dropdown.innerHTML = `
                <div style="padding: 4px 12px 8px; color: var(--warning); font-size: 0.75em; border-bottom: 1px solid var(--border); margin-bottom: 4px;">
                    Jump to pattern for "${matchedWord}":
                </div>
                ${items.map(item => `
                    <button type="button" class="duplicate-dropdown-item" onclick="jumpToWordAndClose(${item.originalIndex})">
                        <span class="pattern-color" style="background: ${item.color};"></span>
                        ${item.word.length > 35 ? item.word.substring(0, 35) + '...' : item.word}
                    </button>
                `).join('')}
            `;

            const parentItem = event.target.closest('.duplicate-item');
            if (!parentItem) return;
            parentItem.appendChild(dropdown);
            currentDuplicateDropdown = dropdown;

            // Close on outside click
            setTimeout(() => {
                document.addEventListener('click', closeDuplicateDropdownOnOutsideClick);
            }, 0);
        }

        function jumpToWordAndClose(index) {
            closeDuplicateDropdown();
            jumpToWord(index);
        }

        function closeDuplicateDropdownOnOutsideClick(event) {
            if (currentDuplicateDropdown && !currentDuplicateDropdown.contains(event.target)) {
                closeDuplicateDropdown();
            }
        }

        function closeDuplicateDropdown() {
            if (currentDuplicateDropdown) {
                currentDuplicateDropdown.remove();
                currentDuplicateDropdown = null;
                document.removeEventListener('click', closeDuplicateDropdownOnOutsideClick);
            }
        }
