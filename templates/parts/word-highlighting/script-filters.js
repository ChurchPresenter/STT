
        // Hallucination Filter Functions
        async function loadHallucinationFilter() {
            try {
                const response = await fetch('/api/config');
                const data = await response.json();

                if (data.success) {
                    const config = data.config;
                    document.getElementById('hallucination_filter_enabled').checked = config.hallucination_filter?.enabled !== false;
                    document.getElementById('cjk_filter_enabled').checked = config.hallucination_filter?.cjk_filter_enabled !== false;
                    const defaultHallucinations = ['Субтитры сделал DimaTorzok', 'Thank you for watching', 'Please subscribe'];
                    const hallucinationPhrases = config.hallucination_filter?.phrases || defaultHallucinations;
                    document.getElementById('hallucination_phrases').value = Array.isArray(hallucinationPhrases) ? hallucinationPhrases.join('\n') : hallucinationPhrases;
                }
            } catch (error) {
                console.error('Error loading hallucination filter:', error);
            }
        }

        async function toggleHallucinationFilter() {
            try {
                const response = await fetch('/api/hallucination-filter/toggle', {
                    method: 'POST'
                });
                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ Hallucination filter ${data.enabled ? 'enabled' : 'disabled'}`, 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        async function toggleCjkFilter() {
            try {
                const response = await fetch('/api/hallucination-filter/cjk-toggle', {
                    method: 'POST'
                });
                const data = await response.json();

                if (data.success) {
                    showAlert(`✅ CJK character filter ${data.cjk_filter_enabled ? 'enabled' : 'disabled'}`, 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        async function saveProfanityWords() {
            const words = document.getElementById('profanity_words').value.split('\n')
                .map(w => w.trim()).filter(w => w.length > 0);
            try {
                const response = await fetch('/api/profanity-filter/words', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ words })
                });
                const data = await response.json();
                if (data.success) {
                    showAlert('✅ Profanity word list saved', 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        async function toggleProfanityFilter() {
            try {
                const response = await fetch('/api/profanity-filter/toggle', { method: 'POST' });
                const data = await response.json();
                if (data.success) {
                    showAlert(`✅ Profanity filter ${data.enabled ? 'enabled' : 'disabled'}`, 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }

        async function loadProfanityFilter() {
            try {
                const response = await fetch('/api/config');
                const data = await response.json();
                if (data.success) {
                    const cfg = data.config.profanity_filter || {};
                    document.getElementById('profanity_filter_enabled').checked = cfg.enabled === true;
                    const words = cfg.words || [];
                    document.getElementById('profanity_words').value = words.join('\n');
                }
            } catch (error) {
                console.error('Error loading profanity filter:', error);
            }
        }

        async function saveHallucinationPhrases() {
            const phrases = document.getElementById('hallucination_phrases').value.split('\n')
                .map(line => line.trim())
                .filter(line => line.length > 0);

            try {
                const response = await fetch('/api/hallucination-filter/phrases', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ phrases })
                });
                const data = await response.json();

                if (data.success) {
                    showAlert('✅ Hallucination phrases saved', 'success');
                } else {
                    showAlert('❌ Error: ' + data.error, 'error');
                }
            } catch (error) {
                showAlert('❌ Error: ' + error.message, 'error');
            }
        }
