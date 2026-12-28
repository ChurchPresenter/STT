
  // The proposals panel. Nothing here changes a setting until Apply is clicked, and every
  // row shows what it was measured from — a suggestion with no evidence beside it is just
  // another hardcoded number with extra steps.
  async function loadProposals() {
    const status = document.getElementById('sp-learn-status');
    status.textContent = 'Reading the archive…';
    try {
      const resp = await fetch('/api/service-phase/learn', { method: 'POST' });
      const data = await resp.json();
      if (!data.success) {
        status.textContent = data.error || 'Could not read the archive.';
        return;
      }
      status.textContent = data.corrections + ' corrections across ' + data.sessions
        + ' sessions · ' + data.actionable + ' worth changing';
      renderProposals(data);
    } catch (e) {
      status.textContent = 'Could not read the archive: ' + e;
    }
  }

  function renderProposals(data) {
    const host = document.getElementById('sp-proposals');
    host.innerHTML = '';
    if (!data.proposals.length) return;
    data.proposals.forEach(p => {
      const row = document.createElement('div');
      row.className = 'sp-block' + (p.actionable ? ' corrected' : '');
      const shown = Array.isArray(p.suggested) ? p.suggested.join(' · ') : p.suggested;
      row.innerHTML =
        '<span class="sp-label" style="min-width: 220px;">' + esc(p.key) + '</span>' +
        '<span class="sp-conf">baseline ' + esc(p.baseline) + ' · now ' + esc(p.current) + '</span>' +
        '<span class="sp-label">' + (p.actionable ? '&rarr; ' + esc(shown) : '—') + '</span>' +
        '<span class="sp-cues" style="color: var(--text-muted);">' + esc(p.evidence) + '</span>' +
        (p.actionable
          ? '<span class="sp-fix"><button type="button" onclick="applyProposal(\'' +
            esc(p.key) + '\')">Apply</button></span>'
          : '<span class="sp-fix"><span class="sp-conf">' + p.samples + '/' +
            data.min_samples + ' samples</span></span>');
      host.appendChild(row);
    });
  }

  async function applyProposal(key) {
    try {
      const resp = await fetch('/api/service-phase/learn/apply', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keys: [key] })
      });
      const data = await resp.json();
      if (data.success) {
        showAlert('Applied ' + key + '. Re-run the detector to see it.', 'success');
        loadProposals();
      } else {
        showAlert('Could not apply: ' + data.error, 'error');
      }
    } catch (e) {
      showAlert('Could not apply: ' + e, 'error');
    }
  }

  function togglePick(index, on) {
    if (on) picked.add(index); else picked.delete(index);
    refreshPickCount();
  }

  function refreshPickCount() {
    document.getElementById('sp-pick-count').textContent =
      picked.size ? picked.size + ' selected' : '';
  }

  // Contiguity is checked here rather than server-side because it is a statement about the
  // detector's block list, which only the page holds — the stored group is just a span.
  async function groupPicked() {
    const chosen = spData.blocks.filter(b => picked.has(b.index))
      .sort((a, b) => a.start_ms - b.start_ms);
    if (chosen.length < 2) {
      showAlert('Tick at least two rows to group them.', 'error');
      return;
    }
    const first = spData.blocks.indexOf(chosen[0]);
    const contiguous = chosen.every((b, i) => spData.blocks[first + i] === b);
    if (!contiguous) {
      showAlert('Only neighbouring rows can be one phase.', 'error');
      return;
    }
    const label = (document.getElementById('sp-group-label').value || '').trim();
    if (!label) {
      showAlert('Give the group a name first.', 'error');
      return;
    }
    const kinds = new Set(chosen.map(b => b.kind));
    try {
      const resp = await fetch('/api/service-phase/group', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody({
          start_ms: chosen[0].start_ms,
          end_ms: chosen[chosen.length - 1].end_ms,
          kind: kinds.size === 1 ? chosen[0].kind : '',
          label: label,
          note: (document.getElementById('sp-group-note').value || '').trim()
        })
      });
      const data = await resp.json();
      if (data.success) {
        spData.corrections = data.corrections || [];
        picked.clear();
        refreshPickCount();
        document.getElementById('sp-group-label').value = '';
        document.getElementById('sp-group-note').value = '';
        renderBlocks();
        renderNow();
        showAlert('Grouped ' + chosen.length + ' blocks.', 'success');
      } else {
        showAlert('Could not group: ' + data.error, 'error');
      }
    } catch (e) {
      showAlert('Could not group: ' + e, 'error');
    }
  }

  async function loadPhases(recompute) {
    const status = document.getElementById('sp-status');
    try {
      const resp = await pollFetch('/api/service-phase' + spQuery(recompute ? { recompute: 1 } : {}));
      const data = await resp.json();
      if (!data.success) {
        status.textContent = data.error || 'Could not load.';
        return;
      }
      spData = data;
      status.textContent = data.session_id + ' · ' + data.bins.length + ' min'
        + (data.recomputed ? ' · re-run, not saved' : '');
      renderDetectState(!!data.enabled);
      if (data.recomputed) { markUnsaved(); } else { markSaved(); }
      render();
      // The sermon is what an operator came to check, so it is what the panel opens on —
      // and it opens on the range they corrected it to, not the one the detector guessed.
      // Reading blocks alone meant a refresh after moving an edge quietly went back to the
      // old boundaries while the timeline beside it showed the new ones.
      if (!spSel) {
        const pick = sermonToOpen();
        // The live service opens at the live edge and keeps following it; a finished one
        // has no edge to follow, so it opens on the sermon, which is what it is reviewed for.
        if (pick) selectPhase(pick.start_ms, pick.end_ms, pick.label, pick.kind, !!spSession,
                              { open: !!pick.open, markId: pick.marked ? pick.id : null });
        else loadCaptions(false);   // no phases yet: the words are still worth showing
      } else {
        // The whole-service read on the slow tick. The fast poll only ever appends, so a
        // line denied or corrected since is otherwise still sitting on screen.
        loadCaptions(false);
      }
    } catch (e) {
      // A paused poll is not an error to report — the last loaded view stays.
      if (e && e.pollingPaused) return;
      status.textContent = 'Could not load: ' + e;
    }
  }

  // A recompute shows the operator a timeline the database does not hold. Until now the
  // only way to keep it was to know that a differently-named button existed; the pill makes
  // the unsaved state visible and gives it one obvious action.
  let spUnsaved = false;

  function markUnsaved() {
    if (spUnsaved) return;
    spUnsaved = true;
    document.getElementById('unsaved-bar').classList.add('is-visible');
  }

  function markSaved() {
    spUnsaved = false;
    document.getElementById('unsaved-bar').classList.remove('is-visible');
  }
  unsavedGuard.add({ dirty: () => spUnsaved, save: () => saveRecomputed() });

  // Both states say something. The old message only appeared while detection was off, so
  // "on" was silent and the row reflowed whenever it changed.
  function renderDetectState(enabled) {
    document.getElementById('sp-detect-enabled').checked = enabled;
    document.getElementById('sp-state').textContent = enabled ? 'Detecting phases' : 'Detection off';
  }

  async function saveDetectEnabled() {
    const box = document.getElementById('sp-detect-enabled');
    try {
      const resp = await pollFetch('/api/service-phase/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: box.checked }),
      });
      const data = await resp.json();
      if (!data.success) {
        box.checked = !box.checked;  // the setting did not change; the box must not claim it did
        showAlert('Could not save: ' + data.error, 'error');
        return;
      }
      renderDetectState(data.enabled);
      showAlert(data.enabled
        ? 'Detection on. It resumes on the next tick.'
        : 'Detection off. The saved timeline stays as it is.', 'success');
    } catch (e) {
      box.checked = !box.checked;
      showAlert('Could not save: ' + e, 'error');
    }
  }
