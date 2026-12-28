
  function fmtDuration(minutes) {
    const h = Math.floor((minutes || 0) / 60), m = (minutes || 0) % 60;
    return (h ? h + 'h' : '') + m + 'm';
  }

  // Whether a service is running at all. Without one there is no live view to return to,
  // and 'Back to live' has to say so rather than appearing to do nothing.
  let spHasLive = false;

  // Safe to call repeatedly: the chosen service is preserved across a refresh. Re-rendering
  // the list and letting the selection fall back to the first option would silently move an
  // operator off the service they were part-way through reviewing.
  async function loadSessions() {
    const select = document.getElementById('sp-session');
    const previous = spSession;
    try {
      const resp = await pollFetch('/api/service-phase/sessions');
      const data = await resp.json();
      if (!data.success) return;
      // The live service sorts to the top and stays selectable even before it has rows;
      // an operator mid-service is looking for it, not for last Sunday.
      const rows = (data.sessions || []).slice().sort((a, b) => (b.live ? 1 : 0) - (a.live ? 1 : 0));
      spHasLive = rows.some(r => r.live);
      const options = rows.map(r => {
        const bits = [r.live ? 'Live' : (r.date || r.session_id)];
        if (r.rows) bits.push(fmtDuration(r.minutes), r.rows + ' rows');
        if (r.has_summaries) bits.push('📖');
        return '<option value="' + (r.live ? '' : esc(r.session_id)) + '">'
          + esc(bits.join(' · ')) + '</option>';
      }).join('');
      // An archive the server cannot read is not an empty archive, and the two used to
      // render identically: "No recorded service" appeared over a complete service the
      // process had simply stopped being able to open. Name the failure instead.
      const unreadable = data.unreadable || [];
      const warning = unreadable.length
        ? '<option value="" disabled title="'
          + esc(unreadable.map(u => u.session_id + ' - ' + u.error).join(' | ')) + '">'
          + '\u26a0 ' + unreadable.length + (unreadable.length === 1 ? ' session' : ' sessions')
          + ' could not be read</option>'
        : '';
      select.innerHTML = (options + warning) || '<option value="">No recorded service</option>';

      const kept = Array.prototype.some.call(select.options, o => o.value === previous);
      select.value = kept ? previous : (select.options[0] || {}).value || '';
      spSession = select.value || '';
      showArchivedBadge();
    } catch (e) {
      if (e && e.pollingPaused) return;
    }
  }

  function showArchivedBadge() {
    // spSession is '' only for the running service, so it is the whole test.
    document.getElementById('sp-archived').style.display = spSession ? '' : 'none';
    document.getElementById('sp-back-live').style.display = spSession ? '' : 'none';
  }

  function pickSession() {
    spSession = document.getElementById('sp-session').value || '';
    showArchivedBadge();
    picked.clear();
    // The panel is about the service that was on screen. Left alone, loadPhases would keep
    // the old selection and the new service's timeline would disagree with the words beside it.
    spSel = null;
    spCaps = [];
    spTruncated = false;
    spFollow = true;
    spPending = 0;
    markSaved();  // the pill belongs to the service that was on screen, not the new one
    loadPhases();
  }

  // The way back. It refreshes the list first: a service that started after this page
  // loaded has no entry yet, and 'no live option' is otherwise indistinguishable from
  // 'nothing is running'.
  async function backToLive() {
    await loadSessions();
    if (!spHasLive) {
      showAlert('No service is running right now.', 'info');
      return;
    }
    document.getElementById('sp-session').value = '';
    pickSession();
  }

  // Distinct from 'Re-run detector', which recomputes and stores nothing on purpose. This
  // is the one that brings a service's saved phases up to date with current logic, and it
  // is what the Save pill calls.
  async function saveRecomputed() { return rerunAndSave(); }

  async function rerunAndSave() {
    const status = document.getElementById('sp-status');
    const buttons = ['sp-rerun', 'sp-recompute', 'sp-load'].map(id => document.getElementById(id));
    const before = status.textContent;
    status.textContent = 'Re-running…';
    // Disabled while in flight: the work is milliseconds, so a second press means the first
    // is stuck waiting on a lock, and queueing another write behind it does not help.
    buttons.forEach(b => { if (b) b.disabled = true; });
    try {
      const resp = await fetch('/api/service-phase/rerun', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody({})
      });
      const data = await resp.json();
      if (!data.success) {
        // Put the failure where the operator was already looking. Leaving 'Re-running…' on
        // screen after a refused request is what made a 404 look like a hang.
        status.textContent = 'Could not re-run: ' + data.error;
        showAlert('Could not re-run: ' + data.error, 'error');
        return;
      }
      markSaved();
      showAlert('Saved: ' + data.blocks + ' blocks (' + data.elapsed_ms + ' ms).', 'success');
      await loadPhases();
    } catch (e) {
      status.textContent = 'Could not re-run: ' + e;
      showAlert('Could not re-run: ' + e, 'error');
    } finally {
      buttons.forEach(b => { if (b) b.disabled = false; });
      if (status.textContent === 'Re-running…') status.textContent = before;
    }
  }

  async function generateSummaries() {
    try {
      const resp = await fetch('/api/sermon-summary/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody({})
      });
      const data = await resp.json();
      if (!data.success) { showAlert('Could not queue: ' + data.error, 'error'); return; }
      showAlert(data.queued
        ? 'Queued ' + data.queued + (data.queued === 1 ? ' sermon.' : ' sermons.')
        : (data.reason || 'Nothing to summarise in this service.'),
        data.queued ? 'success' : 'info');
    } catch (e) {
      showAlert('Could not queue: ' + e, 'error');
    }
  }

  // Live updates straight from the detector tick.
  const socket = io();
  socket.on('service_phase_update', function (data) {
    if (spSession) return;  // watching a finished service; the live tick is not about it
    spData.current = data.current;
    spData.blocks = data.blocks || [];
    spData.spans = data.spans || [];
    renderNow();
    renderBlocks();
    // Blocks moved, so which phase a line is in may have moved with them.
    renderCaptions(false);
  });

  document.addEventListener('DOMContentLoaded', async function () {
    // Following the live edge is the default, and scrolling up is what stops it — the same
    // bargain the corrections page makes, in the one box on this page that scrolls.
    const capBody = document.getElementById('sp-tr-body');
    capBody.addEventListener('scroll', function () {
      spFollow = capBody.scrollHeight - capBody.scrollTop - capBody.clientHeight < 40;
      if (spFollow) spPending = 0;   // caught up
      updateJump();
    });
    document.getElementById('sp-jump').addEventListener('click', function () {
      spFollow = true;
      spPending = 0;
      capBody.scrollTop = capBody.scrollHeight;
      updateJump();
    });

    // One delegated pair of handlers for the whole strip: the cells are rebuilt on every
    // tick, and per-cell listeners would have to be rebuilt with them.
    const strip = document.getElementById('sp-strip');
    strip.addEventListener('mouseover', function (ev) {
      const cell = ev.target.closest('.sp-cell');
      if (!cell || !cell.dataset.tip) return;
      const tip = spTip();
      tip.innerHTML = cell.dataset.tip;
      tip.classList.add('is-visible');
      // Above the cell it describes, and shifted back inside the strip when the cell is near
      // an edge — a tooltip half off the panel is worse than none.
      const box = strip.getBoundingClientRect(), at = cell.getBoundingClientRect();
      const left = Math.max(6, Math.min(at.left - box.left + at.width / 2 - tip.offsetWidth / 2,
                                        box.width - tip.offsetWidth - 6));
      const above = at.top - box.top - tip.offsetHeight - 8;
      tip.style.left = left + 'px';
      tip.style.top = (above < 0 ? at.bottom - box.top + 8 : above) + 'px';
    });
    strip.addEventListener('mouseleave', function () {
      spTip().classList.remove('is-visible');
    });

    await loadSessions();
    loadPhases();
    // Fast enough that a line appears while it is still being said. Only the running
    // service has a tail to poll, and pollCaptions is what decides that.
    setInterval(pollCaptions, 5000);
    // Only the live service changes under us; polling a finished one would keep
    // overwriting whatever the operator is part-way through reading.
    setInterval(function () {
      // Only the live service changes under us; polling a finished one would keep
      // overwriting whatever the operator is part-way through reading. The session list
      // is refreshed either way, so a service that starts now becomes reachable without
      // a reload.
      loadSessions();
      if (!spSession) loadPhases();
    }, 60000);
  });
