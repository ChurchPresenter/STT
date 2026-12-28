
  // Clicking a line and nudging with ± are the same correction aimed two ways, so they go
  // through one path: the whole range, written to the grouping route.
  function setEdge(startAt, endAt) {
    if (!spSel) return;
    // Moving the start of a phase that is still running is a mark, not a span: a span
    // carries both edges, so writing one here closed the phase at the last word said —
    // which is what happened to an operator adjusting where the sermon began while it was
    // still being preached. Ending it stays a span, because that is what it means.
    if (endAt === null && spSel.open) {
      return moveMarkStart(startAt, spSel.label, spSel.kind, spSel.markId);
    }
    // A caption's stamp is where it *begins*, so ending "here" has to include it — a minute,
    // the width of a bin, rather than a hairline that would cut the line it names.
    const start = startAt === null ? spSel.start_ms : startAt;
    const end = endAt === null ? spSel.end_ms : endAt + 60000;
    writeRange(start, end, spSel.label, spSel.kind);
  }

  // Moving an edge a minute at a time.
  //
  // Grouping snaps to whole blocks and needs at least two of them, so until now a sermon's
  // start and end could not be moved at all — and those edges are what decides whether the
  // summary reads the introduction or the end of the song before it. The detector is right
  // about the structure and approximate about the edges; this is where that gets fixed.
  //
  // Each click writes the whole corrected range, so the same control works whether it is
  // adjusting the detector's block or an adjustment already made.
  const NUDGE_MS = 60000;

  function nudger(startMs, endMs, label, kind, open, markId) {
    const a = [startMs, endMs, esc(label || ''), kind || 'S'];
    const call = (ds, de) => 'nudgeRange(' + a[0] + ',' + a[1] + ',' + ds + ',' + de
      + ',\'' + a[2].replace(/'/g, "\\'") + '\',\'' + a[3] + '\',' + (open ? 1 : 0)
      + ',' + (markId || 0) + ')';
    return '<span class="sp-nudge" title="Move this phase\'s edges a minute at a time. '
      + 'What you set here is what gets summarised.'
      + (open ? ' It is still running: moving its start keeps it running, and its end stays '
                + 'with the detector until you say otherwise.' : '') + '">'
      + '<span class="sp-nudge-lbl">start' + (open ? ' (keeps running)' : '') + '</span>'
      + '<button type="button" onclick="' + call(-NUDGE_MS, 0) + '">−</button>'
      + '<button type="button" onclick="' + call(NUDGE_MS, 0) + '">+</button>'
      + '<span class="sp-nudge-lbl">end</span>'
      + '<button type="button" onclick="' + call(0, -NUDGE_MS) + '">−</button>'
      + '<button type="button" onclick="' + call(0, NUDGE_MS) + '">+</button>'
      + '</span>';
  }

  function nudgeRange(startMs, endMs, dStart, dEnd, label, kind, open, markId) {
    // Same rule as the transcript's ⇤: the start of a running phase moves its mark, so the
    // phase keeps running. Liveness comes from the row the button is on rather than from
    // whatever happens to be selected.
    if (open && dEnd === 0) return moveMarkStart(startMs + dStart, label, kind, markId);
    return writeRange(startMs + dStart, endMs + dEnd, label, kind);
  }

  // A running phase has one beginning however many times the operator adjusts it, so this
  // moves the mark that holds it rather than adding another — two marks would resolve into
  // two phases of the same name, the first ending where the operator first pressed.
  async function moveMarkStart(at, label, kind, markId) {
    if (!label) {
      showAlert('Name the phase first, then adjust its edges.', 'error');
      return;
    }
    if (at > Date.now()) {
      showAlert('A phase cannot start later than now.', 'error');
      return;
    }
    const data = await postMark({ label: label, kind: kind || 'S', at_ms: at,
                                  move_id: markId || 0 },
      label + ' now starts ' + fmtWall(at) + ' — still running.');
    // The panel follows the edge that just moved, and takes the new row's id with it so the
    // next nudge moves this mark again instead of laying a second one beside it.
    if (data && spSel) { spSel.start_ms = at; spSel.open = true; spSel.markId = data.id || null; }
  }

  async function writeRange(start, end, label, kind) {
    if (end - start < NUDGE_MS) {
      showAlert('A phase has to be at least a minute long.', 'error');
      return;
    }
    if (!label) {
      showAlert('Name the phase first, then adjust its edges.', 'error');
      return;
    }
    try {
      const resp = await fetch('/api/service-phase/group', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody({ start_ms: start, end_ms: end, kind: kind, label: label,
                       note: 'edge adjusted' })
      });
      const data = await resp.json();
      if (!data.success) { showAlert('Could not adjust: ' + data.error, 'error'); return; }
      // Saying what it now is, not that something happened: the whole reason to move an edge
      // is the range it lands on, and without this the click looked like it did nothing.
      showAlert(label + ' now runs ' + fmtWall(start) + ' – ' + fmtWall(end)
        + ' (' + Math.max(1, Math.round((end - start) / 60000)) + ' min).', 'success');
      spData.corrections = data.corrections || [];
      // The panel follows the edge that just moved, so the tint and the timeline never
      // disagree about where the phase is.
      if (spSel) { spSel.start_ms = start; spSel.end_ms = end; }
      renderBlocks();
      renderNow();
      renderStrip();
      renderCaptions(false);
    } catch (e) {
      showAlert('Could not adjust: ' + e, 'error');
    }
  }

  // One row standing in for every block the operator grouped, spanning their whole range.
  function groupRow(g, anchor) {
    const row = document.createElement('div');
    const isSel = spSel && spSel.start_ms === g.start_ms && spSel.end_ms === g.end_ms;
    row.className = 'sp-block corrected sp-group' + (isSel ? ' selected' : '')
      + (g.marked ? ' sp-marked' : '');
    row.addEventListener('click', ev => {
      if (ev.target.closest('button, select, input, a')) return;
      selectPhase(g.start_ms, g.end_ms, g.label, g.kind || 'S', undefined,
                  { open: !!g.open, markId: g.marked ? g.id : null });
    });
    const into = (anchor !== null && g.start_ms >= anchor)
      ? fmtClock(g.start_ms, anchor) + ' – ' + fmtClock(g.end_ms, anchor)
      : '—';
    const covered = spData.blocks.filter(b => b.start_ms >= g.start_ms && b.end_ms <= g.end_ms);
    row.innerHTML =
      '<span class="sp-pick-gap"></span>' +
      '<span class="sp-time">' + fmtWall(g.start_ms) + ' – ' + fmtWall(g.end_ms) + '</span>' +
      '<span class="sp-time sp-since">' + into + '</span>' +
      '<span class="sp-now-kind sp-kind-' + (g.kind || '_') + '">' +
        (g.detected ? 'detected' : (g.marked ? 'marked' : 'grouped')) + '</span>' +
      '<span class="sp-label">' + esc(g.label) + '</span>' +
      // Said rather than implied: a phase still running is one the operator can still end,
      // and one whose end the detector may still move.
      (g.marked && g.open ? '<span class="sp-marked-tag">running</span>' : '') +
      '<span class="sp-conf">' + Math.round((g.end_ms - g.start_ms) / 60000) + ' min · '
        + covered.length + ' blocks'
        + (g.detected ? ' · ' + Math.round((g.confidence || 0) * 100) + '%' : '') + '</span>' +
      '<span class="sp-fix">' +
        (g.detected
          ? '<input type="text" id="sp-span-' + esc(g.id) + '" class="sp-custom" placeholder="rename">'
            + '<button type="button" onclick="acceptSpan(\'' + esc(g.id) + '\')">Correct</button>'
          : '<button type="button" class="sp-undo" onclick="ungroup(' + g.id + ')">Ungroup</button>') +
        nudger(g.start_ms, g.end_ms, g.label, g.kind || 'S', !!g.open,
               g.marked ? g.id : null) +
      '</span>' +
      (g.note ? '<span class="sp-was">' + esc(g.note) + '</span>' : '');
    return row;
  }

  function renderNotes() {
    const el = document.getElementById('sp-notes');
    const notes = spData.notes || [];
    if (!notes.length) { el.style.display = 'none'; return; }
    el.style.display = '';
    el.innerHTML = notes.map(n => '&#9888; ' + n).join('<br>');
  }

  function render() {
    renderNotes();
    renderNow();
    renderStrip();
    renderBlocks();
  }

  async function correctBlock(index, kind) {
    const sel = document.getElementById('sp-sel-' + index);
    if (!sel) return;
    // Typed text wins over the dropdown: the operator only fills it in to say something the
    // vocabulary cannot. Blank falls back to the selected label, which is the common case.
    const typed = (document.getElementById('sp-txt-' + index) || {}).value || '';
    const note = (document.getElementById('sp-note-' + index) || {}).value || '';
    const b = (spData.blocks || []).find(x => x.index === index) || {};
    try {
      const resp = await fetch('/api/service-phase/correct', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // The block's own span goes with the index. Blocks renumber whenever the detector
        // changes shape, so the index alone would let this correction drift onto a
        // neighbouring phase; the span is what keeps it on the stretch that was named.
        body: spBody({ block_index: index, kind: kind,
                       start_ms: b.start_ms, end_ms: b.end_ms,
                       label: typed.trim() || sel.value, note: note.trim() })
      });
      const data = await resp.json();
      if (data.success) {
        spData.corrections = data.corrections || [];
        renderBlocks();
        renderNow();
        showAlert('Correction saved.', 'success');
      } else {
        showAlert('Could not save: ' + data.error, 'error');
      }
    } catch (e) {
      showAlert('Could not save: ' + e, 'error');
    }
  }

  // Withdraws the correction rather than overwriting it, so the block goes back to being
  // the detector's own answer. Re-renders from the server's list: an undo can move the
  // service anchor, so every row's "into service" column may change, not just this one.
  async function undoCorrection(index) {
    await withdraw({ block_index: index }, 'Correction removed.');
  }

  // A group has no block index to name it by, so it is withdrawn by the row id the page
  // already holds. The blocks underneath reappear as the detector found them.
  async function ungroup(id) {
    await withdraw({ id: id }, 'Group removed.');
  }

  async function withdraw(body, ok) {
    try {
      const resp = await fetch('/api/service-phase/uncorrect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody(body)
      });
      const data = await resp.json();
      if (data.success) {
        spData.corrections = data.corrections || [];
        renderBlocks();
        renderNow();
        showAlert(ok, 'success');
      } else {
        showAlert('Could not undo: ' + data.error, 'error');
      }
    } catch (e) {
      showAlert('Could not undo: ' + e, 'error');
    }
  }

  // Confirming a detected span turns it into an operator group over the same minutes: the
  // detector's guess becomes ground truth, which is what the learner reads back. Renaming
  // is the same act, so the text box is optional rather than a second control.
  async function acceptSpan(id) {
    const span = groups().find(g => String(g.id) === String(id));
    if (!span) return;
    const typed = (document.getElementById('sp-span-' + id) || {}).value || '';
    try {
      const resp = await fetch('/api/service-phase/group', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody({
          start_ms: span.start_ms, end_ms: span.end_ms, kind: span.kind || '',
          label: typed.trim() || span.label, note: ''
        })
      });
      const data = await resp.json();
      if (data.success) {
        spData.corrections = data.corrections || [];
        renderBlocks();
        renderNow();
        showAlert('Confirmed.', 'success');
      } else {
        showAlert('Could not confirm: ' + data.error, 'error');
      }
    } catch (e) {
      showAlert('Could not confirm: ' + e, 'error');
    }
  }
