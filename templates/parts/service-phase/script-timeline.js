  // The same in-flow banner every other page uses, against the same .alert classes. The
  // base fallback floats one instead, and those background tokens are semi-transparent —
  // fine sitting on the page, wrong laid over content.
  function showAlert(message, type) {
    const el = document.getElementById('alert_message');
    el.textContent = message;
    el.className = 'alert ' + (type || 'info') + ' show';
    clearTimeout(showAlert._timer);
    showAlert._timer = setTimeout(() => el.classList.remove('show'), 5000);
  }

  // The detector's own vocabulary. Kept in sync with stt/service_phase.py by hand: the
  // page only ever offers labels the detector can also produce, so a correction stays
  // comparable with what it is correcting.
  const SP_LABELS = ['Opening', 'Songs', 'Sermon 1', 'Sermon 2', 'Sermon 3',
                     'Communion', 'Prayer', 'Poem', 'Closing', 'Speaking', 'Music', 'Other'];
  const SP_KINDS = { 'M': 'Songs', 'S': 'Speaking', '_': 'Quiet' };

  let spData = { blocks: [], bins: [], corrections: [] };

  // Which service every request on this page is about. '' means the running one, which is
  // what the routes default to. Held here rather than read from the <select> at each call
  // site so a write can never disagree with what the badge is showing.
  let spSession = '';

  // Every POST body goes through here. The alternative — remembering to add `session` at
  // six call sites — is how a correction ends up written to the wrong service.
  function spBody(obj) {
    return JSON.stringify(Object.assign({ session: spSession }, obj));
  }

  function spQuery(extra) {
    const p = new URLSearchParams();
    if (spSession) p.set('session', spSession);
    Object.keys(extra || {}).forEach(k => p.set(k, extra[k]));
    const q = p.toString();
    return q ? '?' + q : '';
  }

  // Which rows are ticked for grouping. Held outside the DOM because the socket tick
  // re-renders the list every 20 seconds and would otherwise clear the operator's selection
  // mid-decision.
  const picked = new Set();

  // Operator text goes through innerHTML, so it is escaped on the way out. The labels are
  // free-form now: a stray < in a note should not be able to rewrite the page.
  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, c => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function fmtClock(ms, base) {
    const s = Math.max(0, Math.round((ms - base) / 1000));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return (h ? h + 'h' : '') + String(m).padStart(h ? 2 : 1, '0') + 'm';
  }

  function fmtWall(ms) {
    // hour12 pinned rather than left to the locale, to match server-settings.html and to
    // keep the column a predictable width.
    return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: true });
  }

  // Mirrors service_phase.match_corrections: a correction carrying its own span belongs to
  // the block it overlaps most, and only one without a span falls back to the index. The
  // timeline has to name the same stretch the summariser will read.
  function correctionFor(idx) {
    const block = (spData.blocks || []).find(x => x.index === idx);
    if (!block) return null;
    let best = null, bestOverlap = 0;
    (spData.corrections || []).forEach(c => {
      if (c.block_index === null || c.block_index === undefined) return;
      if (!c.start_ms || !c.end_ms) return;
      const overlap = Math.min(c.end_ms, block.end_ms) - Math.max(c.start_ms, block.start_ms);
      if (overlap > bestOverlap) { best = c; bestOverlap = overlap; }
    });
    if (best) return best;
    // Legacy rows, written before the span was recorded, have only the index.
    return (spData.corrections || []).find(
      c => c.block_index === idx && !c.start_ms && !c.end_ms) || null;
  }

  // A correction outranks the detector, so the anchor moves when an operator names a
  // different block Opening. That is the only override: the detector's own Opening is a
  // guess from duration and ordering, not from anything said.
  function effectiveLabel(b) {
    const fix = correctionFor(b.index);
    return (fix && fix.label) ? fix.label : b.label;
  }

  // Corrections with no block_index are groups: one phase covering several detected blocks,
  // identified by their span rather than by any one block.
  // Two kinds of span render the same way: one the operator drew, and one the detector
  // found. A communion is several blocks — a reading, then quiet distribution with music
  // over it — so the rules can return the same shape a group has. The operator's wins where
  // they overlap, because it is the one that was made on purpose.
  function groups() {
    // Newest wins where the operator's spans overlap, matching sermon_ranges() on the
    // server. A grouping correction is always an insert, so adjusting an edge leaves every
    // earlier position on record; drawing them all would stack a row per click.
    const mine = [];
    spData.corrections
      .filter(c => c.block_index === null && c.start_ms && c.end_ms)
      .slice()
      .sort((a, b) => (b.id || 0) - (a.id || 0))
      .forEach(c => {
        if (mine.some(k => c.start_ms < k.end_ms && c.end_ms > k.start_ms)) return;
        mine.push(Object.assign({ detected: false }, c));
      });
    // What the operator marked live, resolved on the server so the page and the summariser
    // cannot disagree about where a marked phase ended. Ranked under a span they drew while
    // reviewing — that is the more considered statement — and over anything detected.
    const marked = (spData.mark_spans || [])
      .filter(s => !mine.some(g => s.start_ms < g.end_ms && g.start_ms < s.end_ms))
      .map(s => Object.assign({ detected: false, note: '' }, s, { marked: true }));
    const claimed = mine.concat(marked);
    const found = (spData.spans || [])
      .filter(s => !claimed.some(g => s.start_ms < g.end_ms && g.start_ms < s.end_ms))
      .map((s, i) => Object.assign({ id: 'span-' + i, detected: true, note: '' }, s));
    return claimed.concat(found).sort((a, b) => a.start_ms - b.start_ms);
  }

  function groupCovering(b) {
    return groups().find(g => b.start_ms >= g.start_ms && b.end_ms <= g.end_ms) || null;
  }

  function serviceStartMs() {
    const named = groups().find(g => g.label === 'Opening');
    if (named) return named.start_ms;
    const opening = spData.blocks.find(b => effectiveLabel(b) === 'Opening');
    return opening ? opening.start_ms : null;
  }

  // Mirrors number_songs_from_opening() in stt/service_phase.py, because a correction that
  // moves the opening has to move the song numbers with it and the detector will not re-run
  // until the next tick — and would not read the correction if it did. Returns a map of
  // block index to label, so a row can be renamed without touching the stored data.
  function songNumbering(anchor) {
    const out = {};
    if (anchor === null) return out;
    const songsMin = spData.songs_min_minutes || 3;
    let n = 0;
    spData.blocks.forEach(b => {
      if (b.kind !== 'M' || !b.label) return;
      // A corrected block shows what the operator typed and takes no number with it.
      // Without this, marking a music block Opening leaves the count starting at Songs 2.
      // A grouped block is absorbed into the group's own name, so it takes none either.
      if (correctionFor(b.index) || groupCovering(b)) return;
      if (b.start_ms < anchor) out[b.index] = 'Music';
      else if (b.minutes >= songsMin) out[b.index] = 'Songs ' + (++n);
    });
    return out;
  }

  function renderNow() {
    const cur = spData.current;
    const label = document.getElementById('sp-now-label');
    const kind = document.getElementById('sp-now-kind');
    const meta = document.getElementById('sp-now-meta');
    if (!cur) {
      label.textContent = '—';
      kind.textContent = '—';
      kind.className = 'sp-now-kind sp-kind-_';
      meta.textContent = 'No phases detected for this session yet.';
      return;
    }
    const anchor = serviceStartMs();
    const renumbered = songNumbering(anchor)[cur.index];
    label.textContent = (correctionFor(cur.index) || {}).label
      || renumbered || cur.label || SP_KINDS[cur.kind] || '—';
    kind.textContent = SP_KINDS[cur.kind] || cur.kind;
    kind.className = 'sp-now-kind sp-kind-' + cur.kind;
    const conf = Math.round((cur.confidence || 0) * 100);
    const into = (anchor !== null && cur.start_ms >= anchor)
      ? ' · ' + fmtClock(cur.start_ms, anchor) + ' into the service' : '';
    meta.textContent = cur.minutes + ' min' + (cur.ongoing ? ' and running' : '')
      + ' · confidence ' + conf + '%' + into
      + (spData.first_sunday ? ' · first Sunday' : '');
  }

  // Kept out of the markup because renderStrip clears the strip on every tick; this puts it
  // back rather than leaving a dangling id behind.
  function spTip() {
    const strip = document.getElementById('sp-strip');
    let tip = document.getElementById('sp-tip');
    if (!tip) {
      tip = document.createElement('div');
      tip.id = 'sp-tip';
      strip.appendChild(tip);
    }
    return tip;
  }

  // What one cell is saying, spelled out: when it was, what the detector called it, the
  // counts it called it from, any cue words in that minute, and which phase it ended up in.
  function cellTip(b, i, cls, segs) {
    const cues = (b.cues && Object.keys(b.cues).length)
      ? Object.entries(b.cues).map(([k, v]) => esc(k) + '×' + v).join(', ') : '';
    const seg = (segs || []).find(g => b.end_ms > g.start_ms && b.start_ms < g.end_ms);
    return '<div class="sp-tip-row"><b>' + esc(fmtWall(b.start_ms)) + '</b>'
      + '<span class="sp-tip-kind sp-kind-' + kindClass(cls) + '">'
      + esc(SP_KINDS[cls] || 'Unknown') + '</span></div>'
      + '<div>minute ' + i + (seg ? ' · ' + esc(seg.label) : '') + '</div>'
      + '<div>' + b.speech + ' speech · ' + b.music + ' music · ' + b.quiet + ' quiet'
      + (b.words ? ' · ' + b.words + ' words' : '') + '</div>'
      + (cues ? '<div class="sp-tip-cues">cues: ' + cues + '</div>' : '<div>no cues</div>');
  }

  function renderStrip() {
    const strip = document.getElementById('sp-strip');
    strip.innerHTML = '';
    const classes = spData.classes || '';
    if (!classes) {
      strip.textContent = 'No audio bins recorded yet.';
      strip.style.color = 'var(--text-secondary)';
      strip.style.fontSize = '0.86em';
      return;
    }
    strip.style.color = '';
    // Resolved once for the whole strip: every cell asks the same question of the same data.
    const segs = capSegments();
    spData.bins.forEach((b, i) => {
      const cell = document.createElement('div');
      const hasCue = b.cues && Object.keys(b.cues).length > 0;
      // Outlined while it falls inside the selected phase, so the minute strip and the
      // transcript agree about where that phase is.
      const inSel = spSel && b.end_ms > spSel.start_ms && b.start_ms < spSel.end_ms;
      cell.className = 'sp-cell ' + (classes[i] || '_') + (hasCue ? ' cue' : '')
        + (inSel ? ' inrange' : '');
      // Built here rather than on hover: the strip is a few hundred cells, and doing it
      // once per render costs less than doing it once per pointer move.
      cell.dataset.tip = cellTip(b, i, classes[i] || '_', segs);
      strip.appendChild(cell);
    });
    strip.appendChild(spTip());
  }

  // Whether the selected phase is still running is re-read from the data on every render
  // rather than remembered from the click: a phase the detector has closed since must not
  // still be adjusted as though it were live, or moving its start would re-open it.
  function refreshSelection() {
    if (!spSel) return;
    if (spSel.markId) {
      const span = (spData.mark_spans || []).find(s => s.id === spSel.markId);
      if (!span) { spSel.open = false; spSel.markId = null; return; }
      spSel.start_ms = span.start_ms;
      spSel.end_ms = span.end_ms;
      spSel.open = !!span.open;
      return;
    }
    // A block is found by its start, which does not move; its end does, while it is still
    // being spoken — and following it is what keeps the row highlighted and the words tinted
    // as the phase grows.
    const b = (spData.blocks || []).find(x => x.start_ms === spSel.start_ms);
    if (!b) return;
    spSel.end_ms = b.end_ms;
    spSel.open = !!b.ongoing;
  }

  function renderBlocks() {
    const host = document.getElementById('sp-blocks');
    host.innerHTML = '';
    refreshSelection();
    const anchor = serviceStartMs();
    const songs = songNumbering(anchor);
    // Phases and blocks are drawn from one list in time order, rather than the phases being
    // drawn from inside a walk over the blocks. A phase the operator marked a moment ago
    // covers no block — the detector is a minute or two behind, which is the whole reason
    // to mark — and driving the loop from blocks left that press with nowhere to appear
    // until the detector caught up. A marked stretch sitting in a gap between blocks had
    // the same problem, and drew out of order when it did appear.
    const gs = groups();
    const rows = gs.map(g => ({ at: g.start_ms, draw: () => groupRow(g, anchor) }));
    spData.blocks.forEach(b => {
      // The blocks under a phase are absorbed into it: one row for the stretch the operator
      // says was one thing.
      if (gs.some(g => b.start_ms >= g.start_ms && b.end_ms <= g.end_ms)) return;
      rows.push({ at: b.start_ms, draw: () => blockRow(b, anchor, songs) });
    });
    if (!rows.length) host.innerHTML = '<div class="sp-empty">Nothing detected yet.</div>';
    rows.sort((x, y) => x.at - y.at).forEach(r => host.appendChild(r.draw()));
    host.appendChild(markRow());   // the first minutes are exactly when marking helps most
  }

  // One detected block the operator has not grouped or renamed away.
  function blockRow(b, anchor, songs) {
    const fix = correctionFor(b.index);
    const shown = fix && fix.label ? fix.label : (songs[b.index] || b.label);
    const row = document.createElement('div');
    const flags = b.unusual || [];
    const isSel = spSel && spSel.start_ms === b.start_ms && spSel.end_ms === b.end_ms;
    row.className = 'sp-block' + (fix ? ' corrected' : '') + (b.ongoing ? ' ongoing' : '')
      + (flags.length ? ' unusual' : '') + (isSel ? ' selected' : '');
    // Anywhere but the controls: the row is the handle for "show me these words".
    row.addEventListener('click', ev => {
      if (ev.target.closest('button, select, input, a')) return;
      selectPhase(b.start_ms, b.end_ms, shown, b.kind, undefined, { open: !!b.ongoing });
    });

    const cues = Object.entries(b.cues || {}).map(([k, v]) => k + '×' + v).join(' ');
    // "Songs 2" is not in the vocabulary but "Songs" is; without this the dropdown falls
    // back to its first entry and a stray Correct click relabels the block Opening.
    const base = (shown || '').replace(/ \d+$/, '');
    const opts = SP_LABELS.map(l =>
      '<option value="' + l + '"' + (l === shown || l === base ? ' selected' : '') + '>' + l + '</option>'
    ).join('');

    const into = (anchor !== null && b.start_ms >= anchor)
      ? fmtClock(b.start_ms, anchor) + ' – ' + fmtClock(b.end_ms, anchor)
      : '—';

    row.innerHTML =
      '<input type="checkbox" class="sp-pick" id="sp-pick-' + b.index + '"' +
        (picked.has(b.index) ? ' checked' : '') +
        ' onchange="togglePick(' + b.index + ', this.checked)">' +
      '<span class="sp-time">' + fmtWall(b.start_ms) + ' – ' + fmtWall(b.end_ms) + '</span>' +
      '<span class="sp-time sp-since">' + into + '</span>' +
      '<span class="sp-now-kind sp-kind-' + b.kind + '">' + (SP_KINDS[b.kind] || b.kind) + '</span>' +
      '<span class="sp-label">' + esc(shown || '—') + '</span>' +
      '<span class="sp-conf">' + b.minutes + ' min · ' + Math.round((b.confidence || 0) * 100) + '%</span>' +
      '<span class="sp-cues">' + cues + '</span>' +
      '<span class="sp-fix">' +
        '<select id="sp-sel-' + b.index + '">' + opts + '</select>' +
        '<input type="text" id="sp-txt-' + b.index + '" class="sp-custom" placeholder="or type a name">' +
        '<input type="text" id="sp-note-' + b.index + '" class="sp-note-in" placeholder="note (optional)">' +
        '<button type="button" onclick="correctBlock(' + b.index + ', \'' + b.kind + '\')">Correct</button>' +
        (fix ? '<button type="button" class="sp-undo" onclick="undoCorrection(' + b.index + ')">Undo</button>' : '') +
        nudger(b.start_ms, b.end_ms, shown, b.kind, !!b.ongoing, null) +
      '</span>' +
      (flags.length ? '<span class="sp-flag">&#9888; ' + flags.join(' · ') + '</span>' : '') +
      (fix ? '<span class="sp-was">corrected to "' + esc(fix.label) + '"' +
             (fix.note ? ' — ' + esc(fix.note) : '') +
             (fix.corrected_at ? ' at ' + esc(fix.corrected_at) : '') + '</span>' : '');
    return row;
  }

  // The operator's own row, always the last one: the detector's rows are the past, and this
  // is the present. It exists because the two are good at different things — the detector
  // never misses a transition but is a minute or two late and cannot name a stretch until
  // it is over, while an operator in the room knows the moment exactly and knows what it is
  // before it has finished. Pressing here says only when and what; where it *ends* stays
  // with the detector unless they press again, so marking a start and then watching the
  // service instead of the screen costs nothing.
  // Held on the page rather than read from the <select> at press time, so the tick that
  // redraws this row every twenty seconds cannot reset what the operator had chosen.
  let spMarkLabel = 'Sermon 1';

  function markRow() {
    const row = document.createElement('div');
    row.className = 'sp-block sp-mark-row';
    if (spSession) {
      // "Now" is not a moment in a finished service. Its edges are moved with the ⇤ ⇥
      // controls on the transcript, which say which words are in.
      row.className += ' sp-mark-idle';
      row.innerHTML = '<span class="sp-pick-gap"></span>'
        + '<span class="sp-mark-hint">Reviewing a finished service — move edges from the '
        + 'transcript beside it.</span>';
      return row;
    }
    const opts = SP_LABELS.map(l =>
      '<option value="' + l + '"' + (l === spMarkLabel ? ' selected' : '') + '>' + l + '</option>'
    ).join('');
    row.innerHTML =
      '<span class="sp-pick-gap"></span>' +
      '<span class="sp-time">' + fmtWall(Date.now()) + ' · now</span>' +
      '<span class="sp-mark-say">This is</span>' +
      '<select id="sp-mark-label" onchange="spMarkLabel = this.value">' + opts + '</select>' +
      '<button type="button" class="sp-mark-go" onclick="markNow()">Starts now</button>' +
      '<button type="button" onclick="markEnd()">Ends now</button>' +
      '<button type="button" class="sp-undo" onclick="undoMark()">Undo</button>' +
      '<span class="sp-mark-state">' + esc(spData.marked || 'nothing marked yet') + '</span>';
    return row;
  }

  async function postMark(body, said) {
    try {
      const resp = await fetch('/api/service-phase/mark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: spBody(body)
      });
      const data = await resp.json();
      if (!data.success) { showAlert('Could not mark: ' + data.error, 'error'); return null; }
      spData.corrections = data.corrections || [];
      spData.mark_spans = data.mark_spans || [];
      spData.marked = data.marked || '';
      showAlert(said, 'success');
      renderNow();
      renderBlocks();
      renderStrip();
      renderCaptions(false);
      return data;
    } catch (e) {
      showAlert('Could not mark: ' + e, 'error');
    }
    return null;
  }

  // The moment is taken here, not on the server: a press travelling over a slow link should
  // land where the operator was standing, not where the request arrived.
  function markNow() {
    const kind = spMarkLabel === 'Music' || spMarkLabel.startsWith('Songs') ? 'M' : 'S';
    postMark({ label: spMarkLabel, kind: kind, at_ms: Date.now() },
             spMarkLabel + ' starts now.');
  }

  function markEnd() {
    postMark({ end: true, at_ms: Date.now() }, 'Marked as ended.');
  }

  function undoMark() {
    postMark({ undo: true }, 'Last mark removed.');
  }

  // The phase whose words are on screen, and the captions around it.
  //
  // The panel exists because the edge controls were blind: you moved a boundary a minute and
  // nothing told you which sentence you had just taken in or left out — while those edges are
  // what decides the material a summary is written from.
  let spSel = null;      // {start_ms, end_ms, label, kind}
  let spCaps = [];       // every caption of the service on screen, oldest first
  const CAP_PAD_MS = 8 * 60000;   // slack either side of the service's own span
  let spTruncated = false;  // the route capped the read, and the tail is not on screen
  let spFollow = true;   // pinned to the live edge until the operator scrolls off it
  let spPending = 0;     // lines that arrived while they were reading further up
  let spCapsBusy = false;   // one caption request at a time, so a slow one cannot stack

  // Corrected span first, then one the detector grouped, then a bare block. Whatever the
  // operator has said outranks what was derived, which is the same order everything else
  // on this page and in the summariser resolves in.
  function sermonToOpen() {
    const named = groups().filter(g => (g.label || '').startsWith('Sermon'));
    const corrected = named.find(g => !g.detected);
    if (corrected) return corrected;
    if (named.length) return named[0];
    const block = (spData.blocks || []).find(b => (effectiveLabel(b) || '').startsWith('Sermon'))
      || (spData.blocks || [])[0];
    return block
      ? { start_ms: block.start_ms, end_ms: block.end_ms, open: !!block.ongoing,
          label: effectiveLabel(block), kind: block.kind }
      : null;
  }
