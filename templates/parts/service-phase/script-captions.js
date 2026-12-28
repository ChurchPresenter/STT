
  // ``scroll`` is what the operator asked for: clicking a phase in the timeline means "show
  // me that", and the pane goes there. Opening the page on the running service means the
  // opposite — the words being spoken now — so the automatic selection does not drag the
  // view back to where the sermon started.
  // ``live`` says whether the phase is still running and, if it is a marked one, which row
  // holds its start — the two things an edge control has to know before it writes anything,
  // because a running phase is adjusted by moving its mark and a finished one by its span.
  function selectPhase(start_ms, end_ms, label, kind, scroll, live) {
    spSel = { start_ms: start_ms, end_ms: end_ms, label: label || '', kind: kind || 'S',
              open: !!(live && live.open), markId: (live && live.markId) || null };
    renderBlocks();
    renderStrip();
    loadCaptions(scroll !== false);
  }

  // The whole service, not one phase. The pane shows every phase and colours the lines by
  // which one they are in, so the window is the service's own span — and open at the live
  // end, where words are still arriving.
  function capWindow() {
    const bins = spData.bins || [], blocks = spData.blocks || [];
    let first = bins.length ? bins[0].start_ms : (blocks.length ? blocks[0].start_ms : null);
    // A service in its first minute has no bins yet, and the operator is watching the words
    // arrive right now — so the running one falls back to a window wide enough to hold a
    // service, rather than showing nothing until the detector's first tick.
    if (first === null && !spSession) first = Date.now() - 4 * 3600000;
    if (first === null) return null;
    const last = bins.length ? bins[bins.length - 1].end_ms
                             : (blocks.length ? blocks[blocks.length - 1].end_ms : first);
    return { start_ms: Math.max(0, first - CAP_PAD_MS),
             end_ms: spSession ? last + CAP_PAD_MS : Date.now() + 60000 };
  }

  async function loadCaptions(scroll) {
    const win = capWindow();
    if (!win) return;
    const body = document.getElementById('sp-tr-body');
    try {
      // 5000 is the route's ceiling; a long service can reach it, and the header says so
      // rather than letting the tail go missing quietly.
      const qs = spQuery({ start_ms: win.start_ms, end_ms: win.end_ms, limit: 5000 });
      const resp = await pollFetch('/api/service-phase/transcript' + qs);
      const data = await resp.json();
      if (!data.success) { body.innerHTML = '<div class="sp-cap">' + esc(data.error) + '</div>'; return; }
      const rows = data.rows || [];
      // The whole-service read on the slow tick must not wipe the pill's count: lines that
      // arrived while the operator was reading further up are still unread to them.
      if (!spFollow && spCaps.length) {
        const had = new Set(spCaps.map(r => r.id));
        spPending += rows.filter(r => !had.has(r.id)).length;
      } else {
        spPending = 0;
      }
      spCaps = rows;
      spTruncated = !!data.truncated;
      renderCaptions(scroll);
    } catch (e) {
      if (e && e.pollingPaused) return;
      body.innerHTML = '<div class="sp-cap">Could not load the transcript: ' + esc(e) + '</div>';
    }
  }

  // Only the tail. A service is a few thousand captions and the operator is watching them
  // arrive one at a time; refetching all of them every five seconds to learn about the last
  // one is the kind of poll that shows up in the access log rather than on screen. The slow
  // tick does the whole-service read, which is what catches a line denied or corrected since.
  async function pollCaptions() {
    if (spSession || spCapsBusy || document.hidden) return;
    spCapsBusy = true;
    try {
      if (!spCaps.length) { await loadCaptions(false); return; }
      const last = spCaps[spCaps.length - 1].ts_ms;
      const qs = spQuery({ start_ms: last + 1, end_ms: Date.now() + 60000, limit: 5000 });
      const resp = await pollFetch('/api/service-phase/transcript' + qs);
      const data = await resp.json();
      if (!data.success) return;
      // The window starts a millisecond past the newest line we hold, but a row sharing that
      // stamp would still come back, so identity decides what is new — not the stamp.
      const have = new Set(spCaps.map(r => r.id));
      const fresh = (data.rows || []).filter(r => !have.has(r.id));
      if (!fresh.length) return;
      spCaps = spCaps.concat(fresh);
      if (!spFollow) spPending += fresh.length;
      renderCaptions(false);
    } catch (e) {
      if (e && e.pollingPaused) return;
    } finally {
      spCapsBusy = false;
    }
  }

  // The phases the lines are coloured by, resolved the same way the timeline resolves them:
  // groups first, then the blocks no group covers, carrying the song numbering the Opening
  // implies. Deriving it any other way would let the pane and the timeline disagree about
  // which phase a sentence is in.
  function capSegments() {
    const numbers = songNumbering(serviceStartMs());
    const segs = groups().map(g => ({
      start_ms: g.start_ms, end_ms: g.end_ms,
      label: g.label || 'Phase', kind: g.kind || 'S' }));
    (spData.blocks || []).forEach(b => {
      if (groupCovering(b)) return;
      segs.push({ start_ms: b.start_ms, end_ms: b.end_ms, kind: b.kind,
                  label: numbers[b.index] || effectiveLabel(b) || SP_KINDS[b.kind] || 'Phase' });
    });
    return segs.sort((a, b) => a.start_ms - b.start_ms);
  }

  // A kind straight from the server goes into a class name, so it is mapped rather than
  // interpolated: only the three the stylesheet knows about can come out.
  function kindClass(kind) {
    return kind === 'M' ? 'M' : (kind === 'S' ? 'S' : '_');
  }

  function renderCaptions(scroll) {
    const body = document.getElementById('sp-tr-body');
    document.getElementById('sp-tr-hint').textContent = spTruncated
      ? 'Long service — showing the first 5000 lines'
      : (spSel ? 'Click ⇤ or ⇥ on a line to move an edge there'
               : 'Pick a phase to move its edges');
    if (!spCaps.length) {
      body.innerHTML = '<div class="sp-cap">No captions in this service yet.</div>';
      updateJump();
      return;
    }
    const segs = capSegments();
    const inside = spSel
      ? spCaps.filter(r => r.ts_ms >= spSel.start_ms && r.ts_ms <= spSel.end_ms) : [];
    const firstIn = inside.length ? inside[0].ts_ms : null;
    const lastIn = inside.length ? inside[inside.length - 1].ts_ms : null;

    // Captions and phases are both in time order, so one index walking forward does what a
    // find() per row would, and a whole service is a few thousand rows.
    let at = -1, band = false;
    const html = [];
    spCaps.forEach(r => {
      let next = at;
      while (next + 1 < segs.length && segs[next + 1].start_ms <= r.ts_ms) next++;
      if (next !== at) {
        at = next;
        band = !band;
        // A phase with no captions of its own never gets a header, which is right: there is
        // nothing under it to label.
        if (at >= 0 && r.ts_ms <= segs[at].end_ms) {
          const seg = segs[at];
          html.push('<div class="sp-cap-phase">'
            + '<span class="sp-cap-at">' + esc(fmtWall(seg.start_ms)) + '</span>'
            + '<span class="sp-cap-phase-name sp-kind-' + kindClass(seg.kind) + '">'
            + esc(seg.label) + '</span></div>');
        }
      }
      const seg = (at >= 0 && r.ts_ms <= segs[at].end_ms) ? segs[at] : null;
      const isIn = !!spSel && r.ts_ms >= spSel.start_ms && r.ts_ms <= spSel.end_ms;
      const edge = !spSel ? '' : (r.ts_ms === firstIn ? 'start' : (r.ts_ms === lastIn ? 'end' : ''));
      html.push('<div class="sp-cap k-' + (seg ? kindClass(seg.kind) : '_')
          + (band ? ' sp-band' : '') + (isIn ? ' inside' : '') + '" id="sp-cap-' + r.id + '">'
        + '<span class="sp-cap-at">' + esc(fmtWall(r.ts_ms)) + '</span>'
        + '<span class="sp-cap-text">' + esc(r.text)
        + (edge ? '<span class="sp-cap-edge">' + edge + '</span>' : '') + '</span>'
        // Nothing to move an edge of until a phase is picked, so the buttons stay away
        // rather than sitting there doing nothing.
        + (spSel
          ? '<span class="sp-cap-set">'
            +   '<button type="button" title="' + (spSel.open
                    ? 'Start the phase here — it keeps running'
                    : 'Start the phase here') + '" '
            +     'onclick="setEdge(' + r.ts_ms + ', null)">⇤</button>'
            +   '<button type="button" title="End the phase here" '
            +     'onclick="setEdge(null, ' + r.ts_ms + ')">⇥</button>'
            + '</span>'
          : '')
        + '</div>');
    });

    // Every render rewrites the list, which resets the scroll — so where it was is restored,
    // or held at the live edge while the operator is following it.
    const keep = body.scrollTop;
    body.innerHTML = html.join('');
    if (scroll && firstIn !== null) {
      spFollow = false;   // they went to a phase to read it, not to watch the tail
      const el = body.querySelector('.sp-cap.inside');
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    } else if (spFollow) {
      body.scrollTop = body.scrollHeight;
    } else {
      body.scrollTop = keep;
    }
    updateJump();
  }

  // Only on the running service: on a finished one there is no latest to catch up with.
  function updateJump() {
    const btn = document.getElementById('sp-jump');
    if (!btn) return;
    document.getElementById('sp-jump-count').textContent = spPending > 0 ? spPending : '';
    btn.classList.toggle('is-visible', !spFollow && !spSession);
  }
