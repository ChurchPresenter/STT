    // From a spoken word to the screen: one point per caption (stt/caption_latency.py), placed at
    // the time it was said. The graph ends now, so it moves on when nobody speaks.
    // Colour is the kind; a dotted line is its finished sentences.
    const LAT_KINDS = [["text", "Transcription", "--lat-text"], ["translation", "Translation", "--lat-trans"]];
    const LAT_LINES = LAT_KINDS.flatMap(([k, n, c]) => [[k, n + ", first seen", c, ""], [k + "_done", n + ", finished sentence", c, "1 5"]]);
    const LAT_BANDS = { music: "Music", quiet: "Quiet" };
    const LAT_GAP = 20000;  // no caption for this long: the line stops and starts again
    let latData = null, latDrawn = "";

    const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const latText = (k) => k ? k.median.toFixed(1) + " s" : "—";
    const latBoth = (k) => k ? `${latText(k)} / ${latText(k.finished)}` : "—";
    const latSecs = (v) => v === null || v === undefined ? "—" : v.toFixed(1);

    function svg(tag, attrs, parent) {
        const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const k in attrs) el.setAttribute(k, attrs[k]);
        if (parent) parent.appendChild(el);
        return el;
    }

    function renderLatency(d) {
        const l = d.latency, main = l && (l.translation || l.text);
        // The colours' names, with the usual wait of each: the graph's legend.
        $("lat-heads").replaceChildren(...LAT_KINDS.map(([kind, name, colour]) => {
            const k = l && l[kind], box = document.createElement("div");
            const sub = document.createElement("div"), pair = document.createElement("div");
            sub.className = "stat-sub"; pair.className = "latency-pair";
            [["first seen", k, "solid"], ["finished sentence", k && k.finished, "dotted"]].forEach(([what, figures, line]) => {
                const one = document.createElement("div"), label = document.createElement("div"), value = document.createElement("div"), key = document.createElement("i");
                label.className = "stat-label"; value.className = "stat-value";
                key.style.borderTop = `3px ${line} var(${colour})`;
                label.append(key, ` ${name}, ${what}`);
                value.textContent = latText(figures);
                one.append(label, value);
                pair.appendChild(one);
            });
            sub.textContent = !k ? "" : [`slowest 1 in 10: ${k.p90.toFixed(1)} s and ${k.finished.p90.toFixed(1)} s`,
                k.on_screen ? "" : "until sent: no page is showing it",
                k.live_hidden ? "the open page hides the live text" : k.live ? "" : "no live text"].filter(Boolean).join(" · ");
            box.append(pair, sub);
            return box;
        }), latBandKey());
        $("m-lat-sub").textContent = l ? `usual wait for a word, over the last ${l.captions} captions${d.running ? "" : " · stopped"}`
            : (d.running ? "waiting for the first captions" : "shown while transcribing");
        setStatus("c-lat", !main || !d.running ? "unknown" : main.median > d.warn_seconds ? "degraded" : "healthy");
        if (document.activeElement !== $("lat-limit")) $("lat-limit").value = d.warn_seconds;
        latData = d;
        drawLatency();
    }

    function latBandKey() {
        const box = document.createElement("div"), sub = document.createElement("div");
        ["music", "quiet"].forEach(kind => {
            const label = document.createElement("div"), key = document.createElement("i");
            label.className = "stat-label"; key.className = `latency-band-key ${kind}`;
            label.append(key, LAT_BANDS[kind]);
            box.append(label);
        });
        sub.className = "stat-sub";
        sub.textContent = "nothing is timed";
        box.append(sub);
        return box;
    }

    function drawLatency() {
        const box = $("lat-plot"), w = box.clientWidth, h = box.clientHeight;
        if (!latData || !w) return;
        if (!$("lat-tip").hidden) return;  // it stands still while a point is being read
        const all = (latData.latency && latData.latency.points) || [], limit = latData.warn_seconds, bands = Object.keys(LAT_BANDS).flatMap(kind => (latData[kind] || []).map(b => [...b, kind]));
        // After an update these pages are new before the server is, and it does not send the time yet.
        const span = (latData.graph_seconds || 600) * 1000, present = latData.now || Date.now();
        const end = latData.running ? present : Math.max(0, ...all.map(p => p.at), ...bands.map(m => m[1])) || present;
        const start = end - span, points = all.filter(p => p.at >= start), pieces = bands.filter(m => m[1] > start);
        const now = JSON.stringify([w, h, limit, end, points, pieces]);
        if (now === latDrawn) return;  // redrawing would take the focus and the tooltip away
        latDrawn = now;
        hideLatencyTip();
        const left = 34, right = 10, top = 16, bottom = h - 20, plot = w - left - right;
        const most = Math.max(limit * 1.15, ...points.flatMap(p => LAT_LINES.map(([k]) => p[k] || 0)));
        const step = [0.5, 1, 2, 5, 10, 20, 50].find(s => most / s <= 5) || 50;
        const high = Math.ceil(most / step) * step;
        const at = (ms) => left + plot * Math.max(0, Math.min(1, (ms - start) / span)), x = (i) => at(points[i].at), y = (v) => bottom - (bottom - top) * v / high;
        const root = svg("svg", { role: "group", "aria-label": `Seconds from a spoken word to the screen over the last ${Math.round(span / 60000)} minutes: ${points.length} captions` + (pieces.length ? `; ${pieces.map(m => `${m[2]} from ${clock(m[0])} to ${clock(m[1])}`).join(", ")}` : "") });
        pieces.forEach(([from, to, kind]) => {
            const x0 = at(from), wide = Math.max(2, at(to) - x0);
            svg("rect", { class: kind, x: x0, y: top, width: wide, height: bottom - top }, root);
            if (wide > 44) svg("text", { x: x0 + wide / 2, y: top + 14, "text-anchor": "middle" }, root).textContent = LAT_BANDS[kind];
        });
        for (let v = 0; v <= high + 1e-9; v += step) {
            svg("line", { x1: left, x2: w - right, y1: y(v), y2: y(v), stroke: "var(--border)" }, root);
            svg("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, root).textContent = v + (v ? "" : " s");
        }
        svg("line", { x1: left, x2: w - right, y1: y(limit), y2: y(limit), stroke: "var(--text-secondary)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }, root);
        svg("text", { x: left + 4, y: y(limit) - 5 }, root).textContent = `Limit ${limit} s`;
        LAT_LINES.forEach(([kind, , colour, dots]) => {
            let path = "", pen = "M";
            points.forEach((p, i) => {
                const before = i && points[i - 1].at;
                if (i && (p.at - before > LAT_GAP || pieces.some(m => m[0] < p.at && m[1] > before))) pen = "M";
                if (p[kind] === null) { pen = "M"; return; }  // a gap, not a guess
                path += `${pen}${x(i)},${y(p[kind])}`;
                pen = "L";
            });
            if (path) svg("path", { d: path, fill: "none", stroke: `var(${colour})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": dots || "none" }, root);
            const last = points.length - 1;
            if (last >= 0 && points[last][kind] !== null) {
                svg("circle", { cx: x(last), cy: y(points[last][kind]), r: 4, fill: `var(${colour})`, stroke: "var(--bg-card)", "stroke-width": 2 }, root);
            }
        });
        points.forEach((p, i) => {
            const g = svg("g", { class: "hit", tabindex: i === points.length - 1 ? 0 : -1, role: "img", "aria-label":
                `${clock(p.at)}: ` + LAT_LINES.filter(([k]) => p[k] !== null).map(([k, n]) => `${n} ${p[k].toFixed(1)} seconds`).join(", ") }, root);
            svg("line", { class: "cross", x1: x(i), x2: x(i), y1: top, y2: bottom, stroke: "var(--text-muted)" }, g);
            LAT_LINES.forEach(([kind, , colour]) => {
                if (p[kind] !== null) svg("circle", { class: "ring", cx: x(i), cy: y(p[kind]), r: 4, fill: `var(${colour})`, stroke: "var(--bg-card)", "stroke-width": 2 }, g);
            });
            const from = Math.max(x(i) - 12, i ? (x(i - 1) + x(i)) / 2 : left), to = Math.min(x(i) + 12, i < points.length - 1 ? (x(i) + x(i + 1)) / 2 : w - right);
            svg("rect", { x: from, y: top, width: Math.max(1, to - from), height: bottom - top, fill: "transparent" }, g);
            const show = () => showLatencyTip(p, x(i), w);
            g.addEventListener("pointerenter", show);
            g.addEventListener("focus", show);
            g.addEventListener("pointerleave", hideLatencyTip);
            g.addEventListener("blur", hideLatencyTip);
            g.addEventListener("keydown", (e) => {
                const next = e.key === "ArrowLeft" ? g.previousElementSibling : e.key === "ArrowRight" ? g.nextElementSibling : null;
                if (next && next.classList.contains("hit")) { e.preventDefault(); next.focus(); }
            });
        });
        for (let t = Math.ceil(start / 120000) * 120000; t <= end; t += 120000) {
            if (at(t) > left + 20 && at(t) < w - right - 20) svg("text", { x: at(t), y: h - 4, "text-anchor": "middle" }, root).textContent = new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        }
        if (!points.length && !pieces.length) {
            svg("text", { x: left + plot / 2, y: (top + bottom) / 2 + 24, "text-anchor": "middle", stroke: "var(--bg-card)", "stroke-width": 6, "paint-order": "stroke" }, root).textContent = "Each caption becomes a point here";
        }
        const old = box.querySelector("svg");
        if (old) old.remove();
        box.appendChild(root);

        $("lat-numbers").replaceChildren(...all.slice().reverse().map((p) => {
            const tr = document.createElement("tr");
            [clock(p.at), latSecs(p.text), latSecs(p.text_done), latSecs(p.translation), latSecs(p.translation_done), latSecs(p.to_text), latSecs(p.to_translation)].forEach((v) => {
                tr.appendChild(document.createElement("td")).textContent = v;
            });
            return tr;
        }));
    }

    function showLatencyTip(p, x, width) {
        const tip = $("lat-tip"), rows = [document.createElement("div")];
        rows[0].textContent = "Said at " + clock(p.at);
        LAT_LINES.forEach(([kind, name, colour, dots]) => {
            if (p[kind] === null) return;
            const div = document.createElement("div"), key = document.createElement("i"), strong = document.createElement("b");
            key.style.borderTop = `3px ${dots ? "dotted" : "solid"} var(${colour})`;
            strong.textContent = p[kind].toFixed(1) + " s";
            div.append(key, strong, ` ${name}`);
            rows.push(div);
        });
        tip.replaceChildren(...rows);
        tip.hidden = false;
        const side = x > width / 2 ? x - tip.offsetWidth - 14 : x + 14;
        tip.style.left = Math.max(0, Math.min(width - tip.offsetWidth, side)) + "px";
    }
    function hideLatencyTip() { $("lat-tip").hidden = true; }
    new ResizeObserver(drawLatency).observe($("lat-plot"));

    async function loadLatencySessions() {
        const body = $("lat-sessions");
        try {
            const d = await (await pollFetch("/api/latency/sessions")).json();
            const rows = (d.sessions || []).map((s) => {
                const tr = document.createElement("tr");
                const main = s.translation || s.text;
                [s.session, latBoth(s.text), latBoth(s.translation), main.p90.toFixed(1) + " s", main.on_screen ? "screen" : "sent",
                 [s.speech_model, s.translation_model].filter(Boolean).join(" + ")].forEach((v) => {
                    tr.appendChild(document.createElement("td")).textContent = v;
                });
                return tr;
            });
            if (rows.length) body.replaceChildren(...rows);
            else body.innerHTML = '<tr><td colspan="6">No session has been timed yet.</td></tr>';
        } catch (err) { body.innerHTML = '<tr><td colspan="6">Could not read the sessions.</td></tr>'; }
    }
    $("lat-more").addEventListener("toggle", () => { if ($("lat-more").open) loadLatencySessions(); });
    $("lat-limit").addEventListener("change", async () => {
        const msg = $("lat-limit-msg");
        try {
            const d = await (await fetch("/api/latency/limit", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ warn_seconds: Number($("lat-limit").value) }) })).json();
            msg.textContent = d.success ? "Saved" : d.error;
        } catch (err) { msg.textContent = "Could not save"; }
    });

