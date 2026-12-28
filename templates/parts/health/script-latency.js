    // From the spoken word to the screen: one bar per caption (stt/caption_latency.py).
    const secs = (v) => v === null || v === undefined ? "—" : Number(v).toFixed(1) + " <small>s</small>";
    const LAT_STEPS = [["to_text", "Speech to text", "--lat-text"], ["to_translation", "Translation", "--lat-trans"],
                       ["to_sent", "Sending", "--lat-sent"], ["to_screen", "Drawing on screen", "--lat-screen"]];
    const LAT_BARS = 60;
    let latData = null, latDrawn = "";

    const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

    function svg(tag, attrs, parent) {
        const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const k in attrs) el.setAttribute(k, attrs[k]);
        if (parent) parent.appendChild(el);
        return el;
    }

    function renderLatency(d) {
        const l = d.latency;
        const onScreen = !l || l.on_screen;
        $("m-lat-label").textContent = onScreen ? "Spoken to on screen" : "Spoken to sent (no caption page is open)";
        $("m-lat").innerHTML = secs(l && l.median);
        $("m-lat-sub").textContent = l
            ? `usual time over the last ${l.captions} captions · slowest 1 in 10: ${l.p90.toFixed(1)} s${d.running ? "" : " · stopped"}`
            : (d.running ? "waiting for the first captions" : "shown while transcribing");
        setStatus("c-lat", !l || !d.running ? "unknown" : l.median > d.warn_seconds ? "degraded" : "healthy");
        if (document.activeElement !== $("lat-limit")) $("lat-limit").value = d.warn_seconds;

        $("lat-legend").replaceChildren(...LAT_STEPS.map(([key, name, colour]) => {
            const li = document.createElement("li"), mark = document.createElement("i"), value = document.createElement("b");
            mark.style.background = `var(${colour})`;
            value.textContent = l && l[key] !== null ? l[key].toFixed(1) + " s" : "—";
            li.append(mark, name + " ", value);
            return li;
        }));
        latData = d;
        drawLatency();
    }

    function drawLatency() {
        const box = $("lat-plot"), w = box.clientWidth, h = box.clientHeight;
        if (!latData || !w) return;
        const bars = latData.captions || [], limit = latData.warn_seconds;
        const now = JSON.stringify([w, h, limit, bars]);
        if (now === latDrawn) return;  // redrawing would take the focus and the tooltip away
        latDrawn = now;
        hideLatencyTip();
        const left = 34, right = 8, top = 16, bottom = h - 20, plot = w - left - right;
        const most = Math.max(limit * 1.15, ...bars.map(b => b.total));
        const step = [0.5, 1, 2, 5, 10, 20, 50].find(s => most / s <= 5) || 50;
        const high = Math.ceil(most / step) * step;
        const y = (v) => bottom - (bottom - top) * v / high;
        const root = svg("svg", { role: "group", "aria-label": `Seconds from spoken to on screen for the last ${bars.length} captions` });
        for (let v = 0; v <= high + 1e-9; v += step) {
            svg("line", { x1: left, x2: w - right, y1: y(v), y2: y(v), stroke: "var(--border)" }, root);
            svg("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, root).textContent = v + (v ? "" : " s");
        }
        const band = plot / LAT_BARS, bar = Math.min(24, Math.max(2, band - 2)), first = LAT_BARS - bars.length;
        bars.forEach((b, i) => {
            const x = left + (first + i) * band + (band - bar) / 2;
            const g = svg("g", { class: "bar", tabindex: i === bars.length - 1 ? 0 : -1, role: "img", "aria-label":
                `${clock(b.at)}: ${b.total.toFixed(1)} seconds. ` + LAT_STEPS.filter(([k]) => b[k] !== null).map(([k, n]) => `${n} ${b[k].toFixed(1)}`).join(", ") }, root);
            let base = 0;
            const parts = LAT_STEPS.filter(([k]) => b[k] > 0);
            parts.forEach(([k, , colour], n) => {
                const y0 = y(base), y1 = y(base += b[k]), last = n === parts.length - 1;
                const tall = y0 - y1 - (last ? 0 : 2);  // the gap between two parts
                if (tall < 0.5) return;
                const r = last ? Math.min(4, bar / 2, tall) : 0;
                svg("path", { class: "seg", fill: `var(${colour})`, d: `M${x},${y0}v${-(y0 - y1 - (last ? 0 : 2) - r)}q0,${-r} ${r},${-r}h${bar - 2 * r}q${r},0 ${r},${r}v${tall - r}z` }, g);
            });
            svg("rect", { class: "hit", x: left + (first + i) * band, y: top, width: band, height: bottom - top, fill: "transparent" }, g);
            const show = () => showLatencyTip(b, x + bar / 2, w);
            g.addEventListener("pointerenter", show);
            g.addEventListener("focus", show);
            g.addEventListener("pointerleave", hideLatencyTip);
            g.addEventListener("blur", hideLatencyTip);
            g.addEventListener("keydown", (e) => {
                const next = e.key === "ArrowLeft" ? g.previousElementSibling : e.key === "ArrowRight" ? g.nextElementSibling : null;
                if (next && next.classList.contains("bar")) { e.preventDefault(); next.focus(); }
            });
        });
        svg("line", { x1: left, x2: w - right, y1: y(limit), y2: y(limit), stroke: "var(--text-secondary)", "stroke-width": 1.5, "stroke-dasharray": "6 4", "pointer-events": "none" }, root);
        svg("text", { x: left + 4, y: y(limit) - 5, "pointer-events": "none" }, root).textContent = `Limit ${limit} s`;
        if (bars.length) {
            const newest = bars[bars.length - 1];
            svg("text", { x: w - right, y: h - 4, "text-anchor": "end" }, root).textContent = clock(newest.at);
            if (bars.length * band > 150) svg("text", { x: left + first * band, y: h - 4 }, root).textContent = clock(bars[0].at);
        } else {
            svg("text", { x: left + plot / 2, y: (top + bottom) / 2 + 24, "text-anchor": "middle", stroke: "var(--bg-card)", "stroke-width": 6, "paint-order": "stroke" }, root).textContent = "Each caption becomes a bar here";
        }
        const old = box.querySelector("svg");
        if (old) old.remove();
        box.appendChild(root);

        $("lat-numbers").replaceChildren(...bars.slice().reverse().map((b) => {
            const tr = document.createElement("tr");
            [clock(b.at), b.total, ...LAT_STEPS.map(([k]) => b[k])].forEach((v) => {
                tr.appendChild(document.createElement("td")).textContent = v === null ? "—" : typeof v === "number" ? v.toFixed(1) : v;
            });
            return tr;
        }));
    }

    function showLatencyTip(b, x, width) {
        const tip = $("lat-tip"), rows = [];
        const row = (value, label, colour) => {
            const div = document.createElement("div"), strong = document.createElement("b");
            if (colour) {
                const key = document.createElement("i");
                key.style.background = `var(${colour})`;
                div.append(key);
            }
            strong.textContent = value.toFixed(1) + " s";
            div.append(strong, " " + label);
            rows.push(div);
        };
        row(b.total, "in all, said at " + clock(b.at));
        LAT_STEPS.forEach(([k, name, colour]) => { if (b[k] !== null) row(b[k], name, colour); });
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
                [s.session, s.median.toFixed(1) + " s", s.p90.toFixed(1) + " s", s.to_text.toFixed(1) + " s",
                 s.to_translation === null ? "—" : s.to_translation.toFixed(1) + " s", s.on_screen ? "screen" : "sent",
                 [s.speech_model, s.translation_model].filter(Boolean).join(" + ")].forEach((v) => {
                    tr.appendChild(document.createElement("td")).textContent = v;
                });
                return tr;
            });
            if (rows.length) body.replaceChildren(...rows);
            else body.innerHTML = '<tr><td colspan="7">No session has been timed yet.</td></tr>';
        } catch (err) { body.innerHTML = '<tr><td colspan="7">Could not read the sessions.</td></tr>'; }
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

