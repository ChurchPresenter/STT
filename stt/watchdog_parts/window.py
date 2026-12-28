"""The desktop window.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import json
import logging
import os
import sys
import threading
import webbrowser

wd: Any = None


class GuiWindow:
    def __init__(self, state, pm, updater, monitoring=False):
        import tkinter as tk
        from tkinter import messagebox
        self._tk = tk
        self._mb = messagebox
        self.state = state
        self.pm = pm
        self.updater = updater
        self._monitoring = monitoring
        self.root = tk.Tk()
        self._transcription_running = False
        # SOURCE commit at launch; if the checkout later advances (auto-update),
        # a watchdog restart would apply the newer code — surfaced on the button.
        self._launch_head = wd._source_head()
        self._restart_needed = False  # published by the daemon (monitor mode)
        self._set_icon()
        self._build_ui()
        self.root.after(500, self._poll)

    def _set_icon(self):
        try:
            icon_path = os.path.join(sys._MEIPASS if wd._FROZEN else  # type: ignore[attr-defined]
                                     os.path.dirname(os.path.abspath(wd.__file__)),
                                     "icon.ico")
            if os.path.exists(icon_path):
                self.root.iconbitmap(icon_path)
        except Exception:
            pass

    def _build_ui(self):
        tk = self._tk
        root = self.root
        root.title(f"STT v{wd.read_display_version()}")
        # Suppress Tk's auto-populated macOS menubar (File/Edit/…): this app
        # uses none of it. An empty menubar clears the stock entries; macOS
        # still provides the standard app menu (and its own Window/Help).
        root.config(menu=tk.Menu(root))
        root.resizable(False, False)
        # Fixed width, but let the height track the content (Tk sizes the window
        # to its packed widgets when no explicit height is forced) — otherwise a
        # hard-coded height clips the lower buttons as sections are added/shown.
        root.minsize(340, 1)

        pad = {"padx": 12, "pady": 4}

        # ── Web UI row ───────────────────────────────────────────────────────
        sf = tk.Frame(root)
        sf.pack(fill="x", **pad)
        tk.Label(sf, text="Web UI:", width=13, anchor="w").pack(side="left")
        self._status_lbl = tk.Label(
            sf, text="● Stopped", fg="red", font=("", 10, "bold")
        )
        self._status_lbl.pack(side="left", expand=True, anchor="w")
        if self._monitoring:
            tk.Label(sf, text="Daemon managed", fg="gray", font=("", 8)).pack(side="right")
            self._toggle_btn = None
        else:
            self._toggle_btn = tk.Button(
                sf, text="Start", width=10, command=self._on_toggle
            )
            self._toggle_btn.pack(side="right")

        # ── Transcription row ────────────────────────────────────────────────
        tf = tk.Frame(root)
        tf.pack(fill="x", **pad)
        tk.Label(tf, text="Transcription:", width=13, anchor="w").pack(side="left")
        self._transcription_lbl = tk.Label(
            tf, text="● Stopped", fg="red", font=("", 10, "bold")
        )
        self._transcription_lbl.pack(side="left", expand=True, anchor="w")
        self._transcription_btn = tk.Button(
            tf, text="Start", width=10, command=self._on_toggle_transcription,
            state="disabled"
        )
        self._transcription_btn.pack(side="right")

        tk.Frame(root, height=1, bg="#cccccc").pack(fill="x", padx=12, pady=4)

        # ── Getting started ─────────────────────────────────────────────────
        # A live checklist of the prerequisites for transcription to work:
        # server running → a model downloaded → a microphone selected. Each row
        # flips to green as its step is done; once all three pass the rows
        # collapse to a single "Ready" line so the checklist gets out of the way.
        tk.Label(root, text="── Getting started ──").pack()
        # Container holds this slot in the root's pack order; _refresh_checklist
        # swaps between the rows and the "Ready" line inside it so collapsing
        # never reorders the surrounding widgets.
        self._checklist_container = tk.Frame(root)
        self._checklist_container.pack(fill="x", padx=12, pady=(0, 2))
        self._checklist_frame = tk.Frame(self._checklist_container)
        self._checklist_frame.pack(fill="x")
        self._ready_lbl = tk.Label(
            self._checklist_container,
            text="✓ Ready — press Start under Transcription",
            fg="green", font=("", 9, "bold"),
        )  # packed/unpacked by _refresh_checklist when all steps pass

        def _step_row(text, action=None):
            row = tk.Frame(self._checklist_frame)
            row.pack(fill="x", pady=1)
            mark = tk.Label(row, text="☐", fg="red", width=2, font=("", 11))
            mark.pack(side="left")
            tk.Label(row, text=text, anchor="w").pack(side="left")
            if action:
                label, path = action
                tk.Button(
                    row, text=label, font=("", 8),
                    command=lambda p=path: self._on_open_browser(p),
                ).pack(side="right")
            return mark

        self._chk_server = _step_row("Start the web server")
        self._chk_model = _step_row("Download & select a model (faster-whisper recommended)", ("Model Manager", "/model-manager"))
        self._chk_mic = _step_row("Select a microphone", ("Settings", "/live-settings"))
        # Cache the disk/config-derived checks so _poll doesn't re-listdir every
        # second; recomputed on a counter tick or when config.json changes.
        self._checklist_tick = 0
        self._checklist_cfg_mtime = None
        self._model_ready = False
        self._mic_ready = False

        # ── Configuration ───────────────────────────────────────────────────
        tk.Label(root, text="── Configuration ──").pack()
        cf = tk.Frame(root)
        cf.pack(fill="x", **pad)

        tk.Label(cf, text="Port:", width=11, anchor="w").grid(
            row=0, column=0, sticky="w"
        )
        self._port_var = tk.StringVar()
        tk.Entry(cf, textvariable=self._port_var, width=14).grid(
            row=0, column=1, sticky="w"
        )

        tk.Label(cf, text="Password:", width=11, anchor="w").grid(
            row=1, column=0, sticky="w", pady=3
        )
        self._pass_var = tk.StringVar()
        tk.Entry(cf, textvariable=self._pass_var, width=14, show="•").grid(
            row=1, column=1, sticky="w"
        )

        tk.Label(cf, text="Channel:", width=11, anchor="w").grid(
            row=2, column=0, sticky="w"
        )
        self._chan_var = tk.StringVar(value="Main")
        tk.OptionMenu(cf, self._chan_var, "Main", "Stable").grid(
            row=2, column=1, sticky="w"
        )

        # Microphone: populated from the running server's /api/audio-devices;
        # saving on change goes through /api/config (sets the flag + hot-reloads).
        tk.Label(cf, text="Microphone:", width=11, anchor="w").grid(
            row=3, column=0, sticky="w", pady=3
        )
        self._mic_var = tk.StringVar(value="— start server —")
        self._mic_map = {}  # display label -> device_id
        self._mic_menu = tk.OptionMenu(cf, self._mic_var, self._mic_var.get())
        self._mic_menu.config(width=13, font=("", 9))
        self._mic_menu.grid(row=3, column=1, sticky="w")

        # Load current values without triggering the auto-save trace below.
        self._suppress_autosave = True
        self._reload_config()
        self._suppress_autosave = False

        # Auto-save whenever any field changes — no Save button needed.
        for _var in (self._port_var, self._pass_var, self._chan_var):
            _var.trace_add("write", self._on_config_change)

        tk.Label(
            root,
            text="Changes save automatically · port applies after restart",
            fg="gray",
            font=("", 8),
        ).pack(pady=(2, 0))
        bf = tk.Frame(root)
        bf.pack(pady=2)
        tk.Button(
            bf, text="Main Page", command=lambda: self._on_open_browser("/")
        ).pack(side="left", padx=2)
        tk.Button(
            bf, text="Settings", command=lambda: self._on_open_browser("/live-settings")
        ).pack(side="left", padx=2)
        tk.Button(
            bf, text="URL Builder", command=lambda: self._on_open_browser("/url-builder")
        ).pack(side="left", padx=2)
        # Two manual update actions: "Check for Updates" reports availability
        # without touching anything; "Update Now" applies it (idle-gated). A
        # client (monitor) window has no updater of its own, so its buttons
        # command the background daemon over the control-file channel instead.
        uf = tk.Frame(root)
        uf.pack(pady=2)
        self._check_btn = tk.Button(
            uf, text="Check for Updates", command=self._on_check_update
        )
        self._check_btn.pack(side="left", padx=2)
        self._update_now_btn = tk.Button(
            uf, text="Update Now", command=self._on_update_now
        )
        self._update_now_btn.pack(side="left", padx=2)

        # "Restart" applies a pulled update (reloads the watchdog + server, and
        # this window, from source). Hidden until a restart is actually needed;
        # the container holds its slot so showing it doesn't shift other widgets.
        self._restart_container = tk.Frame(root)
        self._restart_container.pack(fill="x")
        self._restart_wd_btn = tk.Button(
            self._restart_container, text="Restart", command=self._on_restart_watchdog
        )  # packed on demand by _refresh_checklist

        # Fully stop STT (server + background daemon). Closing the window only
        # hides it; this is how a user quits when it runs as a daemon.
        tk.Button(
            root, text="Quit STT", fg="#b00020", command=self._on_quit_stt
        ).pack(pady=(0, 2))

        tk.Frame(root, height=1, bg="#cccccc").pack(fill="x", padx=12, pady=4)

        _footer = tk.Frame(root)
        _footer.pack(fill="x", padx=12)
        self._check_lbl = tk.Label(
            _footer, text="Last check: —", fg="gray", font=("", 8)
        )
        self._check_lbl.pack(side="left")
        # Show both the installed app version and the running (auto-updated) code
        # version. They diverge once git-pull updates advance the source checkout
        # ahead of the installed .app/.exe; collapse to one when they match.
        _installed = wd.read_bundle_version()
        _running = wd.read_display_version()
        _ver_text = f"v{_running}" if _running == _installed else f"app v{_installed} · run v{_running}"
        tk.Label(
            _footer, text=_ver_text, fg="gray", font=("", 8)
        ).pack(side="right")
        self._result_lbl = tk.Label(root, text="", fg="gray", font=("", 9))
        self._result_lbl.pack()

    @staticmethod
    def _selected_model_downloaded(cfg):
        """True when the *currently selected* transcription model is on disk.

        Mirrors _selected_model_downloaded / ModelFactory._load_* in
        speech_to_text.py (the watchdog can't import the server), so this is
        'downloaded AND set' — a different downloaded model doesn't satisfy it.
        """
        model_cfg = cfg.get("model", {})
        mtype = model_cfg.get("type", "whisper")
        if mtype == "whisper":
            name = model_cfg.get("whisper", {}).get("model", "small")
            if model_cfg.get("backend", "whisper") == "faster-whisper":
                return os.path.isdir(os.path.join(wd.MODELS_DIR, f"faster-whisper-{name}"))
            if os.path.isdir(os.path.join(wd.MODELS_DIR, f"whisper-{name}")):
                return True
            return os.path.exists(os.path.expanduser(f"~/.cache/whisper/{name}.pt"))
        if mtype == "huggingface":
            model_id = model_cfg.get("huggingface", {}).get("model_id", "openai/whisper-tiny")
            return os.path.isdir(os.path.join(wd.MODELS_DIR, model_id.replace("/", "--")))
        if mtype == "custom":
            return os.path.exists(model_cfg.get("custom", {}).get("model_path", ""))
        return False

    @staticmethod
    def _mic_configured(cfg):
        """True when an audio input is configured. The system default ('default')
        counts — on a single-mic machine it's the only option, so requiring an
        explicit non-default pick was a dead-end. Only a truly empty value reads
        as 'no mic configured'. Mirrors _mic_explicitly_selected in the server.
        """
        audio = cfg.get("audio", {})
        return bool(audio.get("default_microphone")) or \
            bool(audio.get("default_microphone_name")) or \
            bool(audio.get("microphone_selected"))

    def _refresh_checklist(self, status):
        """Update the getting-started rows. Cheap config/HTTP-derived row 1 is
        refreshed every call; the disk/config-derived model + mic checks are
        recomputed only every 5th tick or when config.json changes."""
        self._checklist_tick += 1
        try:
            mtime = os.path.getmtime(wd.CONFIG_FILE)
        except OSError:
            mtime = None
        if (self._checklist_tick % 5 == 1) or mtime != self._checklist_cfg_mtime:
            self._checklist_cfg_mtime = mtime
            cfg = wd.load_config()
            self._model_ready = self._selected_model_downloaded(cfg)
            self._mic_ready = self._mic_configured(cfg)
            # Show the Restart button only when a restart would apply a pulled
            # update, hidden otherwise. Owner: the source advanced past what this
            # process launched with. Client: the daemon says it's behind, or this
            # frozen window is behind the pulled source (a window update waits).
            if self._restart_wd_btn.cget("text") != "Restarting…":
                if self._monitoring:
                    needs_restart = self._restart_needed
                    try:
                        if wd.read_version() != wd.read_bundle_version():
                            needs_restart = True
                    except Exception:
                        pass
                else:
                    cur = wd._source_head()
                    needs_restart = bool(self._launch_head) and bool(cur) and cur != self._launch_head
                if needs_restart and not self._restart_wd_btn.winfo_manager():
                    self._restart_wd_btn.pack(pady=(0, 2))
                elif not needs_restart and self._restart_wd_btn.winfo_manager():
                    self._restart_wd_btn.pack_forget()

        def _set(mark, ok):
            mark.config(text="☑" if ok else "☐", fg="green" if ok else "red")

        server_ok = status == "running"
        _set(self._chk_server, server_ok)
        _set(self._chk_model, self._model_ready)
        _set(self._chk_mic, self._mic_ready)

        # Grey out the transcription Start button until setup is complete. When
        # transcription is already active, always leave Stop clickable.
        if server_ok and not self._transcription_running:
            self._transcription_btn.config(
                state="normal" if (self._model_ready and self._mic_ready) else "disabled"
            )

        all_ok = server_ok and self._model_ready and self._mic_ready
        if all_ok and self._checklist_frame.winfo_manager():
            self._checklist_frame.pack_forget()
            self._ready_lbl.pack(fill="x")
        elif not all_ok and self._ready_lbl.winfo_manager():
            self._ready_lbl.pack_forget()
            self._checklist_frame.pack(fill="x")

    def _reload_config(self):
        cfg = wd.load_config()
        self._port_var.set(str(cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)))
        self._pass_var.set(
            cfg.get("web_server", {})
               .get("password_auth", {})
               .get("password", "")
        )
        ch = cfg.get("watchdog", {}).get("update_channel", "main")
        # Legacy 'beta' configs display (and save back) as Stable.
        self._chan_var.set({"beta": "Stable", "stable": "Stable"}.get(ch, "Main"))

    def _poll(self):
        cfg = wd.load_config()
        port = cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)
        # Is the web server actually serving yet?
        web_ok = False
        try:
            import urllib.request as _ur
            _ur.urlopen(f"http://127.0.0.1:{port}/api/transcription/status", timeout=1)
            web_ok = True
        except Exception:
            web_ok = False
        # Process-level status: the owner reads its own state; a client reads the
        # daemon's published status.
        if self._monitoring:
            proc = None
            try:
                with open(wd.WD_STATUS_FILE, encoding="utf-8") as f:
                    proc = json.load(f).get("status")
            except (OSError, ValueError):
                pass
        else:
            proc = self.state.get("status")
        # Derive the Web UI status, surfacing "starting" — the process is up but
        # the web server hasn't bound yet — between stopped and running.
        if web_ok:
            status = "running"
        elif proc in ("running", "starting"):
            status = "starting"
        elif proc in ("crashed", "updating", "stopped"):
            status = proc
        else:
            status = "stopped"
        colors = {
            "running": "green",
            "stopped": "red",
            "crashed": "orange",
            "starting": "#aaaa00",
            "updating": "#0066cc",
        }
        self._status_lbl.config(
            text=f"● {status.capitalize()}", fg=colors.get(status, "gray")
        )
        if self._toggle_btn:
            self._toggle_btn.config(
                text="Stop" if status == "running" else "Start"
            )

        # ── Transcription button ─────────────────────────────────────────────
        if status == "running":
            self._transcription_btn.config(state="normal")
            try:
                import urllib.request, json as _json
                cfg = wd.load_config()
                port = cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/transcription/status", timeout=1
                ) as r:
                    data = _json.loads(r.read())
                tstate = data.get("state", {})
                running = tstate.get("running", False)
                # "Starting" is its own thing here: during a model load `running`
                # is still false, and labelling that "Stopped" invited an operator
                # to press Start again on a worker already busy coming up.
                starting = tstate.get("status") == "starting"
                self._transcription_lbl.config(
                    text="● Starting" if starting else ("● Active" if running else "● Stopped"),
                    fg="orange" if starting else ("green" if running else "red"),
                )
                self._transcription_btn.config(
                    text="Stop" if (running or starting) else "Start"
                )
                self._transcription_running = running or starting
            except Exception:
                self._transcription_lbl.config(text="● Unknown", fg="gray")
        else:
            self._transcription_btn.config(state="disabled", text="Start")
            self._transcription_lbl.config(text="● Stopped", fg="red")
            self._transcription_running = False

        # Update status: the owner reads its own state; a client (monitor) reads
        # the status file the daemon publishes over the control channel.
        if self._monitoring:
            chk = res = None
            pending = False
            try:
                with open(wd.WD_STATUS_FILE, encoding="utf-8") as f:
                    _st = json.load(f)
                chk = _st.get("last_update_check")
                res = _st.get("last_update_result")
                pending = bool(_st.get("pending"))
                self._restart_needed = bool(_st.get("restart_needed"))
            except (OSError, ValueError):
                pass
        else:
            chk = self.state.get("last_update_check")
            res = self.state.get("last_update_result")
            pending = bool(self.updater._pending_update)
        if chk:
            self._check_lbl.config(text=f"Last check: {chk}")
        if res:
            # Colour the outcome so "up to date" reads as a clear success rather
            # than looking like nothing happened after a check.
            _rl = res.lower()
            if "up to date" in _rl:
                _fg = "green"
            elif "available" in _rl or "updated to" in _rl:
                _fg = "#0066cc"
            elif "fail" in _rl or "error" in _rl:
                _fg = "red"
            else:
                _fg = "gray"
            self._result_lbl.config(text=res, fg=_fg)
        # Update Now is clickable only when an update is actually available
        # (pending, from a manual check or the hourly scheduler); otherwise it's
        # disabled. Left alone while a click is in flight.
        if self._update_now_btn.cget("text") not in ("Updating…",):
            self._update_now_btn.config(
                text="Update Now ●" if pending else "Update Now",
                state="normal" if pending else "disabled",
            )

        self._refresh_checklist(status)

        # Populate the microphone dropdown once the server is up (it enumerates
        # devices via ffmpeg, so fetch only until we have the list).
        if status == "running" and not self._mic_map:
            self._refresh_mic_options()

        self.root.after(1000, self._poll)

    def _on_toggle(self):
        if self.pm.is_alive():
            threading.Thread(target=self.pm.stop, daemon=True).start()
        else:
            threading.Thread(target=self.pm.start, daemon=True).start()

    def _on_toggle_transcription(self):
        import urllib.request, urllib.error
        cfg = wd.load_config()
        port = cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)
        action = "stop" if self._transcription_running else "start"
        def _call():
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/transcription/{action}",
                    data=b"", method="POST"
                )
                urllib.request.urlopen(req, timeout=5)
            except Exception as e:
                logging.warning(f"[GUI] Transcription {action} failed: {e}")
        threading.Thread(target=_call, daemon=True).start()

    def _refresh_mic_options(self):
        """Fetch audio devices from the running server and fill the dropdown.
        Runs off the Tk thread (ffmpeg enumeration is slow); the menu is rebuilt
        back on the main thread via root.after."""
        if getattr(self, "_mic_fetching", False):
            return
        self._mic_fetching = True
        port = wd.load_config().get("web_server", {}).get("port", wd.DEFAULT_PORT)
        def _work():
            labels, mapping, current = [], {}, "default"
            try:
                import urllib.request, json as _json
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/audio-devices", timeout=3
                ) as r:
                    data = _json.loads(r.read())
                for d in (data.get("devices") or []):
                    name = d.get("name") or d.get("device_id") or "?"
                    label = f"{name} (Default)" if d.get("is_default") else name
                    mapping[label] = d.get("device_id") or "default"
                    labels.append(label)
                current = wd.load_config().get("audio", {}).get("default_microphone", "default")
            except Exception:
                pass
            finally:
                self._mic_fetching = False
            if labels:
                self.root.after(0, lambda: self._apply_mic_options(labels, mapping, current))
        threading.Thread(target=_work, daemon=True).start()

    def _apply_mic_options(self, labels, mapping, current):
        self._mic_map = mapping
        menu = self._mic_menu["menu"]
        menu.delete(0, "end")
        for label in labels:
            menu.add_command(label=label, command=lambda l=label: self._on_mic_change(l))
        sel = next((l for l, did in mapping.items() if did == current), None) or labels[0]
        self._mic_var.set(sel)  # programmatic set doesn't fire _on_mic_change

    def _on_mic_change(self, label):
        """Save the picked mic via /api/config (sets the flag + hot-reloads)."""
        self._mic_var.set(label)
        device_id = self._mic_map.get(label, "default")
        port = wd.load_config().get("web_server", {}).get("port", wd.DEFAULT_PORT)
        def _work():
            try:
                import urllib.request, json as _json
                body = _json.dumps({"audio": {"default_microphone": device_id}}).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/config", data=body, method="POST",
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)
                logging.info(f"[GUI] Microphone set to {device_id}")
            except Exception as e:
                logging.warning(f"[GUI] Saving microphone failed: {e}")
        threading.Thread(target=_work, daemon=True).start()

    def _send_wd_command(self, cmd):
        """Client (monitor) window: ask the background daemon to run an update
        action, since we have no updater/pm of our own."""
        try:
            with open(wd.WD_CMD_FILE, "w", encoding="utf-8") as f:
                f.write(cmd)
        except OSError as e:
            logging.warning(f"[GUI] Could not send '{cmd}' to daemon: {e}")

    def _on_check_update(self):
        """Check for an available update and report it — never applies."""
        self._check_btn.config(state="disabled", text="Checking…")
        # Immediate acknowledgment; _poll replaces it with the colour-coded
        # outcome (e.g. green "Up to date …") once the check finishes.
        self._result_lbl.config(text="Checking for updates…", fg="gray")
        if self._monitoring:
            self._send_wd_command("check")
            self.root.after(4000, lambda: self._check_btn.config(
                state="normal", text="Check for Updates"))
            return
        def _run():
            try:
                self.updater.check_for_update()  # sets last_update_result + _pending_update
            finally:
                self.root.after(0, lambda: self._check_btn.config(
                    state="normal", text="Check for Updates"))
        threading.Thread(target=_run, daemon=True).start()

    def _on_update_now(self):
        """Check and apply immediately (idle-gated so it never interrupts a run)."""
        # Idle-gate on the client side too: don't ask the daemon to update while
        # a transcription is running.
        if self._transcription_running:
            self._result_lbl.config(text="Transcription running — stop it to update")
            return
        self._update_now_btn.config(state="disabled", text="Updating…")
        if self._monitoring:
            self._send_wd_command("update")
            self.root.after(6000, lambda: self._update_now_btn.config(
                state="normal", text="Update Now"))
            return
        def _run():
            try:
                self.updater.check_for_update()
                self.updater.apply_pending_update()  # may restart the process
            finally:
                self.root.after(0, lambda: self._update_now_btn.config(
                    state="normal", text="Update Now"))
        threading.Thread(target=_run, daemon=True).start()

    def _on_restart_watchdog(self):
        """Restart to apply a pulled update — reloads the watchdog, server, and
        this window from source (keeping the app icon via the in-process load)."""
        if self._transcription_running and not self._mb.askyesno(
            "Restart",
            "This stops transcription briefly and restarts STT to apply the "
            "update. Continue?",
        ):
            return
        self._restart_wd_btn.config(state="disabled", text="Restarting…")
        if self._monitoring:
            # Ask the daemon to restart itself (reloads watchdog + restarts the
            # server from updated source), then re-run this window so its code
            # updates too. Re-exec ends the Tk loop, which is expected.
            self._send_wd_command("restart")
            threading.Thread(target=lambda: wd._relaunch_watchdog(None), daemon=True).start()
            return
        # Owner window: re-exec restarts the watchdog, server, and this window.
        threading.Thread(target=lambda: wd._relaunch_watchdog(self.pm), daemon=True).start()

    def _on_quit_stt(self):
        """Fully stop STT (server + background daemon), not just close the window."""
        if not self._mb.askyesno(
            "Quit STT",
            "Stop STT completely?\n\nThis stops transcription and the background "
            "service. Re-open STT from Applications to start it again.",
        ):
            return
        if self._monitoring:
            # The daemon owns the process/LaunchAgents; ask it to quit, then close
            # this client window (the daemon also boots out the control-window agent).
            self._send_wd_command("quit")
            self.root.destroy()
            return
        # Owner window: stop everything from here.
        threading.Thread(target=lambda: wd._quit_watchdog(self.pm), daemon=True).start()

    def _on_config_change(self, *_args):
        """Trace callback: persist config whenever a field changes."""
        if getattr(self, "_suppress_autosave", False):
            return
        self._persist_config()

    def _persist_config(self):
        try:
            port = int(self._port_var.get())
        except ValueError:
            # Half-typed / empty port entry: skip silently and save once it's a
            # valid number, so auto-save never writes a partial value or nags.
            return
        cfg = wd.load_config()
        if "web_server" not in cfg:
            cfg["web_server"] = {}
        cfg["web_server"]["port"] = port
        if "password_auth" not in cfg["web_server"]:
            cfg["web_server"]["password_auth"] = {}
        cfg["web_server"]["password_auth"]["password"] = self._pass_var.get()
        if "watchdog" not in cfg:
            cfg["watchdog"] = {}
        cfg["watchdog"]["update_channel"] = (
            "stable" if self._chan_var.get() == "Stable" else "main"
        )
        wd.save_config(cfg)

    def _on_open_browser(self, path="/"):
        cfg = wd.load_config()
        port = cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)
        webbrowser.open(f"http://127.0.0.1:{port}{path}")

    def mainloop(self):
        self.root.mainloop()
