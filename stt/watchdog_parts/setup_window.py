"""First-run setup, with or without a window.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import logging
import os
import sys
import threading
import time

wd: Any = None


def _run_provisioning_headless(max_attempts=None):
    """Provision with retry+backoff (30s doubling, unbounded by default).
    Headless means unattended — an autostarted kiosk must self-heal from a
    transient failure (network blip mid-download, a prerequisite installed a
    minute later) instead of exiting and staying down until someone logs in.
    Steps are idempotent, so a retry resumes where it left off; the GUI path
    has its Retry button for the same purpose.

    The backoff ceiling depends on what failed. A dependency install that
    cannot resolve, or that fell back to a source build and could not compile
    it, will fail identically on the next attempt: those stretch to six hours
    rather than ten minutes, so a machine waiting on someone to install a
    toolchain still heals itself without re-running a doomed install 144 times
    a day.

    Only the first failure is reported, through _sentry_capture. Every log line
    here is a warning: an error record becomes a Sentry issue of its own, which
    duplicates the capture and, on retries, mints a fresh issue per attempt
    because the attempt number is in the message."""
    delay, attempt = 30, 0
    while True:
        attempt += 1
        try:
            wd.Provisioner(log=lambda m: logging.info(f"[SETUP] {m}")).run()
            return True
        except wd.UnsupportedPlatformError as e:
            # Permanent: retrying re-downloads and re-resolves every 10 minutes
            # forever on a machine that can never finish. Report once, give up,
            # and let main() park instead of exiting into a service restart.
            # warning: an error record is itself a Sentry issue, and the
            # capture below already reports this one.
            logging.warning(f"[SETUP] Cannot run on this computer: {e}")
            wd._sentry_capture(e)
            raise
        except Exception as e:
            permanent = wd._is_permanent_dep_failure(str(e))
            if attempt == 1:
                # warning: an error record is itself a Sentry issue, so logging
                # at error here filed every failure twice.
                logging.warning(f"[SETUP] Provisioning failed: {e}")
                wd._sentry_capture(e, fingerprint=wd._provision_fingerprint(e), level=wd._provision_level(e))
                hint = wd._newer_release_hint(str(e))
                if hint:
                    logging.warning(f"[SETUP] {hint}")
            else:
                logging.warning(f"[SETUP] Provisioning failed again (attempt {attempt}): {e}")
            if max_attempts is not None and attempt >= max_attempts:
                return False
            logging.info(f"[SETUP] Retrying in {delay}s...")
            time.sleep(delay)
            delay = min(delay * 2,
                        wd._RETRY_CAP_PERMANENT if permanent else wd._RETRY_CAP_TRANSIENT)


class ProvisionWindow:
    """First-run setup window: runs the Provisioner on a worker thread, streams
    its log into a text pane with a step label + progress bar, and offers
    Retry/Cancel on failure. Returns success via mainloop()."""

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk, scrolledtext
        import queue
        self._tk = tk
        self.root = tk.Tk()
        self.root.title(f"STT Setup v{wd.read_version()}")
        self.root.geometry("580x440")
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self.success = False
        self._set_icon()

        self._step = tk.Label(self.root, text="Preparing setup…", anchor="w",
                              font=("", 11, "bold"))
        self._step.pack(fill="x", padx=12, pady=(12, 4))
        self._bar = ttk.Progressbar(self.root, mode="indeterminate")
        self._bar.pack(fill="x", padx=12)
        self._logw = scrolledtext.ScrolledText(self.root, height=18, state="disabled",
                                                font=("monospace", 9))
        self._logw.pack(fill="both", expand=True, padx=12, pady=8)
        row = tk.Frame(self.root)
        row.pack(fill="x", padx=12, pady=(0, 12))
        self._retry = tk.Button(row, text="Retry", command=self._start, state="disabled")
        self._retry.pack(side="right", padx=4)
        tk.Button(row, text="Cancel", command=self._on_cancel).pack(side="right")

        self.root.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.root.after(120, self._pump)
        self._start()

    def _set_icon(self):
        try:
            icon = os.path.join(sys._MEIPASS if wd._FROZEN else  # type: ignore[attr-defined]
                                os.path.dirname(os.path.abspath(wd.__file__)), "icon.ico")
            if os.path.exists(icon):
                self.root.iconbitmap(icon)
        except Exception:
            pass

    def _emit(self, m):
        self._q.put(("log", m))

    def _start(self):
        self._retry.config(state="disabled")
        self._bar.start(12)

        def work():
            try:
                wd.Provisioner(log=self._emit).run()
                self._q.put(("done", True))
            except wd.UnsupportedPlatformError as e:
                # Retry is a slower version of the same failure — keep it disabled.
                self._q.put(("log", f"[ERROR] {e}"))
                self._q.put(("fatal", str(e)))
                wd._sentry_capture(e)
            except Exception as e:
                self._q.put(("log", f"[ERROR] {e}"))
                hint = wd._newer_release_hint(str(e))
                if hint:
                    self._q.put(("log", f"[SETUP] {hint}"))
                self._q.put(("done", False))
                # Same grouping as the headless path: an operator pressing
                # Retry five times must not mint five issues.
                wd._sentry_capture(e, fingerprint=wd._provision_fingerprint(e), level=wd._provision_level(e))

        threading.Thread(target=work, daemon=True).start()

    def _append(self, m):
        self._logw.config(state="normal")
        self._logw.insert("end", m + "\n")
        self._logw.see("end")
        self._logw.config(state="disabled")

    def _pump(self):
        try:
            while True:
                kind, payload = self._q.get_nowait()
                if kind == "log":
                    self._append(payload)
                    if payload.startswith("[") and "/" in payload[:6]:
                        self._step.config(text=payload.lstrip("[0123456789/] "))
                elif kind == "fatal":
                    self.success = False
                    self._bar.stop()
                    self._step.config(text="STT cannot run on this computer — see log below.")
                else:  # done
                    self.success = bool(payload)
                    self._bar.stop()
                    if self.success:
                        self._step.config(text="Setup complete — starting STT…")
                        self.root.after(700, self.root.destroy)
                    else:
                        self._step.config(text="Setup failed — see log below. Retry or Cancel.")
                        self._retry.config(state="normal")
        except Exception:
            pass
        self.root.after(150, self._pump)

    def _on_cancel(self):
        self.success = False
        self.root.destroy()

    def mainloop(self):
        self.root.mainloop()
        return self.success


def run_provisioning(use_gui):
    """Provision the runtime. GUI shows a progress window; headless logs to stdout.

    Raises UnsupportedPlatformError when this machine can never be provisioned."""
    if use_gui:
        try:
            return wd.ProvisionWindow().mainloop()
        except wd.UnsupportedPlatformError:
            raise
        except Exception as e:
            logging.warning(f"[SETUP] GUI unavailable ({e}); running headless setup")
    return wd._run_provisioning_headless()


def _park_unsupported(reason):
    """Idle forever after a permanent setup failure.

    Exiting would be worse than looping: the launchd plist and the systemd unit
    both restart the watchdog unconditionally, which turns a 10-minute retry
    loop into a ~10-second respawn loop. Staying alive and idle keeps one Sentry
    report, a quiet log, and no CPU."""
    logging.error(f"[SETUP] {reason}")
    logging.error("[SETUP] Setup cannot continue; idling. Uninstall STT or move "
                  "it to a supported computer.")
    while True:
        time.sleep(3600)
        logging.error(f"[SETUP] Still unable to run on this computer: {reason}")
