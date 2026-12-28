"""Running the server, and starting it again when it crashes.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import logging
import os
import signal
import subprocess
import threading
import time

wd: Any = None


class WatchdogState:
    def __init__(self):
        self._lock = threading.Lock()
        self.status = "stopped"          # "starting"|"running"|"stopped"|"crashed"|"updating"
        self.process = None              # subprocess.Popen | None
        self.consecutive_crashes = 0
        self.last_update_check = ""
        self.last_update_result = ""
        self.stop_requested = False      # set True on watchdog shutdown

    def get(self, attr):
        with self._lock:
            return getattr(self, attr)

    def set(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)


class ProcessManager:
    def __init__(self, state, no_restart_event):
        self.state = state
        self._no_restart = no_restart_event   # set = don't auto-restart on exit
        self._python = wd.get_python_bin()
        self._log_fh = None
        # One start at a time: the crash thread, the updater and the control
        # channel all call start(), and a second one closes the log handle the
        # first is about to hand to Popen.
        self._start_lock = threading.Lock()
        # Windows job object binding the server's whole tree; see stt/win_job.py.
        # Unbound on POSIX, where start_new_session + killpg already do this.
        self._job = wd._win_job.JobResult(None, False)

    def start(self):
        with self._start_lock:
            return self._start_locked()

    def _start_locked(self):
        with self.state._lock:
            if self.state.process and self.state.process.poll() is None:
                logging.warning("[PM] STT is already running")
                return False

        self._no_restart.clear()   # allow crash recovery once running
        log_path = os.path.join(wd.LOG_DIR, "stt.log")
        try:
            if self._log_fh:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
            # Bound stt.log across restarts (the worker holds it open via Popen
            # while running, so rotate now that the old handle is closed).
            wd._rotate_if_large(log_path, max_bytes=10_000_000, backups=5)
            self._log_fh = open(log_path, "a", encoding="utf-8")
            # Resolve the venv python fresh (provisioning may have created it after
            # this manager was constructed). Always run the real script from SOURCE.
            self._python = wd.get_python_bin()
            cmd = [self._python, wd.STT_SCRIPT]
            # Keep DATA and SOURCE separate for the worker, and expose any
            # provisioned ffmpeg (DATA_DIR/bin) so audio_capture's bare 'ffmpeg' resolves.
            env = dict(os.environ)
            env["STT_DATA_DIR"] = wd.DATA_DIR
            env["STT_MANAGED"] = "1"  # tells the server it's watchdog-managed (skip its own git self-update)
            env["PYTHONUNBUFFERED"] = "1"
            # UTF-8 mode: the worker's config/templates and its transcription
            # output are UTF-8 (Cyrillic phrase lists and captions), but Windows
            # defaults every open() and non-console stdout to cp1252, which
            # can't even decode bytes like 0x81 (field crash on 26.1.146, and
            # a latent UnicodeEncodeError for any printed Cyrillic caption).
            # stt.log is opened as UTF-8 above, so worker output stays coherent.
            env["PYTHONUTF8"] = "1"
            # Full augmented PATH (not just DATA_DIR/bin): the worker starts
            # with this as its own environment, so provisioned ffmpeg AND
            # git (MinGit / fresh installs) resolve inside it — git_describe
            # display and any VCS pip installs need git on the worker's PATH.
            env["PATH"] = wd._augmented_path()
            proc = subprocess.Popen(
                cmd,
                cwd=wd.SOURCE_DIR,
                env=env,
                # stdin pipe = graceful-shutdown channel: stop() writes
                # 'shutdown' and the worker runs the same teardown its POSIX
                # signal handler does. Windows offers no cross-process SIGTERM,
                # so without this every stop was a TerminateProcess mid-write.
                stdin=subprocess.PIPE,
                stdout=self._log_fh,
                stderr=self._log_fh,
                close_fds=not wd.IS_WINDOWS,
                creationflags=wd._CREATE_NO_WINDOW,
                # POSIX: give the worker its own session/process group (setsid) so
                # stop() can sweep the entire tree — the multiprocessing spawn
                # workers and their resource_tracker — with one killpg. Without
                # this a non-graceful kill (e.g. an update mid-transcription)
                # orphans those children to init, where they linger across
                # restarts and leak memory. No-op on Windows.
                start_new_session=not wd.IS_WINDOWS,
            )
            # Windows has no process groups to sweep, so bind the server and
            # everything it spawns into a job that dies when we close its handle.
            # Without it, terminating the server orphans its multiprocessing
            # children — measured in the field at four strays holding ~1.1 GB,
            # one with a Whisper model still resident. See stt/win_job.py.
            self._job = wd._win_job.bind_process_tree(proc.pid)
            if wd.IS_WINDOWS and not self._job.bound:
                logging.warning(f"[PM] Could not bind STT to a job object "
                                f"({self._job.error}); its children may outlive it")
            self.state.set(process=proc, status="running", consecutive_crashes=0)
            logging.info(f"[PM] STT started (PID {proc.pid})")
            return True
        except Exception as e:
            # A policy block on this machine (STT-2X) is the operator's to fix;
            # at error it becomes a Sentry issue nobody can act on in the code.
            if wd._environment_problem(e):
                logging.warning(f"[PM] Failed to start STT: {e} — {wd._environment_problem(e)}")
            else:
                logging.error(f"[PM] Failed to start STT: {e}")
            self.state.set(status="stopped")
            return False

    def stop(self, timeout=15, graceful_timeout=10):
        with self.state._lock:
            proc = self.state.process

        if proc is None or proc.poll() is not None:
            self.state.set(status="stopped", process=None)
            return True

        self._no_restart.set()   # tell crash thread this stop is intentional
        logging.info(f"[PM] Stopping STT (PID {proc.pid})...")
        # Capture the POSIX process-group id while the worker is still alive, so
        # after teardown we can sweep any multiprocessing children that outlived
        # the main process (see the killpg at the end of stop()).
        pgid = None
        if not wd.IS_WINDOWS:
            try:
                pgid = os.getpgid(proc.pid)  # type: ignore[attr-defined]  # guarded by IS_WINDOWS
            except (ProcessLookupError, OSError):
                pgid = None
        # Graceful first: ask over the stdin channel (the only cross-process
        # "signal" Windows has; the worker runs its normal shutdown handler and
        # exits cleanly — no mid-write cuts to the DB/backup files). Escalate
        # to terminate (SIGTERM on POSIX — same handler), then kill.
        try:
            assert proc.stdin is not None  # stdin=PIPE in start()
            proc.stdin.write(b"shutdown\n")
            proc.stdin.flush()
            proc.wait(timeout=graceful_timeout)
            logging.info("[PM] STT shut down gracefully")
        except Exception:
            if proc.poll() is None:
                logging.warning("[PM] Graceful shutdown not answered; terminating...")
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                logging.warning("[PM] STT did not stop in time, killing...")
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass

        # Best-effort: clean up orphaned ffmpeg subprocesses
        try:
            if wd.IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/IM", "ffmpeg.exe"],
                    capture_output=True, timeout=5, creationflags=wd._CREATE_NO_WINDOW,
                )
            else:
                subprocess.run(
                    ["pkill", "-f", r"ffmpeg.*pipe:1"],
                    capture_output=True, timeout=5,
                )
        except Exception:
            pass

        # POSIX: sweep the worker's whole process group so any surviving
        # multiprocessing spawn workers + resource_tracker die with it instead
        # of orphaning to init. Guarded so we never signal the watchdog's own
        # group (would only happen if start_new_session didn't take effect).
        if pgid is not None:
            try:
                if pgid != os.getpgid(0):  # type: ignore[attr-defined]
                    # POSIX-only process-group kill; pgid is None on Windows,
                    # so this block never runs there.
                    os.killpg(pgid, signal.SIGKILL)  # type: ignore[attr-defined]
            except (ProcessLookupError, OSError):
                pass

        # Windows equivalent of the killpg above: closing the job handle kills
        # everything still in it, children included.
        if wd._win_job.release(self._job):
            logging.info("[PM] Job object closed; any surviving children went with it")
        self._job = wd._win_job.JobResult(None, False)

        self.state.set(process=None, status="stopped")
        logging.info("[PM] STT stopped")
        return True

    def is_alive(self):
        with self.state._lock:
            p = self.state.process
        return p is not None and p.poll() is None


class CrashRecoveryThread(threading.Thread):
    def __init__(self, state, pm, no_restart_event, crash_reporter=None):
        super().__init__(daemon=True, name="CrashRecovery")
        self.state = state
        self.pm = pm
        self._no_restart = no_restart_event
        self._crash_reporter = crash_reporter

    def run(self):
        last_proc = None
        while not self.state.get("stop_requested"):
            with self.state._lock:
                proc = self.state.process

            if proc is None or proc is last_proc:
                time.sleep(0.5)
                continue

            last_proc = proc
            start_time = time.monotonic()
            returncode = proc.wait()     # blocks until the process exits
            elapsed = time.monotonic() - start_time

            # Intentional stop (pm.stop() sets _no_restart) or shutdown
            if self._no_restart.is_set() or self.state.get("stop_requested"):
                continue

            # The server asked to be restarted (the web UI's Restart button): start it
            # again now — no backoff, no crash count, no crash report.
            if returncode == wd.RESTART_EXIT_CODE:
                logging.info(f"[CR] STT asked to be restarted (code {returncode}); restarting now")
                self.pm.start()
                continue

            # Clean exit — don't restart
            if returncode == 0:
                self.state.set(status="stopped")
                logging.info("[CR] STT exited cleanly (code 0)")
                continue

            # Crash — apply backoff then restart
            if elapsed >= wd.STABLE_RUN_THRESHOLD:
                self.state.set(consecutive_crashes=0)

            with self.state._lock:
                n = self.state.consecutive_crashes + 1
                self.state.consecutive_crashes = n

            delay = wd.BACKOFF[min(n - 1, len(wd.BACKOFF) - 1)]
            logging.warning(
                f"[CR] STT crashed (code {returncode}), "
                f"restarting in {delay}s (crash #{n})"
            )
            self.state.set(status="crashed")
            if self._crash_reporter:
                self._crash_reporter.report(returncode, n)

            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                if self._no_restart.is_set() or self.state.get("stop_requested"):
                    break
                time.sleep(0.1)
            else:
                self.pm.start()
