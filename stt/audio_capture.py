"""
Audio capture module using ffmpeg backend only.
PyAudio/ALSA dependencies have been removed - ffmpeg handles everything.
"""

import collections
import re
import subprocess
import threading
import time
import sys
import os
from queue import Queue
from typing import Callable, Optional
from datetime import datetime

from stt.caption_latency import TimedQueue

# select.select() doesn't work on pipes on Windows - only on sockets
_IS_WINDOWS = sys.platform.startswith('win')
if not _IS_WINDOWS:
    import select

# The worker runs windowless on Windows, so every ffmpeg spawn (capture start,
# backup-split restarts, device probes) would flash its own console window
# without this. 0 off-Windows: safe to pass unconditionally.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def parse_asound_cards(content, deprioritize_markers=None):
    """Parse /proc/asound/cards content into a device list.

    deprioritize_markers: lowercase substrings matched against the card
    id/description; matching cards are never flagged as is_default.
    """
    import re

    deprioritize_markers = [m.lower() for m in (deprioritize_markers or [])]
    devices: "list[dict]" = []

    # Parse card entries (format: " N [ID]: TYPE - NAME")
    # Match lines like " 0 [NVidia         ]: HDA-Intel - HDA NVidia"
    card_pattern = r'^\s*(\d+)\s+\[([^\]]+)\]\s*:\s+([^-]+)\s*-\s*(.+)$'

    for line in content.split('\n'):
        match = re.match(card_pattern, line)
        if match:
            card_num = match.group(1).strip()
            card_id = match.group(2).strip()
            card_desc = match.group(4).strip()

            # Use card description as the display name
            display_name = f'{card_desc}'

            # Use plughw instead of hw for better format compatibility
            # plughw handles automatic format/rate conversion
            is_deprioritized = any(
                m in card_id.lower() or m in card_desc.lower()
                for m in deprioritize_markers
            )
            devices.append({
                'name': f'plughw:{card_num},0',
                'index': len(devices),
                'display_name': display_name,
                'card_id': card_id,
                'is_deprioritized': is_deprioritized,
                'is_default': False,
            })

    # Pick the default after enumerating all cards: prefer the
    # first non-deprioritized device, else fall back to the
    # first device. (Selecting in-loop left no default when the
    # first card was deprioritized.)
    if devices:
        default_dev = next(
            (d for d in devices if not d['is_deprioritized']),
            devices[0],
        )
        default_dev['is_default'] = True
    for d in devices:
        d.pop('is_deprioritized', None)
    return devices


#: Lines ffmpeg always prints at startup. Skipped when quoting stderr back to
#: the operator: the reason a device would not open is the last thing said, and
#: the build banner is 2 KB of noise in front of it.
#: ("--" catches the configure flags that continue the "configuration:" line;
#: "lib" the per-library version lines.)
_FFMPEG_BANNER_PREFIXES = (
    "ffmpeg version", "built with", "configuration:", "--", "lib",
)


def is_ffmpeg_noise(line):
    """True for a startup line that says nothing about why a device failed.

    ffmpeg opens with ~2 KB of build banner and then repeats a `size=... time=...`
    progress line for the rest of the session. Neither belongs in an operator's
    error message; the reason a device would not open is the last real thing said
    before it exited.
    """
    stripped = line.strip()
    if not stripped:
        return True
    return stripped.startswith(_FFMPEG_BANNER_PREFIXES) or stripped.startswith("size=")


#: ffmpeg tags most lines with the component and a heap address, e.g.
#: "[in#0 @ 0x8b6c10000] Error opening input: ...". The address changes every run
#: and means nothing to a reader, so it is stripped before the line is shown.
#:
#: The "0x" is optional because only Unix builds print it: on Windows the same
#: tag reads "[in#0 @ 000002375ec46e00]", bare hex. Requiring the prefix left the
#: address in the operator's message on the one platform this filtering was
#: written for, and the tests could not see it — every fixture was Unix-shaped.
_FFMPEG_TAG = re.compile(r"^\[[^\]]*@\s*(?:0x)?[0-9a-f]+\]\s*", re.IGNORECASE)


def strip_ffmpeg_tag(line):
    """Drop ffmpeg's "[component @ ADDR] " prefix from one line."""
    return _FFMPEG_TAG.sub("", line.strip())


def summarise_ffmpeg_error(lines, max_lines=3, max_chars=300):
    """The last few meaningful lines ffmpeg wrote, as one sentence.

    ffmpeg says exactly why a device would not open — "Error opening input:
    Input/output error", "Device or resource busy" — and that text was going
    only to the log as [DEBUG-TS-STDERR], never to the operator, who got a
    generic "no data" instead. Pure so the filtering is testable without a
    subprocess.

    Repeats are collapsed: ffmpeg routinely reports one fault two or three times
    as it unwinds, and three copies of the same sentence reads like three faults.
    """
    seen = set()
    meaningful = []
    for line in lines:
        if is_ffmpeg_noise(line):
            continue
        text = strip_ffmpeg_tag(line)
        if text and text not in seen:
            seen.add(text)
            meaningful.append(text)
    return "; ".join(meaningful[-max_lines:])[:max_chars]


def normalise_exit_code(returncode):
    """The exit code as a reader would recognise it, on any platform.

    Windows reports a process's full 32-bit exit code, so ffmpeg failing with -5
    arrives as 4294967291; Unix truncates the same exit to 251. Ten digits match
    nothing an operator can search for and read like a corrupted number, so a
    value in the negative half of the 32-bit range is folded back to the signed
    form it was before Windows widened it.

    Left alone otherwise: a plain 1 or 251 is already what the platform means.
    """
    if returncode is None:
        return None
    if isinstance(returncode, int) and 0x80000000 <= returncode <= 0xFFFFFFFF:
        return returncode - 0x100000000
    return returncode


def _open_failure_message(returncode, detail):
    """One sentence for a device that never produced audio.

    The device name is deliberately absent: the only caller wraps this in
    "Failed to open audio device <name>: ...", and naming it twice made the
    message read like two stacked errors.
    """
    text = "ffmpeg exited before producing any audio"
    returncode = normalise_exit_code(returncode)
    if returncode is not None:
        text += f" (exit code {returncode})"
    return f"{text}: {detail}" if detail else (
        f"{text}; the device may not exist, or may be in use by another application")


def ffmpeg_input_args(device_name: Optional[str], platform: Optional[str] = None) -> list:
    """The ffmpeg input arguments that open `device_name` on this platform.

    A path to an existing file is played back at real-time pace (file-playback
    mode, for testing). Shared by the transcription capture and the
    high-quality listening capture (stt/hq_audio.py) so the two always open a
    device the same way.
    """
    if device_name and os.path.isfile(device_name):
        return ['-re', '-i', device_name]
    platform = platform or sys.platform
    if platform.startswith('linux'):
        # Linux: ALSA (or the PulseAudio/PipeWire ALSA plugin)
        return ['-f', 'alsa', '-i', device_name or 'default']
    if platform == 'darwin':
        return ['-f', 'avfoundation', '-i', f':{device_name}' if device_name else ':0']
    if platform.startswith('win'):
        return ['-f', 'dshow', '-i', f'audio={device_name}' if device_name else 'audio=Microphone']
    raise RuntimeError(f"Unsupported platform: {platform}")


class FFmpegAudioCapture:
    """Audio capture using ffmpeg - reliable cross-platform audio backend"""

    def __init__(self, sample_rate=16000, chunk_duration=1.0, device_name=None, backup_dir=None, filename_format=None, filename_prefix=None, ts_enabled=True, open_timeout=5.0,
                 hq_format=None, on_hq_chunk=None):
        self.sample_rate = sample_rate
        # Full-quality listening branch (stt/hq_audio.py): (sample_rate, channels) and a
        # callback that must never block. It is one more output of this same ffmpeg,
        # written to an extra pipe, so the device is opened once — a second open of an
        # ALSA plughw: device fails with "Device or resource busy". Windows cannot pass
        # an extra pipe to a child, so it keeps hq_audio.HqCapture's second open.
        self.hq_format = hq_format if (hq_format and on_hq_chunk and not _IS_WINDOWS) else None
        self._on_hq_chunk = on_hq_chunk
        self.chunk_duration = chunk_duration
        self.chunk_size = int(sample_rate * chunk_duration)
        self.device_name = device_name
        self.process = None
        self.thread = None
        self.running = False
        # How long start() waits for ffmpeg to prove it opened the device (first
        # chunk of data) before giving up on treating a later failure as an open
        # failure. Overridable so tests don't have to sleep multiple seconds.
        self.open_timeout = open_timeout
        # Signaled once the capture thread has EITHER produced its first chunk of
        # real audio OR demonstrated the device could not be opened (Popen raised,
        # or ffmpeg exited before sending any data). start() waits briefly on this
        # so an open failure reaches the caller's fallback loop instead of the
        # unconditional "[OK] Audio initialized successfully" it used to log —
        # Popen/_get_ffmpeg_command()/every open error used to live entirely
        # inside the background thread with no way back to the caller.
        self._open_event = threading.Event()
        self._open_error = None
        # Last lines ffmpeg wrote to stderr, kept by the logging thread below so
        # an open failure can quote the reason rather than only "no data". Bounded
        # because a session's worth of progress lines must not accumulate; a deque
        # is used for the same reason it is thread-safe here — append and iteration
        # from two threads without a lock.
        self._stderr_tail: collections.deque = collections.deque(maxlen=40)
        # Wall-clock (time.monotonic()) of the last chunk pulled from ffmpeg's
        # stdout; None until the first chunk arrives. Lets a caller tell "silent
        # but still recording" (muted/unplugged mic) from "recording normally"
        # without threading a callback through the whole transcription pipeline.
        self.last_data_at = None
        # True while the existing 10s-no-data auto-restart (below) is active;
        # cleared as soon as data resumes. The caller-visible half of a retry
        # that was previously invisible outside the log file.
        self.is_stalled = False
        # Serialises every change of self.process between the capture thread and
        # stop(). Without it a stalled-stream respawn landing during teardown wrote
        # its handle into self.process just as stop() nulled it — leaving an ffmpeg
        # nobody held, still writing its .ts file long after the session ended. Seen
        # on a Windows box where a model download starved the capture stream.
        self._process_lock = threading.Lock()
        self.data_queue = None  # Queue for compatibility with speech_recognition interface
        # Uppercase attributes for compatibility with speech_recognition interface
        self.SAMPLE_RATE = sample_rate
        self.SAMPLE_WIDTH = 2  # 16-bit = 2 bytes per sample
        # Buffer flush support for phrase timeout
        self._flush_event = threading.Event()
        # Set when a played FILE reaches EOF (never for a mic) so the consumer
        # can auto-stop the session at end of file.
        self.playback_finished = threading.Event()
        # Audio backup file path (for power-fail recovery)
        self.backup_file = None
        # Track how many .ts files have been created this session (for split detection)
        self._ts_file_count = 0
        # Whether .ts backup is enabled
        self.ts_enabled = ts_enabled
        # Filename format from config (default: %Y-%m-%d_%H%M%S)
        self.filename_format = filename_format if filename_format else "%Y-%m-%d_%H%M%S"
        # Filename prefix from config (default: empty)
        self.filename_prefix = filename_prefix if filename_prefix else ""
        # Use provided backup_dir or default to _AUTOMATIC_BACKUP with date path
        if backup_dir and ts_enabled:
            self.backup_dir = backup_dir
        elif ts_enabled:
            # Default: _AUTOMATIC_BACKUP/YYYY/MM (same as full session audio)
            # Use local timezone for path
            # Use APP_DIR from main module if available, else fallback to script dir
            _app_dir = getattr(sys.modules.get('speech_to_text'), 'APP_DIR', None) or os.path.dirname(os.path.abspath(__file__))
            base_dir = os.path.join(_app_dir, "_AUTOMATIC_BACKUP")
            date_path = datetime.now().astimezone().strftime("%Y/%m")
            self.backup_dir = os.path.join(base_dir, date_path)
        else:
            self.backup_dir = None

        # Debug: Log initialization settings
        if self.ts_enabled:
            print(f"[DEBUG-TS-INIT] Backup dir: {self.backup_dir}", flush=True)
            print(f"[DEBUG-TS-INIT] Filename format: {self.filename_format}, prefix: '{self.filename_prefix}'", flush=True)
        else:
            print("[DEBUG-TS-INIT] .ts backup DISABLED", flush=True)

    def flush_buffer(self):
        """Signal capture thread to flush any remaining buffered audio data.

        Called when phrase timeout triggers to ensure partial audio chunks
        get sent to the queue immediately (padded with silence if needed).
        """
        self._flush_event.set()

    def _signal_eof_if_file(self):
        """Mark end-of-stream, but only when the source is a played FILE.

        ffmpeg only closes stdout (empty read) at a file's natural end; a mic
        stream never ends this way, and a mic's transient ffmpeg death must
        trigger a restart, not a session stop — so this is gated on the source
        being an on-disk file, exactly as file-playback mode is selected.
        """
        if self.device_name and os.path.isfile(self.device_name):
            self.playback_finished.set()

    def _get_ffmpeg_command(self, hq_fd=None):
        """Build ffmpeg command for the current platform with optional MPEG-TS backup.

        With ``hq_fd`` (and ``hq_format``), one more branch of the same capture is
        written as s16le PCM to that inherited file descriptor."""
        import sys

        # Create backup directory and generate timestamped filename (only if ts_enabled)
        if self.ts_enabled:
            os.makedirs(self.backup_dir, exist_ok=True)
            # Use local timezone for timestamp (astimezone() gets system local time)
            timestamp = datetime.now().astimezone().strftime(self.filename_format)
            # Build filename: {timestamp}_{prefix}.ts or {timestamp}.ts
            if self.filename_prefix:
                self.backup_file = os.path.join(self.backup_dir, f"{timestamp}_{self.filename_prefix}.ts")
            else:
                self.backup_file = os.path.join(self.backup_dir, f"{timestamp}.ts")

            self._ts_file_count += 1
            print(f"[DEBUG-TS-FILE] Created backup path: {self.backup_file}", flush=True)
            if self._ts_file_count > 1:
                print(f"[DEBUG-TS-SPLIT] *** WARNING: THIS IS BACKUP FILE #{self._ts_file_count} - RECORDING HAS BEEN SPLIT ***", flush=True)

        input_args = ffmpeg_input_args(self.device_name)
        convert = ['-ar', str(self.sample_rate), '-ac', '1']  # mono
        if hq_fd is not None and self.hq_format:
            hq_rate, hq_channels = self.hq_format
            outputs = [['-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1']]
            if self.ts_enabled:
                outputs.append(['-c:a', 'mp2', '-b:a', '128k', '-f', 'mpegts', str(self.backup_file)])
            # flush_packets: hand each packet over at once instead of in ~170 ms pipe-buffer lumps
            outputs.append(['-ar', str(hq_rate), '-ac', str(hq_channels), '-c:a', 'pcm_s16le',
                            '-flush_packets', '1', '-f', 's16le', f'pipe:{hq_fd}'])
            labels = [f'[a{i + 1}]' for i in range(len(outputs))]
            cmd = ['ffmpeg', '-y', *input_args, *convert,
                   '-filter_complex', f'[0:a]asplit={len(outputs)}{"".join(labels)}']
            for label, out in zip(labels, outputs):
                cmd += ['-map', label, *out]
        elif self.ts_enabled:
            # Split audio: raw PCM to stdout, MP2 to MPEG-TS file
            # MPEG-TS requires a proper codec (mp2) for power-fail recovery
            cmd = [
                'ffmpeg', '-y', *input_args, *convert,
                '-filter_complex', '[0:a]asplit=2[a1][a2]',
                '-map', '[a1]', '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1',
                '-map', '[a2]', '-c:a', 'mp2', '-b:a', '128k', '-f', 'mpegts', self.backup_file,
            ]
        else:
            cmd = ['ffmpeg', '-y', *input_args, *convert, '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1']

        print(f"[DEBUG-TS-CMD] FFmpeg command: {' '.join(cmd)}", flush=True)
        return cmd

    # --- full-quality branch ---------------------------------------------------
    def _open_hq_pipe(self):
        """(read, write) ends for the full-quality branch, or (None, None) without one."""
        if not self.hq_format:
            return None, None
        return os.pipe()

    @staticmethod
    def _hq_popen_kwargs(hq_w):
        return {"pass_fds": (hq_w,)} if hq_w is not None else {}

    @staticmethod
    def _close_fds(*fds):
        for fd in fds:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _start_hq_reader(self, hq_r, hq_w):
        """Close our copy of the write end (so ffmpeg's exit reaches the reader as EOF)
        and drain the read end on its own thread."""
        if hq_r is None:
            return
        self._close_fds(hq_w)
        threading.Thread(target=self._read_hq, args=(hq_r,), name="audio-hq-reader", daemon=True).start()

    def _read_hq(self, fd):
        """Read the full-quality branch until ffmpeg exits, in whole 100 ms chunks.

        This thread never waits on anything but the pipe: if it stopped reading, ffmpeg
        would block on the full pipe and stall the transcription output with it. The
        callback is expected to drop chunks nobody is taking rather than wait."""
        from stt.hq_audio import Chunker, chunk_bytes
        assert self.hq_format is not None  # only started when the branch exists
        chunker = Chunker(chunk_bytes(*self.hq_format))
        failed = False
        try:
            while True:
                data = os.read(fd, 65536)
                if not data:
                    return
                for chunk in chunker.feed(data):
                    try:
                        self._on_hq_chunk(chunk)
                    except Exception as e:  # never let a listener problem stop the drain
                        if not failed:
                            print(f"[AUDIO-HQ] chunk handler error: {e}", flush=True)
                            failed = True
        except OSError:
            pass
        finally:
            self._close_fds(fd)

    def _capture_loop(self, callback):
        """Main capture loop running in a separate thread"""
        # Debug tracking variables
        bytes_received_total = 0
        last_debug_time = time.time()

        try:
            hq_r, hq_w = self._open_hq_pipe()
            cmd = self._get_ffmpeg_command(hq_fd=hq_w)
            print(f"[FFMPEG] Starting audio capture: {' '.join(cmd)}")

            # Start ffmpeg process
            try:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=self.chunk_size * 2,  # 16-bit samples
                    creationflags=_CREATE_NO_WINDOW,
                    **self._hq_popen_kwargs(hq_w),
                )
            except OSError as e:
                print(f"[FFMPEG] Failed to start ffmpeg: {e}", flush=True)
                self._close_fds(hq_r, hq_w)
                self._open_error = e
                self._open_event.set()
                return
            self._start_hq_reader(hq_r, hq_w)

            print(f"[DEBUG-TS-START] FFmpeg started, PID: {self.process.pid}", flush=True)
            print(f"[DEBUG-TS-START] Backup file target: {self.backup_file}", flush=True)

            # Start thread to capture stderr for debugging. It also keeps the last
            # few lines, because ffmpeg states the reason a device would not open
            # ("Error opening input: Input/output error", "Device or resource
            # busy") and that text used to reach the log only — an operator whose
            # device failed got a generic "no data" and no way to tell why.
            def log_stderr():
                try:
                    for line in self.process.stderr:
                        decoded = line.decode(errors="replace").strip()
                        if decoded:
                            self._stderr_tail.append(decoded)
                            print(f"[DEBUG-TS-STDERR] {decoded}", flush=True)
                except Exception as e:
                    print(f"[DEBUG-TS-STDERR] Error reading stderr: {e}", flush=True)
            stderr_thread = threading.Thread(target=log_stderr, daemon=True)
            stderr_thread.start()

            bytes_per_chunk = self.chunk_size * 2  # 16-bit = 2 bytes per sample
            timeout_count = 0
            buffer = b''  # Buffer for accumulating partial reads

            # Windows: select() doesn't work on pipes, use a threaded reader instead
            pipe_queue = None
            pipe_eof = None
            reader_thread = None

            def _pipe_reader(stdout, q, eof_event):
                """Read from pipe in a blocking thread, push data to queue"""
                try:
                    while True:
                        data = stdout.read(bytes_per_chunk)
                        if not data:
                            break
                        q.put(data)
                except (OSError, ValueError):
                    pass
                finally:
                    eof_event.set()

            if _IS_WINDOWS:
                pipe_queue = Queue()
                pipe_eof = threading.Event()
                reader_thread = threading.Thread(
                    target=_pipe_reader,
                    args=(self.process.stdout, pipe_queue, pipe_eof),
                    daemon=True,
                )
                reader_thread.start()
            else:
                # Unix: use select() + non-blocking I/O for efficient pipe reading
                # Unix-only; the Windows branch above uses a reader thread. mypy on
                # a Windows runner cannot narrow on the _IS_WINDOWS constant.
                os.set_blocking(self.process.stdout.fileno(), False)  # type: ignore[attr-defined]

            def _restart_ffmpeg():
                """Kill and restart ffmpeg, returns new buffer (empty bytes).

                Does nothing once stop() has been called. A respawn racing teardown
                is how a session left an orphan behind: stop() terminates the process
                it can see and sets self.process to None, and a Popen landing in
                between wrote a handle into a field that was about to be cleared —
                after which nothing held the new ffmpeg and it kept appending to its
                .ts file indefinitely. Both sides wait up to 2s on a terminate, so
                the window is seconds wide, not microseconds.
                """
                nonlocal cmd, pipe_queue, pipe_eof, reader_thread
                if not self.running:
                    return b''
                old_backup_file = self.backup_file
                print(f"[DEBUG-TS-RESTART] Old backup file: {old_backup_file}", flush=True)
                if old_backup_file and os.path.exists(old_backup_file):
                    print(f"[DEBUG-TS-RESTART] Old backup file size: {os.path.getsize(old_backup_file)} bytes", flush=True)
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                hq_r, hq_w = self._open_hq_pipe()
                cmd = self._get_ffmpeg_command(hq_fd=hq_w)
                print(f"[DEBUG-TS-SPLIT] *** BACKUP FILE SPLIT DUE TO TIMEOUT *** Old: {old_backup_file} -> New: {self.backup_file}", flush=True)
                print(f"[FFMPEG] Restarting: {' '.join(cmd)}", flush=True)
                with self._process_lock:
                    # Re-checked under the lock: stop() may have run while the old
                    # process was being terminated above, and spawning here would
                    # then create exactly the orphan this guard exists to prevent.
                    if not self.running:
                        print("[DEBUG-TS-RESTART] Stopping — not respawning ffmpeg", flush=True)
                        self._close_fds(hq_r, hq_w)
                        return b''
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            bufsize=self.chunk_size * 2,
                            creationflags=_CREATE_NO_WINDOW,
                            **self._hq_popen_kwargs(hq_w),
                        )
                    except OSError:
                        self._close_fds(hq_r, hq_w)
                        raise
                    self.process = proc
                self._start_hq_reader(hq_r, hq_w)
                # Everything below reads the local handle, not self.process: stop()
                # may null the field the moment the lock is released, and the reader
                # this sets up still has to be attached to the process just spawned.
                print(f"[DEBUG-TS-RESTART] New FFmpeg PID: {proc.pid}", flush=True)
                if _IS_WINDOWS:
                    pipe_queue = Queue()
                    pipe_eof = threading.Event()
                    reader_thread = threading.Thread(
                        target=_pipe_reader,
                        args=(proc.stdout, pipe_queue, pipe_eof),
                        daemon=True,
                    )
                    reader_thread.start()
                else:
                    os.set_blocking(proc.stdout.fileno(), False)  # type: ignore[attr-defined]
                return b''

            while self.running:
                # --- Wait for data with timeout ---
                if _IS_WINDOWS:
                    # Windows: pull from threaded reader queue
                    try:
                        data = pipe_queue.get(timeout=2.0)
                        has_data = True
                    except Exception:
                        data = None
                        has_data = False
                    if not has_data and pipe_eof.is_set() and pipe_queue.empty():
                        rc = self.process.poll()
                        print(f"[DEBUG-TS-DIED] FFmpeg pipe closed, exit code: {rc}", flush=True)
                        self._signal_open_failure(rc)
                        break
                else:
                    # Unix: use select to wait for data with timeout
                    try:
                        ready, _, _ = select.select([self.process.stdout], [], [], 2.0)  # type: ignore[type-var]  # stdout=PIPE at start()
                    except (ValueError, OSError) as e:
                        print(f"[FFMPEG] Select error: {e}", flush=True)
                        break
                    has_data = bool(ready)
                    data = None

                if not has_data:
                    # Timeout - check if process is still alive
                    timeout_count += 1
                    print(f"[DEBUG-TS-TIMEOUT] No data for {timeout_count * 2}s, process poll: {self.process.poll()}", flush=True)
                    if self.process.poll() is not None:
                        print(f"[DEBUG-TS-DIED] FFmpeg died with exit code: {self.process.returncode}", flush=True)
                        if self.backup_file and os.path.exists(self.backup_file):
                            print(f"[DEBUG-TS-DIED] Backup file size at death: {os.path.getsize(self.backup_file)} bytes", flush=True)
                        else:
                            print(f"[DEBUG-TS-DIED] WARNING: Backup file does not exist: {self.backup_file}", flush=True)
                        self._signal_open_failure(self.process.returncode)
                        break
                    if timeout_count >= 5:  # 10 seconds of no data
                        print(f"[DEBUG-TS-RESTART] Restarting FFmpeg after {timeout_count * 2}s timeout", flush=True)
                        self.is_stalled = True
                        buffer = _restart_ffmpeg()
                        timeout_count = 0
                    continue

                # Data available - read it
                timeout_count = 0  # Reset timeout counter
                try:
                    if _IS_WINDOWS:
                        # data already read from queue above
                        if not data:
                            print("[FFMPEG] No more audio data (EOF)", flush=True)
                            self._signal_eof_if_file()
                            self._signal_open_failure(self.process.poll())
                            break
                    else:
                        data = os.read(self.process.stdout.fileno(), bytes_per_chunk)
                        if not data:
                            # This — not the poll() branch above — is where a
                            # device that failed to open actually lands on Unix:
                            # select() reports a closed pipe as *readable*, so the
                            # read returns b'' long before any select timeout.
                            print("[FFMPEG] No more audio data (EOF)", flush=True)
                            self._signal_eof_if_file()
                            self._signal_open_failure(self.process.poll())
                            break
                    if not self._open_event.is_set():
                        self._open_event.set()  # first real data => device opened successfully
                    self.last_data_at = time.monotonic()
                    self.is_stalled = False
                    buffer += data
                    bytes_received_total += len(data)

                    # Periodic debug logging (every 10 seconds)
                    if time.time() - last_debug_time > 10:
                        print(f"[DEBUG-TS-DATA] Total bytes received: {bytes_received_total}, buffer: {len(buffer)}", flush=True)
                        if self.backup_file and os.path.exists(self.backup_file):
                            ts_size = os.path.getsize(self.backup_file)
                            print(f"[DEBUG-TS-DATA] Backup file size: {ts_size} bytes ({ts_size/1024:.1f} KB)", flush=True)
                        else:
                            print(f"[DEBUG-TS-DATA] WARNING: Backup file not found: {self.backup_file}", flush=True)
                        last_debug_time = time.time()
                except BlockingIOError:
                    # No data available right now despite select saying ready
                    continue
                except OSError as e:
                    print(f"[FFMPEG] Read error: {e}", flush=True)
                    break

                # Process complete chunks from buffer
                while len(buffer) >= bytes_per_chunk:
                    audio_data = buffer[:bytes_per_chunk]
                    buffer = buffer[bytes_per_chunk:]

                    # If using queue mode (for compatibility with speech_recognition)
                    if self.data_queue is not None:
                        self.data_queue.put(audio_data)
                    else:
                        # Convert to numpy array (lazy import: numpy is a runtime
                        # dep the test/CI environment doesn't install)
                        import numpy as np
                        audio_array = np.frombuffer(audio_data, dtype=np.int16)
                        # Call the callback with the audio data
                        callback(audio_array)

                # Check if flush was requested (phrase timeout triggered)
                if self._flush_event.is_set():
                    self._flush_event.clear()
                    print(f"[DEBUG-TS-FLUSH] Flush triggered, buffer: {len(buffer)} bytes", flush=True)
                    if len(buffer) > 0 and self.data_queue is not None:
                        # Pad partial buffer with silence to make a full chunk
                        padding_needed = bytes_per_chunk - len(buffer)
                        padded_chunk = buffer + b'\x00' * padding_needed
                        original_size = len(buffer)
                        buffer = b''
                        self.data_queue.put(padded_chunk)
                        print(f"[FFMPEG] Flushed {original_size} bytes (padded with {padding_needed} bytes of silence)", flush=True)

        except Exception as e:
            print(f"[FFMPEG] Error in capture loop: {e}", flush=True)
            import traceback
            traceback.print_exc()
            if not self._open_event.is_set():
                self._open_error = e
                self._open_event.set()
        finally:
            if self.process:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            # Backstop: whatever else happened, start() must not block its full
            # timeout on a thread that has already ended without ever reporting
            # in (e.g. an exception before the first Popen attempt).
            self._signal_open_failure(None, fallback="audio capture thread exited before producing data")

    def start(self, callback: Optional[Callable] = None):
        """Start capturing audio

        Args:
            callback: Optional callback function. If None, uses queue mode (set data_queue first)
        """
        print("[DEBUG-TS-START] Starting audio capture", flush=True)
        print(f"[DEBUG-TS-START] Device: {self.device_name}, Sample rate: {self.sample_rate}", flush=True)

        # Reset file count for new session
        self._ts_file_count = 0
        self.playback_finished.clear()
        self._open_event.clear()
        self._open_error = None
        self._stderr_tail.clear()
        self.last_data_at = None
        self.is_stalled = False

        if self.running:
            raise RuntimeError("Already capturing")

        # If no callback provided, we must have a queue
        if callback is None and self.data_queue is None:
            raise RuntimeError("Either callback or data_queue must be set")

        # Log existing backup files
        if self.backup_dir and os.path.exists(self.backup_dir):
            ts_files = [f for f in os.listdir(self.backup_dir) if f.endswith('.ts')]
            if ts_files:
                print(f"[AUDIO BACKUP] Found {len(ts_files)} existing backup files in {self.backup_dir}")

        self.running = True
        # daemon so a reader that fails to join within stop()'s timeout (e.g.
        # ffmpeg not closing the pipe cleanly) doesn't linger across start/stop
        # cycles holding process/pipe references.
        self.thread = threading.Thread(target=self._capture_loop, args=(callback if callback else lambda x: None,), daemon=True)
        self.thread.start()

        print("[DEBUG-TS-START] Capture thread started", flush=True)

        self._wait_for_open_or_raise()

        # Log the backup file location
        if self.backup_file:
            print(f"[AUDIO BACKUP] Recording to: {self.backup_file}")

    def _signal_open_failure(self, returncode, fallback=None):
        """Record that the device never produced audio, and release start().

        No-op once the open has been decided: after the first chunk of real audio
        this is a mid-session ffmpeg death (handled by the restart path), not an
        open failure, and after an earlier failure the first cause is the useful
        one.

        Called from every path that ends the capture loop without data, so the
        message an operator sees is the same wherever the failure was noticed —
        it used to depend on which branch happened to catch it, and the branch
        that catches it on Unix set nothing at all.
        """
        if self._open_event.is_set():
            return
        process = self.process
        # ffmpeg can close stdout a moment before it exits; waiting briefly gets a
        # real exit code, and gives the stderr thread time to see ffmpeg's last
        # word. Bounded, and only ever reached on this path.
        try:
            if process is not None and process.poll() is None:
                process.wait(timeout=0.5)
        except Exception:
            pass
        try:
            rc = process.poll() if process is not None else returncode
        except Exception:
            rc = returncode
        if rc is None:
            rc = returncode
        detail = summarise_ffmpeg_error(list(self._stderr_tail))
        if detail or rc is not None or not fallback:
            self._open_error = RuntimeError(_open_failure_message(rc, detail))
        else:
            self._open_error = self._open_error or RuntimeError(fallback)
        self._open_event.set()

    def _wait_for_open_or_raise(self):
        """Block until the capture thread reports open success/failure, or give up.

        Split out from start() so the decision (raise / don't raise / how long to
        wait) is testable without a real ffmpeg subprocess or capture thread —
        those stay out of unit-test scope, but this contract is the actual fix
        for a bad device silently reporting "[OK]".
        """
        opened = self._open_event.wait(timeout=self.open_timeout)
        if opened and self._open_error is not None:
            self.running = False
            err = self._open_error
            self._open_error = None
            raise RuntimeError(f"Failed to open audio device {self.device_name!r}: {err}") from err

    def stop(self):
        """Stop capturing audio"""
        print("[DEBUG-TS-STOP] Stopping audio capture", flush=True)
        if self.backup_file:
            if os.path.exists(self.backup_file):
                size = os.path.getsize(self.backup_file)
                print(f"[DEBUG-TS-STOP] Final backup file size: {size} bytes ({size/1024:.1f} KB)", flush=True)
            else:
                print(f"[DEBUG-TS-STOP] WARNING: Backup file missing: {self.backup_file}", flush=True)

        # Cleared before anything is terminated, and read by _restart_ffmpeg under
        # the same lock, so the capture thread cannot decide to respawn after this.
        self.running = False

        # Terminate ffmpeg process first (before joining thread)
        with self._process_lock:
            process, self.process = self.process, None
        if process:
            pid = process.pid
            print(f"[DEBUG-TS-STOP] Terminating ffmpeg process PID={pid}", flush=True)
            try:
                process.terminate()
                try:
                    process.wait(timeout=2)
                    print("[DEBUG-TS-STOP] ffmpeg process terminated gracefully", flush=True)
                except subprocess.TimeoutExpired:
                    print("[DEBUG-TS-STOP] ffmpeg not responding, sending SIGKILL", flush=True)
                    process.kill()
                    try:
                        process.wait(timeout=2)
                        print("[DEBUG-TS-STOP] ffmpeg process killed", flush=True)
                    except subprocess.TimeoutExpired:
                        # Last resort: use os.kill with SIGKILL
                        print(f"[DEBUG-TS-STOP] Force killing via os.kill({pid}, 9)", flush=True)
                        try:
                            os.kill(pid, 9)  # SIGKILL
                        except ProcessLookupError:
                            print("[DEBUG-TS-STOP] Process already dead", flush=True)
                        except Exception as e:
                            print(f"[DEBUG-TS-STOP] os.kill failed: {e}", flush=True)
            except Exception as e:
                print(f"[DEBUG-TS-STOP] Error terminating ffmpeg: {e}", flush=True)

        # Now join the capture thread
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                print("[DEBUG-TS-STOP] WARNING: Capture thread still alive after join timeout", flush=True)

        # Backstop: if the thread was mid-respawn when stop() ran, or did not finish
        # within the join, a process may have appeared after the terminate above.
        # Nothing else will ever hold it, so it is killed here rather than left to
        # keep writing its .ts file for the rest of the machine's uptime.
        with self._process_lock:
            stray, self.process = self.process, None
        if stray:
            print(f"[DEBUG-TS-STOP] Killing ffmpeg spawned during teardown PID={stray.pid}",
                  flush=True)
            try:
                stray.kill()
                stray.wait(timeout=2)
            except Exception as e:
                print(f"[DEBUG-TS-STOP] Could not kill respawned ffmpeg: {e}", flush=True)

        print("[DEBUG-TS-STOP] Audio capture stopped", flush=True)
        if self._ts_file_count > 1:
            print(f"[DEBUG-TS-SPLIT] *** SESSION HAD {self._ts_file_count} BACKUP FILES (recording was split {self._ts_file_count - 1} time(s)) ***", flush=True)

    @staticmethod
    def list_devices(deprioritize_markers=None):
        """List available audio devices using ffmpeg

        deprioritize_markers: optional list of lowercase substrings matched against
        the card name/description; matching cards are never flagged as is_default.
        """
        import sys
        import os

        deprioritize_markers = [m.lower() for m in (deprioritize_markers or [])]

        try:
            if sys.platform.startswith('linux'):
                devices = []

                # Method 1: Check /proc/asound/cards (most reliable)
                if os.path.exists('/proc/asound/cards'):
                    try:
                        with open('/proc/asound/cards', 'r') as f:
                            content = f.read()
                        devices = parse_asound_cards(content, deprioritize_markers)
                    except Exception as e:
                        print(f"[FFMPEG] Error reading /proc/asound/cards: {e}")

                # Method 2: Try arecord if available
                if not devices:
                    try:
                        cmd = ['arecord', '-L']
                        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False,
                                creationflags=_CREATE_NO_WINDOW)
                        for line in result.stdout.split('\n'):
                            line = line.strip()
                            if line and not line.startswith(' '):
                                devices.append({
                                    'name': line,
                                    'index': len(devices),
                                    'display_name': line,
                                    'card_id': '',
                                    'is_default': len(devices) == 0
                                })
                    except FileNotFoundError:
                        pass  # arecord not available

                # Add default devices if nothing found
                if not devices:
                    devices.append({
                        'name': 'default',
                        'index': 0,
                        'display_name': 'Default Audio Device',
                        'card_id': '',
                        'is_default': True
                    })
                    devices.append({
                        'name': 'plughw:0,0',
                        'index': 1,
                        'display_name': 'Hardware Device 0',
                        'card_id': '',
                        'is_default': False
                    })

                return devices

            elif sys.platform == 'darwin':
                # List macOS devices
                cmd = ['ffmpeg', '-f', 'avfoundation', '-list_devices', 'true', '-i', '']
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False,
                                creationflags=_CREATE_NO_WINDOW)
                # Parse ffmpeg output for audio devices
                # Each audio device line looks like:
                #   [AVFoundation indev @ 0x...] [0] Built-in Microphone
                # Splitting on '] ' gives: ['[prefix', '[0', 'Built-in Microphone']
                devices: "list[dict]" = []
                in_audio_section = False
                for line in result.stderr.split('\n'):
                    if 'AVFoundation audio devices' in line:
                        in_audio_section = True
                        continue
                    if 'AVFoundation video devices' in line:
                        in_audio_section = False
                        continue
                    if in_audio_section and '] [' in line:
                        parts = line.split('] ')
                        if len(parts) >= 3:
                            # parts[1] is '[N' — extract the index
                            try:
                                idx = int(parts[1].lstrip('['))
                            except ValueError:
                                idx = len(devices)
                            # parts[2:] is the device name (rejoin in case name contained '] ')
                            display_name = '] '.join(parts[2:]).strip()
                            # The ffmpeg command builder prepends ':' to make ':N' for avfoundation
                            device_id = str(idx)
                            devices.append({
                                'name': device_id,
                                'display_name': display_name,
                                'index': idx,
                                'is_default': idx == 0,
                            })
                return devices

            elif sys.platform.startswith('win'):
                # List Windows devices. encoding/errors are explicit: text=True alone
                # decodes with the console's ANSI codepage, which mangles non-ASCII
                # device names into mojibake that can never match on the way back in.
                cmd = ['ffmpeg', '-list_devices', 'true', '-f', 'dshow', '-i', 'dummy']
                result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=5, check=False,
                                creationflags=_CREATE_NO_WINDOW)
                devices: list = []
                # Index into `devices` of the audio device the last line belonged
                # to, so a following "Alternative name" line (dshow's disambiguator
                # for two devices sharing a display name) attaches to it. Reset to
                # None on every other line so a video device's alternative name
                # (also emitted by dshow) can never attach to the wrong entry.
                last_audio_idx = None
                for line in result.stderr.split('\n'):
                    if 'Alternative name' in line:
                        if last_audio_idx is not None:
                            start = line.find('"')
                            end = line.find('"', start + 1)
                            if start != -1 and end != -1:
                                devices[last_audio_idx]['alt_name'] = line[start+1:end]
                        last_audio_idx = None
                        continue
                    if '"' in line and 'audio' in line.lower():
                        # Extract device name from quotes
                        start = line.find('"')
                        end = line.find('"', start + 1)
                        if start != -1 and end != -1:
                            name = line[start+1:end]
                            # dshow has no separate short id the way ALSA's card_id
                            # is; the quoted name is the only stable identifier, so
                            # it doubles as card_id for resolve_device_by_name.
                            #
                            # is_default is False for every device, deliberately.
                            # dshow enumerates in driver order and reports nothing
                            # about which input Windows actually defaults to —
                            # that lives behind Core Audio's
                            # IMMDeviceEnumerator::GetDefaultAudioEndpoint, which
                            # we have no way to call. Flagging the first device
                            # instead put "(Default)" beside a name picked at
                            # random, on the first-run screen where an operator is
                            # deciding which microphone to trust. Selecting
                            # nothing is the same behaviour minus the false claim:
                            # a <select> already shows its first option, and the
                            # saved device overrides this anyway.
                            devices.append({
                                'name': name,
                                'index': len(devices),
                                'display_name': name,
                                'card_id': name,
                                'alt_name': None,
                                'is_default': False,
                            })
                            last_audio_idx = len(devices) - 1
                            continue
                    last_audio_idx = None
                return devices

        except Exception as e:
            print(f"[FFMPEG] Error listing devices: {e}")
            return []

    @staticmethod
    def resolve_device_by_name(saved_name, devices=None):
        """Find the device matching saved_name (case-insensitive).

        Two passes, and the order is the point. An exact match wins outright,
        because substring matching cannot tell apart two devices that share a
        prefix — and Windows hands out names like that routinely:

            "Microphone (USB Audio Device)"
            "Microphone (USB Audio Device) #2"

        Searching by substring alone, the saved "#2" matches the shorter name
        (its own name contains the other's), and the saved shorter name matches
        "#2" (it is a substring of it) — so whichever the operator picked, the
        answer depended on enumeration order and was wrong half the time. The
        substring pass is kept as a fallback because an ALSA card_id genuinely is
        a fragment of the fuller description it is saved from.
        """
        if not saved_name:
            return None
        if devices is None:
            devices = FFmpegAudioCapture.list_devices()
        needle = saved_name.strip().lower()
        if not needle:
            return None

        def fields(dev):
            # alt_name is dshow's own disambiguator ("@device_cm_{GUID}\wave_{GUID}"),
            # which is what tells two identically-named mics apart when even the
            # display names are equal. Only exact matching is meaningful for it.
            return (
                (dev.get('card_id') or '').lower(),
                (dev.get('display_name') or '').lower(),
                (dev.get('alt_name') or '').lower(),
            )

        for dev in devices:
            if needle in (f for f in fields(dev) if f):
                return dev

        for dev in devices:
            card_id, disp, _alt = fields(dev)
            # `card_id in needle` only means something when card_id is non-empty —
            # otherwise it's `'' in needle`, true of every string, which made every
            # saved device name resolve to devices[0] on the platforms that leave
            # card_id unset (Windows, until it was populated; macOS still).
            if needle in card_id or needle in disp or (card_id and card_id in needle):
                return dev
        return None


def list_audio_devices(deprioritize_markers=None):
    """List available audio devices using ffmpeg"""
    return FFmpegAudioCapture.list_devices(deprioritize_markers=deprioritize_markers)


def resolve_audio_device_by_name(saved_name, devices=None):
    return FFmpegAudioCapture.resolve_device_by_name(saved_name, devices)


def selected_device(saved_id: str, saved_name: str, devices: list) -> tuple:
    """(device name to show as chosen, saved name that is not connected).

    The settings page must show the input the recorder will open, and the recorder goes by
    name: ``plughw:N,0`` numbers move between reboots. Showing the stale number put another
    card in the list, and saving the page then recorded from it. A saved input that is not
    connected is reported rather than replaced, for the same reason.
    """
    if saved_id and os.path.isfile(saved_id):
        return saved_id, None
    if saved_name:
        found = resolve_audio_device_by_name(saved_name, devices)
        return (found["name"], None) if found else (None, saved_name)
    return (saved_id if any(d.get("name") == saved_id for d in devices) else None), None


def name_to_save(chosen_id: str, devices: list) -> Optional[str]:
    """The name to keep for a newly chosen input, or None to leave the saved one alone.

    Numbers move (``plughw:N,0`` on Linux, ``N`` on a Mac), so the name is what finds it again.
    Choosing the default clears it: a name left behind would keep winning."""
    if chosen_id == "default":
        return ""
    found = next((d for d in devices if d.get("name") == chosen_id), None)
    return (found.get("card_id") or found.get("display_name") or None) if found else None


def create_compatible_audio_source(device_name=None, sample_rate=16000, backup_dir=None, filename_format=None, filename_prefix=None, ts_enabled=True,
                                   hq_format=None, on_hq_chunk=None, chunk_duration=1.0):
    """
    Create an audio source compatible with the existing queue-based transcription system.

    Args:
        device_name: Audio device name (None for default)
        sample_rate: Sample rate in Hz (default 16000)
        backup_dir: Directory for MPEG-TS backup files (None for default _AUTOMATIC_BACKUP/YYYY/MM)
        filename_format: strftime format for backup filenames (None for default %Y-%m-%d_%H%M%S)
        filename_prefix: Optional prefix for backup filenames (None for no prefix)
        ts_enabled: Whether to enable .ts backup (default True)
        hq_format: (sample_rate, channels) of the full-quality listening branch, or None
        on_hq_chunk: Non-blocking callback for each 100 ms full-quality chunk
        chunk_duration: Seconds of audio in each queued piece

    Returns:
        A source object with SAMPLE_WIDTH attribute and a data queue that can be used
        for audio capture using ffmpeg.
    """
    source = FFmpegAudioCapture(
        sample_rate=sample_rate,
        chunk_duration=chunk_duration,
        device_name=device_name,
        backup_dir=backup_dir,
        filename_format=filename_format,
        filename_prefix=filename_prefix,
        ts_enabled=ts_enabled,
        hq_format=hq_format,
        on_hq_chunk=on_hq_chunk,
    )
    source.data_queue = TimedQueue()
    return source
