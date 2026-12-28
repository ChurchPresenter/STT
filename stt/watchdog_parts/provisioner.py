"""Installing the server and what it needs on a new machine.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
import datetime
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from typing import Any, ClassVar

wd: Any = None


class Provisioner:
    """Builds the local runtime on first launch: uv, Python, git, ffmpeg, source
    checkout, venv, and dependencies. Each step is idempotent and retriable; the
    marker is only written once every step has succeeded. `log` is a callback
    (message) -> None used by both the GUI pane and headless logging."""

    # Ordered (label, method-name) — drives the "Step k/N" display.
    STEPS: ClassVar[list] = [
        ("Checking disk space",        "_step_disk"),
        ("Installing uv",              "_step_uv"),
        ("Installing Python",          "_step_python"),
        ("Installing git",             "_step_git"),
        ("Installing ffmpeg",          "_step_ffmpeg"),
        ("Downloading application",     "_step_source"),
        ("Creating environment",       "_step_venv"),
        ("Installing dependencies",    "_step_deps"),
    ]

    def __init__(self, log=None):
        self.log = log or (lambda m: logging.info(m))
        self._uv = None  # resolved uv path
        # Extra env for uv python/venv steps; set when the managed-Python store
        # is relocated to UV_PYTHON_FALLBACK_DIR (see _step_python).
        self._uv_env = None
        # Absolute path of a salvaged interpreter (untrusted-mount recovery);
        # when set, _step_venv pins `uv venv --python` to it.
        self._uv_python = None

    # -- orchestration -------------------------------------------------------

    def run(self):
        """Run every step in order. Raises ProvisionError on the first failure."""
        self._preflight()
        total = len(self.STEPS)
        for i, (label, meth) in enumerate(self.STEPS, 1):
            self.log(f"[{i}/{total}] {label}...")
            getattr(self, meth)()
        self._write_marker()
        self.log("Setup complete.")

    def _preflight(self):
        """Refuse a machine that can never finish setup, before anything is
        downloaded. Deliberately not a ninth STEP: the "[k/8]" labels the GUI
        parses stay stable, and this has to run ahead of uv/Python/git/ffmpeg
        and the source checkout, which are minutes of work on the way to a
        failure that was knowable at launch."""
        reason = wd._unsupported_platform_reason()
        if reason:
            raise wd.UnsupportedPlatformError(reason)

    def _write_marker(self):
        try:
            os.makedirs(wd.DATA_DIR, exist_ok=True)
            with open(wd.PROVISION_MARKER, "w", encoding="utf-8") as f:
                json.dump({
                    "version": wd.read_version(),
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "gpu": self._has_nvidia(),
                    "source_dir": wd.SOURCE_DIR,
                }, f, indent=2)
        except OSError as e:
            self.log(f"[WARN] Could not write provision marker: {e}")

    # -- process helper ------------------------------------------------------

    def _run(self, cmd, desc=None, check=True, timeout=3600, extra_env=None):
        """Run a subprocess, streaming stdout to the log callback.

        git and uv act on the checkout, so under a root service they run as its owner
        first and as root only if that fails (stt/owner_exec). Everything else — sudo,
        brew, winget, installers — runs as this process always has.
        """
        if desc:
            self.log(f"  $ {desc}")
        env = dict(os.environ)
        env["PATH"] = wd._augmented_path()
        if extra_env:
            env.update(extra_env)
        tool = os.path.basename(str(cmd[0])).lower()
        owner = (wd._owner_exec.foreign_owner(wd.SOURCE_DIR)
                 if tool in ("git", "uv") and os.path.isdir(wd.SOURCE_DIR) else None)
        if owner is not None:
            wd._owner_exec.reclaim(wd.SOURCE_DIR, owner)
            code = self._run_once(cmd, False, timeout, env, wd._owner_exec.owner_popen_kwargs(owner, env))
            if code == 0:
                return 0
            self.log(f"  [WARN] {tool} failed as {owner.name}; retrying as root")
        return self._run_once(cmd, check, timeout, env, {})

    def _run_once(self, cmd, check, timeout, env, as_user):
        """One attempt of _run; ``as_user`` carries user=/group=/env= for a dropped child."""
        env = as_user.pop("env", env) if as_user else env
        as_user = as_user or {}
        # Windows resolves a bare program name against *this* process's PATH,
        # not the env passed to the child — so a tool installed moments ago
        # (winget git, MinGit, static ffmpeg) is visible to _which() yet not
        # spawnable by name (verified: CreateProcess ignores the child env for
        # lookup). Resolve through the augmented path up front.
        cmd = [wd._which(str(cmd[0])) or cmd[0], *cmd[1:]]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                # uv/git emit UTF-8 on every platform; the locale default
                # (cp1252 on Windows) is strict and dies on bytes like 0x81 —
                # e.g. a Cyrillic username in a path echoed by uv.
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                creationflags=wd._CREATE_NO_WINDOW, **as_user,
            )
        except OSError as e:
            # FileNotFoundError means the tool is absent; PermissionError
            # ([WinError 5] Access is denied) means AppLocker/AV/EDR refused to
            # spawn it — seen in the field on powershell.exe under
            # C:\Program Files\STT. Both are a failed command, not a crash: a
            # check=False caller still gets to try its fallback.
            reason = "not found" if isinstance(e, FileNotFoundError) else "could not be started"
            if check:
                raise wd.ProvisionError(f"{cmd[0]} {reason}: {e}") from e
            self.log(f"  [WARN] {cmd[0]} {reason}: {e}")
            return 1
        tail = []
        # The read loop below blocks on the pipe, so proc.wait(timeout=...)
        # alone never fires for a command that hangs without closing stdout
        # (an installer waiting on a prompt nobody can answer). Kill it from a
        # timer instead, which ends the read loop and lands on the normal
        # nonzero-exit path with a message that says what happened.
        timed_out = threading.Event()

        def _kill_hung():
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass  # already gone

        timer = threading.Timer(timeout, _kill_hung)
        timer.daemon = True
        timer.start()
        try:
            assert proc.stdout is not None  # stdout=PIPE above
            for line in proc.stdout:
                line = line.rstrip()
                if line and not wd._is_progress_noise(line):
                    self.log("    " + line)
                    tail.append(line)
                    if len(tail) > 5:
                        tail.pop(0)
            code = proc.wait()
        finally:
            timer.cancel()
        if timed_out.is_set():
            msg = f"timed out after {timeout}s: {' '.join(str(c) for c in cmd)}"
            if check:
                raise wd.ProvisionError(msg)
            self.log(f"  [WARN] {msg}")
            return 1
        if check and code != 0:
            # Include the last output lines so remote crash reports carry the
            # actual error, not just the exit code.
            detail = f" — last output: {' | '.join(tail)}" if tail else ""
            # The command line names the venv interpreter and the requirements
            # file, both under the operator's home directory, and this message
            # travels to Sentry as an issue title and as a log record. Sentry
            # Logs bypass before_send, so redact at the source rather than in
            # the hook.
            raise wd.ProvisionError(wd.redact_home_paths(
                f"command failed ({code}): {' '.join(str(c) for c in cmd)}{detail}"))
        return code

    # -- environment detection ----------------------------------------------

    def _has_nvidia(self):
        return wd._which("nvidia-smi") is not None

    def _compute_capability(self):
        """The lowest CUDA compute capability present, as nvidia-smi prints it.

        None when there is no card, no driver, or a driver too old to answer — which
        stt.cuda_index treats as "do not choose a CUDA index" rather than guessing.
        """
        if not self._has_nvidia():
            return None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30)
        except Exception:
            return None
        if out.returncode != 0:
            return None
        caps = []
        for line in (out.stdout or "").splitlines():
            try:
                caps.append(float(line.strip()))
            except ValueError:
                continue  # a header, "N/A" on an old driver, an error line
        # Lowest wins: the wheels have to run on every card in the box.
        return min(caps) if caps else None

    def _torch_index_url(self):
        """The torch wheel index this machine's GPU needs, or None for plain PyPI.

        Mirrors stt/cuda_index.py — see the note at the call site for why it is not
        imported. None on an unreadable capability, because guessing cu128 on a card
        that has no kernels for it is precisely the failure this replaced.
        """
        cap = self._compute_capability()
        if cap is None:
            return None
        return ("https://download.pytorch.org/whl/cu128" if cap >= 7.0
                else "https://download.pytorch.org/whl/cu126")

    def _is_mac_arm(self):
        return sys.platform == "darwin" and platform.machine() == "arm64"

    # -- steps ---------------------------------------------------------------

    def _step_disk(self):
        # DATA_DIR may not exist yet on a first run; its drive is what matters.
        probe = wd.DATA_DIR if os.path.isdir(wd.DATA_DIR) else os.path.dirname(wd.DATA_DIR)
        try:
            free_gb = shutil.disk_usage(probe).free / (1024 ** 3)
        except OSError:
            return
        cuda = wd._installs_cuda_torch(self._has_nvidia())
        need_gb = wd._DISK_NEED_CUDA_GB if cuda else wd._DISK_NEED_CPU_GB
        self.log(f"  {free_gb:.1f} GB free, ~{need_gb:.0f} GB needed")
        if free_gb < need_gb:
            raise wd.InsufficientDiskError(
                wd._disk_shortfall_message(free_gb, need_gb, wd._disk_label(wd.DATA_DIR), cuda))

    def _step_uv(self):
        uv = wd._which("uv")
        if uv:
            self._uv = uv
            self.log(f"  uv present: {uv}")
            return
        self.log(f"  downloading uv {wd._uv_release.VERSION}...")
        # A private folder: the file is checked and then run, so nobody else may
        # be able to replace it in between.
        folder = tempfile.mkdtemp(prefix="stt-uv-")
        try:
            if wd.IS_WINDOWS:
                # The zip, over our certifi-backed urllib, rather than the
                # PowerShell installer: that one checks nothing it downloads, and
                # AppLocker, antivirus and TLS 1.0 defaults have all blocked it.
                name = wd._uv_release.windows_zip(platform.machine())
                tmp = os.path.join(folder, name)
                self._download_file(wd._uv_release.zip_url(name), tmp)
                self._verify_uv(tmp, name)
                dest_dir = os.path.join(os.path.expanduser("~"), ".local", "bin")
                os.makedirs(dest_dir, exist_ok=True)
                with zipfile.ZipFile(tmp) as zf:
                    zf.extractall(dest_dir)
            else:
                tmp = os.path.join(folder, wd._uv_release.INSTALLER)
                self._download_file(wd._uv_release.installer_url(), tmp)
                self._verify_uv(tmp, wd._uv_release.INSTALLER)
                self._run(["sh", tmp], desc=f"install uv {wd._uv_release.VERSION}",
                          extra_env=wd._uv_release.checksum_env(folder, wd._augmented_path()))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        self._uv = wd._which("uv")
        if not self._uv:
            raise wd.ProvisionError("uv installation did not put 'uv' on PATH")
        self.log(f"  uv installed: {self._uv}")

    def _verify_uv(self, path, name):
        try:
            wd._uv_release.verify(path, name)
        except ValueError as e:
            raise wd.ProvisionError(str(e)) from e

    def _step_python(self):
        # uv-managed Python removes any dependency on a system Python.
        try:
            self._run([self._uv, "python", "install", wd.UV_PYTHON_VERSION],
                      desc=f"uv python install {wd.UV_PYTHON_VERSION}")
            return
        except wd.ProvisionError as e:
            if not wd._is_untrusted_mount_error(str(e)):
                raise
        # os error 448: the junction uv creates as the store's minor-version
        # link was refused (see UV_PYTHON_FALLBACK_DIR). The interpreter
        # itself usually extracted fine — use it directly instead of
        # re-downloading into a store that will fail the same way.
        if self._salvage_python(wd._uv_default_python_store()):
            self.log("  store link was refused (untrusted mount point); "
                     f"using the extracted interpreter directly: {self._uv_python}")
            return
        # Nothing extracted → the store dir itself is unreachable (e.g. a
        # redirected %APPDATA%). Retry with a relocated store, then salvage
        # from that as the last resort.
        self.log("  default uv Python dir is behind an untrusted mount point; "
                 f"retrying with the store under {wd.UV_PYTHON_FALLBACK_DIR}")
        self._uv_env = {"UV_PYTHON_INSTALL_DIR": wd.UV_PYTHON_FALLBACK_DIR}
        try:
            self._run([self._uv, "python", "install", wd.UV_PYTHON_VERSION],
                      desc=f"uv python install {wd.UV_PYTHON_VERSION} (fallback dir)",
                      extra_env=self._uv_env)
        except wd.ProvisionError as e:
            if not wd._is_untrusted_mount_error(str(e)) or \
                    not self._salvage_python(wd.UV_PYTHON_FALLBACK_DIR):
                raise
            self.log("  relocated store link was refused too; "
                     f"using the extracted interpreter directly: {self._uv_python}")

    def _find_store_python(self, store_dir):
        """Newest fully-extracted CPython UV_PYTHON_VERSION.x in a uv store, or
        None. Matches only patch-versioned dirs (cpython-3.11.15-<platform>) —
        never the minor-version link (cpython-3.11-<platform>, no patch dot),
        which is exactly the junction whose creation fails. uv extracts to a
        temp dir and renames into place, so a matching dir is complete."""
        prefix = f"cpython-{wd.UV_PYTHON_VERSION}."
        best_ver, best_exe = None, None
        try:
            names = os.listdir(store_dir)
        except OSError:
            return None
        for name in names:
            if not name.startswith(prefix):
                continue
            d = os.path.join(store_dir, name)
            exe = (os.path.join(d, "python.exe") if wd.IS_WINDOWS
                   else os.path.join(d, "bin", "python3"))
            if not os.path.isfile(exe):
                continue
            ver = wd.parse_version(name.split("-")[1])
            if best_ver is None or ver > best_ver:
                best_ver, best_exe = ver, exe
        return best_exe

    def _salvage_python(self, store_dir):
        """Copy an interpreter that uv extracted (before dying on the store's
        junction) into UV_SALVAGED_PYTHON_DIR and record it for _step_venv.
        The copy is required, not defensive: `uv venv --python <store path>`
        writes the minor-version *link* as the venv's base (pyvenv.cfg home),
        and that link is what could not be created. Returns True on success."""
        src_exe = self._find_store_python(store_dir)
        if not src_exe:
            return False
        # store/<name>/python.exe (win) or store/<name>/bin/python3 (posix)
        src_dir = (os.path.dirname(src_exe) if wd.IS_WINDOWS
                   else os.path.dirname(os.path.dirname(src_exe)))
        dest_dir = os.path.join(wd.UV_SALVAGED_PYTHON_DIR, os.path.basename(src_dir))
        dest_exe = os.path.join(dest_dir, os.path.relpath(src_exe, src_dir))
        try:
            if not os.path.isfile(dest_exe):
                if os.path.isdir(dest_dir):
                    shutil.rmtree(dest_dir)  # broken/partial previous copy
                os.makedirs(wd.UV_SALVAGED_PYTHON_DIR, exist_ok=True)
                self.log(f"  copying extracted interpreter out of the store: "
                         f"{src_dir} -> {dest_dir}")
                shutil.copytree(src_dir, dest_dir, symlinks=True)
        except OSError as e:
            self.log(f"  [WARN] could not copy interpreter out of the store: {e}")
            return False
        if self._run([dest_exe, "--version"], desc=f"{dest_exe} --version",
                     check=False) != 0:
            self.log("  [WARN] salvaged interpreter failed to run")
            return False
        self._uv_python = dest_exe
        return True

    def _step_git(self):
        if wd._git_usable():
            self.log("  git present")
            return
        self.log("  git missing; attempting to install...")
        try:
            if wd.IS_WINDOWS and wd._which("winget"):
                self._run(["winget", "install", "--id", "Git.Git", "-e",
                           "--accept-source-agreements", "--accept-package-agreements"],
                          desc="winget install Git.Git")
            elif sys.platform == "darwin" and wd._which("brew"):
                self._run(["brew", "install", "git"], desc="brew install git")
            elif wd._which("apt-get"):
                self._run(["sudo", "-n", "apt-get", "install", "-y", "git"],
                          desc="apt-get install git", check=False)
        except wd.ProvisionError as e:
            self.log(f"  [WARN] git install failed: {e}")
        if wd.IS_WINDOWS and not wd._git_usable():
            # Clean Windows installs often have no working winget (missing App
            # Installer, store agreements, elevation). MinGit is a portable zip
            # — no installer, no admin — mirroring the uv-zip and static-ffmpeg
            # fallbacks. Without git, deps fail on the whisper VCS requirement.
            try:
                self._install_mingit()
            except Exception as e:
                self.log(f"  [WARN] MinGit fallback failed: {e}")
        # Not fatal here: source can still be fetched via zipball fallback
        # (_step_deps re-checks and fails with instructions if git is needed).
        if not wd._git_usable():
            self.log("  [WARN] git unavailable; will fetch source as an archive "
                     "(auto-updates will use archive fallback).")

    def _install_mingit(self):
        """Provision portable MinGit from the latest git-for-windows release
        into DATA_DIR/git (its cmd/ dir is on the augmented path)."""
        self.log("  downloading MinGit (portable git)...")
        data = json.loads(self._download_text(
            "https://api.github.com/repos/git-for-windows/git/releases/latest"))
        url = wd._pick_mingit_asset(data.get("assets", []), platform.machine())
        if not url:
            raise wd.ProvisionError("no MinGit asset in the latest git-for-windows release")
        tmp = os.path.join(tempfile.gettempdir(), "mingit.zip")
        self._download_file(url, tmp)
        if os.path.isdir(wd._MINGIT_DIR):
            shutil.rmtree(wd._MINGIT_DIR, ignore_errors=True)  # broken previous attempt
        os.makedirs(wd._MINGIT_DIR, exist_ok=True)
        with zipfile.ZipFile(tmp) as zf:
            zf.extractall(wd._MINGIT_DIR)  # zip root holds cmd/, mingw64/, etc.
        os.remove(tmp)
        if not wd._git_usable():
            raise wd.ProvisionError(f"MinGit extracted to {wd._MINGIT_DIR} but git is still not runnable")
        self.log(f"  MinGit installed to {wd._MINGIT_DIR}")

    def _step_ffmpeg(self):
        if wd._which("ffmpeg"):
            self.log("  ffmpeg present")
            return
        self.log("  ffmpeg missing; attempting to install...")
        try:
            if wd.IS_WINDOWS and wd._which("winget"):
                self._run(["winget", "install", "--id", "Gyan.FFmpeg", "-e",
                           "--accept-source-agreements", "--accept-package-agreements"],
                          desc="winget install Gyan.FFmpeg", check=False)
            elif sys.platform == "darwin" and wd._which("brew"):
                self._run(["brew", "install", "ffmpeg"], desc="brew install ffmpeg", check=False)
            elif wd._which("apt-get"):
                self._run(["sudo", "-n", "apt-get", "install", "-y", "ffmpeg"],
                          desc="apt-get install ffmpeg", check=False)
        except wd.ProvisionError as e:
            self.log(f"  [WARN] package-manager ffmpeg install failed: {e}")
        if wd._which("ffmpeg"):
            self.log("  ffmpeg installed")
            return
        # Static-binary fallback into DATA_DIR/bin (prepended to worker PATH).
        self._install_static_ffmpeg()

    def _install_static_ffmpeg(self):
        import tarfile
        os.makedirs(wd._FFMPEG_BIN_DIR, exist_ok=True)
        urls = wd._STATIC_FFMPEG_URLS.get(wd._static_ffmpeg_platform())
        if not urls:
            raise wd.ProvisionError("no static ffmpeg source for this platform")
        # One mirror down (gyan.dev answered a Windows setup with 503) is not a
        # reason to fail setup while another one serves the same thing.
        failures = []
        for url in urls:
            self.log(f"  downloading static ffmpeg from {url}")
            archive = os.path.join(tempfile.gettempdir(), os.path.basename(url.split("?")[0]) or "ffmpeg.pkg")
            try:
                self._download_file(url, archive)
                self._extract_ffmpeg(archive, wd._FFMPEG_BIN_DIR)
            except (OSError, zipfile.BadZipFile, tarfile.TarError) as e:
                # OSError covers urllib's HTTPError/URLError and socket timeouts.
                self.log(f"  [WARN] {url} failed: {e}")
                failures.append(f"{url}: {e}")
                continue
            if wd._which("ffmpeg"):
                self.log(f"  static ffmpeg installed to {wd._FFMPEG_BIN_DIR}")
                return
            failures.append(f"{url}: archive held no runnable ffmpeg")
        raise wd.ProvisionError(
            "ffmpeg could not be provisioned; install it manually and re-run setup. "
            + "; ".join(failures)
        )

    def _extract_ffmpeg(self, archive, dest):
        """Extract just the ffmpeg (+ffprobe) binaries from a static archive into dest.

        A bare ``.gz`` (not ``.tar.gz``) is one gzipped ffmpeg binary."""
        import gzip
        import tarfile
        wanted = ("ffmpeg", "ffprobe", "ffmpeg.exe", "ffprobe.exe")
        if archive.endswith((".tar.xz", ".tar.gz", ".txz", ".tgz")):
            with tarfile.open(archive) as tf:
                for m in tf.getmembers():
                    base = os.path.basename(m.name)
                    if base in wanted and m.isfile():
                        m.name = base
                        tf.extract(m, dest)
                        os.chmod(os.path.join(dest, base), 0o755)
        elif archive.endswith(".gz"):
            target = os.path.join(dest, "ffmpeg.exe" if wd.IS_WINDOWS else "ffmpeg")
            with gzip.open(archive) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            if not wd.IS_WINDOWS:
                os.chmod(target, 0o755)
        else:  # zip (a .whl is one too)
            with zipfile.ZipFile(archive) as zf:
                for n in zf.namelist():
                    base = os.path.basename(n)
                    # imageio-ffmpeg names its binary ffmpeg-<os>-<arch>-v<ver>[.exe].
                    if n.startswith("imageio_ffmpeg/binaries/ffmpeg-"):
                        base = "ffmpeg.exe" if base.endswith(".exe") else "ffmpeg"
                    if base in wanted:
                        with zf.open(n) as src, open(os.path.join(dest, base), "wb") as out:
                            shutil.copyfileobj(src, out)
                        if not wd.IS_WINDOWS:
                            os.chmod(os.path.join(dest, base), 0o755)

    def _step_source(self):
        if os.path.isfile(wd.STT_SCRIPT) and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git")):
            # Valid checkout — leave it on whatever ref the auto-updater pinned;
            # resetting to origin/HEAD here would drag releases back to main.
            self.log("  source checkout present")
            return
        os.makedirs(os.path.dirname(wd.SOURCE_DIR) or wd.DATA_DIR, exist_ok=True)
        if wd._git_usable():
            if os.path.isdir(wd.SOURCE_DIR) and os.listdir(wd.SOURCE_DIR):
                # Non-git leftovers — clear so clone can proceed (DATA is separate).
                shutil.rmtree(wd.SOURCE_DIR, ignore_errors=True)
            try:
                self._run(["git", "clone", "--depth", "1", wd.GITHUB_REPO_URL, wd.SOURCE_DIR],
                          desc=f"git clone {wd.GITHUB_REPO_URL}")
                self._pin_latest_release()
            except wd.ProvisionError as e:
                # git passed _git_usable() and still could not clone — a proxy
                # blocking the git protocol, a filtered github.com, a partial
                # install. The archive path already exists for the git-less
                # case and needs only HTTPS, so use it rather than ending setup.
                self.log(f"  [WARN] git clone failed ({e}); falling back to the source archive")
                shutil.rmtree(wd.SOURCE_DIR, ignore_errors=True)  # partial clone
                self._fetch_source_zipball()
        else:
            self._fetch_source_zipball()
        if not os.path.isfile(wd.STT_SCRIPT):
            raise wd.ProvisionError("source checkout did not produce speech_to_text.py")

    def _pin_latest_release(self):
        """Move a fresh clone from the default branch to the newest release tag so
        installs and auto-updates track the same refs. No tags → stay on main.

        A tag is only followed when it is an ancestor of the branch. A release
        workflow that tags and pushes the branch in two steps can leave a tag on a
        commit that reached no branch — and that is exactly the newest tag, so a
        fresh install would pin to it and silently run code that was never
        released. Observed once, from a branch push rejected as non-fast-forward
        while its tag went through.
        """
        self._run(["git", "-C", wd.SOURCE_DIR, "fetch", "--depth", "1", "--force",
                   "origin", "+refs/tags/*:refs/tags/*"],
                  desc="git fetch --tags", check=False)
        try:
            r = subprocess.run([wd._which("git") or "git", "-C", wd.SOURCE_DIR, "tag", "--list"],
                               capture_output=True, text=True, timeout=120,
                               creationflags=wd._CREATE_NO_WINDOW)
        except (OSError, subprocess.SubprocessError) as e:
            # This one call bypasses _run, so a git that cannot be spawned here
            # would escape as a bare OSError and crash setup. Staying on the
            # default branch is the same answer as "no tags" below.
            self.log(f"  [WARN] could not list tags ({e}) — staying on default branch")
            return
        tags = [t.strip() for t in r.stdout.splitlines() if t.strip()] if r.returncode == 0 else []
        if not tags:
            self.log("  no release tags — staying on default branch")
            return
        for tag in sorted(tags, key=wd.parse_version, reverse=True):
            if not self._tag_is_on_branch(tag):
                self.log(f"  skipping {tag} — tagged commit is on no branch "
                         f"(a release that half-published)")
                continue
            self.log(f"  pinning to release {tag}")
            self._run(["git", "-C", wd.SOURCE_DIR, "reset", "--hard", tag],
                      desc=f"git reset --hard {tag}", check=False)
            return
        self.log("  no release tag is on the branch — staying on default branch")

    def _tag_is_on_branch(self, tag):
        """Whether ``tag`` is an ancestor of the checked-out branch.

        Fails **open** (True) when the answer cannot be determined — a shallow
        clone has no history to walk, and refusing every tag there would leave
        every install on the default branch instead. The check exists to catch a
        tag that git can positively prove is unreachable, not to demand proof of
        reachability.
        """
        git = wd._which("git") or "git"
        try:
            r = subprocess.run([git, "-C", wd.SOURCE_DIR, "rev-parse", "--is-shallow-repository"],
                               capture_output=True, text=True, creationflags=wd._CREATE_NO_WINDOW)
            if r.returncode != 0 or r.stdout.strip() == "true":
                return True
            r = subprocess.run([git, "-C", wd.SOURCE_DIR, "merge-base", "--is-ancestor", tag, "HEAD"],
                               capture_output=True, text=True, creationflags=wd._CREATE_NO_WINDOW)
            return r.returncode == 0
        except OSError:
            return True

    def _latest_release_tag(self):
        """Latest release tag from the GitHub API, or None (offline / no releases)."""
        try:
            data = json.loads(self._download_text(f"{wd.GITHUB_API_BASE}/releases/latest"))
            return data.get("tag_name") or None
        except Exception:
            return None

    def _fetch_source_zipball(self):
        """git-less fallback: download the latest-release source archive (default
        branch when no releases exist)."""
        tag = self._latest_release_tag()
        if tag:
            url = f"{wd.GITHUB_REPO_URL}/archive/refs/tags/{tag}.zip"
        else:
            url = f"{wd.GITHUB_REPO_URL}/archive/refs/heads/main.zip"
        self.log(f"  downloading source archive {url}")
        archive = os.path.join(tempfile.gettempdir(), "stt-source.zip")
        self._download_file(url, archive)
        os.makedirs(wd.SOURCE_DIR, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            root = zf.namelist()[0].split("/")[0]
            for member in zf.infolist():
                rel = member.filename[len(root) + 1:]
                if not rel:
                    continue
                target = os.path.join(wd.SOURCE_DIR, rel)
                # zip-slip guard
                if not os.path.abspath(target).startswith(os.path.abspath(wd.SOURCE_DIR)):
                    continue
                if member.is_dir():
                    os.makedirs(target, exist_ok=True)
                else:
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with zf.open(member) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)

    def _step_venv(self):
        venv_dir = os.path.join(wd.SOURCE_DIR, ".venv")
        # Skip when the venv interpreter already exists (keying off its file, not
        # '!= sys.executable', which is False when we're running the venv python).
        if os.path.isfile(wd.venv_python(venv_dir)):
            self.log("  venv present")
            return
        # --clear: we only get here when no *valid* venv exists, but a broken or
        # partial .venv dir may still be present (e.g. an interrupted first run).
        # Without --clear, `uv venv` fails with "already exists" (exit 2) and
        # provisioning aborts forever. Matches install.sh's `uv venv --clear`.
        # _uv_env carries UV_PYTHON_INSTALL_DIR when _step_python fell back to
        # the relocated store — uv must look there to find the interpreter.
        # _uv_python pins the exact exe when the store was unusable and the
        # extracted interpreter was copied out (untrusted-mount salvage); the
        # absolute path keeps uv from routing the venv through store links.
        py = self._uv_python or wd.UV_PYTHON_VERSION
        self._run([self._uv, "venv", venv_dir, "--clear", "--python", py],
                  desc="uv venv", extra_env=self._uv_env)

    def install_deps_only(self, log=None):
        """Resolve uv and (re)install dependencies — reused by the auto-updater."""
        if log:
            self.log = log
        self._preflight()
        self._uv = wd._which("uv") or self._uv
        if not self._uv:
            self._step_uv()
        self._step_deps()

    def _step_deps(self):
        req = os.path.join(wd.SOURCE_DIR, "requirements.txt")
        # uv shells out to git for VCS requirements. The shipped requirements
        # have none (whisper comes from PyPI), so this is a guard for anyone
        # adding one back: fail up front with instructions instead of uv's
        # mid-install "Git executable not found" — _step_git only warns,
        # because a git-less install is fine for everything else.
        try:
            with open(req, encoding="utf-8") as f:
                needs_git = wd._requirements_need_git(f.read())
        except OSError:
            needs_git = False  # let uv report the missing/broken file itself
        if needs_git and not wd._git_usable():
            raise wd.ProvisionError(
                "requirements.txt contains git-based packages but git is not "
                "available. Install Git (https://git-scm.com/downloads), then "
                "press Retry — setup resumes where it left off."
            )
        py = wd.venv_python()
        # --only-binary: uv falls back to a source build when no wheel matches
        # the platform, which on a machine with no compiler fails after a long
        # download and looks like "setup is stuck". Refusing the fallback makes
        # uv backtrack to a release that does publish a wheel here instead.
        cmd = [self._uv, "pip", "install", "--python", py, "-r", req]
        cmd += wd.only_binary_args()
        gpu = self._has_nvidia()
        if gpu and sys.platform.startswith(("linux", "win")):
            # Chosen by compute capability, not by the presence of nvidia-smi: cu128
            # carries no sm_61 kernels, so on a Pascal card it installs cleanly,
            # reports cuda.is_available() True, and then fails every kernel launch.
            #
            # Duplicated from stt/cuda_index.py rather than imported: this file is a
            # standalone bootstrapper, frozen with stdlib only, and it runs before the
            # repo it would import from has been cloned. That module is the source of
            # truth and carries the tests; keep the threshold here in step with it.
            index_url = self._torch_index_url()
            if index_url:
                cmd += ["--extra-index-url", index_url]
                self.log(f"  NVIDIA GPU detected — installing CUDA wheels from {index_url}")
            else:
                self.log("  NVIDIA GPU detected but its compute capability could not be "
                         "read — installing default wheels")
        elif self._is_mac_arm():
            self.log("  Apple Silicon — installing MPS/CPU wheels")
        else:
            self.log("  no NVIDIA GPU — installing CPU wheels")
        try:
            self._run(cmd, desc="uv pip install -r requirements.txt", timeout=7200)
        except wd.ProvisionError as e:
            if not wd._is_app_control_block(str(e)):
                raise
            # Windows Application Control (WDAC/AppLocker) refused to run the
            # throwaway interpreter uv creates under its cache to build
            # openai-whisper, which has no wheel on PyPI. The venv's own python
            # is the one the app runs as, so it is allowed: build there instead
            # of in uv's isolated build environment.
            self.log("  Application Control blocked uv's build environment — "
                     "retrying with openai-whisper built in the project venv")
            self._run([self._uv, "pip", "install", "--python", py, "setuptools", "wheel"],
                      desc="uv pip install build tools", timeout=1800)
            self._run([*cmd, "--no-build-isolation-package", "openai-whisper"],
                      desc="uv pip install -r requirements.txt (no build isolation)",
                      timeout=7200)

    # -- download helpers ----------------------------------------------------

    def _download_text(self, url):
        req = urllib.request.Request(url, headers={"User-Agent": "STT-Bootstrapper"})
        with urllib.request.urlopen(req, timeout=60, context=wd._SSL_CTX) as resp:
            return resp.read().decode("utf-8", "replace")

    def _download_file(self, url, dest):
        # Staged: an interrupted transfer must not leave a file at `dest` that
        # the next attempt takes for a whole archive.
        part = dest + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "STT-Bootstrapper"})
        try:
            with urllib.request.urlopen(req, timeout=120, context=wd._SSL_CTX) as resp, \
                    open(part, "wb") as out:
                shutil.copyfileobj(resp, out)
            os.replace(part, dest)
        finally:
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
