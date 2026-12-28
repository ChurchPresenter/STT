"""What this machine is and has: platform, disk, git, uv and ffmpeg.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import os
import platform
import shutil
import subprocess
import sys

wd: Any = None


def _dep_failure_marker():
    """Path of the file recording the commit whose dependency install failed, so
    the updater does not re-attempt the same doomed target on every launch (see
    AutoUpdater._dep_failure_blocks). Resolved per call, not at import: DATA_DIR
    is what tests redirect, and a stray marker under a real ~/.stt would silently
    block that install's updates."""
    return os.path.join(wd.DATA_DIR, ".dep-failure")


def _static_ffmpeg_platform():
    """The _STATIC_FFMPEG_URLS key for this machine ('' when there is none)."""
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "darwin"
    return "win32" if wd.IS_WINDOWS else ""


def _is_app_control_block(message):
    """True when a failed command was refused by Windows Application Control.

    os error 4551 is ERROR_APPHOST_BLOCKED / "an application control policy has
    blocked this file", whatever language Windows reports it in.
    """
    return "os error 4551" in message


def _installs_cuda_torch(has_nvidia, sys_platform=None, machine=None):
    """Whether setup's torch will be the multi-GB CUDA build.

    An NVIDIA card gets the CUDA index. Without one, plain PyPI torch is CPU-only
    on Windows and macOS but is the CUDA build on Linux x86_64, which pulls the
    nvidia-* wheels whether or not a card exists.
    """
    sys_platform = sys.platform if sys_platform is None else sys_platform
    machine = platform.machine() if machine is None else machine
    if has_nvidia:
        return True
    return sys_platform.startswith("linux") and machine.lower() in ("x86_64", "amd64")


def _disk_label(path, sys_platform=None):
    """How to name the disk holding ``path`` to an operator: "C:" on Windows,
    the folder elsewhere (with the home directory as ~, since this message
    reaches Sentry)."""
    sys_platform = sys.platform if sys_platform is None else sys_platform
    if sys_platform == "win32":
        import ntpath  # os.path on Windows; explicit so the rule is testable anywhere
        drive = ntpath.splitdrive(path)[0]
        if drive:
            return drive
    return wd.redact_home_paths(path)


def _disk_shortfall_message(free_gb, need_gb, disk, cuda):
    """What to do, not just what is wrong: the amount to free and where."""
    build = "GPU (CUDA) build" if cuda else "CPU build"
    short = max(0.1, need_gb - free_gb)
    return (f"Not enough disk space: {free_gb:.1f} GB free on {disk}, "
            f"~{need_gb:.0f} GB needed for the {build} of PyTorch and a first model. "
            f"Free at least {short:.1f} GB on {disk} and press Retry.")


def _mac_hardware_is_arm64():
    """True when this Mac's *hardware* is Apple Silicon, regardless of the arch
    of the running process. platform.machine() reports the process arch, which
    is x86_64 for an Intel build under Rosetta on an M-series Mac — reading the
    hardware directly keeps that case from being told to buy a new computer.
    Falls back to the process arch when sysctl is unavailable."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.optional.arm64"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() == "1"
    except Exception:
        pass
    return platform.machine() == "arm64"


def _macos_major():
    """This Mac's major macOS version, or None when it cannot be read."""
    try:
        release = platform.mac_ver()[0]
    except Exception:
        return None
    try:
        return int(str(release).split(".")[0])
    except (AttributeError, IndexError, ValueError):
        return None


def _unsupported_platform_reason():
    """None when this machine can run STT, else a user-facing explanation.

    Two permanent conditions, both Macs. A Mac that is not Apple Silicon:
    PyTorch published its last macOS x86_64 wheels with 2.2.2, so the pinned
    torch in requirements.txt can never resolve there. And an Apple Silicon Mac
    on macOS 11 or older: the compiled scientific packages stopped tagging
    their arm64 wheels for it, and no older release of scipy or scikit-learn
    ever carried one, so there is nothing for the resolver to fall back to.

    That second case reached us as an install retrying every ten minutes for
    hours. uv found no matching llvmlite wheel, quietly fell back to the source
    distribution, and failed to compile it on a machine with no toolchain — a
    two-hour failure that said "build error", not "your macOS is too old".

    Both are permanent, not transient setup failures. Every other OS/arch
    returns None — this is not a general allowlist."""
    if sys.platform != "darwin":
        return None
    if not wd._mac_hardware_is_arm64():
        return (
            "This Mac has an Intel processor. STT needs PyTorch, which no longer "
            "publishes Intel-Mac builds, so its dependencies cannot be installed "
            "here. Run STT on an Apple Silicon Mac (M1 or newer), or on a "
            "Windows or Linux PC."
        )
    if platform.machine() != "arm64":
        return (
            "This is an Intel build of STT running under Rosetta on an Apple "
            "Silicon Mac, and its dependencies have no Intel-Mac builds. Install "
            "the Apple Silicon (arm64) build of STT instead."
        )
    major = wd._macos_major()
    # An unreadable version is not a refusal: let setup try and report what it
    # actually hits, rather than turning a failed lookup into a locked-out Mac.
    if major is not None and major < wd.MIN_MACOS_MAJOR:
        return (
            f"This Mac runs macOS {major}, and STT needs macOS "
            f"{wd.MIN_MACOS_NAME} or later — the audio libraries it depends on "
            "stopped publishing builds for older versions. The update is free "
            "for every Apple Silicon Mac: open System Preferences → Software "
            "Update, install it, then start STT again."
        )
    return None


def _is_permanent_dep_failure(message):
    """True when a dependency install cannot succeed on this machine as it stands.

    Two shapes, both hopeless on repeat: uv gave up resolving, or it fell back
    to a source distribution and the compile failed (no wheel for this
    interpreter, no toolchain to build one). Neither is a network blip, so the
    retry loop must not keep hammering every ten minutes — but it must not give
    up either: someone can install the missing toolchain an hour later and the
    next attempt then succeeds. Callers stretch the interval instead.
    """
    low = (message or "").lower()
    return any(sign in low for sign in wd._RESOLUTION_FAILURE_SIGNS + wd._BUILD_FAILURE_SIGNS)


def _newer_release_hint(message):
    """"Download the latest installer" line when a permanent dep failure during
    first-run SETUP could be fixed by a newer release, or None otherwise.

    SETUP runs on the bootstrapper baked into *this* executable, before any
    source checkout or venv exists — there is no auto-update, no
    _fresh_provisioner, no self-healing of any kind available to it. A machine
    stuck here (e.g. no wheel for a dependency on this platform, later fixed by
    wheel_policy) can only be unstuck by a person downloading a build that
    already has the fix. This is the one failure path that must say so,
    because every other repair mechanism is structurally unreachable from it.
    """
    if not wd._is_permanent_dep_failure(message):
        return None
    try:
        latest = wd.Provisioner(log=lambda m: None)._latest_release_tag()
        if not latest:
            return None
        if wd.parse_version(latest.lstrip("v")) <= wd.parse_version(wd.read_bundle_version()):
            return None
    except Exception:
        return None
    return (f"A newer STT version ({latest}) is available and may fix this — "
            f"download it from {wd.GITHUB_REPO_URL}/releases/latest")


def _is_resolution_failure(message):
    """True when uv gave up while *resolving* requirements, before installing.

    A resolution failure never reaches the venv: nothing is downloaded and no
    installed package is replaced, so the environment is exactly what it was
    before the attempt. The updater uses this to skip the repair reinstall it
    would otherwise run over a venv that was never damaged — a reinstall that
    fails for the same reason a moment later, and reports itself as a second
    error."""
    low = (message or "").lower()
    return any(sign in low for sign in wd._RESOLUTION_FAILURE_SIGNS)


def is_provisioned():
    """True when SOURCE is checked out with a venv the worker can run from.

    Checks the venv interpreter *file* exists rather than 'get_python_bin() !=
    sys.executable' — that comparison is False whenever this process already is
    the venv python (i.e. after the hand-off), which made a handed-off watchdog
    re-run first-time setup on every launch.
    """
    have_source = os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git")) or os.path.exists(wd.PROVISION_MARKER)
    return (
        have_source
        and os.path.isfile(wd.STT_SCRIPT)
        and os.path.isfile(wd.venv_python())
    )


def _registry_path():
    """Machine+user PATH read live from the registry (Windows; '' elsewhere).

    The process copy of PATH is frozen at launch, so anything installed while
    setup is running — git to a custom directory, a tool the user added after
    a failed step — is invisible to it. Folding the current registry PATH in
    makes the setup window's Retry button genuinely sufficient: no 'restart
    the app to pick up PATH changes' ever."""
    if not wd.IS_WINDOWS:
        return ""
    try:
        import winreg
    except ModuleNotFoundError:
        return ""  # IS_WINDOWS forced on a POSIX host (tests)
    parts = []
    for root, key in ((winreg.HKEY_LOCAL_MACHINE,  # type: ignore[attr-defined]
                       r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                      (winreg.HKEY_CURRENT_USER, r"Environment")):  # type: ignore[attr-defined]
        try:
            with winreg.OpenKey(root, key) as k:  # type: ignore[attr-defined]
                val, _ = winreg.QueryValueEx(k, "Path")  # type: ignore[attr-defined]
                if val:
                    parts.append(os.path.expandvars(val))
        except OSError:
            pass
    return os.pathsep.join(parts)


def _augmented_path():
    """PATH with the common uv/git/ffmpeg install locations prepended. A tool
    winget just installed is not on the running process's PATH (Windows never
    updates live processes), so the canonical install dirs are listed
    explicitly — that lets _which() see it in the same provisioning run, and
    _run() hands this PATH to subprocesses, so uv can shell out to git for
    VCS requirements (seen in the field: `uv pip install` died on the whisper
    git URL right after winget had installed git). The live registry PATH is
    appended as well, covering installs to non-canonical locations."""
    home = os.path.expanduser("~")
    extra = [
        os.path.join(home, ".local", "bin"),
        os.path.join(home, ".cargo", "bin"),
        wd._FFMPEG_BIN_DIR,
    ]
    if wd.IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if base:
                extra.append(os.path.join(base, "Git", "cmd"))
        extra += [
            # User-scope Git for Windows installer.
            os.path.join(local, "Programs", "Git", "cmd"),
            # Our portable MinGit fallback (see _install_mingit).
            os.path.join(wd._MINGIT_DIR, "cmd"),
            # winget's shims for portable packages (e.g. Gyan.FFmpeg) — without
            # this, a successful winget ffmpeg install went unseen and a
            # redundant static build was downloaded on top.
            os.path.join(local, "Microsoft", "WinGet", "Links"),
        ]
    elif sys.platform == "darwin":
        # A GUI app gets launchd's PATH, not the shell's, so Homebrew (and the
        # ffmpeg it installs) went unseen and setup downloaded one regardless.
        extra += ["/opt/homebrew/bin", "/usr/local/bin"]
    tail = os.environ.get("PATH", "")
    reg = wd._registry_path()
    if reg:
        tail = tail + os.pathsep + reg
    return os.pathsep.join(extra) + os.pathsep + tail


def _which(name):
    return shutil.which(name, path=wd._augmented_path())


def _git_usable():
    """True when a real git is on PATH. On macOS without the Command Line
    Tools, /usr/bin/git is an xcode-select shim that pops Apple's GUI install
    dialog and exits 1 on first use — treat that shim as no git so provisioning
    falls back to the archive download instead of failing.

    Windows gets the same treatment for a different shim: an App Execution
    Alias under %LOCALAPPDATA%\\Microsoft\\WindowsApps answers PATH lookups
    with a 0-byte reparse point, and spawning it raises OSError [WinError 1920]
    when no Store app backs it. Being on PATH proves nothing there, so run git
    and see. Deliberately uncached — _step_git re-checks after installing git
    and has to observe the change."""
    git = wd._which("git")
    if not git:
        return False
    if sys.platform == "darwin" and os.path.realpath(git).startswith("/usr/bin"):
        try:
            return subprocess.run(["xcode-select", "-p"], capture_output=True).returncode == 0
        except OSError:
            return False
    if wd.IS_WINDOWS:
        try:
            return subprocess.run([git, "--version"], capture_output=True, timeout=30,
                                  creationflags=wd._CREATE_NO_WINDOW).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return True


def _iter_update_items(src_root):
    """Yield SOURCE-relative paths to swap in from an update archive.

    Top-level entries as a whole, minus _UPDATE_PRESERVE, plus the archive's
    config/*.default.json templates individually so archive-updated installs
    still receive new defaults."""
    for item in sorted(os.listdir(src_root)):
        if item == "config":
            cfg_src = os.path.join(src_root, item)
            if not os.path.isdir(cfg_src):
                continue
            for name in sorted(os.listdir(cfg_src)):
                if name.endswith(".default.json"):
                    yield os.path.join(item, name)
        elif item not in wd._UPDATE_PRESERVE:
            yield item


def _have_git_checkout():
    """True when the managed source can actually be updated with git.

    Both halves matter: _git_usable() over _which() sees a MinGit installed
    after this process started and rejects the macOS xcode-select shim, and a
    zipball-provisioned SOURCE has no .git at all. Callers fall back to the
    source-archive update path when this is False."""
    return wd._git_usable() and os.path.isdir(os.path.join(wd.SOURCE_DIR, ".git"))


def _requirements_need_git(text):
    """True when a requirements file holds a VCS requirement needing the git CLI.

    `uv pip install` has no bundled git and shells out for VCS requirements, so
    provisioning checks this before it starts. Requirement lines only: the file
    is heavily commented, and prose mentioning a git+ URL must not strand an
    install that has no real VCS dependency. Matches a bare `git+https://...`
    line and the PEP 508 direct reference `name @ git+https://...`.
    """
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, sep, _ = line.partition(" #")   # inline comment, as pip parses it
        if sep:
            line = head.strip()
        _, at, target = line.partition("@")
        candidate = target.strip() if at else line
        if candidate.lower().startswith(("git+", "git:")):
            return True
    return False


def _is_progress_noise(line):
    """True for progress-animation frames some installers (winget) write to a
    pipe: spinner characters and block-element progress bars. Each \r-redrawn
    frame arrives as its own 'line' (universal newlines), so one download can
    drown the provisioning log in hundreds of them (seen in the field)."""
    s = line.strip()
    return s in wd._PROGRESS_SPINNER or "█" in s or "▒" in s


def _pick_mingit_asset(assets, machine):
    """browser_download_url of the right MinGit zip from a git-for-windows
    release asset list, or None. Prefers the standard build over busybox
    (busybox is accepted as a last resort), matching the CPU architecture."""
    arch = "arm64" if machine.lower() in ("arm64", "aarch64") else "64-bit"
    fallback = None
    for a in assets:
        name = a.get("name", "")
        if not (name.startswith("MinGit-") and name.endswith(".zip") and arch in name):
            continue
        if "busybox" in name.lower():
            fallback = fallback or a.get("browser_download_url")
        else:
            return a.get("browser_download_url")
    return fallback


def _is_untrusted_mount_error(msg):
    """True when uv extracted the interpreter but could not create the store's
    minor-version link: Windows' 'untrusted mount point' (os error 448) — see the
    UV_PYTHON_FALLBACK_DIR comment for the scenarios that raise it — or uv's
    'Missing expected target directory for Python minor version link', the same step
    failing because the link's target is absent (a half-written store, seen on a
    machine with a roamed %APPDATA%). Both recover the same way: use the extracted
    interpreter directly, else relocate the store."""
    return ("untrusted mount point" in msg or "os error 448" in msg
            or "minor version link" in msg)


def _uv_default_python_store():
    """Where `uv python install` puts interpreters when we don't relocate it
    (mirrors uv's own resolution order)."""
    explicit = os.environ.get("UV_PYTHON_INSTALL_DIR")
    if explicit:
        return explicit
    data_dir = os.environ.get("UV_DATA_DIR")
    if data_dir:
        return os.path.join(data_dir, "python")
    if wd.IS_WINDOWS:
        base = os.environ.get("APPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(base, "uv", "python")
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "uv", "python")
