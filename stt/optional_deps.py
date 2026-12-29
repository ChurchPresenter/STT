"""Optional runtime dependencies that the live config asks for but requirements.txt omits.

A few packages are deliberately left out of requirements.txt because most installs
will never use them and they are large: see the commented block at the end of that
file. ``llama-cpp-python`` is the current one — the in-process GGUF runtime behind
``live_translation.llm.provider = "local"``.

Leaving them to a manual ``pip install`` worked until the venv was rebuilt. Then the
package was gone, the config still asked for a local GGUF, and the translation path
degraded exactly as designed: ``get_local_llm()`` returned None and ``fallback:
"skip"`` handed each caption back untranslated, with HTTP 200. The paired machine
could not tell that apart from a working translation, so a service ran on passthrough
captions. Nothing was broken enough to notice.

The dependency sync in ``self_update`` cannot cover this. It is gated on the sha256
of requirements.txt and installs exactly what that file lists, so a package the file
deliberately omits is invisible to it no matter how often it runs.

What this module adds is the missing question: *does the venv have what the config is
asking it to do?* Asked at startup, when a restart is already happening anyway and an
install costs nothing that is not already being spent.

Stdlib-only and side-effect free at import. The pure decisions take config and probes
as parameters so they can be unit-tested without a venv; the CLI at the bottom is the
only part that touches the filesystem or runs uv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import (Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set,
                    Tuple)

from stt import owner_exec as _owner_exec
from stt.llm_translate import uses_local_llm

# The server runs windowless on Windows; without this the uv child would flash a
# console window. 0 off-Windows: safe to pass unconditionally.
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Long enough for a source build on a slow box, bounded so a wedged install can
# never hold a restart open forever — a late server is recoverable, a hung one
# during a service is not.
DEFAULT_TIMEOUT = 900
#: Asked for by a person who can see it working: 2 GB over a slow line takes a while.
REQUESTED_TIMEOUT = 3600

# Specs that failed to install are recorded here so the next restart does not pay
# for the same failing build again. Inside .venv so it dies with the venv it
# describes, the same reasoning as .requirements-synced (see self_update).
SKIP_MARKER_NAME = ".optional-deps-skip"


class OptionalDep(NamedTuple):
    """A package requirements.txt omits, and the config that makes it necessary."""

    module: str                                  # import name, for probing
    spec: str                                    # requirement string, for uv
    setting: str                                 # the config that asks for it
    wanted: Callable[[Mapping[str, Any]], bool]  # given the whole config
    # Extra uv arguments for a platform whose plain PyPI release cannot be installed.
    extra_args: Callable[[str], List[str]] = lambda _platform: []
    # Python run after the import, with the imported module bound to ``m``. For a package
    # whose import succeeds and whose first native call is what fails on this CPU.
    probe: str = ""


def _wants_local_llm(config: Mapping[str, Any]) -> bool:
    """True when captions are meant to be translated by a GGUF model here.

    Delegates to the one definition of that question rather than re-reading
    provider == "local" — llm_translate.uses_local_llm documents what drifted the
    last time two copies of this test existed.
    """
    return uses_local_llm(config.get("live_translation") or {})


# PyPI publishes only the source of llama-cpp-python, which needs a compiler: it fails on most
# Windows machines, and on Linux it builds a version that cannot use the graphics card. The
# project's own indexes have ready-made builds; --only-binary makes a miss fail at once instead
# of starting a build. uv takes the package from the extra index whenever it is there.
LLAMA_CPP_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
LLAMA_CPP_METAL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/metal"
# Links the CUDA 12 runtime torch ships, which stt/llm_sidecar.py loads first. A 2 GB download.
LLAMA_CPP_CUDA_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cu124"
#: Room the CUDA build needs while it installs. It keeps about 2.2 GB of it: see store_once.
LLAMA_CPP_CUDA_BYTES = 10 * 10**9
#: Smaller files are not worth storing once.
_LARGE_FILE = 10 * 2**20


def has_nvidia_gpu() -> bool:
    """True when ``nvidia-smi`` exists and reports at least one card. Never raises."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=15,
                           creationflags=_CREATE_NO_WINDOW, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "GPU" in (r.stdout or "")


def _llama_cpp_args(platform: str, nvidia: Optional[bool] = None) -> List[str]:
    if platform == "darwin":
        index = LLAMA_CPP_METAL_INDEX
    else:
        index = LLAMA_CPP_CUDA_INDEX if (has_nvidia_gpu() if nvidia is None else nvidia) else LLAMA_CPP_INDEX
    return ["--only-binary", "llama-cpp-python", "--extra-index-url", index]


OPTIONAL_DEPS: Sequence[OptionalDep] = (
    OptionalDep(
        module="llama_cpp",
        # Older ones cannot open Gemma 4, and only say "Failed to load model from file".
        spec="llama-cpp-python>=0.3.28",
        setting='live_translation.llm.provider = "local"',
        wanted=_wants_local_llm,
        extra_args=_llama_cpp_args,
        # An unsupported instruction (Windows 0xc000001d) is not hit at import: the
        # wheel imports fine and dies in llama_backend_init, which is the first thing
        # the model calls. Observed on a Ryzen 5 5600 with a prebuilt Windows wheel.
        probe="m.llama_backend_init()",
    ),
)


def wanted_deps(config: Mapping[str, Any],
                deps: Sequence[OptionalDep] = OPTIONAL_DEPS) -> List[OptionalDep]:
    """The optional deps this config actually asks for.

    A config that offloads translation to a peer, or uses NMT, asks for none of
    them — the point is to install what this machine is configured to do, not
    every optional package that exists.
    """
    wanted = []
    for dep in deps:
        try:
            if dep.wanted(config):
                wanted.append(dep)
        except Exception:  # noqa: BLE001 - a malformed config must not block startup
            continue
    return wanted


def missing_deps(config: Mapping[str, Any],
                 is_installed: Callable[[str], bool],
                 deps: Sequence[OptionalDep] = OPTIONAL_DEPS) -> List[OptionalDep]:
    """Optional deps the config asks for that are not importable."""
    return [dep for dep in wanted_deps(config, deps) if not is_installed(dep.module)]


def parse_skip_marker(text: str) -> Set[str]:
    """Specs recorded as previously-failed. Blank lines and # comments ignored."""
    specs = set()
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            specs.add(stripped)
    return specs


def format_skip_marker(specs: Set[str]) -> str:
    """Serialize the failed-spec set, with a note for whoever finds the file."""
    header = ("# Optional dependencies whose automatic install failed.\n"
              "# Delete this file (or the offending line) to retry on next start.\n")
    return header + "".join(spec + "\n" for spec in sorted(specs))


def module_installed(name: str) -> bool:
    """Whether *name* is importable by the running interpreter.

    Probed rather than imported: importing llama_cpp loads a multi-hundred-MB
    native library, which is a lot to pay to answer a yes/no question during
    startup. Mirrors local_llm_available() in the monolith.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - a broken/partial install must read as absent
        return False


class RuntimeProbe:
    """Whether an optional module is importable *now*, cheap enough to ask per caption.

    :func:`module_installed` alone is not enough for a long-running server. A package
    installed while the process is running is invisible to ``find_spec`` until the path
    finders' cached directory listings are dropped, so a venv repaired mid-service stays
    "missing" until a restart — and a venv that *lost* a package (the rebuild this module
    exists for) turns every caption into a log line and a passthrough.

    So: a present answer is cached and never re-probed — an importable module does not stop
    being importable, and the import itself caches after the first use. An absent one is
    re-probed at most every ``retry_seconds``, with :func:`importlib.invalidate_caches`
    first, which is the part that lets a repair take effect without a restart.

    :meth:`take_report` hands the caller each state change exactly once, so an outage is one
    log line and a recovery is one more carrying the number of calls served while degraded —
    rather than the same line once per caption, which is how 124 of them went unnoticed.
    """

    __slots__ = ("_absent_calls", "_checked_at", "_clock", "_invalidate", "_is_installed",
                 "_pending", "_present", "module", "retry_seconds")

    def __init__(self, module: str, *, retry_seconds: float = 30.0,
                 clock: Optional[Callable[[], float]] = None,
                 is_installed: Callable[[str], bool] = module_installed,
                 invalidate: Callable[[], None] = importlib.invalidate_caches) -> None:
        self.module = module
        self.retry_seconds = float(retry_seconds)
        self._clock = clock if clock is not None else time.monotonic
        self._is_installed = is_installed
        self._invalidate = invalidate
        self._present: Optional[bool] = None
        self._checked_at = 0.0
        self._absent_calls = 0
        self._pending: Optional[Tuple[str, int]] = None

    def available(self) -> bool:
        """True when the module can be imported, re-probing an absence periodically."""
        if self._present:
            return True
        now = self._clock()
        if self._present is None or now - self._checked_at >= self.retry_seconds:
            if self._present is False:
                # Only on a re-probe: the first check runs against a cache nothing has had
                # the chance to invalidate, and dropping it costs every finder a re-scan.
                try:
                    self._invalidate()
                except Exception:  # noqa: BLE001 - a probe must never raise at a call site
                    pass
            was = self._present
            try:
                self._present = bool(self._is_installed(self.module))
            except Exception:  # noqa: BLE001 - absent is the safe reading, and this is
                self._present = False  # called per caption: it must never raise here
            self._checked_at = now
            if self._present and was is False:
                self._pending = ("restored", self._absent_calls)
                self._absent_calls = 0
            elif not self._present and was is not False:
                self._pending = ("missing", 0)
        if not self._present:
            self._absent_calls += 1
        return bool(self._present)

    def take_report(self) -> Optional[Tuple[str, int]]:
        """The pending state change, once: ``("missing", 0)`` or ``("restored", n)``.

        ``n`` is how many calls were answered while it was gone — on the caption path, how
        many captions went out untranslated.
        """
        report, self._pending = self._pending, None
        return report

    def degraded_calls(self) -> int:
        """Calls answered "absent" in the current outage; 0 when nothing is wrong."""
        return self._absent_calls if self._present is False else 0


def venv_python(repo_dir: str) -> str:
    """Path to the venv interpreter, or '' when there is no venv to install into."""
    if os.name == "nt":
        candidate = os.path.join(repo_dir, ".venv", "Scripts", "python.exe")
    else:
        candidate = os.path.join(repo_dir, ".venv", "bin", "python3")
    return candidate if os.path.isfile(candidate) else ""


def data_dir() -> str:
    """The live data directory — where config.json actually lives.

    Not the checkout: config/ there holds only the shipped template. Same
    resolution the start/restart scripts use for the port.
    """
    return os.environ.get("STT_DATA_DIR") or os.path.join(os.path.expanduser("~"), ".stt")


def read_config(directory: str) -> dict:
    """The live config, or {} when it cannot be read.

    An unreadable config means "ask for nothing" rather than an error: this runs
    before the server starts, and a fresh install has no config yet.
    """
    try:
        with open(os.path.join(directory, "config", "config.json"), encoding="utf-8") as f:
            loaded = json.load(f)
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def install_command(uv: str, python_bin: str, spec: str,
                    extra_args: Sequence[str] = ()) -> List[str]:
    """The uv invocation that installs *spec* into *python_bin*'s environment.

    ``--python`` is explicit for the same reason update_server.sh passes it: bare
    ``uv`` commands can decide to build a project environment of their own, and
    the one that must be modified is the venv the server will be launched from.
    """
    return [uv, "pip", "install", "--python", python_bin, spec, *extra_args]


def _package_name(spec: str) -> str:
    """``llama-cpp-python>=0.3.28`` -> ``llama-cpp-python``."""
    return re.split(r"[<>=!~\[;\s]", spec, maxsplit=1)[0]


def site_packages_dirs(repo_dir: str) -> List[str]:
    venv = os.path.join(repo_dir, ".venv")
    return (glob.glob(os.path.join(venv, "lib", "python*", "site-packages"))
            or glob.glob(os.path.join(venv, "Lib", "site-packages")))


def store_once(site_packages: str, package: str) -> int:
    """Keep one copy of each large file *package* installed several times. Returns bytes freed.

    The CUDA build of llama-cpp-python for Linux carries the same 1.1 GB library six times. The
    copies become hard links to one file, so every path still works and uninstalling still does.
    """
    freed = 0
    first: Dict[str, str] = {}
    for record in glob.glob(os.path.join(site_packages, package.replace("-", "_") + "-*.dist-info", "RECORD")):
        with open(record, encoding="utf-8", newline="") as f:
            rows = [row for row in csv.reader(f) if len(row) == 3 and row[1] and row[2]]
        for name, digest, size in rows:
            path = os.path.join(site_packages, name)
            if int(size) < _LARGE_FILE or not os.path.isfile(path) or os.path.getsize(path) != int(size):
                continue
            kept = first.setdefault(digest, path)
            if os.path.samefile(kept, path):
                continue
            link = path + ".link"
            try:
                os.link(kept, link)
                os.replace(link, path)
                freed += int(size)
            except OSError:  # a disk without hard links keeps its copies
                return freed
    return freed


def _run_install(uv: str, python_bin: str, dep: OptionalDep, repo_dir: str,
                 timeout: int, reinstall: bool = False) -> Tuple[bool, List[str]]:
    """Run the uv install for *dep*; returns (ok, last output lines). Never raises.

    ``reinstall`` replaces a copy that is present but does not load. Only that package:
    uv's bare ``--reinstall`` reinstalls everything in the venv.
    """
    args = dep.extra_args(sys.platform)
    if reinstall:
        args = [*args, "--reinstall-package", _package_name(dep.spec)]
    # A cache of its own, on the same disk and thrown away: uv's shared one would keep every
    # copy of a multi-gigabyte build, and a temporary folder may be held in memory.
    cache = os.path.join(repo_dir, ".venv", ".optional-dep-cache")
    args = [*args, "--cache-dir", cache]
    try:
        # As the checkout's owner when the server runs as root: stt/owner_exec.
        r = _owner_exec.run(install_command(uv, python_bin, dep.spec, args),
                            owned_by=repo_dir, reclaim_dirs=(repo_dir,),
                            cwd=repo_dir, capture_output=True, text=True,
                            timeout=timeout, check=False,
                            creationflags=_CREATE_NO_WINDOW)
        if r.returncode == 0:
            for folder in site_packages_dirs(repo_dir):
                store_once(folder, _package_name(dep.spec))
        return r.returncode == 0, (r.stderr or r.stdout or "").strip().splitlines()
    except subprocess.TimeoutExpired:
        return False, [f"timed out after {timeout}s"]
    except Exception as e:  # noqa: BLE001 - never let this stop the server starting
        return False, [f"{type(e).__name__}: {e}"]
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def module_loads(module: str, python_bin: str, timeout: int = 180, needs_gpu: bool = False) -> Tuple[bool, str]:
    """Whether *python_bin* can actually import *module*, asked in a child process.

    :func:`module_installed` only finds the package on disk. A native build that needs a
    CPU instruction this machine lacks is present and still dies on import (Windows error
    0xc000001d), so "installed" has to mean "loads" — and for a package with a ``probe``,
    "its first native call survives". Done in a subprocess because that
    failure can take the interpreter with it. torch is imported first, as the server does,
    so a CUDA build finds the runtime DLLs torch ships. ``needs_gpu``: a llama_cpp that cannot
    use the graphics card is the wrong build for this machine.
    """
    dep = next((d for d in OPTIONAL_DEPS if d.module == module), None)
    code = ("try:\n import torch\nexcept Exception:\n pass\n"
            "import importlib, sys\nm = importlib.import_module(sys.argv[1])\n"
            + ((dep.probe + "\n") if dep and dep.probe else "")
            + ("assert m.llama_supports_gpu_offload(), 'built without graphics card support'\n" if needs_gpu else ""))
    try:
        r = subprocess.run([python_bin, "-c", code, module], capture_output=True, text=True,
                           timeout=timeout, creationflags=_CREATE_NO_WINDOW, check=False)
    except subprocess.TimeoutExpired:
        return False, f"importing {module} timed out after {timeout}s"
    except OSError as e:
        return False, f"{type(e).__name__}: {e}"
    if r.returncode == 0:
        return True, ""
    lines = (r.stderr or r.stdout or "").strip().splitlines()
    return False, lines[-1] if lines else f"exit code {r.returncode}"


def install_module(module: str, repo_dir: str, timeout: int = REQUESTED_TIMEOUT) -> Tuple[bool, str]:
    """Install the optional dep providing *module* on request (a Download & install button).

    Unlike :func:`ensure` this is asked for by a person, so it ignores the skip marker
    (a previous failure must not stop an explicit retry) and returns a message for them
    instead of echoing to a log. Only names in OPTIONAL_DEPS are installable: the route
    that calls this takes a module name from the network, and must never turn it into
    an arbitrary package install.
    """
    from stt.self_update import find_uv

    dep = next((d for d in OPTIONAL_DEPS if d.module == module), None)
    if dep is None:
        return False, f"{module} is not an installable optional package."
    python_bin = venv_python(repo_dir)
    if not python_bin:
        return False, "No .venv found to install into."
    broken = False
    nvidia = module == "llama_cpp" and has_nvidia_gpu()
    if module_installed(module):
        loads, why = module_loads(module, python_bin, needs_gpu=nvidia)
        if loads:
            return True, f"{dep.spec} is already installed."
        broken = True  # present but unusable: replace it rather than report it healthy
    uv = find_uv(repo_dir)
    if not uv:
        return False, "uv was not found. Install manually: " + " ".join(
            install_command("uv", python_bin, dep.spec, dep.extra_args(sys.platform)))
    if nvidia and shutil.disk_usage(repo_dir).free < LLAMA_CPP_CUDA_BYTES:
        return False, (f"The version for NVIDIA cards needs {LLAMA_CPP_CUDA_BYTES / 10**9:.0f} GB of free disk space "
                       "while it installs.")
    ok, detail = _run_install(uv, python_bin, dep, repo_dir, timeout, reinstall=broken)
    if not ok:
        return False, detail[-1] if detail else "unknown error"
    loads, why = module_loads(module, python_bin, needs_gpu=nvidia)
    if not loads:
        return False, f"{dep.spec} installed but does not load on this machine: {why}"
    importlib.invalidate_caches()
    marker = os.path.join(repo_dir, ".venv", SKIP_MARKER_NAME)
    try:
        with open(marker, encoding="utf-8") as f:
            failed = parse_skip_marker(f.read())
        failed.discard(dep.spec)
        if failed:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(format_skip_marker(failed))
        else:
            os.unlink(marker)
    except OSError:
        pass
    return True, f"Installed {dep.spec}."


def ensure(repo_dir: str,
           directory: Optional[str] = None,
           timeout: int = DEFAULT_TIMEOUT,
           echo: Callable[[str], None] = print) -> int:
    """Install optional deps the live config asks for and the venv lacks.

    Returns the number installed. Best-effort throughout: every failure path
    reports the manual command and returns, because a missing optional package
    degrades one feature while a start script that refuses to start does not.
    """
    from stt.self_update import find_uv  # local: keeps import-time cost off startup

    config = read_config(directory if directory is not None else data_dir())
    missing = missing_deps(config, module_installed)
    if not missing:
        return 0

    python_bin = venv_python(repo_dir)
    if not python_bin:
        echo("[DEPS] No .venv found; skipping optional dependency check.")
        return 0

    marker = os.path.join(repo_dir, ".venv", SKIP_MARKER_NAME)
    try:
        with open(marker, encoding="utf-8") as f:
            failed = parse_skip_marker(f.read())
    except OSError:
        failed = set()

    uv = find_uv(repo_dir)
    installed = 0
    for dep in missing:
        args = dep.extra_args(sys.platform)
        manual = " ".join(install_command(uv or "uv", python_bin, dep.spec, args))
        if dep.spec in failed:
            echo(f"[DEPS] {dep.spec} is missing and a previous install failed; "
                 f"not retrying automatically. To retry: rm {marker} && {manual}")
            continue
        if not uv:
            echo(f"[DEPS] {dep.spec} is required by {dep.setting} but uv was not found; "
                 f"install it manually: {manual}")
            continue
        echo(f"[DEPS] {dep.setting} needs {dep.spec}, which is not installed. Installing...")
        ok, detail = _run_install(uv, python_bin, dep, repo_dir, timeout)

        if ok:
            installed += 1
            failed.discard(dep.spec)
            echo(f"[DEPS] Installed {dep.spec}.")
        else:
            failed.add(dep.spec)
            echo(f"[DEPS] Could not install {dep.spec}: {detail[-1] if detail else 'unknown error'}")
            echo(f"[DEPS] Starting without it — {dep.setting} will not work. "
                 f"To retry manually: {manual}")

    try:
        if failed:
            with open(marker, "w", encoding="utf-8") as f:
                f.write(format_skip_marker(failed))
        elif os.path.exists(marker):
            os.unlink(marker)
    except OSError:
        pass  # the marker is an optimisation; losing it only costs a retry

    return installed


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI for the start/restart scripts.

    Always exits 0 in --ensure mode: this runs on the startup path, and a
    dependency problem must never be the reason the server does not come up.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--timeout", type=int,
                        default=int(os.environ.get("STT_OPTIONAL_DEPS_TIMEOUT") or DEFAULT_TIMEOUT))
    parser.add_argument("--check", action="store_true",
                        help="report what is missing without installing (exit 1 if any)")
    args = parser.parse_args(argv)

    if args.check:
        config = read_config(args.data_dir if args.data_dir is not None else data_dir())
        missing = missing_deps(config, module_installed)
        for dep in missing:
            print(f"{dep.spec}\t{dep.setting}")
        return 1 if missing else 0

    try:
        ensure(args.repo_dir, args.data_dir, timeout=args.timeout)
    except Exception as e:  # noqa: BLE001 - belt and braces on the startup path
        print(f"[DEPS] Optional dependency check failed: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
