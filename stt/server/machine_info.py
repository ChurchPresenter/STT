"""What this machine is, and the anonymous ping that says so.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import sys
import threading

from stt import config_utils as _config_utils, livemap as _livemap
from stt.model_memory import check_system_requirements, estimate_memory_requirements

srv: Any = None


def _compute_display_version():
    """Single monotonic version string for scripts and the UI (see stt/config_utils.py)."""
    return _config_utils.compute_display_version(srv.SERVER_DESCRIBE, srv.SERVER_COMMIT, srv.SERVER_VERSION)


def _os_version_string():
    """The specific OS release for the live-map ping ("15.5", "Ubuntu 24.04.1 LTS").

    Reading it is the IO half of stt.livemap.os_version_label: platform's own accessors
    plus, on Linux, /etc/os-release — the kernel version says nothing useful about a
    distro, so PRETTY_NAME is preferred and the kernel is only the fallback.
    """
    import platform as _platform
    distro = ""
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    distro = line.partition("=")[2].strip().strip('"')
                    break
    except OSError:
        pass  # not Linux, or an image without it — the kernel fallback covers it
    return _livemap.os_version_label(
        sys.platform,
        mac_ver=_platform.mac_ver()[0],
        win_ver=_platform.win32_ver()[1],
        distro=distro,
        kernel=_platform.release())


def _remote_ping_provenance():
    """``(model, method)`` of the paired machine, or ("", "") when not offloading.

    Only those two of the provenance keys: the same probe returns the remote's LLM
    endpoint and system prompt, which are the operator's own infrastructure and must
    never leave the building.

    The cache is preferred and a probe is the fallback, because it is empty until
    something has asked — which on a boot-time app_start ping is always. Affording the
    probe is what makes an idle offloading box report its peer at all; it costs a
    5-second timeout on a thread whose whole job is fire-and-forget.
    """
    try:
        remote = (srv.config.get("live_translation") or {}).get("remote") or {}
        if not (remote.get("enabled") and remote.get("endpoint")):
            return "", ""
        provenance = srv._remote_effective or srv._fetch_remote_provenance()
        return (provenance.get("mt.remote.effective.model", ""),
                provenance.get("mt.remote.effective.method", ""))
    except Exception:
        return "", ""  # an unreachable peer still leaves an install worth counting


def _send_livemap_ping(event, **fields):
    """Send one anonymous live-map ping. Returns whether the collector was reached.

    Call this on a daemon thread, never inline: it makes a network request, and neither
    a server boot nor a transcription start may wait on a collector that is slow, down,
    or unreachable because the box has no route out at all. Every failure is one printed
    line — the ping is the least important thing this process does.

    The URL and the shape of the two events live in stt/livemap.py; what stays here is
    the part that cannot be unit-tested without a network: the config read, the install
    id, the hardware probe, and the request itself.
    """
    try:
        endpoint = (srv.config.get("analytics", {}) or {}).get("endpoint")
        # No collector, no probe: an opted-out install does no analytics work at all,
        # not even the LAN round trip to its own peer.
        _remote_model, _remote_method = (_remote_ping_provenance()
                                         if str(endpoint or "").strip() else ("", ""))
        url = _livemap.build_ping_url(
            endpoint,
            event=event,
            os_name=_livemap.os_name_for_platform(sys.platform),
            version=_livemap.numeric_version(srv.SERVER_DISPLAY_VERSION, srv.SERVER_VERSION),
            commit=srv.SERVER_COMMIT,
            os_version=srv.SERVER_OS_VERSION,
            arch=srv.SERVER_ARCH,
            # Cached after the first probe; on a CPU-only box this is blank, which is
            # itself the answer to half the "why is it slow" questions.
            gpu=_livemap.gpu_label(_probe_hardware().get("gpu_name") or ""),
            # A trial is not an install. The collector filters on this, so a demo
            # that failed to say so would be counted as a church running the app.
            src="demo" if srv.DEMO else ("dev" if srv.SERVER_IS_DEV else ""),
            as_root=getattr(os, "geteuid", None) is not None and os.geteuid() == 0,
            **_livemap.install_fields_from_config(srv.config, remote_model=_remote_model,
                                                  remote_method=_remote_method),
            **fields)
        if url is None:
            return False  # blank endpoint: the operator has opted out
        import requests as _req
        _req.get(url, headers={"X-Install-Id": srv._get_install_id()}, timeout=10)
        return True
    except Exception as e:
        print(f"[LIVEMAP] Ping failed ({event}): {e}")
        return False


def _ping_transcription_started():
    """Tell the live map a session has begun, from whichever path began it.

    Four places put {"command": "start"} on the control queue, and for a long time
    only the /api/transcription/start route pinged. An install running with
    audio.autostart therefore reported itself alive at every boot and never once
    reported a service — precisely inverted for the unattended installs that caption
    every service they are used for. Calibration is deliberately excluded: it starts a
    real session, but to set levels, and the map counts services.
    """
    threading.Thread(
        target=_send_livemap_ping,
        args=(_livemap.EVENT_TRANSCRIPTION_START,),
        kwargs=_livemap.ping_fields_from_config(srv.config),
        daemon=True, name="livemap-transcription-start").start()


def _livemap_app_start_worker():
    """The app-start ping, with one retry for a box that boots faster than its network.

    .62 starts under systemd at boot, where DNS is routinely not up yet when this
    thread runs. A single attempt would fail there nearly every time and the app-start
    signal would be missing from exactly the installs that run unattended, so a failure
    is retried once a minute later. One retry, not a schedule: if the network is still
    down after a minute the machine has a real problem, and the next restart pings.
    """
    if _send_livemap_ping(_livemap.EVENT_APP_START):
        return
    # Event rather than sleep: a shutdown during the wait should not be held up by it.
    threading.Event().wait(60)
    _send_livemap_ping(_livemap.EVENT_APP_START)


def _get_total_ram_bytes():
    """Total physical RAM in bytes, stdlib only; 0 when unknown (no false warning)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            status = _MemStatus()
            status.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
            return 0
        if sys.platform == "darwin":
            import subprocess
            r = subprocess.run(["sysctl", "-n", "hw.memsize"],
                               capture_output=True, text=True, timeout=5)
            return int(r.stdout.strip()) if r.returncode == 0 else 0
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


def _probe_gpu():
    """``(name, vram_bytes)`` for CUDA device 0; either half is None when unknown.

    Name and VRAM come from the same source in one shot: the requirements check needs
    the size, the live-map ping needs the model, and asking nvidia-smi twice would pay
    the subprocess twice for one answer.

    Never triggers the heavy torch import itself: uses torch only when it is
    already in sys.modules, otherwise falls back to nvidia-smi (stdlib-only,
    works at startup before the lazy ML import runs).
    """
    try:
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return getattr(props, "name", None), int(props.total_memory)
            return None, None  # torch is loaded and says no CUDA — trust it
    except Exception:
        pass
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0 and r.stdout.strip():
            name, _, total = r.stdout.strip().splitlines()[0].partition(",")
            return name.strip() or None, int(float(total)) * 1024**2
    except Exception:
        pass
    return None, None


def _probe_apple_gpu_name():
    """The Apple Silicon chip ("Apple M2 Pro"), or None. The GPU is part of the SoC."""
    try:
        import subprocess
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip() or None
    except Exception:
        pass
    return None


def _probe_hardware():
    """Cached hardware snapshot; every field fails open (0 / None / False).

    VRAM is re-probed on later calls if it was unknown and torch has since
    been imported (the lazy ML import can happen after startup).
    """
    with srv._HW_PROBE_LOCK:
        hw = srv._HW_PROBE_CACHE
        if hw is None:
            try:
                import platform as _platform  # module-level `platform` is sys.platform
                apple_silicon = sys.platform == "darwin" and _platform.machine() == "arm64"
            except Exception:
                apple_silicon = False
            gpu_name, vram = _probe_gpu()
            hw = {
                "ram_bytes": _get_total_ram_bytes(),
                "cpu_cores": os.cpu_count() or 0,
                "vram_bytes": vram,
                "has_cuda": vram is not None,
                "apple_silicon": apple_silicon,
                # Reported to the live map, not used for the requirements check. On a
                # Mac the accelerator is the SoC, so the chip name is the GPU name.
                "gpu_name": gpu_name or (_probe_apple_gpu_name() if apple_silicon else None),
            }
            srv._HW_PROBE_CACHE = hw
        elif hw["vram_bytes"] is None and "torch" in sys.modules:
            gpu_name, vram = _probe_gpu()
            hw["vram_bytes"] = vram
            hw["has_cuda"] = vram is not None
            hw["gpu_name"] = gpu_name or hw.get("gpu_name")
    try:
        import shutil
        hw["disk_free_bytes"] = shutil.disk_usage(srv.APP_DIR).free  # cheap; keep current
    except Exception:
        hw["disk_free_bytes"] = 0
    return hw


def _estimate_memory_requirements(cfg, gpu_available=False, unified=False):
    """Thin shim: pure math lives in stt.model_memory; inject MODELS_DIR."""
    return estimate_memory_requirements(cfg, srv.MODELS_DIR, gpu_available=gpu_available, unified=unified)


def _check_system_requirements(cfg=None, hw=None):
    """Thin shim: default cfg/hw to the live config + cached probe (both IO),
    then delegate to the pure stt.model_memory.check_system_requirements."""
    if cfg is None:
        cfg = srv.config
    if hw is None:
        hw = _probe_hardware()
    return check_system_requirements(cfg, hw, srv.MODELS_DIR)
