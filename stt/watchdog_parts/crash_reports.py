"""Recording crashes, and reporting them where that is switched on.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import hashlib
import logging
import os
import platform
import re
import sys

wd: Any = None


def _crash_fingerprint(log_tail: str) -> str:
    """Stable 12-char hash of the crash signature (traceback, minus line numbers)."""
    lines = log_tail.splitlines()
    sig_lines = []
    for line in lines[-60:]:
        s = line.strip()
        if any(kw in s for kw in ('Error', 'Exception', 'Traceback', 'CRITICAL', 'File "',
                                   'dyld', 'library load', 'system policy')):
            # Strip line numbers so the same bug hashes identically across versions
            sig_lines.append(re.sub(r',\s*line\s+\d+', '', s))
    signature = '\n'.join(sig_lines) if sig_lines else log_tail[-300:]
    return hashlib.sha256(signature.encode('utf-8', errors='replace')).hexdigest()[:12]


def _run_crash_report_test():
    wd.setup_logging()
    reporter = wd.CrashReporter()
    # Synthesize a crash and write it locally (bypass the cooldown for the test).
    reporter._state = {}
    reporter._write_local(exit_code=1, consecutive_crashes=1, cfg=wd.load_config())
    latest = None
    try:
        files = [os.path.join(reporter._CRASH_DIR, n) for n in os.listdir(reporter._CRASH_DIR)]
        latest = max(files, key=os.path.getmtime) if files else None
    except OSError:
        pass
    if latest:
        print(f"[test] OK — wrote local crash dump: {latest}")
    else:
        print("[test] FAIL — no crash dump was written (check logs/ permissions)")
        raise SystemExit(1)


def _provision_fingerprint(exc):
    """A stable Sentry grouping key for a provisioning failure.

    The raw message cannot group: it ends in the last five lines of uv output,
    which name a per-run temporary build directory, so every machine and every
    attempt lands on its own issue. Keep the part that identifies the failure —
    the command, with home directories already redacted by ``Provisioner._run``
    — and whether it is the kind that a retry can fix.
    """
    if isinstance(exc, wd.InsufficientDiskError):
        # The message carries this machine's free GB; one issue for all of them.
        return ["provisioning", type(exc).__name__]
    message = wd.redact_home_paths(str(exc))
    command = message.split(" — last output:")[0].strip()
    kind = "permanent" if wd._is_permanent_dep_failure(message) else "transient"
    return ["provisioning", type(exc).__name__, command, kind]


def _provision_level(exc):
    """Sentry level for a provisioning failure: a full disk is the operator's to
    fix, so it is counted as a warning rather than filed as an error."""
    return "warning" if isinstance(exc, wd.InsufficientDiskError) else None


def _dep_failure_fingerprint(stage, message):
    """Grouping key for an auto-update dependency failure.

    The logged message ends in uv's last output, which names a per-run temporary
    build directory, so grouping on it minted one Sentry issue per retry. Keep
    the command and whether a retry can fix it, as _provision_fingerprint does."""
    command = wd.redact_home_paths(message).split(" — last output:")[0].strip()
    kind = "permanent" if wd._is_permanent_dep_failure(message) else "transient"
    return ["auto-update", stage, command, kind]


def _log_grouped(level, message, fingerprint):
    """logging.log with a Sentry fingerprint on the event the record becomes."""
    try:
        import sentry_sdk
        scope_cm = sentry_sdk.new_scope()
    except Exception:
        scope_cm = None
    if scope_cm is None:
        logging.log(level, message)
        return
    with scope_cm as scope:
        scope.fingerprint = fingerprint
        logging.log(level, message)


def _sentry_capture(exc, fingerprint=None, level=None):
    """Best-effort capture+flush of a watchdog-side exception (e.g. a
    provisioning failure). Silent no-op when the SDK is absent or Sentry is
    disabled; the flush matters because the headless path exits right after.
    ``level`` overrides the event's level, e.g. "warning" for a condition of the
    operator's machine rather than a fault of ours."""
    try:
        import sentry_sdk
    except Exception:
        return
    scope_cm = None
    if fingerprint or level:
        try:
            scope_cm = sentry_sdk.new_scope()
        except Exception:
            # An SDK too old for new_scope, or a scope API that moved. Grouping
            # is a nicety; the report is the point, so fall through without it.
            scope_cm = None
    try:
        if scope_cm is not None:
            with scope_cm as scope:
                if fingerprint:
                    scope.fingerprint = fingerprint
                if level:
                    scope.level = level
                sentry_sdk.capture_exception(exc)
        else:
            sentry_sdk.capture_exception(exc)
        sentry_sdk.flush(timeout=5)
    except Exception:
        pass


def _init_sentry():
    """Sentry error reporting + logs, on by default. Silent no-op when disabled
    in config or the SDK is absent. The frozen bootstrapper bundles the SDK
    (see packaging/watchdog.spec) so even first-run provisioning failures are
    reported; source runs report once the venv provides sentry-sdk."""
    try:
        cr = wd.load_config().get("crash_reporting", {})
    except Exception:
        cr = {}
    if not cr.get("sentry_enabled", True):
        return
    dsn = (cr.get("sentry_dsn", "") or "").strip() or wd._SENTRY_DEFAULT_DSN
    try:
        import sentry_sdk
        release = None
        try:
            release = "stt@" + wd.read_version()
        except Exception:
            pass
        sentry_sdk.init(
            dsn=dsn,
            release=release,
            # PII off: no client IP addresses, headers or cookies. Opt-in via a
            # new key — see the note in speech_to_text.py's _init_sentry.
            send_default_pii=bool(cr.get("sentry_send_pii_optin", False)),
            # Frame locals can hold install paths and config values.
            include_local_variables=False,
            # Drops sys.argv and rewrites home directories to <home>. Without
            # it a provisioning failure puts the operator's username in the
            # issue title, which the server process has never done.
            # Annotated with plain dicts, which is what the hook actually
            # receives; the SDK's stub says Event (a TypedDict) and the two do
            # not unify. crash_reports must stay stdlib-only — it is imported
            # by the frozen bootstrapper — so it cannot import the type.
            before_send=wd.scrub_event,  # type: ignore[arg-type]
            # Otherwise the SDK sends socket.gethostname().
            server_name="stt",
            # The watchdog logs via the logging module — these become Sentry Logs
            enable_logs=bool(cr.get("sentry_enable_logs", True)),
        )
        sentry_sdk.set_tag("process", "watchdog")
        # A dependency failure on macOS x86_64 means one of two different
        # things — an Intel Mac, or the Intel build running under Rosetta on
        # Apple Silicon — and the advice differs. Neither the platform tag in
        # uv's error nor anything else in the report tells them apart.
        sentry_sdk.set_tag("arch", platform.machine())
        if sys.platform == "darwin":
            sentry_sdk.set_tag("mac_hardware",
                               "arm64" if wd._mac_hardware_is_arm64() else "x86_64")
        print("[SENTRY] Error reporting enabled")
    except ImportError:
        pass
    except Exception as e:
        print(f"[SENTRY] Init failed (continuing without): {e}")
