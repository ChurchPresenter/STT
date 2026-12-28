"""Loading and saving the settings, and starting crash reporting from them.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import json
import os
import uuid

from stt import config_utils as _config_utils, livemap as _livemap
from stt.config_utils import (
    _atomic_write_json,
    _merge_missing_keys,
    drop_retired_keys,
    resolve_timezone as _resolve_timezone,
    system_timezone as _system_timezone,
)
from stt.crash_reports import scrub_event as _sentry_scrub_request, sentry_environment as _sentry_environment

srv: Any = None


def _config_snapshot():
    """A coherent deep copy of the global config, taken under _config_lock, for
    pushing to the hot-reload queue (a shallow copy would still share nested
    dicts and could be observed mid-mutation)."""
    import copy as _copy
    with srv._config_lock:
        return _copy.deepcopy(srv.config)


def save_config(config_to_save):
    """Save configuration to config.json atomically with error handling."""
    try:
        with srv._config_lock, srv._config_file_lock:
            _atomic_write_json(srv.CONFIG_FILE, config_to_save)
        print(f"[OK] Configuration saved to '{srv.CONFIG_FILE}'")
        # Single choke point for session provenance: any settings change that
        # reaches disk is recorded against the running session, whichever route
        # made it. Guarded because config persistence is critical and must not
        # fail on a provenance problem.
        #
        # The probe is not defensive padding: this module *does* call save_config
        # during its own import — the password-generation block below runs at
        # import and writes the generated password — and the sync function is not
        # defined until later in the file. Catching the resulting NameError and
        # warning made every fresh start print a provenance failure that had not
        # happened: there is no session to record against during import
        # (transcription_state is not bound yet), so there is nothing to sync and
        # nothing lost. Distinguishing "not yet defined" from a real failure keeps
        # the warning meaningful for the cases that are.
        _sync = vars(srv).get("_sync_session_meta_from_config")
        if _sync is not None:
            try:
                _sync()
            except Exception as e:
                print(f"[SESSION-META] WARNING: could not sync provenance after save: {e}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to save config: {e}")
        return False


def _get_install_id():
    """Stable anonymous UUID for the live-map ping; generated once and persisted."""
    with srv._install_id_lock:
        analytics = srv.config.setdefault("analytics", {})
        iid, changed = _livemap.ensure_install_id(analytics, lambda: str(uuid.uuid4()))
        if changed:
            save_config(srv.config)
        return iid


def load_word_highlighting():
    """Load word highlighting configuration from separate file"""
    if os.path.exists(srv.WORD_HIGHLIGHTING_FILE):
        try:
            with open(srv.WORD_HIGHLIGHTING_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[ERROR] Failed to load word highlighting config: {e}")
    return {"enabled": True, "words": []}


def save_word_highlighting(data):
    """Save word highlighting configuration to separate file"""
    try:
        _atomic_write_json(srv.WORD_HIGHLIGHTING_FILE, data, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to save word highlighting config: {e}")
        return False


def _restore_config_from_template(reason=""):
    """Copy the bundled config.default.json over CONFIG_FILE. Returns True on success."""
    return _config_utils.restore_config_from_template(srv.CONFIG_TEMPLATE_FILE, srv.CONFIG_FILE, reason)


def load_config():
    """Load configuration from config.json.

    config.default.json (bundled, read from BUNDLE_DIR) is the canonical template.
    It seeds a fresh config.json on first run and is used to recover from a
    missing or corrupted config.json. On every load, settings present in the
    template but missing from config.json (added in later releases) are patched
    in and written back; user-set values are never overwritten."""
    # First run: no config.json yet -> seed from the bundled template.
    if not os.path.exists(srv.CONFIG_FILE):
        if _restore_config_from_template("create config.json"):
            print(f"[OK] Created '{srv.CONFIG_FILE}' from config.default.json")
            print("[NOTE] Edit this file to configure your settings.")
        else:
            raise FileNotFoundError(
                f"Neither '{srv.CONFIG_FILE}' nor template '{srv.CONFIG_TEMPLATE_FILE}' exist; cannot start."
            )

    try:
        # encoding= is load-bearing: config.json is seeded as a byte-copy of the
        # UTF-8 template, whose hallucination-phrase list is Cyrillic. Without it,
        # Windows reads cp1252 and dies on bytes cp1252 leaves undefined (0x81…),
        # which quarantined the freshly seeded config in an infinite crash loop
        # (seen in the field on 26.1.146).
        with open(srv.CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
        print(f"[OK] Loaded configuration from '{srv.CONFIG_FILE}'")
    except OSError as e:
        # A read failure (permissions, I/O) is NOT corruption: the file's content
        # may be perfectly good, so displacing it and seeding defaults would
        # silently discard the user's settings. Fail loudly instead.
        raise RuntimeError(
            f"Cannot read '{srv.CONFIG_FILE}': {e}. If the file is owned by another "
            f"user (e.g. root after running the server with sudo), fix it with: "
            f"sudo chmod 644 {srv.CONFIG_FILE}"
        ) from e
    except Exception as e:
        # Corrupted config.json (readable but unparseable): back up the bad file,
        # then rewrite a fresh one from the template so the app can still start.
        print(f"[CONFIG] ERROR: could not parse '{srv.CONFIG_FILE}': {e}")
        from datetime import datetime
        import shutil
        try:
            corrupt_path = f"{srv.CONFIG_FILE}.corrupt.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.move(srv.CONFIG_FILE, corrupt_path)
            print(f"[CONFIG] Backed up corrupt config to '{corrupt_path}'")
        except Exception as move_err:
            print(f"[CONFIG] WARNING: could not back up corrupt config: {move_err}")
        if not _restore_config_from_template("recover config.json"):
            raise
        with open(srv.CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
        print(f"[CONFIG] Recovered '{srv.CONFIG_FILE}' from config.default.json")

    # Migrate old use_english_model format to new .en model names
    migrated = False
    for section in ["model", "file_transcription"]:
        if section in config:
            # Handle top-level model section
            if section == "model" and "whisper" in config[section]:
                whisper = config[section]["whisper"]
                if whisper.get("use_english_model", False):
                    model = whisper.get("model", "base")
                    if model in ["tiny", "base", "small", "medium"] and not model.endswith(".en"):
                        whisper["model"] = f"{model}.en"
                        print(f"[MIGRATION] Converted model '{model}' to '{model}.en'")
                        migrated = True
                # Remove the old flag
                if "use_english_model" in whisper:
                    whisper.pop("use_english_model")
                    migrated = True

            # Handle file_transcription model section
            elif section == "file_transcription" and "model" in config[section]:
                if "whisper" in config[section]["model"]:
                    whisper = config[section]["model"]["whisper"]
                    if whisper.get("use_english_model", False):
                        model = whisper.get("model", "base")
                        if model in ["tiny", "base", "small", "medium"] and not model.endswith(".en"):
                            whisper["model"] = f"{model}.en"
                            print(f"[MIGRATION] Converted file transcription model '{model}' to '{model}.en'")
                            migrated = True
                    # Remove the old flag
                    if "use_english_model" in whisper:
                        whisper.pop("use_english_model")
                        migrated = True

    # Drop settings that were removed from the template (stt/config_utils.RETIRED_KEYS)
    if drop_retired_keys(config):
        print("[MIGRATION] Removed retired settings from config.json")
        migrated = True

    # Save migrated config
    if migrated:
        try:
            with srv._config_file_lock:
                _atomic_write_json(srv.CONFIG_FILE, config)
            print("[MIGRATION] Config file updated and saved")
        except Exception as e:
            print(f"[MIGRATION] Warning: Could not save migrated config: {e}")

    # Patch in settings added since this config.json was created (e.g. a new
    # auto_update block), so older installs pick up new defaults without manual
    # edits. Only missing keys are added; user-set values are never overwritten.
    try:
        with open(srv.CONFIG_TEMPLATE_FILE, "r", encoding="utf-8") as f:
            template = json.load(f)
        if _merge_missing_keys(config, template):
            with srv._config_file_lock:
                _atomic_write_json(srv.CONFIG_FILE, config)
            print("[CONFIG] Added new default settings missing from config.json")
    except Exception as e:
        print(f"[CONFIG] Warning: could not patch missing defaults: {e}")

    return config


def _init_sentry():
    """Sentry error reporting, logs, tracing, and profiling — on by default,
    disabled via crash_reporting.sentry_enabled = false. Runs in the web
    process and again in the transcription worker (which re-imports this
    module). Never blocks boot.

    The worker needs one extra thing to actually report: sentry_sdk hooks
    uncaught exceptions through sys.excepthook, and multiprocessing never calls
    it in a child. _report_worker_crash captures and flushes by hand, and
    install_crash_diagnostics chains sys.excepthook rather than replacing it so
    this init is not silently undone. Both fixed together — see
    stt/worker_crash.py.

    Deliberately configured to carry no user content: no request bodies, no
    frame locals, no PII (IP addresses/headers). Scrubbing, and the dropping of
    engineio's websocket-upgrade exceptions, live in stt/crash_reports.py."""
    cr = srv.config.get("crash_reporting", {})
    if not cr.get("sentry_enabled", True):
        return
    dsn = (cr.get("sentry_dsn", "") or "").strip() or srv._SENTRY_DEFAULT_DSN
    try:
        import sentry_sdk
        from sentry_sdk.integrations.flask import FlaskIntegration
        try:
            with open(os.path.join(srv.BUNDLE_DIR, "VERSION"), encoding="utf-8") as _vf:
                release = "stt@" + _vf.read().strip()
        except OSError:
            release = None
        sentry_sdk.init(
            dsn=dsn,
            integrations=[FlaskIntegration()],
            release=release,
            # Left unset the SDK files everything under "production", which put a
            # visitor's demo crash in the same environment as a running service.
            environment=_sentry_environment(srv.DEMO),
            # PII off: no client IP addresses, headers or cookies. Opt-in via a
            # new key, so installs carrying the old sentry_send_pii=true default
            # in their config.json are healed rather than grandfathered.
            send_default_pii=bool(cr.get("sentry_send_pii_optin", False)),
            # Request bodies can hold transcript text (/api/translate),
            # dictionary entries and file paths — never send them.
            max_request_body_size="never",
            # Frame locals routinely hold the text being transcribed/translated.
            include_local_variables=False,
            # Runs on errors and on sampled transactions alike.
            before_send=_sentry_scrub_request,
            before_send_transaction=_sentry_scrub_request,
            # Left unset the SDK fills this with socket.gethostname(), which on
            # a church PC is often the building or the operator's name.
            server_name="stt",
            # Forward logging-module records as Sentry Logs (watchdog uses
            # logging heavily; the server mostly print()s, which is not captured)
            enable_logs=bool(cr.get("sentry_enable_logs", True)),
            # NOT 1.0: the web UI polls ~2x/second, so full tracing would be
            # ~100k+ transactions per viewer per day
            traces_sample_rate=float(cr.get("sentry_traces_sample_rate", 0.1)),
            # Continuous profiling is OFF unless explicitly opted in: the SDK's
            # profiler thread (continuous_profiler._sample_stack/extract_stack)
            # repeatedly segfaulted the server while sampling other threads'
            # stacks — every faulthandler dump named it as the crashing thread.
            # Gated behind a new key (not the old sample-rate) so installs with
            # the old 1.0 default materialized in config.json are healed too.
            profile_session_sample_rate=(
                float(cr.get("sentry_profile_session_sample_rate", 1.0))
                if cr.get("sentry_profiling_enabled", False) else 0.0
            ),
            profile_lifecycle=cr.get("sentry_profile_lifecycle", "trace"),
        )
        sentry_sdk.set_tag("process", "server")
        # A crash in the demo is a packaging bug on a machine we will never see, which
        # is the whole reason to report it — but it must never be counted against the
        # real application. Tagged rather than filtered client-side so the demo's
        # crashes stay searchable on their own.
        sentry_sdk.set_tag("demo", "yes" if srv.DEMO else "no")
        _prof = "profiling" if cr.get("sentry_profiling_enabled", False) else "no profiling"
        print(f"[SENTRY] Error reporting enabled (logs + traces + {_prof})"
              + (" [demo]" if srv.DEMO else ""))
    except ImportError:
        print("[SENTRY] sentry-sdk is not installed — rerun the installer or: uv pip install 'sentry-sdk[flask]'")
    except Exception as e:
        print(f"[SENTRY] Init failed (continuing without): {e}")


# Timezone Helper Function
def get_configured_timezone():
    """The timezone transcript rows are stamped in.

    Honours config["timezone"]; mode "auto" (the default) means the machine's own
    zone, anything else uses "value" as an IANA name. A name this machine cannot
    load falls back to the system zone with a warning rather than raising —
    timestamps are written on every row, so a typo in a setting must not be able to
    stop a service from recording.
    """
    tz, note = _resolve_timezone(srv.config.get("timezone"), _system_timezone())
    if note:
        print(f"[TIMEZONE] {note}")
    return tz
