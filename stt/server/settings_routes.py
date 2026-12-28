"""The settings, logs and calibration routes.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import time

from stt import config_secrets as _config_secrets, request_log as _request_log
from stt.calibration import analyze_calibration_data
from stt.coercion import coerce_int
from stt.config_utils import (
    _atomic_write_json,
    is_known_timezone as _is_known_timezone,
    resolve_timezone as _resolve_timezone,
    system_timezone as _system_timezone,
)
from stt.nllb_catalog import supported_target
from stt.session_meta import changed_keys as _session_meta_changed_keys

srv: Any = None


def get_config():
    """API endpoint to get current configuration"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        auth = srv.config.get("web_server", {}).get("password_auth", {})
        return srv.jsonify({
            "success": True,
            "config": _config_secrets.masked(srv.config),
            "default_password": bool(auth.get("enabled")) and _config_secrets.is_shipped_password(auth.get("password")),
        })
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def _log_window_args():
    """Parse ?since=/?until= (epoch seconds) off the current request.

    Returns ``(since, until)``, either of which is None when the argument is
    absent or unparseable — a malformed bound widens the view rather than
    failing the request, matching how ?limit= is handled.
    """
    bounds = []
    for name in ("since", "until"):
        raw = srv.request.args.get(name)
        try:
            bounds.append(float(raw) if raw not in (None, "") else None)
        except (TypeError, ValueError):
            bounds.append(None)
    return bounds[0], bounds[1]


def api_logs():
    """Return recent access-log entries (newest first), with optional filters:
    ?source=web|api|socket, ?kind=http|connection|action, ?ip=<exact address>,
    ?origin=local|lan|tunnel, ?search=<substr>, ?hide_polling=1 (drop
    high-frequency dashboard polling), ?since=/?until= (epoch seconds bounding
    the half-open window [since, until)), ?limit=<n>. Each entry carries the
    reverse-DNS ``hostname`` for its IP when one is already cached (see
    /api/logs/ips)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    if srv.request_logger is None:
        return srv.jsonify({"success": True, "entries": [], "total": 0, "enabled": False})
    try:
        limit = int(srv.request.args.get("limit", 200))
    except (TypeError, ValueError):
        limit = 200
    limit = max(1, min(limit, 2000))
    since, until = _log_window_args()
    try:
        hide_polling = srv.request.args.get("hide_polling") in ("1", "true", "yes")
        entries = srv.request_logger.query(
            source=(srv.request.args.get("source") or None),
            kind=(srv.request.args.get("kind") or None),
            ip=(srv.request.args.get("ip") or None),
            origin=(srv.request.args.get("origin") or None),
            search=(srv.request.args.get("search") or None),
            exclude_paths=srv.POLLING_LOG_PATHS if hide_polling else None,
            since=since,
            until=until,
            limit=limit,
        )
        # Reverse-DNS only for addresses on our own network. Resolving a tunnel
        # visitor's public IP would hand it to a DNS resolver for no operational
        # benefit — the row already names them.
        names = srv.hostname_cache.get_many({
            e.get("ip") for e in entries
            if e.get("ip") and e.get("origin") != _request_log.ORIGIN_TUNNEL
        })
        for entry in entries:
            entry["hostname"] = names.get(entry.get("ip"))
        return srv.jsonify({
            "success": True,
            "entries": entries,
            "total": srv.request_logger.count(since=since, until=until),
            "enabled": srv._access_log_enabled(),
        })
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def api_logs_ips():
    """Return every distinct client IP in the access log, busiest first.

    Feeds the log viewer's IP filter. Each entry is
    ``{ip, count, last_ts, hostname}`` — the hostname is the cached reverse-DNS
    name, or null while the (background) lookup is still running or when the
    address has no PTR record. ?hide_polling=1 excludes the same dashboard
    polling paths the entry list hides, and ?since=/?until= bound the same
    window, so the counts describe what the viewer is showing."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    if srv.request_logger is None:
        return srv.jsonify({"success": True, "ips": []})
    since, until = _log_window_args()
    try:
        hide_polling = srv.request.args.get("hide_polling") in ("1", "true", "yes")
        rows = srv.request_logger.distinct_ips(
            exclude_paths=srv.POLLING_LOG_PATHS if hide_polling else None,
            since=since,
            until=until,
            limit=500,
        )
        names = srv.hostname_cache.get_many([row["ip"] for row in rows])
        for row in rows:
            row["hostname"] = names.get(row["ip"])
        return srv.jsonify({"success": True, "ips": rows})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def api_logs_clear():
    """Delete all access-log entries."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        if srv.request_logger is not None:
            srv.request_logger.clear()
        return srv.jsonify({"success": True})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def update_config():
    """API endpoint to update configuration"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        new_config = srv.request.get_json()

        if not new_config:
            return srv.jsonify(
                {"success": False, "error": "No configuration data provided"}
            ), 400

        _config_secrets.drop_unchanged(new_config)
        _prev_password = srv.config.get("web_server", {}).get("password_auth", {}).get("password")

        # Deep merge to preserve fields not sent from frontend (like audio.backend)
        def deep_merge(base, updates):
            """Recursively merge updates into base, preserving existing fields"""
            for key, value in updates.items():
                if (
                    key in base
                    and isinstance(base[key], dict)
                    and isinstance(value, dict)
                ):
                    deep_merge(base[key], value)
                else:
                    base[key] = value
            return base

        # Snapshot restart-relevant values BEFORE merging — deep_merge mutates
        # `config` in place, so reading them afterwards (or re-loading the file
        # once it's written) would always match the new values and the
        # "restart required" prompt would never fire. These settings are not
        # hot-reloadable (model/VAD are bound at worker init).
        _prev_whisper_model = srv.config.get("whisper", {}).get("model")
        _prev_vad_enabled = srv.config.get("vad", {}).get("enabled")
        # Snapshot the target language too, so a change made via the generic
        # /api/config editor (not the Translations tab) still reaches a paired
        # offload server. The model is not snapshotted: an offload server runs its
        # own model and this machine no longer has an opinion about it.
        _lt_prev = srv.config.get("live_translation", {})
        _prev_lt_target = _lt_prev.get("target_language")
        # Provenance snapshot before the merge, for the same reason: deep_merge
        # mutates config in place, so a post-merge read can't see what changed.
        # This is the hot-reload path (config edited outside the Translations tab),
        # so without it a mid-session retune would leave no record.
        _meta_before = srv._current_session_meta()

        # Merge new config into existing config (preserves backend and other fields)
        with srv._config_lock:
            srv.config = deep_merge(srv.config, new_config)
        srv._ensure_server_password()
        if srv.config.get("web_server", {}).get("password_auth", {}).get("password") != _prev_password:
            # Whoever knew the old password is logged out, except the person changing it.
            with srv.auth_sessions_lock:
                for _tok in [t for t in srv.auth_sessions if t != srv.request.cookies.get("auth_session")]:
                    del srv.auth_sessions[_tok]

        # Live transcription requires temperature 0: nonzero output varies between
        # re-transcription passes, so same_output_threshold finalization never
        # triggers and no rows are ever saved.
        live_temp_clamped = False
        _live_decode = srv.config.get("whisper_decoding", {}).get("live_transcription")
        if isinstance(_live_decode, dict) and "temperature" in _live_decode:
            _temp = _live_decode["temperature"]
            if isinstance(_temp, (list, tuple)) or (_temp or 0) != 0:
                _live_decode["temperature"] = 0.0
                live_temp_clamped = True

        # If the audio device selection changed, also persist a stable name-based
        # identifier so the correct card can be re-found after ALSA index reshuffles
        # across reboots (USB vs onboard/GPU HDA enumeration order is not stable).
        try:
            new_mic = new_config.get("audio", {}).get("default_microphone")
            if new_mic:
                # Durable "the user actively chose an input" flag. Value alone
                # can't signal this: the Default device saves as "default"
                # (same as the initial value), and on macOS there's no ALSA
                # card_id to populate default_microphone_name. The flag lets the
                # setup checklist tick off even when Default is selected.
                srv.config.setdefault("audio", {})["microphone_selected"] = True
            if new_mic and os.path.isfile(new_mic):
                # A "Test Audio File" selection is a file path, not hardware. Clear the
                # stale stable-name so it doesn't keep resolving to a real device.
                srv.config.setdefault("audio", {})["default_microphone_name"] = ""
            elif new_mic:
                from stt.audio_capture import list_audio_devices, name_to_save
                markers = srv.config.get("audio", {}).get("deprioritize_device_markers", [])
                stable_name = name_to_save(new_mic, list_audio_devices(deprioritize_markers=markers))
                # One sent along with the choice is the caller's own.
                if stable_name or (stable_name == "" and not new_config["audio"].get("default_microphone_name")):
                    srv.config.setdefault("audio", {})["default_microphone_name"] = stable_name
        except Exception as e:
            srv.app_logger.warning(f"Could not derive stable microphone name: {e}")

        # Write to config file
        with srv._config_file_lock:
            _atomic_write_json(srv.CONFIG_FILE, srv.config)

        # Send config update through queue for hot-reload
        try:
            srv.config_queue.put({"type": "config_update", "config": srv._config_snapshot()})
        except (OSError, ValueError):
            pass  # Queue might be full or process not ready

        # Propagate live-translation model/language changes to a paired offload
        # server — these can't ride the per-request payload, so without this the
        # remote keeps its old model/precision/voice after a /api/config edit.
        try:
            _lt_now = srv.config.get("live_translation", {})
            _new_target = _lt_now.get("target_language")
            if _new_target and _new_target != _prev_lt_target \
                    and supported_target(_new_target, _lt_now.get("translation_method", "nllb")):
                # The helper needs config to hold the OLD language so its old!=new
                # side-effects fire; deep_merge already wrote the new value.
                srv.config["live_translation"]["target_language"] = _prev_lt_target
                srv._apply_translation_language_switch(_new_target)
        except Exception as e:
            print(f"[REMOTE] Could not propagate live_translation change to remote: {e}")

        # This route writes config directly rather than through save_config, so
        # the provenance choke point has to be invoked explicitly here.
        srv._sync_session_meta_from_config()
        _meta_changes = _session_meta_changed_keys(_meta_before, srv._current_session_meta())
        if any(k.startswith(("mt.offloaded", "mt.remote.")) for k in _meta_changes):
            srv._reprobe_remote_provenance_async()

        # Determine which settings need restart (compare pre-merge snapshot
        # against the now-merged config)
        needs_restart = False
        restart_reason = []

        if _prev_whisper_model != srv.config.get("whisper", {}).get("model"):
            needs_restart = True
            restart_reason.append("Whisper model changed")

        if _prev_vad_enabled != srv.config.get("vad", {}).get("enabled"):
            needs_restart = True
            restart_reason.append("VAD enabled/disabled")

        message = "Configuration updated successfully!"
        if live_temp_clamped:
            message += " Live temperature forced to 0 — nonzero values prevent segment finalization."
        if needs_restart:
            message += ' Some changes require restarting the transcription process. Use the "Restart Transcription" button.'
        else:
            message += " Changes will be applied automatically within a few seconds."

        return srv.jsonify(
            {
                "success": True,
                "message": message,
                "config": _config_secrets.masked(srv.config),
                "needs_restart": needs_restart,
                "restart_reason": restart_reason,
            }
        )
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def reset_config():
    """API endpoint to reset configuration to defaults with optional backup"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        # Check if backup is requested
        request_data = srv.request.get_json() or {}
        create_backup = request_data.get("create_backup", False)
        backup_path = None

        # Create backup if requested
        if create_backup and os.path.exists(srv.CONFIG_FILE):
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"{srv.CONFIG_FILE}.backup.{timestamp}"

            try:
                import shutil
                shutil.copy2(srv.CONFIG_FILE, backup_path)
                print(f"[OK] Config backup created: {backup_path}")
            except Exception as backup_error:
                print(f"[WARNING] Failed to create backup: {backup_error}")
                # Continue with reset even if backup fails
                backup_path = None

        # Reset to defaults: reseed config.json from the canonical template, then
        # reload it (same path as first-run init).
        if not srv._restore_config_from_template("reset config to defaults"):
            return srv.jsonify({"success": False, "error": "Default config template is missing; cannot reset."}), 500
        srv.config = srv.load_config()
        srv._ensure_server_password()

        # Send config update through queue
        try:
            srv.config_queue.put({"type": "config_update", "config": srv._config_snapshot()})
        except (OSError, ValueError):
            pass

        response_data = {
            "success": True,
            "message": 'Configuration reset to defaults. Use "Restart Transcription" button to apply changes.',
            "config": _config_secrets.masked(srv.config),
            "needs_restart": True,
        }

        if backup_path:
            response_data["backup_path"] = backup_path

        return srv.jsonify(response_data)
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def start_calibration():
    """Start calibration mode to analyze environment and suggest optimal settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    try:
        # Get duration and skip_step1 from request
        request_data = srv.request.get_json() or {}
        # Clamp to a numeric range: this flows to the transcription worker
        # (elapsed >= duration, duration * 2); a non-numeric value would crash it.
        duration = coerce_int(request_data.get("duration"), 15, lo=3, hi=120)
        skip_step1 = request_data.get("skip_step1", False)

        # Auto-start transcription if not running (calibration needs audio data)
        if not srv.transcription_state["running"]:
            print("[CALIBRATION] Auto-starting transcription for calibration...", flush=True)
            srv.control_queue.put({"command": "start"})
            srv.transcription_state["status"] = "starting"
            srv.transcription_state["message"] = "Starting for calibration..."

            # Wait for model to be fully loaded (status changes to "running")
            max_wait = 60  # Maximum 60 seconds for model loading
            waited = 0
            while srv.transcription_state["status"] != "running" and waited < max_wait:
                time.sleep(0.5)
                waited += 0.5
                if srv.transcription_state["status"] == "error":
                    return srv.jsonify({"success": False, "error": srv.transcription_state.get("error", "Model loading failed")}), 500

            if srv.transcription_state["status"] != "running":
                return srv.jsonify({"success": False, "error": "Timeout waiting for model to load"}), 500

            print(f"[CALIBRATION] Model ready after {waited}s", flush=True)

        # Clear shared calibration data
        srv.calibration_data_shared["speech_samples"][:] = []
        srv.calibration_data_shared["noise_samples"][:] = []
        srv.calibration_data_shared["silence_durations"][:] = []
        srv.calibration_data_shared["energy_levels"][:] = []
        srv.calibration_data_shared["vad_probabilities"][:] = []

        # Clear step 1 data
        srv.calibration_step1_data["noise_energies"][:] = []
        srv.calibration_step1_data["avg_noise"] = 0.0
        srv.calibration_step1_data["max_noise"] = 0.0

        # Initialize shared calibration state for two-step process
        srv.calibration_state["active"] = True
        srv.calibration_state["start_time"] = time.time()
        srv.calibration_state["duration"] = duration
        srv.calibration_state["speech_samples"] = 0
        srv.calibration_state["noise_samples"] = 0
        srv.calibration_state["silence_samples"] = 0

        if skip_step1:
            # Skip directly to Step 2
            srv.calibration_state["step"] = 2
            srv.calibration_state["step1_complete"] = True
            # Use current energy threshold from config as noise baseline
            # This preserves user's existing tuning
            current_threshold = srv.config.get("audio", {}).get("energy_threshold", 300)
            # Use inverse of suggestion formula (suggested = avg_noise * 2.0)
            # So avg_noise = current_threshold / 2.0 to maintain round-trip consistency
            srv.calibration_step1_data["avg_noise"] = float(current_threshold / 2.0)
            srv.calibration_step1_data["max_noise"] = float(current_threshold)
            print(f"[CALIBRATION] Skipping Step 1, starting at Step 2 (speech only) - using current threshold {current_threshold} as baseline", flush=True)
        else:
            # Normal two-step process
            srv.calibration_state["step"] = 1
            srv.calibration_state["step1_complete"] = False
            print(f"[CALIBRATION] Started two-step calibration - {duration}s per step ({duration * 2}s total)", flush=True)

        # Send calibration command to transcription process via control queue
        srv.control_queue.put({
            "command": "start_calibration",
            "duration": duration
        })

        return srv.jsonify({
            "success": True,
            "message": f"Two-step calibration started ({duration}s per step)",
            "duration": duration,
            "total_duration": duration * 2
        })
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def calibration_status():
    """Get current calibration progress (two-step process)"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    if not srv.calibration_state["active"]:
        return srv.jsonify({"calibrating": False, "active": False})

    elapsed = time.time() - srv.calibration_state["start_time"]
    duration = srv.calibration_state.get("duration", 15)
    current_step = srv.calibration_state.get("step", 1)
    progress = min(100, int((elapsed / duration) * 100))

    return srv.jsonify({
        "calibrating": srv.calibration_state["active"],
        "active": srv.calibration_state["active"],
        "step": current_step,
        "step1_complete": srv.calibration_state.get("step1_complete", False),
        "progress": progress,
        "elapsed": round(elapsed, 1),
        "duration": duration,
        "samples_collected": {
            "noise": srv.calibration_state["noise_samples"],
            "speech": srv.calibration_state["speech_samples"],
            "silence": srv.calibration_state["silence_samples"],
        }
    })


def continue_calibration():
    """Continue calibration from Step 1 to Step 2"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    if not srv.calibration_state.get("step1_complete", False):
        return srv.jsonify({"success": False, "error": "Step 1 not complete yet"}), 400

    if srv.calibration_state.get("step", 1) != 1:
        return srv.jsonify({"success": False, "error": "Already on Step 2 or not calibrating"}), 400

    # Transition to step 2
    srv.calibration_state["step"] = 2
    srv.calibration_state["start_time"] = time.time()
    srv.calibration_state["reset_timer"] = True  # Signal transcription process to reset local timer

    print("[CALIBRATION] Transitioning to Step 2 - user clicked Start Step 2", flush=True)

    return srv.jsonify({"success": True, "message": "Starting Step 2"})


def calibration_results():
    """Get calibration results and suggested settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    if srv.calibration_state["active"]:
        return srv.jsonify({"success": False, "error": "Calibration still in progress"}), 400

    # Convert shared data to regular dict for analysis
    calibration_data = {
        "speech_samples": list(srv.calibration_data_shared["speech_samples"]),
        "noise_samples": list(srv.calibration_data_shared["noise_samples"]),
        "silence_durations": list(srv.calibration_data_shared["silence_durations"]),
        "energy_levels": list(srv.calibration_data_shared["energy_levels"]),
        "vad_probabilities": list(srv.calibration_data_shared["vad_probabilities"]),
    }

    if not calibration_data.get("energy_levels"):
        return srv.jsonify({"success": False, "error": "No calibration data available"}), 400

    try:
        # Analyze collected data
        results = analyze_calibration_data(calibration_data)

        return srv.jsonify({
            "success": True,
            "current_settings": {
                "energy_threshold": srv.config.get("audio", {}).get("energy_threshold", 3500),
                "phrase_timeout": srv.config.get("audio", {}).get("phrase_timeout", 2),
                "active_window_duration": srv.config.get("audio", {}).get("active_window_duration", 5.0),
                "confirmation_delay": srv.config.get("audio", {}).get("confirmation_delay", 1.5),
                "stride_length": srv.config.get("audio", {}).get("stride_length", 2.0),
                "vad_enabled": srv.config.get("vad", {}).get("enabled", True),
                "vad_threshold": srv.config.get("vad", {}).get("threshold", 0.5),
            },
            "suggested_settings": results["suggestions"],
            "analysis": results["analysis"],
            "confidence": results["confidence"],
        })
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_file_transcription_settings():
    """API endpoint to get file transcription settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    ft_config = srv.config.get("file_transcription", {})

    return srv.jsonify(
        {
            "success": True,
            "settings": {
                "use_gpu": ft_config.get("use_gpu", True),
                "language": ft_config.get("language", "auto"),
                "translate_enabled": ft_config.get("translate_enabled", False),
                "translate_to": ft_config.get("translate_to", "en"),
                "translation_model": ft_config.get("translation_model", "facebook/nllb-200-distilled-600M"),
                "translation_method": srv.config.get("live_translation", {}).get("translation_method", "nllb"),
                "model": {
                    "type": ft_config.get("model", {}).get("type", "whisper"),
                    "whisper": {
                        "model": ft_config.get("model", {})
                        .get("whisper", {})
                        .get("model", "base"),
                    },
                    "huggingface": {
                        "model_id": ft_config.get("model", {})
                        .get("huggingface", {})
                        .get("model_id", "openai/whisper-base"),
                        "use_flash_attention": ft_config.get("model", {})
                        .get("huggingface", {})
                        .get("use_flash_attention", False),
                    },
                    "custom": {
                        "model_path": ft_config.get("model", {})
                        .get("custom", {})
                        .get("model_path", ""),
                        "model_type": ft_config.get("model", {})
                        .get("custom", {})
                        .get("model_type", "whisper"),
                    },
                },
            },
        }
    )


def save_file_transcription_settings():
    """API endpoint to save file transcription settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)

    if "file_transcription" not in srv.config:
        srv.config["file_transcription"] = {}

    # Update settings
    if "use_gpu" in data:
        srv.config["file_transcription"]["use_gpu"] = data["use_gpu"]
    if "language" in data:
        srv.config["file_transcription"]["language"] = data["language"]
    if "translate_enabled" in data:
        srv.config["file_transcription"]["translate_enabled"] = data["translate_enabled"]
    if "translate_to" in data:
        srv.config["file_transcription"]["translate_to"] = data["translate_to"]
    if "translation_model" in data:
        srv.config["file_transcription"]["translation_model"] = data["translation_model"]

    # Update model settings
    if "model" in data:
        if "model" not in srv.config["file_transcription"]:
            srv.config["file_transcription"]["model"] = {}

        if "type" in data["model"]:
            srv.config["file_transcription"]["model"]["type"] = data["model"]["type"]

        if "whisper" in data["model"]:
            if "whisper" not in srv.config["file_transcription"]["model"]:
                srv.config["file_transcription"]["model"]["whisper"] = {}
            srv.config["file_transcription"]["model"]["whisper"].update(
                data["model"]["whisper"]
            )

        if "huggingface" in data["model"]:
            if "huggingface" not in srv.config["file_transcription"]["model"]:
                srv.config["file_transcription"]["model"]["huggingface"] = {}
            srv.config["file_transcription"]["model"]["huggingface"].update(
                data["model"]["huggingface"]
            )

        if "custom" in data["model"]:
            if "custom" not in srv.config["file_transcription"]["model"]:
                srv.config["file_transcription"]["model"]["custom"] = {}
            srv.config["file_transcription"]["model"]["custom"].update(
                data["model"]["custom"]
            )

    # Save to file
    srv.save_config(srv.config)

    return srv.jsonify(
        {"success": True, "message": "File transcription settings saved successfully"}
    )


def get_timezone_settings():
    """API endpoint to get timezone settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    tz_config = srv.config.get("timezone", {"mode": "auto", "value": ""})

    return srv.jsonify(
        {
            "success": True,
            "settings": {
                "mode": tz_config.get("mode", "auto"),
                "value": tz_config.get("value", ""),
            },
            # What the server is actually stamping rows with right now, which differs
            # from the setting until a restart.
            "effective": str(srv.configured_timezone),
        }
    )


def save_timezone_settings():
    """API endpoint to save timezone settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv._control_params(keep_blank=True)

    if "timezone" not in srv.config:
        srv.config["timezone"] = {}

    mode = str(data.get("mode", srv.config["timezone"].get("mode", "auto")) or "auto").strip().lower()
    value = str(data.get("value", srv.config["timezone"].get("value", "")) or "").strip()

    # Reject an unloadable zone here rather than accepting it and silently falling back
    # to the system zone at the next restart, which is what used to happen.
    if mode != "auto" and not _is_known_timezone(value):
        return srv.jsonify({
            "success": False,
            "error": (f"Unknown timezone {value!r}. Use an IANA name such as "
                      f"'America/New_York' or 'Europe/Kyiv', or set mode to 'auto' "
                      f"to follow the machine's own zone."),
        }), 400

    srv.config["timezone"]["mode"] = mode
    srv.config["timezone"]["value"] = "" if mode == "auto" else value

    # Save to file
    srv.save_config(srv.config)

    _effective, _note = _resolve_timezone(srv.config["timezone"], _system_timezone())
    return srv.jsonify(
        {
            "success": True,
            "effective": str(_effective),
            "message": ("Timezone saved. Restart the server to apply it — rows already "
                        "written keep the timezone they were stamped with."),
        }
    )


def file_transcription_settings_endpoint():
    """Get or update file transcription settings"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403


    if srv.request.method == "GET":
        # Return current file transcription settings
        ft_config = srv.config.get("file_transcription", {})
        model_config = ft_config.get("model", {})

        settings = {
            "model_type": model_config.get("type", "whisper"),
            "whisper_model": model_config.get("whisper", {}).get("model", "base"),
            "hf_model": model_config.get("huggingface", {}).get(
                "model_id", "openai/whisper-base"
            ),
            "language": ft_config.get("language", "auto"),
            "use_gpu": ft_config.get("use_gpu", True),
            "use_flash_attention": model_config.get("huggingface", {}).get(
                "use_flash_attention", False
            ),
        }

        return srv.jsonify({"success": True, "settings": settings})

    elif srv.request.method == "POST":
        # Update file transcription settings
        try:
            new_settings = srv._control_params(keep_blank=True)

            # Update config
            if "file_transcription" not in srv.config:
                srv.config["file_transcription"] = {}

            if "model" not in srv.config["file_transcription"]:
                srv.config["file_transcription"]["model"] = {}

            # Update model type
            if "model_type" in new_settings:
                srv.config["file_transcription"]["model"]["type"] = new_settings[
                    "model_type"
                ]

            # Update Whisper settings
            if "whisper" not in srv.config["file_transcription"]["model"]:
                srv.config["file_transcription"]["model"]["whisper"] = {}

            if "whisper_model" in new_settings:
                srv.config["file_transcription"]["model"]["whisper"]["model"] = (
                    new_settings["whisper_model"]
                )

            # Update HuggingFace settings
            if "huggingface" not in srv.config["file_transcription"]["model"]:
                srv.config["file_transcription"]["model"]["huggingface"] = {}

            if "hf_model" in new_settings:
                srv.config["file_transcription"]["model"]["huggingface"]["model_id"] = (
                    new_settings["hf_model"]
                )

            if "use_flash_attention" in new_settings:
                srv.config["file_transcription"]["model"]["huggingface"][
                    "use_flash_attention"
                ] = new_settings["use_flash_attention"]

            # Update other settings
            if "language" in new_settings:
                srv.config["file_transcription"]["language"] = new_settings["language"]

            if "use_gpu" in new_settings:
                srv.config["file_transcription"]["use_gpu"] = new_settings["use_gpu"]

            # Save config to file
            try:
                with srv._config_file_lock:
                    _atomic_write_json(srv.CONFIG_FILE, srv.config)
                print(
                    "[OK] File transcription settings updated and saved to config.json"
                )
            except Exception as e:
                print(f"[WARNING] Failed to save config to file: {e}")

            return srv.jsonify(
                {"success": True, "message": "Settings updated successfully"}
            )

        except Exception as e:
            return srv.jsonify({"success": False, "error": str(e)}), 500


def get_audio_devices():
    """API endpoint to get list of available audio input devices"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        from stt.audio_capture import list_audio_devices, selected_device

        # Get backend from config
        audio_config = srv.config.get("audio", {})
        backend = audio_config.get("backend", "ffmpeg")

        devices = []
        selected_id = missing_name = None

        # Get devices using ffmpeg
        try:
            markers = audio_config.get("deprioritize_device_markers", [])
            devices = list_audio_devices(deprioritize_markers=markers)
            selected_id, missing_name = selected_device(
                audio_config.get("default_microphone") or "",
                audio_config.get("default_microphone_name") or "", devices)
            # Something polls this endpoint once a minute; only the count
            # changing is news, so the steady state goes to DEBUG.
            _log_devices = (
                srv.app_logger.info
                if srv._poll_log_gate.changed("ffmpeg_devices", len(devices))
                else srv.app_logger.debug
            )
            _log_devices(f"Listed {len(devices)} devices using ffmpeg")

            # Normalize device format for UI compatibility
            normalized_devices = []
            for dev in devices:
                normalized_devices.append(
                    {
                        "index": dev.get("index", 0),
                        "name": dev.get(
                            "display_name", dev.get("name", "Unknown Device")
                        ),
                        "device_id": dev.get(
                            "name"
                        ),  # Actual device identifier for ffmpeg
                        "is_default": dev.get("is_default", False),
                    }
                )
            devices = normalized_devices

            # Prepend any .wav files sitting directly in APP_DIR as selectable test
            # sources (non-recursive — backups live in _AUTOMATIC_BACKUP/ subdirs and
            # are excluded so they don't flood the dropdown).
            import glob
            test_wavs = sorted(glob.glob(os.path.join(srv.APP_DIR, "*.wav")))
            for i, wav_path in enumerate(test_wavs):
                devices.insert(0, {
                    "index": -1 - i,
                    "name": f"{os.path.basename(wav_path)} — Test Audio File",
                    "device_id": wav_path,
                    "is_default": False,
                })

        except Exception as e:
            srv.app_logger.error(f"Error listing devices: {e}")
            devices = []

        # Ensure we have at least one device
        if not devices:
            devices = [
                {
                    "index": 0,
                    "name": "Default Microphone",
                    "device_id": "default",
                    "is_default": True,
                }
            ]

        return srv.jsonify(
            {
                "success": True,
                "devices": devices,
                "default_index": 0,
                "backend": backend,
                "selected_device_id": selected_id,
                "missing_device_name": missing_name,
            }
        )

    except Exception:
        # Return fallback device
        return srv.jsonify(
            {
                "success": True,
                "devices": [
                    {
                        "index": 0,
                        "name": "Default Microphone",
                        "is_default": True,
                    }
                ],
                "default_index": 0,
            }
        )


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/config", methods=["GET"])(get_config)
    app.route("/api/logs", methods=["GET"])(api_logs)
    app.route("/api/logs/ips", methods=["GET"])(api_logs_ips)
    app.route("/api/logs/clear", methods=["POST"])(api_logs_clear)
    app.route("/api/config", methods=["POST"])(update_config)
    app.route("/api/config/reset", methods=["POST"])(reset_config)
    app.route("/api/calibration/start", methods=["POST"])(start_calibration)
    app.route("/api/calibration/status", methods=["GET"])(calibration_status)
    app.route("/api/calibration/continue", methods=["POST"])(continue_calibration)
    app.route("/api/calibration/results", methods=["GET"])(calibration_results)
    app.route("/api/file-transcription/settings", methods=["GET"])(get_file_transcription_settings)
    app.route("/api/file-transcription/settings", methods=["POST"])(save_file_transcription_settings)
    app.route("/api/timezone/settings", methods=["GET"])(get_timezone_settings)
    app.route("/api/timezone/settings", methods=["POST"])(save_timezone_settings)
    app.route("/api/file-transcription-settings", methods=["GET", "POST"])(file_transcription_settings_endpoint)
    app.route("/api/audio-devices", methods=["GET"])(get_audio_devices)
