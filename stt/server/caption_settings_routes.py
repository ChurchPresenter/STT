"""The routes for highlighting, filters, dictionary and shared links.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os

from stt import file_backup as _file_backup

srv: Any = None


def get_highlighted_words():
    """API endpoint to get list of highlighted words (accessible to all for index page)"""
    # No IP whitelist check - this needs to be accessible to all users viewing the index page
    data = srv.load_word_highlighting()
    return srv.jsonify({"success": True, "enabled": data.get("enabled", True), "words": data.get("words", []), "disabled_colors": data.get("disabled_colors", [])})


def add_highlighted_word():
    """Add a new highlighted word
    Example: POST /api/word-highlighting/words {"word": "hello", "color": "#ff0000", "case_sensitive": false}"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    req_data = srv._control_params(keep_blank=True)
    word = req_data.get("word", "").strip()
    color = req_data.get("color", "#ffff00")  # Default yellow
    case_sensitive = req_data.get("case_sensitive", False)
    is_regex = req_data.get("is_regex", False)

    if not word:
        return srv.jsonify({"success": False, "error": "Word is required"}), 400

    # Load from separate file
    wh_data = srv.load_word_highlighting()
    words = wh_data.get("words", [])

    # Check if word already exists
    for existing_word in words:
        if existing_word.get("word") == word:
            return srv.jsonify({"success": False, "error": "Word already exists"}), 400

    # Add new word
    new_word = {"word": word, "color": color, "case_sensitive": case_sensitive, "is_regex": is_regex}
    words.append(new_word)
    wh_data["words"] = words

    # Save to separate file
    srv.save_word_highlighting(wh_data)

    # Broadcast update to all connected clients
    srv.socketio.emit("word_highlighting_update", {
        "enabled": wh_data.get("enabled", True),
        "words": wh_data.get("words", []),
        "disabled_colors": wh_data.get("disabled_colors", [])
    })

    return srv.jsonify({"success": True, "word": new_word})


def delete_highlighted_word(index):
    """Delete a highlighted word by index
    Example: DELETE /api/word-highlighting/words/0"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    wh_data = srv.load_word_highlighting()
    words = wh_data.get("words", [])

    if index < 0 or index >= len(words):
        return srv.jsonify({"success": False, "error": "Invalid index"}), 400

    deleted_word = words.pop(index)
    wh_data["words"] = words

    # Save to separate file
    srv.save_word_highlighting(wh_data)

    # Broadcast update to all connected clients
    srv.socketio.emit("word_highlighting_update", {
        "enabled": wh_data.get("enabled", True),
        "words": wh_data.get("words", []),
        "disabled_colors": wh_data.get("disabled_colors", [])
    })

    return srv.jsonify({"success": True, "deleted": deleted_word})


def update_highlighted_word(index):
    """Update a highlighted word by index
    Example: PUT /api/word-highlighting/words/0 {"word": "test", "color": "#ff0000"}"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    req_data = srv._control_params(keep_blank=True)
    wh_data = srv.load_word_highlighting()
    words = wh_data.get("words", [])

    if index < 0 or index >= len(words):
        return srv.jsonify({"success": False, "error": "Invalid index"}), 400

    # Update word properties
    if "word" in req_data:
        words[index]["word"] = req_data["word"].strip()
    if "color" in req_data:
        words[index]["color"] = req_data["color"]
    if "case_sensitive" in req_data:
        words[index]["case_sensitive"] = req_data["case_sensitive"]
    if "is_regex" in req_data:
        words[index]["is_regex"] = req_data["is_regex"]

    wh_data["words"] = words

    # Save to separate file
    srv.save_word_highlighting(wh_data)

    # Broadcast update to all connected clients
    srv.socketio.emit("word_highlighting_update", {
        "enabled": wh_data.get("enabled", True),
        "words": wh_data.get("words", []),
        "disabled_colors": wh_data.get("disabled_colors", [])
    })

    return srv.jsonify({"success": True, "word": words[index]})


def toggle_word_highlighting():
    """API endpoint to toggle word highlighting on/off"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    wh_data = srv.load_word_highlighting()
    current = wh_data.get("enabled", True)
    wh_data["enabled"] = not current

    # Save to separate file
    srv.save_word_highlighting(wh_data)

    # Broadcast update to all connected clients
    srv.socketio.emit("word_highlighting_update", {
        "enabled": wh_data.get("enabled", True),
        "words": wh_data.get("words", []),
        "disabled_colors": wh_data.get("disabled_colors", [])
    })

    return srv.jsonify({"success": True, "enabled": wh_data["enabled"]})


def toggle_color_group():
    """Toggle a color group on/off (disable highlighting without deleting)
    Example: POST /api/word-highlighting/toggle-color {"color": "#ff0000"}"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    req_data = srv._control_params(keep_blank=True)
    color = req_data.get("color", "").strip().lower()

    if not color:
        return srv.jsonify({"success": False, "error": "Color is required"}), 400

    wh_data = srv.load_word_highlighting()
    disabled_colors = wh_data.get("disabled_colors", [])

    # Toggle the color in disabled list
    if color in disabled_colors:
        disabled_colors.remove(color)
        is_disabled = False
    else:
        disabled_colors.append(color)
        is_disabled = True

    wh_data["disabled_colors"] = disabled_colors
    srv.save_word_highlighting(wh_data)

    # Broadcast update to all connected clients
    srv.socketio.emit("word_highlighting_update", {
        "enabled": wh_data.get("enabled", True),
        "words": wh_data.get("words", []),
        "disabled_colors": disabled_colors
    })

    return srv.jsonify({"success": True, "color": color, "disabled": is_disabled})


def toggle_hallucination_filter():
    """API endpoint to toggle hallucination filter on/off"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        if "hallucination_filter" not in srv.config:
            srv.config["hallucination_filter"] = {"enabled": True, "phrases": []}

        current = srv.config["hallucination_filter"].get("enabled", True)
        srv.config["hallucination_filter"]["enabled"] = not current
        srv.save_config(srv.config)

        return srv.jsonify({"success": True, "enabled": srv.config["hallucination_filter"]["enabled"]})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def toggle_cjk_filter():
    """API endpoint to toggle CJK character hallucination filter on/off"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        if "hallucination_filter" not in srv.config:
            srv.config["hallucination_filter"] = {"enabled": True, "phrases": [], "cjk_filter_enabled": True}

        current = srv.config["hallucination_filter"].get("cjk_filter_enabled", True)
        srv.config["hallucination_filter"]["cjk_filter_enabled"] = not current
        srv.save_config(srv.config)

        return srv.jsonify({"success": True, "cjk_filter_enabled": srv.config["hallucination_filter"]["cjk_filter_enabled"]})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def update_hallucination_phrases():
    """API endpoint to update hallucination filter phrases"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        data = srv.request.get_json()
        phrases = data.get("phrases", [])

        if "hallucination_filter" not in srv.config:
            srv.config["hallucination_filter"] = {"enabled": True, "phrases": []}

        srv.config["hallucination_filter"]["phrases"] = phrases
        srv.save_config(srv.config)

        return srv.jsonify({"success": True, "phrases": phrases})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def toggle_profanity_filter():
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        if "profanity_filter" not in srv.config:
            srv.config["profanity_filter"] = {"enabled": False, "words": []}
        current = srv.config["profanity_filter"].get("enabled", False)
        srv.config["profanity_filter"]["enabled"] = not current
        srv.save_config(srv.config)
        return srv.jsonify({"success": True, "enabled": srv.config["profanity_filter"]["enabled"]})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def update_profanity_words():
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    try:
        data = srv.request.get_json()
        words = data.get("words", [])
        if "profanity_filter" not in srv.config:
            srv.config["profanity_filter"] = {"enabled": False, "words": []}
        srv.config["profanity_filter"]["words"] = words
        srv.save_config(srv.config)
        return srv.jsonify({"success": True, "words": words})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_url_builder_profiles():
    """Return (profiles, active) for the URL builder, migrating the legacy
    single-blob `url_builder_defaults` into a named-profile list on first access.

    profiles: list of {"name": str, "params": {url param dict}}
    active:   name of the profile that drives the root "/" redirect ("" = none)
    """
    profiles = srv.config.get("url_builder_profiles")
    if profiles is None:
        legacy = srv.config.get("url_builder_defaults")
        if legacy:
            profiles = [{"name": "Default", "params": legacy}]
            srv.config["url_builder_active"] = "Default"
        else:
            profiles = []
            srv.config.setdefault("url_builder_active", "")
        srv.config["url_builder_profiles"] = profiles
    return profiles, srv.config.get("url_builder_active", "")


def get_url_builder_profiles_endpoint():
    """List all saved URL builder profiles and which one is active (root)."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    profiles, active = get_url_builder_profiles()
    return srv.jsonify({"success": True, "profiles": profiles, "active": active})


def save_url_builder_profile():
    """Create or update (upsert by name) a URL builder profile."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        data = srv.request.get_json() or {}
        name = (data.get("name") or "").strip()
        params = data.get("params") or {}
        if not name:
            return srv.jsonify({"success": False, "error": "Profile name is required"}), 400
        if not all(c.isalnum() or c in "-_" for c in name):
            return srv.jsonify({"success": False, "error": "Profile names can only use letters, numbers, - and _ (no spaces) for clean /profile URLs"}), 400

        profiles, _ = get_url_builder_profiles()
        for p in profiles:
            if p["name"] == name:
                p["params"] = params
                break
        else:
            profiles.append({"name": name, "params": params})

        srv.config["url_builder_profiles"] = profiles
        srv.save_config(srv.config)
        srv._announce_profiles_changed()
        return srv.jsonify({"success": True, "profiles": profiles, "active": srv.config.get("url_builder_active", "")})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def activate_url_builder_profile():
    """Set which profile drives the root "/" redirect."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        data = srv.request.get_json() or {}
        name = (data.get("name") or "").strip()
        profiles, _ = get_url_builder_profiles()
        if not any(p["name"] == name for p in profiles):
            return srv.jsonify({"success": False, "error": "Profile not found"}), 404

        srv.config["url_builder_active"] = name
        srv.save_config(srv.config)
        srv._announce_profiles_changed()
        return srv.jsonify({"success": True, "active": name})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def delete_url_builder_profile(name):
    """Delete a profile by name; clears active if it was the root profile."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        profiles, active = get_url_builder_profiles()
        new_profiles = [p for p in profiles if p["name"] != name]
        if len(new_profiles) == len(profiles):
            return srv.jsonify({"success": False, "error": "Profile not found"}), 404

        srv.config["url_builder_profiles"] = new_profiles
        if active == name:
            srv.config["url_builder_active"] = ""
        srv.save_config(srv.config)
        srv._announce_profiles_changed()
        return srv.jsonify({"success": True, "profiles": new_profiles, "active": srv.config.get("url_builder_active", "")})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


# Backward-compat shims: map the old single-blob "defaults" API onto the active profile.
def save_url_builder_defaults():
    """Legacy endpoint: upsert a 'Default' profile from the posted params and activate it."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    try:
        data = srv.request.get_json() or {}
        profiles, _ = get_url_builder_profiles()
        for p in profiles:
            if p["name"] == "Default":
                p["params"] = data
                break
        else:
            profiles.append({"name": "Default", "params": data})
        srv.config["url_builder_profiles"] = profiles
        srv.config["url_builder_active"] = "Default"
        srv.save_config(srv.config)
        srv._announce_profiles_changed()
        return srv.jsonify({"success": True, "message": "Default settings saved"})
    except Exception as e:
        return srv.jsonify({"success": False, "error": str(e)}), 500


def get_url_builder_defaults():
    """Legacy endpoint: return the active profile's params as the saved defaults."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    profiles, active = get_url_builder_profiles()
    params = next((p["params"] for p in profiles if p["name"] == active), {})
    return srv.jsonify({"success": True, "defaults": params})


def load_custom_dictionary():
    """Load custom dictionary from JSON file, with caching"""

    dict_file = srv.config.get("custom_dictionary", {}).get("file", "custom_dictionary.json")
    if not os.path.isabs(dict_file):
        dict_file = os.path.join(srv.CONFIG_DIR, dict_file)

    try:
        if os.path.exists(dict_file):
            mtime = os.path.getmtime(dict_file)
            if srv._dictionary_cache is not None and mtime == srv._dictionary_mtime:
                return srv._dictionary_cache
            with open(dict_file, "r", encoding="utf-8") as f:
                import json as _json
                srv._dictionary_cache = _json.load(f)
                srv._dictionary_mtime = mtime
                return srv._dictionary_cache
        else:
            # Create default dictionary file if it doesn't exist
            default_dict = {"glossary": {}}
            import json as _json
            with open(dict_file, "w", encoding="utf-8") as f:
                _json.dump(default_dict, f, indent=2, ensure_ascii=False)
            srv._dictionary_cache = default_dict
            srv._dictionary_mtime = os.path.getmtime(dict_file)
            print(f"[DICTIONARY] Created default dictionary: {dict_file}")
            return default_dict
    except Exception as e:
        print(f"[DICTIONARY] Error loading dictionary: {e}")

    return {"glossary": {}}


def save_custom_dictionary(data):
    """Save custom dictionary to JSON file"""

    dict_file = srv.config.get("custom_dictionary", {}).get("file", "custom_dictionary.json")
    if not os.path.isabs(dict_file):
        dict_file = os.path.join(srv.CONFIG_DIR, dict_file)

    try:
        import json as _json
        # Saving writes the whole file, so one save with an empty box replaces
        # the operator's terms with nothing and there is no undo. Keep the last
        # few versions beside it — see stt/file_backup.
        _file_backup.backup_file(dict_file)
        with open(dict_file, "w", encoding="utf-8") as f:
            _json.dump(data, f, indent=2, ensure_ascii=False)
        srv._dictionary_cache = data
        srv._dictionary_mtime = os.path.getmtime(dict_file)
        return True
    except Exception as e:
        print(f"[DICTIONARY] Error saving dictionary: {e}")
        return False


def get_dictionary():
    """Get the custom dictionary"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    return srv.jsonify({"success": True, "dictionary": load_custom_dictionary()})


def update_dictionary():
    """Update the entire custom dictionary"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    dictionary = data.get("dictionary", {})
    if save_custom_dictionary(dictionary):
        srv._propagate_dictionary_to_remote()  # keep a paired offload server in sync
        return srv.jsonify({"success": True})
    return srv.jsonify({"success": False, "error": "Failed to save dictionary"}), 500


def update_glossary():
    """Add or update a glossary mapping"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    lang_pair = data.get("lang_pair", "").strip()  # e.g., "en_to_es"
    source_term = data.get("source_term", "").strip()
    target_term = data.get("target_term", "").strip()

    if not lang_pair or not source_term or not target_term:
        return srv.jsonify({"success": False, "error": "lang_pair, source_term, and target_term are required"}), 400

    dictionary = load_custom_dictionary()
    dictionary.setdefault("glossary", {}).setdefault(lang_pair, {})[source_term] = target_term
    save_custom_dictionary(dictionary)
    srv._propagate_dictionary_to_remote()  # keep a paired offload server in sync

    return srv.jsonify({"success": True, "glossary": dictionary["glossary"]})


def remove_glossary_entry():
    """Remove a glossary mapping"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    lang_pair = data.get("lang_pair", "").strip()
    source_term = data.get("source_term", "").strip()

    if not lang_pair or not source_term:
        return srv.jsonify({"success": False, "error": "lang_pair and source_term are required"}), 400

    dictionary = load_custom_dictionary()
    glossary = dictionary.get("glossary", {}).get(lang_pair, {})
    if source_term in glossary:
        del glossary[source_term]
        save_custom_dictionary(dictionary)
        srv._propagate_dictionary_to_remote()  # keep a paired offload server in sync

    return srv.jsonify({"success": True, "glossary": dictionary.get("glossary", {})})


def get_corrections_settings():
    """Get corrections configuration"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    return srv.jsonify({"success": True, "corrections": srv.config.get("corrections", {})})


def get_corrections_filter_stats():
    """What the sentence filters have done this session (counts only), for the corrections banner."""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403
    ts = srv._ts_snapshot()
    return srv.jsonify({"success": True, "filters": ts.get("filter_stats") if ts.get("running") else None})


def update_corrections_settings():
    """Update corrections configuration"""
    if not srv.check_ip_whitelist():
        return srv.jsonify({"success": False, "error": "Access Denied"}), 403

    data = srv.request.get_json()
    if not data:
        return srv.jsonify({"success": False, "error": "No data provided"}), 400

    corrections = data.get("corrections", {})
    srv.config["corrections"] = {**srv.config.get("corrections", {}), **corrections}
    srv.save_config(srv.config)
    return srv.jsonify({"success": True, "corrections": srv.config["corrections"]})


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/api/word-highlighting/words", methods=["GET"])(get_highlighted_words)
    app.route("/api/word-highlighting/words", methods=["POST"])(add_highlighted_word)
    app.route("/api/word-highlighting/words/<int:index>", methods=["DELETE"])(delete_highlighted_word)
    app.route("/api/word-highlighting/words/<int:index>", methods=["PUT"])(update_highlighted_word)
    app.route("/api/word-highlighting/toggle", methods=["POST"])(toggle_word_highlighting)
    app.route("/api/word-highlighting/toggle-color", methods=["POST"])(toggle_color_group)
    app.route("/api/hallucination-filter/toggle", methods=["POST"])(toggle_hallucination_filter)
    app.route("/api/hallucination-filter/cjk-toggle", methods=["POST"])(toggle_cjk_filter)
    app.route("/api/hallucination-filter/phrases", methods=["POST"])(update_hallucination_phrases)
    app.route("/api/profanity-filter/toggle", methods=["POST"])(toggle_profanity_filter)
    app.route("/api/profanity-filter/words", methods=["POST"])(update_profanity_words)
    app.route("/api/url-builder/profiles", methods=["GET"])(get_url_builder_profiles_endpoint)
    app.route("/api/url-builder/profiles", methods=["POST"])(save_url_builder_profile)
    app.route("/api/url-builder/profiles/activate", methods=["POST"])(activate_url_builder_profile)
    app.route("/api/url-builder/profiles/<name>", methods=["DELETE"])(delete_url_builder_profile)
    app.route("/api/url-builder/defaults", methods=["POST"])(save_url_builder_defaults)
    app.route("/api/url-builder/defaults", methods=["GET"])(get_url_builder_defaults)
    app.route("/api/dictionary", methods=["GET"])(get_dictionary)
    app.route("/api/dictionary", methods=["POST"])(update_dictionary)
    app.route("/api/dictionary/glossary", methods=["POST"])(update_glossary)
    app.route("/api/dictionary/glossary", methods=["DELETE"])(remove_glossary_entry)
    app.route("/api/corrections/settings", methods=["GET"])(get_corrections_settings)
    app.route("/api/corrections/filter-stats", methods=["GET"])(get_corrections_filter_stats)
    app.route("/api/corrections/settings", methods=["POST"])(update_corrections_settings)
