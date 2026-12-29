"""The pages themselves.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import logging

from stt import manager_proxy as _manager_proxy, not_found, url_profiles

srv: Any = None


def _viewer_page(profile=None):
    """The caption page. ``profile`` is url_profiles.for_page's, or None when the address has the settings."""
    response = srv.make_response(srv.render_template("index.html", profile=profile))
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    if profile:
        response.headers['X-Profile-Revision'] = profile["rev"]  # what static/follow-profile.js asks for
    return response


def index():
    if srv.request.args:
        from flask import redirect
        short = url_profiles.saved_link(srv.request.args)
        return redirect(short) if short else _viewer_page()
    # No settings in the address: the active URL-builder profile's, if there is one
    profiles, active = srv.get_url_builder_profiles()
    params = next((p["params"] for p in profiles if p["name"] == active), None)
    return _viewer_page(url_profiles.for_page(params, "/") if params else None)


def profile_view(name):
    """Display the page using a named profile's settings, e.g. /profile/lower3rd.
    Case-insensitive; unknown names fall back to the root view."""
    from flask import redirect
    profiles, _ = srv.get_url_builder_profiles()
    profile = url_profiles.find(profiles, name)
    if profile is None:
        return redirect("/")
    return _viewer_page(url_profiles.for_page(profile["params"], "/profile/" + profile["name"]))


def _announce_profiles_changed():
    """Tell open screens to check whether their profile moved."""
    srv.socketio.emit("profiles_changed")


def favicon():
    # Return a custom response or an empty response
    return "", 204


def manager_unavailable(e):
    """Routes read the shared state directly in many places. While the server is
    restarting that fails; answer "try again" rather than report a crash. Anything
    else is re-raised and reported as before."""
    if not _manager_proxy.is_expected(e, srv._server_shutting_down.is_set()):
        raise e
    logging.warning("Shared state unavailable (restarting or busy): %s", type(e).__name__)
    return srv.jsonify({"success": False, "error": "Server is busy or restarting"}), 503


def page_not_found(e):
    """A mistyped page goes to one that exists; a program is told that nothing is there."""
    if not_found.is_for_a_program(srv.request.path):
        return srv.jsonify({"success": False, "error": "Not found"}), 404
    if srv.check_ip_whitelist():
        return srv.redirect("/live-settings")
    else:
        return srv.redirect("/")


def settings_page():
    """Render the live settings page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403

    return srv.render_template("live-settings.html")


def corrections_page():
    """Render the corrections page for editing transcriptions in real-time"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403

    return srv.render_template("corrections.html")


def url_builder_page():
    """Render the URL builder page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("url-builder.html")


def server_settings_page():
    """Render the server settings page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("server-settings.html")


def translation_settings_page():
    """Render the live translation settings page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("translation.html")


def word_highlighting_page():
    """Render the word highlighting page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("word-highlighting.html")


def logs_page():
    """Render the access-log viewer page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("logs.html")


def upload_page():
    """Render file transcription page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("file.html")


def model_manager_page():
    """Render model manager page"""
    if not srv.check_ip_whitelist():
        return srv.render_template("auth-required.html"), 403
    return srv.render_template("model-manager.html")


def register(app: Any, socketio: Any) -> None:
    """Attach the routes and event handlers above."""
    app.route("/")(index)
    app.route("/profile/<name>")(profile_view)
    app.route("/favicon.ico")(favicon)
    app.errorhandler(EOFError)(manager_unavailable)
    app.errorhandler(OSError)(manager_unavailable)
    app.errorhandler(404)(page_not_found)
    app.route("/live-settings")(settings_page)
    app.route("/corrections")(corrections_page)
    app.route("/url-builder")(url_builder_page)
    app.route("/server-settings")(server_settings_page)
    app.route("/translation")(translation_settings_page)
    app.route("/word-highlighting")(word_highlighting_page)
    app.route("/logs")(logs_page)
    app.route("/file")(upload_page)
    app.route("/model-manager")(model_manager_page)
