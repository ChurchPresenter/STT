"""The Cloudflare tunnel this server owns, and closing it when a service ends.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import time

from stt import tunnel as tunnel_mod
from stt.coercion import coerce_int

srv: Any = None


def _tunnel_config():
    return srv.config.get("web_server", {}).get("cloudflare_tunnel", {})


def _tunnel_bin_dir():
    """Where our own downloaded cloudflared lives (beside the models cache)."""
    return os.path.join(srv.APP_DIR, "bin")


def _resolve_cloudflared(configured):
    """cloudflared path, preferring the copy we downloaded ourselves."""
    return tunnel_mod.resolve_binary(configured, managed_dir=_tunnel_bin_dir())


def _get_tunnel():
    """The process manager singleton, rebuilt if the configured binary changed."""
    binary = _tunnel_config().get("binary", "cloudflared") or "cloudflared"
    with srv._cloudflare_tunnel_lock:
        if srv._cloudflare_tunnel is None or (
            srv._cloudflare_tunnel._binary != binary and not srv._cloudflare_tunnel.is_running()
        ):
            srv._cloudflare_tunnel = tunnel_mod.CloudflareTunnel(
                binary=binary, resolve=_resolve_cloudflared
            )
        return srv._cloudflare_tunnel


def _tunnel_auto_stop_watcher():
    """Close the tunnel once transcription has been stopped long enough.

    Polls rather than hooking the half-dozen places that set status to
    'stopped': the transitions are spread across the worker, the stop route and
    the shutdown path, and a missed hook here would leave the server publicly
    reachable — the one failure mode worth being conservative about."""

    while not srv._server_shutting_down.is_set():
        try:
            running = bool(srv._ts_get("running", False))
            if running:
                srv._tunnel_seen_transcription = True
                srv._transcription_idle_since = None
            elif srv._transcription_idle_since is None and srv._tunnel_seen_transcription:
                srv._transcription_idle_since = time.time()

            delay = coerce_int(
                _tunnel_config().get("auto_stop_seconds"),
                tunnel_mod.DEFAULT_AUTO_STOP_SECONDS,
                lo=0,
            )
            tunnel = _get_tunnel()
            if tunnel_mod.should_auto_stop(
                tunnel.is_running(), running, srv._transcription_idle_since, time.time(), delay,
                auto_stop_enabled=bool(_tunnel_config().get("auto_stop_enabled", True)),
            ):
                print(f"[TUNNEL] Auto-stopping {delay}s after transcription ended")
                tunnel.stop(reason="transcription ended")
                srv._transcription_idle_since = None
        except Exception as e:
            print(f"[TUNNEL] Auto-stop watcher error: {e}")
        srv._server_shutting_down.wait(5)
