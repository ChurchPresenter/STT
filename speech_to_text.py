import os
import sys
import warnings

# Determine application directory (works for both dev and PyInstaller bundle).
# APP_DIR    = user data dir: config, models, logs, per-session DBs.
# BUNDLE_DIR = bundled read-only assets: templates, static, config.default.
# Every non-override run (frozen OR run-from-repo) uses ~/.stt, so the data dir
# is always the per-user, always-writable location and a run-from-repo server no
# longer writes data into the checkout. STT_DATA_DIR (set by the watchdog) still
# overrides, so a managed worker follows whatever path the watchdog chose.
_data_override = os.environ.get("STT_DATA_DIR")
_script_dir = os.path.dirname(os.path.abspath(__file__))
_is_frozen = getattr(sys, "frozen", False)
# BUNDLE_DIR follows the freeze, not the data override: a frozen build's templates,
# static assets and config templates only exist under _MEIPASS, so resolving them
# next to this file would leave a frozen server with no pages to render. The two
# settings are independent — the watchdog sets STT_DATA_DIR but runs the app
# unfrozen from a checkout, and the demo build is frozen with its own data dir.
BUNDLE_DIR = sys._MEIPASS if _is_frozen else _script_dir
if _data_override:
    APP_DIR = os.path.abspath(os.path.expanduser(_data_override))
else:
    APP_DIR = os.path.join(os.path.expanduser("~"), ".stt")

# Root running a checkout somebody else owns (a User=root service from an older
# install.sh) must not leave root-owned __pycache__ in it; stt/owner_exec.py has the
# rest of that story. Before the first stt import, or that import writes the first one.
if not _is_frozen and getattr(os, "geteuid", None) is not None and os.geteuid() == 0:
    try:
        if os.stat(BUNDLE_DIR).st_uid != 0:
            sys.dont_write_bytecode = True
    except OSError:
        pass

# A demo replays a recorded service instead of transcribing one: no worker process,
# no models, no microphone. Its data root is chosen (and wiped) before anything is
# created, so a demo can never write into a real install. See stt/demo_mode.py.
from stt import demo_mode as _demo_mode  # noqa: E402

DEMO = _demo_mode.enabled()
DEMO_PORT = 0
if DEMO:
    _demo_install_id = _demo_mode.read_install_id()  # before the wipe takes it
    APP_DIR = _demo_mode.prepare_data_dir(BUNDLE_DIR)
    # --port / STT_DEMO_PORT if either was given, otherwise the usual 8099 search.
    # A requested port that is taken still falls through to the next free one: the
    # control window then shows where the demo actually is, which beats dying at bind.
    DEMO_PORT = _demo_mode.pick_port(start=_demo_mode.requested_port() or _demo_mode.DEFAULT_PORT)
    _demo_mode.write_config(APP_DIR, BUNDLE_DIR, DEMO_PORT, install_id=_demo_install_id)

os.makedirs(APP_DIR, exist_ok=True)

MODELS_DIR = os.path.join(APP_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Default base directory for database + audio backups (rooted in APP_DIR so compiled
# builds keep all data under ~/.stt instead of the launch directory).
BACKUP_DIR = os.path.join(APP_DIR, "_AUTOMATIC_BACKUP")


# Live (user-mutated, gitignored) config files live in APP_DIR/config next to
# their tracked *.default.json templates. Templates ship with the checkout;
# live files are seeded from them on first run and never touched by updates.
CONFIG_DIR = os.path.join(APP_DIR, "config")
os.makedirs(CONFIG_DIR, exist_ok=True)

# One-time layout migration: live config files used to sit in APP_DIR root.
# stt/watchdog.py performs the same move-if-absent migration; whichever
# process starts first wins, the other finds nothing left to move.
for _mig_name in ("config.json", "custom_dictionary.json", "word_highlighting.json",
                  "whisper_models.json", "faster_whisper_models.json"):
    _mig_old = os.path.join(APP_DIR, _mig_name)
    _mig_new = os.path.join(CONFIG_DIR, _mig_name)
    if os.path.exists(_mig_old) and not os.path.exists(_mig_new):
        try:
            import shutil as _mig_shutil
            _mig_shutil.move(_mig_old, _mig_new)
            print(f"[MIGRATE] {_mig_name} -> config/{_mig_name}")
        except OSError as _mig_err:
            print(f"[MIGRATE] Could not move {_mig_name}: {_mig_err}")


# Path-containment guards live in stt/paths.py (importable, unit-tested);
# safe_model_path is re-imported and safe_managed_path keeps its APP_DIR default.
from stt import manager_proxy as _manager_proxy
# How a dying worker process reports itself, and why excepthooks are chained
# rather than replaced.
# Clear-all-screens markers: which captions the live displays may still show.
# What may appear in an operator's support report, by allowlist.
from stt import support_session as _support_session
from stt import hq_audio as _hq_audio
from stt import engineio_compat as _engineio_compat
from stt import asr_catalog as _asr_catalog
from stt import caption_order as _caption_order_mod


# The server's working parts live in stt/server; this file keeps their shared state and starts them.
# Nothing here may rebind one of their functions: they call each other by this file's names.
from stt import server as _server_parts
from stt.server.access_control import _ensure_server_password
from stt.server.access_log import _StaleSessionAtInfo, _SuppressBenignWSGINoise, _logging_socketio_on
from stt.server.app_settings import _init_sentry, get_configured_timezone, load_config, save_word_highlighting
from stt.server.data_files import _seed_from_bundle
from stt.server.machine_info import _check_system_requirements, _compute_display_version, _os_version_string
from stt.server.process_control import periodic_cleanup
from stt.server.startup import attach_route_groups, run_server
from stt.server.tts_engine import _load_piper_model, _load_supertonic_model, _synthesize_edge_tts, _synthesize_piper_tts, _synthesize_supertonic_tts
from stt.server.viewer_events import _emit_hq_chunk, _hq_target

_server_parts.bind(sys.modules[__name__], globals())


# Suppress NNPACK warnings from PyTorch (harmless but spammy)
# These are C++ warnings so we need to disable at the PyTorch level
os.environ['NNPACK_DISABLE'] = '1'
os.environ['PYTORCH_NNPACK_WARN'] = '0'
# macOS: allow fork() after Objective-C threads are initialized (Flask, PyTorch, etc.)
# Without this, multiprocessing with fork start method crashes on macOS
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'
warnings.filterwarnings('ignore', message='.*NNPACK.*')

# Set HuggingFace cache to local models directory BEFORE any HF imports
# This prevents models from being downloaded to ~/.cache/huggingface/hub
_models_cache_dir = os.path.join(MODELS_DIR, ".hf_cache")
os.makedirs(_models_cache_dir, exist_ok=True)
os.environ["HF_HUB_CACHE"] = _models_cache_dir
os.environ["HF_HOME"] = _models_cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = _models_cache_dir

# TTS models directory (for piper models)
_tts_cache_dir = os.path.join(MODELS_DIR, "tts")
os.makedirs(_tts_cache_dir, exist_ok=True)

import logging
import threading
import multiprocessing
from multiprocessing import Queue as MPQueue

import secrets
from datetime import datetime
from queue import Queue
import time

# Tracks the most recent file mover run so the UI can show live activity/status.
# Updated by both the automatic (transcription-stop) path and the manual trigger.
_file_mover_runtime_lock = threading.Lock()
file_mover_runtime = {
    "state": "idle",      # idle | running | success | error
    "trigger": None,      # "auto" | "manual"
    "started_at": None,   # ISO timestamp
    "finished_at": None,  # ISO timestamp
    "moved": 0,
    "failed": 0,
    "message": "",
}


from flask import Flask, render_template, jsonify, request, redirect, make_response, g, Response
from flask_socketio import SocketIO, emit
# Both are used only by the transcription worker (capture buffer, PANNs, the audio
# loop) and by local TTS — never by the web layer or the demo's playback. Guarding
# them lets the demo build leave numpy out of the bundle entirely (~35MB). A real
# install that is missing them fails at the top of thread1_function with a clear
# message rather than silently here.
try:
    import speech_recognition as sr
except ImportError:  # pragma: no cover - present in every real install
    sr = None
try:
    import numpy as np
except ImportError:  # pragma: no cover - present in every real install
    np = None

# Heavy ML imports will be loaded lazily when needed
torch = None
whisper = None
AutoModelForSpeechSeq2Seq = None
AutoProcessor = None
AutoModelForCTC = None
Wav2Vec2Processor = None
pipeline = None
HfApi = None
model_info = None


# Suppress pydub ffmpeg warning - ffmpeg is only needed for specific audio formats
# WAV files (which we use) don't require ffmpeg
warnings.filterwarnings("ignore", message="Couldn't find ffmpeg or avconv")
# AudioSegment will be imported lazily when needed
AudioSegment = None


# Whisper decoding parameters optimized for streaming (3s chunks)
LIVE_TRANSCRIPTION_PARAMS = {
    "beam_size": 3,  # Matches config.default.json — accuracy win over greedy, live loop tolerates it
    "best_of": 1,  # No sampling
    "temperature": 0.0,  # Deterministic
    "condition_on_previous_text": False,  # Chunks lack context
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}

# Whisper decoding parameters optimized for file chunks (30s)
FILE_TRANSCRIPTION_PARAMS = {
    "beam_size": 5,  # Better quality for longer audio
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8),  # Fallback on failure
    "condition_on_previous_text": True,  # Chunks have context
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}


# Configuration file management
# The canonical default/template config lives in config.default.json (bundled at
# BUNDLE_DIR when compiled). It is used only to seed a fresh config.json on first
# run, or to recover from a missing/corrupted config.json — see load_config().
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")
CONFIG_TEMPLATE_FILE = os.path.join(BUNDLE_DIR, "config", "config.default.json")

# Serializes all writers to config.json so concurrent endpoint saves cannot
# interleave and corrupt the file.
_config_file_lock = threading.Lock()

# Guards in-memory read-modify-write of the global `config` dict at the hotspots
# (the deep-merge in update_config, save_config's serialization, and the
# snapshots pushed to the transcription worker) so a reader never observes a
# half-mutated config. Reentrant: nested save_config / snapshot calls on one
# thread must not deadlock. Acquire order is always _config_lock -> _config_file_lock.
_config_lock = threading.RLock()


# Config/validation/version helpers live in stt/config_utils.py (importable,
# unit-tested); names are re-imported here so call sites stay unchanged.
# What the live-map pings say and when there is anything to say (stt/livemap.py);
# the HTTP call and the thread stay here.
from stt import livemap as _livemap
from stt.session_reset import SessionTracker


# Serialises first-time id generation. The app-start and transcription-start pings can
# both fire within a second of each other at boot when audio.autostart is on, and two
# threads racing here would generate two ids and persist whichever wrote last — leaving
# the map counting one machine as two installs.
_install_id_lock = threading.Lock()


# Word highlighting uses a separate config file
WORD_HIGHLIGHTING_FILE = _seed_from_bundle("word_highlighting.json")


# Load configuration
config = load_config()


# Project default DSN (ingest-only key). Overridable via crash_reporting.sentry_dsn;
# disable everything with crash_reporting.sentry_enabled = false.
_SENTRY_DEFAULT_DSN = "https://eff01fdec5e9330b80ffd96093038588@o4511050918723584.ingest.us.sentry.io/4511714251702272"


_init_sentry()

# Create empty word highlighting file if it doesn't exist
if not os.path.exists(WORD_HIGHLIGHTING_FILE):
    print(f"[INIT] Creating empty {WORD_HIGHLIGHTING_FILE}")
    save_word_highlighting({"enabled": True, "words": []})

# Calibration mode state
calibration_mode = False
calibration_data = None

# Remote translation state
_pending_pair_requests = {}    # {ip: {"code": str, "expires": float, "attempts": int}}
_pending_pair_lock = threading.Lock()
PAIR_MAX_PENDING = 20          # cap unauthenticated pending requests
PAIR_MAX_ATTEMPTS = 5          # wrong-code guesses before the pending code is voided
_translation_clients = {}      # {ip: last_seen_timestamp}
_translation_clients_lock = threading.Lock()
_trusted_translation_clients = set(
    config.get("live_translation", {}).get("trusted_clients", [])
)
_session_glossary_override = None  # {"glossary": {...}} pushed by a paired Machine A for this session; None = use custom_dictionary.json

# What a paired Machine A has actually taken over on this machine, as opposed to
# what it could take over. A pairing on its own dictates nothing: A pushes a
# language only when it switches one, and a glossary only when one is edited.
# Reported by /api/translation/status so this machine's settings page locks the
# controls A really owns instead of every control it might — locking on the mere
# existence of a pairing shut the operator out of the LLM settings, which A never
# sends at all.
#
# The model is deliberately absent. An offload server runs its own engine and its
# own model, and A has no say in either: it asks for a translation and is told
# what produced it. One machine owning that choice is the whole point — two
# machines negotiating it was a picker on A listing B's files, a push route, a
# reload, and a lock group, all to arrive at a setting B already had.
_a_pushed = {"language": False, "glossary": False}


# A token this machine has just issued but whose owner may not have stored it:
# for this long, that address may ask again. Long enough for Machine A's ~20 s
# heartbeat to retry, short enough that it is not a standing way in. In memory
# only — a restart ends the window, which is the safe direction.
PAIR_TOKEN_GRACE_SECONDS = 120
_pair_token_grace = {}         # {ip: expiry}
_pair_token_grace_lock = threading.Lock()


# {ip: port} for paired clients that have told us where their own UI lives. Kept
# beside _translation_clients rather than in it, because that maps ip -> last-seen
# timestamp and several readers do arithmetic on the value. Seeded from config so
# a paired client can be linked to before it has run a session since our restart.
_translation_client_ports = {
    str(ip): int(port)
    for ip, port in (config.get("live_translation", {}).get("trusted_client_ports", {}) or {}).items()
    if str(port).isdigit()
}


_ensure_server_password()


# Load configured timezone. Read once at import: the value is stamped onto rows in
# the worker, which re-imports this module, so a change needs a restart to take
# effect on both sides — which is what the save endpoint tells the operator.
configured_timezone = get_configured_timezone()
print(f"[OK] Using timezone: {configured_timezone}")


# ====================================================================================
# NLLB Translation Support - Translate to 200+ languages
# ====================================================================================

# NLLB language tables + model catalog live in stt/nllb_catalog.py (importable, tested).
# Session provenance: which models/decode settings produced a given transcript.
# Service-phase detection lives in stt/service_phase.py (importable, unit-tested);
# the monolith supplies the connection and the live config and does nothing else.
from stt.caption_latency import ScreenTimes as _ScreenTimes
from stt.optional_deps import RuntimeProbe as _RuntimeProbe
# The operator's live marks. They resolve into ordinary spans, which is why nothing
# downstream — the timeline, sermon_ranges, the summariser — has to learn what a mark is.

# Sermon summary and chapters live in stt/sermon_summary.py, beside the phase detector that
# tells it where the sermon was; the monolith supplies the connection, the config and the
# model call.
from stt.llm_priority import PeerActivity as _PeerActivity
# Evidence that a paired machine has a service running, kept apart from
# _translation_clients on purpose: that map is refreshed by pairing traffic and by any
# route calling _register_translation_client, so a summariser reading it would see its own
# footprint and never find this machine quiet. Only real caption work and the transcription
# heartbeat land here — see stt/llm_priority.py.
_peer_activity = _PeerActivity()

# Default MADLAD-400 model when the translation engine is set to "madlad".
MADLAD_DEFAULT_MODEL = "google/madlad400-3b-mt"


# Glossary application and the TranslationCache live in stt/translation_utils.py
# (importable, unit-tested); the wrapper below resolves config/session state.
from stt.translation_utils import TranslationCache, TextTranslationCache
from stt.tts_queue import SpokenTracker
from stt.translation_backfill import BackfillAttempts
from stt.offload_jobs import OffloadJobs as _OffloadJobs
from stt.peer_load import WorkTracker as _WorkTracker
from stt.translation_attempts import LiveTranslationAttempts as _LiveTranslationAttempts


# Last successful answer from the paired machine about what it translates with.
# Kept because every offloaded row records the model that produced it, and probing
# per caption would put a network round trip in front of every one.
_remote_effective = {}


# Regenerated on every call, so it can never be compared for equality.
_SESSION_META_VOLATILE = frozenset({"session.started_at"})


# ====================================================================================
# Live Translation - Singleton Model Management and Caching
# ====================================================================================

# Global translation model state (persistent while live translation is enabled)
_live_translation_model = None
_live_translation_tokenizer = None
_live_translation_lock = threading.Lock()
_live_translation_model_loaded = False
_live_translation_model_loading = False  # Track when model is being loaded
_live_translation_model_id = None  # Track which model is loaded to detect config changes
_live_translation_device = None  # 'cuda' | 'mps' | 'cpu' once loaded — exposed in /api/translation/status
_live_translation_is_ct2 = False  # True when the loaded model is a CTranslate2 Translator
_live_translation_target_lang = None
# Set True by load/preload, False by unload. A queued unload re-checks this under
# the lock and aborts if a preload re-requested the model in the meantime, so a
# quick stop->start doesn't ack "already loaded" and then lose the model.
_live_translation_model_wanted = False

# EMA of local NLLB translate time (ms), surfaced on the health dashboard. Set in
# translate_text() around model.generate; read in get_translation_status().
_local_translate_ms_ema = None
_local_translate_ms_lock = threading.Lock()


# EMA of the round-trip time (ms) for an OFFLOADED translation as seen by this
# machine (Machine A): network + serialization + Machine B's inference. Compared
# against Machine B's own local_translate_ms_ema, it separates network overhead
# from remote inference. Set in _translate_via_remote on success.
_remote_translate_ms_ema = None
_remote_translate_ms_lock = threading.Lock()


# Latched so "no translation model chosen" is said once, not once per caption:
# this runs on the caption path. Cleared as soon as a model id appears, so a
# later change back is announced again.
_no_translation_model_logged = False


# ====================================================================================
# TTS (Text-to-Speech) - Multi-backend: edge-tts (cloud), piper and supertonic (local)
# ====================================================================================

# What differs between backends and is data (config keys, audio format, language
# coverage) lives in the registry, not in if/elif chains down here.

from stt import tts_backends

# Loaded local models, keyed by backend id. Both piper and supertonic are local,
# so a single model global would make switching backends unload the wrong one.
_tts_local_models = {}
_tts_sample_rates = {}
_tts_lock = threading.Lock()
_tts_model_loaded = False
_tts_model_loading = False

# Edge-TTS voice cache (populated on first request)
_edge_tts_voices = None
_edge_tts_voices_lock = threading.Lock()


# Piper catalog + pure voice-selection matching live in stt/tts_catalog.py; the
# shims below inject the IO (live edge-tts voices, the downloaded-model check).


_LOCAL_MODEL_LOADERS = {
    tts_backends.PIPER: _load_piper_model,
    tts_backends.SUPERTONIC: _load_supertonic_model,
}


_supertonic_styles = {}


# EMA of TTS synthesis time (ms), surfaced on the health dashboard.
_tts_synth_ms_ema = None
_tts_synth_ms_lock = threading.Lock()


_TTS_SYNTHESIZERS = {
    tts_backends.EDGE: lambda text, language, speed: _synthesize_edge_tts(text, speed=speed),
    tts_backends.PIPER: _synthesize_piper_tts,
    tts_backends.SUPERTONIC: _synthesize_supertonic_tts,
}


# Global translation cache instance
_translation_cache = TranslationCache()

# Server-side cache for offloaded /api/translate requests: keyed by
# (text, langs, num_beams) so repeated phrases skip model.generate. Distinct
# from _translation_cache (segment-id keyed). Sized from config on first use.
_server_text_cache = TextTranslationCache(
    max_size=int((config.get("live_translation", {}).get("remote", {}) or {}).get("server_cache_size", 512) or 512)
)


# ====================================================================================
# Model Factory - Supports multiple STT model types
# ====================================================================================


# Use 'spawn' everywhere, not just where it is the platform default.
#
# The parent process loads the live-translation model, and when that runs on a local
# GPU it initialises a CUDA context. A *forked* child inherits that context, and CUDA
# forbids re-initialising it — so the transcription worker dies the moment it touches
# the GPU:
#
#     RuntimeError: Cannot re-initialize CUDA in forked subprocess.
#                   To use CUDA with multiprocessing, you must use the 'spawn' start method
#
# That makes "Restart Transcription" impossible on Linux+CUDA once translation has
# loaded, which is exactly the configuration that runs translation on the same box.
# macOS has always defaulted to spawn and this module is written for that path (see
# the note below about the child re-importing and receiving its state as arguments),
# so forcing it on Linux aligns the two rather than introducing an untried mode.
#
# Must happen before the Manager and Queues below: they inherit the active context,
# and mixing contexts is unsupported.
if not DEMO and multiprocessing.current_process().name == "MainProcess":
    try:
        if multiprocessing.get_start_method(allow_none=True) != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
            print("[INIT] multiprocessing start method set to 'spawn' (CUDA-safe)")
    except RuntimeError as e:
        # Already started something; leave the existing method rather than crash.
        print(f"[INIT] WARNING: could not set spawn start method: {e}")

# Create shared state only in the main process.
# On macOS, 'spawn' is the default start method (safe — avoids ObjC/fork crashes after
# PyTorch/Whisper initialize the Objective-C runtime with background threads).
# On Linux, 'fork' was the default; the block above now forces spawn there too.
# With spawn (macOS), the child re-imports this module and must NOT recreate the Manager
# (it would fail before bootstrap completes). Instead, the child receives these objects
# as pickled arguments to thread1_function and assigns them to module globals there.
#
# A demo has no worker process — playback and the web server are threads in one
# process — so it uses plain dicts and queues instead. That keeps a spawned Manager
# child out of the frozen bundle (the part of multiprocessing least happy under
# PyInstaller) while leaving every transcription_state[...] call site unchanged.
if DEMO:
    mp_manager = _demo_mode.LocalManager()
    config_queue = _demo_mode.local_queue()
    control_queue = _demo_mode.local_queue()
    audio_stream_queue = _demo_mode.local_queue(maxsize=10)
    hq_stream_queue = _demo_mode.local_queue(maxsize=20)
elif multiprocessing.current_process().name == 'MainProcess':
    # multiprocessing.Manager() with an initializer: the Manager's own process watches for
    # this one to disappear and exits with it, instead of outliving a killed server
    # (stt/parent_watch.py). Manager() is exactly SyncManager(ctx=...).start().
    from multiprocessing.managers import SyncManager as _SyncManager
    from stt.parent_watch import watch_parent as _watch_parent
    mp_manager = _SyncManager(ctx=multiprocessing.get_context())
    mp_manager.start(initializer=_watch_parent)

    # Create multiprocessing Queue for config updates (hot-reload)
    config_queue = MPQueue()

    # Create multiprocessing Queue for control commands (start/stop)
    control_queue = MPQueue()

    # Create multiprocessing Queue for streaming audio to web clients
    audio_stream_queue = MPQueue(maxsize=10)
    # Full-quality listening chunks (100 ms each) from the same capture; dropped when full
    hq_stream_queue = MPQueue(maxsize=20)
else:
    # Spawned worker process: shared objects will be received as function arguments
    # and assigned to these globals at the top of thread1_function.
    mp_manager = None
    config_queue = None
    control_queue = None
    audio_stream_queue = None
    hq_stream_queue = None

if mp_manager is not None:
    # Global transcription state - use Manager.dict() for cross-process sharing
    transcription_state = mp_manager.dict(
        {
            "running": False,
            "status": "stopped",
            "message": "Transcription not started",
            "error": None,  # Error message if status == "error"
            "db_name": None,  # Shared database name for cross-process access
            "session_id": None,  # Stable per-session id (.db filename stem); cross-process
            "audio_level": 0,  # Audio level for histogram (0-100)
            "audio_db": -60,  # Audio level in decibels
            "audio_stalled": False,  # True when ffmpeg has produced no audio for 10s+ (mic muted/unplugged) — mirrors FFmpegAudioCapture.is_stalled
            "audio_lost": False,  # True while an unplugged microphone is being looked for — stt/mic_watch.py
            "audio_silent": False,  # True when audio arrives but every sample has been exactly 0 for 10s+ (macOS mic permission denied, device muted) — stt/digital_silence.py
            "audio_energy": 0,  # Raw audio energy (RMS)
            "start_time": 0,  # epoch seconds when transcription became active; 0 = not running
            "live_text": "",  # Live preview text (not yet saved to DB)
            "live_start": 0,  # Start time of the live preview within the session
            "live_end": 0,  # End time of the live preview within the session
            "live_word_confidences": [],  # Word-level confidence for the live preview
            "loaded_model": "",  # Name of the actual model that was loaded
            "audio_stream_enabled": False,  # Whether to stream audio to web clients
            "audio_hq_enabled": False,  # Whether anyone is in the full-quality listening room
            "audio_device": None,  # Device the worker's capture opened; the HQ listening capture opens the same one
            "audio_type": None,  # "Speaking", "Music", or "Quiet" — PANNs detection (no_speech_prob fallback)
            "detection_mode": None,  # "panns" (tagger live) or "energy" (fallback) — which detector is actually running
            "loaded_model_device": None,  # "cuda" / "mps" / "cpu" the ASR model landed on
            "model_load_ms": None,  # How long the ASR model took to load (ms)
            "infer_ms_ema": None,  # EMA of per-chunk transcribe time (ms) — health dashboard
            "rtf_ema": None,  # EMA real-time factor (transcribe_s / audio_s); <1 keeps up
            "segments_total": 0,  # Chunks transcribed this session (throughput numerator)
            "segments_per_min": None,  # Throughput over the session window
            "rows_saved": 0,  # Finalized transcript lines saved to the session DB
            "queue_depth": None,  # audio_stream_queue depth, when readable
            "filter_stats": None,  # Sentence-filter counts + alert status (stt/disposition_stats.py)
            # Which init step the worker is on, and when it got there. Only
            # meaningful while status == "starting"; see stt/start_watch.py.
            "init_stage": "",
            "init_stage_at": None,
        }
    )

    # Shared calibration state for cross-process communication
    calibration_state = mp_manager.dict(
        {
            "active": False,
            "step": 1,  # 1 = noise floor calibration, 2 = speech calibration
            "step1_complete": False,
            "start_time": 0,
            "duration": 15,  # 15 seconds per step (30 total)
            "speech_samples": 0,
            "noise_samples": 0,
            "silence_samples": 0,
        }
    )

    # Shared calibration data storage (Manager lists for cross-process)
    calibration_data_shared = mp_manager.dict(
        {
            "speech_samples": mp_manager.list(),
            "noise_samples": mp_manager.list(),
            "silence_durations": mp_manager.list(),
            "energy_levels": mp_manager.list(),
            "vad_probabilities": mp_manager.list(),
        }
    )

    # Step 1 calibration data (noise floor only)
    calibration_step1_data = mp_manager.dict(
        {
            "noise_energies": mp_manager.list(),
            "avg_noise": 0.0,
            "max_noise": 0.0,
        }
    )
else:
    transcription_state = None
    calibration_state = None
    calibration_data_shared = None
    calibration_step1_data = None

# Global reference to transcription process for restart functionality
transcription_process = None


# Set once the server begins shutting down / restarting. The transcription_state
# Manager proxy dies when the Manager process is torn down (execv restart, signal,
# auto-update), after which any proxy access raises BrokenPipeError/EOFError/
# ConnectionError. Background emit threads check this and exit cleanly instead of
# crashing with an unhandled error.
_server_shutting_down = threading.Event()


# Every way a dead Manager proxy can fail (stt/manager_proxy.py).
_TS_PROXY_ERRORS = _manager_proxy.PROXY_ERRORS


# Database cache for performance
_db_cache = {
    "last_entries": [],
    "last_fetch_time": 0,
    "cache_duration": 1.0,  # Cache for 1 second
}

# Thread locks for synchronization
_db_lock = threading.Lock()
_cache_lock = threading.Lock()
_transcription_state_lock = threading.Lock()
_transcription_start_lock = threading.Lock()  # Guards worker-process creation in the start route
_audio_queue_lock = threading.Lock()
# Generate the current date and time as a string
current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M_%A")
current_year = datetime.now().strftime("%Y")
current_month = datetime.now().strftime("%Y-%m")

# Database will be created lazily when transcription starts
db_name = None  # Will be set when database is initialized
db_initialized = False
live_session_id = None  # Stable per-session id (the .db filename stem); set in initialize_database


# ============== PANNs audio tagger (music / speech detection) ==============
# Default checkpoint location (kept under APP_DIR so compiled builds stay self-contained)
PANNS_CHECKPOINT = os.path.join(APP_DIR, "panns_data", "Cnn14_mAP=0.431.pth")
PANNS_CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
# AudioSet class labels. panns_inference loads these at IMPORT TIME from a hardcoded
# ~/panns_data/class_labels_indices.csv and (over plain http) tries to wget them if
# absent. When that fetch is blocked/offline it leaves an empty file, which is never
# retried -> labels=[] -> classes_num=0 -> the 527-class CNN14 checkpoint fails to load
# -> music detection silently falls back to energy-only ("Speaking"/"Quiet", never
# "Music"). We ship the CSV under APP_DIR and place a valid copy before importing the
# library (with an https fallback) so detection works self-contained / offline.
PANNS_LABELS_FILENAME = "class_labels_indices.csv"
PANNS_LABELS_BUNDLED = os.path.join(APP_DIR, "panns_data", PANNS_LABELS_FILENAME)
PANNS_LABELS_URL = "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
_PANNS_LABELS_MIN_BYTES = 1024  # a valid 527-row CSV is ~14 KB; smaller == missing/poisoned

#: Below this, the CNN14 checkpoint is a truncated download rather than a model.
#: A floor rather than an exact size: PANNS_CKPT_SIZE is approximate and only ever
#: drove a progress bar, so asserting it as an expectation would fail a good file.
#: Same shape as the labels floor above, for the same reason — it separates
#: "interrupted" from "fine" without claiming precision we do not have.
#:
#: Without it a dropped transfer left a short .pth that every check called
#: present, the download endpoint refused to re-fetch because the path existed,
#: and the detector met it much later.
_PANNS_CKPT_MIN_BYTES = 250_000_000
_panns_labels_ready = False  # only need to repair the on-disk CSV once per process
_audio_tagger = None
_audio_tagger_failed_key = None  # (device, ckpt) that hit a real load error — don't retry it
_audio_tagger_key = None  # (device, ckpt) currently loaded
_panns_label_idx = None  # (music_idx_list, speech_idx_list)
_panns_missing_logged = False  # avoid spamming the "checkpoint missing" log


# Audio-type labels and word-attribution logic live in stt/segments.py
# (importable, unit-tested); names are re-imported so call sites stay unchanged.


_music_detector = None


# File Transcription Helper Functions


# Formatting/export helpers live in stt/formatting.py (importable, unit-tested);
# names are re-imported here so existing call sites stay unchanged.


app = Flask(__name__,
            template_folder=os.path.join(BUNDLE_DIR, "templates"),
            static_folder=os.path.join(BUNDLE_DIR, "static"))
app.config["SECRET_KEY"] = os.environ.get("STT_SECRET_KEY") or secrets.token_urlsafe(32)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4GB cap on uploads (media files are large)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # Auto-reload templates when they change
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # Disable caching for static files
socketio = SocketIO(app, async_mode="threading", static_url_path="/static", static_folder=os.path.join(BUNDLE_DIR, "static"), ping_timeout=120, ping_interval=25)
# A binary broadcast (audio_chunk_hq) shares one packet between websocket and
# polling listeners; engineio caches its first encoding for both. STT-2R.
import engineio.packet as _engineio_packet  # noqa: E402
_engineio_compat.install(_engineio_packet.Packet)

# --- Access log ------------------------------------------------------------
# Records every HTTP request (tagged web vs api), WebSocket connect/disconnect,
# and SocketIO action, into a size-capped SQLite table under APP_DIR/logs.
# Viewed at /logs (page) and /api/logs (JSON). Thin wrapper over stt.request_log.
from stt import request_log as _request_log  # noqa: E402
from stt import repeat_filter as _repeat_filter  # noqa: E402

try:
    os.makedirs(os.path.join(APP_DIR, "logs"), exist_ok=True)
    request_logger = _request_log.RequestLog(
        os.path.join(APP_DIR, "logs", "access_log.db"),
        max_rows=int((config.get("access_log", {}) or {}).get("max_rows", 50000) or 50000),
    )
except Exception:
    # A logging store failure must never stop the server from booting.
    request_logger = None

# Reverse-DNS names for the IPs in the log ("who is 192.168.2.62?"). Lookups run
# on a background thread and are cached, so the logs endpoints never block on a
# LAN address with no PTR record.
from stt.hostname_lookup import HostnameCache  # noqa: E402

hostname_cache = HostnameCache()


# Origin of each live socket connection, by sid. The websocket has no auth of
# its own, so a tunnelled connection would otherwise be able to rewrite
# transcripts and retime live output — gating HTTP alone would be theatre.
# Recorded at connect (the handshake carries the CF headers and the auth cookie)
# because later events cannot be re-classified: engineio may deliver them over a
# polling request whose headers differ from the upgrade's.
_socket_origins = {}
_socket_origins_lock = threading.Lock()


# Wrap socketio.on so every @socketio.on(...) handler registered below is
# transparently logged — connect/disconnect as connections, everything else as
# actions — and so state-changing events are gated for unauthenticated tunnel
# connections. Installed before any handler is defined so all of them are covered.
_socketio_on_orig = socketio.on


socketio.on = _logging_socketio_on
# ---------------------------------------------------------------------------

# When this (web) process started — used for the Server Settings uptime display.
# Resets on restart/redeploy/crash-recovery, reflecting the live server-process lifetime.
SERVER_START_TIME = time.time()

# Running version (read once at startup; a self-update restarts the process, so a
# fresh run picks up the new VERSION). Same source as the Sentry release tag.
try:
    with open(os.path.join(BUNDLE_DIR, "VERSION"), encoding="utf-8") as _vf:
        SERVER_VERSION = _vf.read().strip()
except OSError:
    SERVER_VERSION = "unknown"

# Exact git commit of this checkout (empty for frozen/installer builds with no .git).
# Recorded in the live-map ping alongside SERVER_VERSION; recomputed on self-update re-exec.
try:
    from stt.self_update import git_commit as _git_commit
    SERVER_COMMIT = _git_commit(BUNDLE_DIR)
except Exception:
    SERVER_COMMIT = ""

# Human version of the running checkout, e.g. '26.1.2-9-gc588d29' (tag + commits
# since + commit). The VERSION file only changes on releases, so on a git deploy
# it understates what's actually running; empty for frozen builds.
try:
    from stt.self_update import git_describe as _git_describe
    SERVER_DESCRIBE = _git_describe(BUNDLE_DIR)
except Exception:
    SERVER_DESCRIBE = ""


# Whether this checkout has uncommitted work, i.e. someone is developing on it.
# Sent as src=dev so the live map can hide maintainer machines from a map that is
# meant to show real installs; until this existed STT sent no src at all and every
# dev box counted as a church.
try:
    from stt.self_update import is_dev_checkout as _is_dev_checkout
    SERVER_IS_DEV = _is_dev_checkout(BUNDLE_DIR)
except Exception:
    SERVER_IS_DEV = False


SERVER_DISPLAY_VERSION = _compute_display_version()


# Static for the life of the process, and both ping events carry them.
try:
    import platform as _platform_mod
    SERVER_OS_VERSION = _os_version_string()
    SERVER_ARCH = _livemap.arch_label(_platform_mod.machine())
except Exception:
    SERVER_OS_VERSION = ""
    SERVER_ARCH = ""


# --- System requirements (informational warning shown in the web UI header) ---
# Requirements are estimated from the configured models (live Whisper, file
# transcription Whisper, local NLLB) rather than static tiers, and compared
# against detected hardware: RAM, CUDA VRAM, and Apple Silicon unified memory
# (where CPU and GPU share one pool). Every probe and lookup fails open
# (unknown -> no warning) and must never block startup.

# Model-memory tables + pure estimation/requirements logic live in
# stt/model_memory.py (importable, tested). Hardware probing (below) stays here
# and is injected via the shims further down.


_HW_PROBE_CACHE = None
_HW_PROBE_LOCK = threading.Lock()


SYSTEM_REQUIREMENTS_WARNINGS = _check_system_requirements()
if SYSTEM_REQUIREMENTS_WARNINGS:
    print("[SYSREQ] Below minimum system requirements: "
          + "; ".join(SYSTEM_REQUIREMENTS_WARNINGS))

app_logger = logging.getLogger(__name__)  # Use your module name here
socket_io_logger = logging.getLogger("socketio")

# Polled endpoints that log an unchanging value would otherwise ship the same
# record every minute forever (Sentry Logs are unsampled). Gate them on the
# value actually changing.
from stt.log_gate import ChangeGate

_poll_log_gate = ChangeGate()

# Set log levels as needed
app_logger.setLevel(logging.DEBUG)
socket_io_logger.setLevel(logging.WARNING)

# Disable Flask's built-in logging
log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)


log.addFilter(_SuppressBenignWSGINoise())


logging.getLogger("engineio.server").addFilter(_StaleSessionAtInfo())

# Password-based authentication sessions
# Format: {session_token: {"ip": client_ip, "expires": datetime}}
auth_sessions = {}
auth_sessions_lock = threading.Lock()

#: The one remote-support session, if any. See stt/support_session.py.
_support_sessions = _support_session.SupportSessions()


if DEMO:
    from stt import demo_api as _demo_api

    _demo_api_state = _demo_api.State()

    def _demo_player_ref():
        return globals().get("_demo_player")

    # Registered after the access-log timer so a demo request is still logged, and
    # before dispatch so the production view is never entered: several of those views
    # import huggingface_hub or shell out to uv/git, neither of which exists in a demo
    # build. See stt/demo_api.py for what is answered and what is passed through.
    @app.before_request
    def _demo_api_intercept():
        try:
            canned = _demo_api.intercept(
                request.method, request.path, request.args.to_dict(),
                request.get_json(silent=True) or {},
                _demo_api_state, player=_demo_player_ref())
        except Exception as exc:  # pragma: no cover - a demo must not 500
            print(f"[DEMO] intercept failed for {request.path}: {exc}")
            return None
        if canned is None:
            return None
        payload, status = canned
        return jsonify(payload), status


# Statuses worth thinning when one client repeats them. A refusal repeats
# identically for as long as whatever is being refused keeps asking: an
# unauthorised page polling (403), or a peer polling an endpoint this build does
# not have (404). Everything else stays fully logged — a 400 differs run to run
# and is what someone reads to work out why.
_REFUSAL_STATUSES = (401, 403, 404)
_refusal_log_filter = _repeat_filter.RepeatSuppressor()

#: Why a paired-peer request was refused — see _log_pair_refusal. Its own
#: suppressor, because a peer retrying every 20s is a different rhythm from a
#: browser polling, and one must not use up the other's burst allowance.
_pair_refusal_log_filter = _repeat_filter.RepeatSuppressor()


# What each session last failed with, so a broken archive is reported once rather than
# once per poll: the review pages ask for this listing every minute.
_archive_unreadable_seen = {}


# High-frequency endpoints the web UI polls on a timer — they flood the access
# log and drown out meaningful traffic, so the log viewer hides them by default.
POLLING_LOG_PATHS = [
    "/api/logs",
    "/api/audio-devices",
    "/api/health",
    "/api/health/remote",
    "/api/transcription/status",
    "/api/server/time",
    "/api/system/requirements",
    "/api/translation/status",
    "/api/tts/status",
]


# analyze_calibration_data lives in stt/calibration.py (importable, tested;
# numpy percentile replaced by a stdlib linear-interpolation equivalent).


# Hallucination Filter API Endpoints


# File Transcription Settings Endpoints


# Timezone Settings Endpoints


# Live Translation API Endpoints


#: Shortest gap between two token re-claims. A B that refuses us for a reason
#: re-pairing cannot fix (it has forgotten our address entirely) must not turn
#: every peer call into a claim attempt — one a minute is enough to recover
#: within a heartbeat while costing nothing when it cannot.
_PEER_RECLAIM_MIN_INTERVAL = 60.0
_peer_reclaim_last = 0.0
_peer_reclaim_lock = threading.Lock()


# Remote translation endpoints

# What this machine is doing for paired machines, reported in the heartbeat reply so a
# client whose caption timed out can tell "busy" from "not answering" (stt.peer_load).
_peer_work = _WorkTracker()


# =============================================================================
# TTS (Text-to-Speech) API Endpoints
# =============================================================================

# ─── Piper TTS model management ─────────────────────────────────────────────

# ─── Supertonic TTS model management ────────────────────────────────────────
#
# One model covers every language it supports, so there is exactly one download
# rather than a catalog. It still appears in the Model Manager list so the
# operator downloads it the same way as a piper voice.

# Proxy endpoints — forward browser requests to Machine B server-side (avoids CORS)

_remote_reachable_cache = {}  # {endpoint: (reachable: bool, checked_at: float)}
_remote_reachable_cache_lock = threading.Lock()

_remote_http_session = None
_remote_http_session_lock = threading.Lock()


# Transcription Language Endpoints


# File Transcription Endpoints


# =============================================================================
# Cloudflare tunnel — a public URL for this server, on demand
# =============================================================================
#
# Started only on an explicit press, and closed automatically a short while
# after transcription ends so the public window is bounded by the service.
#
# The tunnel forwards to 127.0.0.1, which check_ip_whitelist trusts, so anyone
# holding the URL has full access. That is the operator's decision (see the
# _security_comment in config.default.json); the auto-stop is what limits it.

_cloudflare_tunnel = None
_cloudflare_tunnel_lock = threading.Lock()
#: When transcription last stopped, for the auto-stop countdown. None while it
#: is running, or before it has run at all.
_transcription_idle_since = None


# The login, tunnel and remote-support routes. The rules for a support session live in
# stt/support_session.py and the wiring in stt/access_routes.py.


#: Whether transcription has run since the server started. Until it has, an
#: idle server is not "just finished a service", so a tunnel opened by hand is
#: not closed out from under the operator who just opened it.
_tunnel_seen_transcription = False


# =============================================================================
# Custom Dictionary API Endpoints
# =============================================================================

_dictionary_cache = None
_dictionary_mtime = 0


# =============================================================================
# Remote Mic API Endpoints
# =============================================================================

# Download progress tracking
DOWNLOAD_PROGRESS_FILE = os.path.join(APP_DIR, "download_progress.json")


# Download tracking lives in stt/downloads.py (importable, unit-tested); the
# module owns the shared state and these names are re-imported so call sites
# stay unchanged.
from stt import downloads as _downloads
from stt.downloads import active_downloads, cleanup_stale_downloads, save_download_progress

_downloads.configure(DOWNLOAD_PROGRESS_FILE)


_asr_catalog.configure(_seed_from_bundle("whisper_models.json"), _seed_from_bundle("faster_whisper_models.json"))

# Restore download state from the previous run.
_downloads.load_state()

# A "downloading" entry loaded from disk means the server died mid-download:
# the download thread is gone, so mark it failed instead of showing it for 24h
for _key, _info in active_downloads.items():
    if _info.get("status") == "downloading":
        _info["status"] = "failed"
        _info["error"] = "Interrupted by server restart"
        _info["last_update"] = time.time()
        print(f"[DOWNLOAD] Marked interrupted download as failed: {_key}")
save_download_progress()

# Clean up stale downloads on startup
cleanup_stale_downloads()


cleanup_thread = threading.Thread(target=periodic_cleanup, daemon=True)
cleanup_thread.start()


# The model routes. Everything they share with the server is named in each Host.


# =============================================================================
# Audio Streaming Socket.IO Handlers
# =============================================================================

# Full-quality listening stream. On Linux/macOS it is a branch of the transcription
# capture itself (FFmpegAudioCapture.hq_format), forwarded only while someone is in
# the room; on Windows, a second ffmpeg on the same device (stt/hq_audio.py). The
# 16 kHz room above is left exactly as it is — Whisper and SongListener both depend
# on its format.
_hq_listeners = set()
_hq_listeners_lock = threading.Lock()


_hq_capture = _hq_audio.HqCapture(_hq_target, _emit_hq_chunk)


# =============================================================================
# Staging Buffer for Output Delay
# =============================================================================


# "Staged" segments are ordinary DB rows whose timestamp is younger than the
# configured delay — emit_new_entries tags them and withholds them from the
# live view. Approve/discard therefore operate on the DB rows directly.


# The latest Clear-all-screens marker id seen in the session database, keyed by
# that database so a new session never inherits the old one's epoch.
_display_epoch_state = {"db": None, "epoch": 0}


_service_phase_last_run = 0.0
_service_phase_state = {"current": None, "blocks": [], "session_id": None}


PHASE_RULES_FILE = os.path.join(CONFIG_DIR, "service_phases.json")
PHASE_RULES_TEMPLATE_FILE = os.path.join(BUNDLE_DIR, "config", "service_phases.default.json")


# Which profile this session is being judged by, and the profile itself, cached on the
# file's mtime so the every-tick re-read stays free while an edit still lands within the
# interval. The name is chosen once when transcription starts; the file behind it may be
# edited mid-service, which is the whole point of not caching by name alone.
_service_phase_profile_state = {"name": "", "mtime": 0.0, "path": "", "profile": None}


# --- Sermon summary -----------------------------------------------------------------
#
# The phase detector says where the sermon was; this says what it was about. The logic
# (chunking, prompts, parsing, and the chapter snapping that keeps invented timestamps out)
# lives in stt/sermon_summary.py; what stays here is the model call, the queue, and the
# rule for when a sermon has settled enough to be worth summarising.

_sermon_queue = Queue()
_sermon_busy = threading.Event()

# Published by the translation pump each cycle so the summariser can tell whether captions
# are waiting. It is a hint, not a handshake: a stale count simply makes the summariser
# more polite than it needed to be, which is the safe direction to be wrong in.
_translation_pending = {"count": 0, "at": 0.0}

# Longest one stand-aside between chunks may last before the caller re-decides. It is a
# poll bound, not a give-up: a service can run for an hour and the sermon simply waits.
_SERMON_YIELD_MAX_SECONDS = 3600.0


_SERMON_FOLD_SYSTEM = (
    "You are condensing two consecutive summaries of parts of one church sermon into one.\n"
    "Write 2-4 short sentences keeping the points, scripture and illustrations of both.\n"
    "Write in the same language as the input.\n"
    "Output only the condensed summary."
)


# Per-session, so a rollover cannot carry one service's spans into the next; the key is a
# span rather than a fingerprint because the question it answers is "has this stretch
# changed", which is asked before there is anything to fingerprint.
_sermon_seen_spans = {"db": "", "spans": {}}


# Whether the summariser is currently standing aside, mirrored locally so the poll loops
# that call _sermon_note_pause every second do not write to the shared state — which is a
# manager dict, and every write to it is an IPC round trip.
_sermon_pause_state = {"paused": False}


# Caches keyed by database row id. Ids restart low in every new session
# database, so anything carried across a rollover addresses unrelated rows.
# Stop/Start used to be the only way to get a new database, and it reloads the
# world anyway; a mid-run session reset does not, so the change has to be
# noticed explicitly. See stt/session_reset.py for why None is not a change.
_session_caches = SessionTracker()


# The prompt template lives in stt/llm_translate.py, where it is parameterised
# by target language and unit-tested.


_local_llm = None           # stt.llm_process.LlmProcess
_screen_times = _ScreenTimes()  # when captions were sent and drawn (stt/caption_latency.py)
_local_llm_path = ""        # file the resident model was loaded from
_local_llm_loading = False  # its process is starting; captions wait for it
_local_llm_retry_at = 0.0   # time.monotonic() before which a failed model is not started again
_local_llm_error = ""       # why: the one-time line a console loses, kept for status/support
_local_llm_lock = threading.Lock()

# Held across a generation, not just a load. A llama.cpp context is not reentrant: two
# threads inside create_completion at once corrupt the shared KV cache. Until the sermon
# summariser arrived only the translation pump ever generated, so an unlocked call was
# safe by accident; it is not any more, and the failure would be a wrong caption or a
# crash mid-service rather than anything as visible as an exception here.
#
# Contention is deliberately shaped rather than avoided: the summariser takes this lock
# for one short chunk at a time and sleeps between chunks, so a caption waits behind a
# single map call instead of a whole sermon.
_local_llm_gen_lock = threading.Lock()


# Probed rather than imported, and absent is not an error — the same treatment
# panns-inference gets, so an install without the optional dependency degrades to the NMT
# model instead of failing to start.
#
# Through a RuntimeProbe rather than a bare find_spec because this is asked once per
# caption and the answer can change under a running server: a venv rebuild takes the
# package away mid-service, and the preflight (or an operator with uv) puts it back. The
# probe caches, invalidates the import caches before re-asking, and hands each state change
# to the caller exactly once — the alternative was one identical log line per caption and
# no way for anyone to notice that captions had stopped being translated at all.
_llama_probe = _RuntimeProbe("llama_cpp")

_LLM_RUNTIME_MISSING = (
    "llama-cpp-python is not installed, so captions are going out untranslated. "
    "Restarting the server installs it; until then this machine is passing the source "
    "text through.")

# True while the runtime the config asks for is absent. Counted separately from the probe's
# own calls because the banner is polled every five seconds by every open page, and a
# number that grows whether or not anyone is speaking is not a count of anything.
_llm_runtime_missing = False
_llm_passthrough_captions = 0


# Below this much remaining budget a second attempt cannot finish in time, so the
# caption goes to the NMT model instead of arriving after the speaker has moved on.
_LLM_RETRY_MIN_SECONDS = 1.5

# The smallest context window the shipped prompt can actually work in. It used to be
# 512, which stopped meaning anything once the prompt grew: the system prompt plus the
# output reservation left a budget of zero, so every caption declined for not fitting
# and LLM translation was silently off for anyone who had lowered the setting. A small
# window is meant to cost context, not captions. At 1024 the shipped prompt still
# leaves ~470 tokens, against a p99.9 caption of 40 words.
_LLM_MIN_N_CTX = 1024


# Which engine served the caption this thread just translated. Thread-local rather
# than a return value because the answer is wanted at the row's UPDATE, several call
# shapes away, and threading it through would mean changing every signature between
# here and there for a field almost none of them care about. The contract is narrow:
# translate_live_text sets it on every return path, and the caller reads it
# immediately afterwards, on the same thread, before translating anything else.
_mt_provenance = threading.local()


# What this session's translating model is, so a row repeats it only when it stops
# being true — see stt.session_meta.row_label_if_changed.
#
# Established by the first caption rather than at session start, because the two
# happen in different processes. initialize_database() runs in the spawned
# transcription worker; captions are translated in the web process, and a global
# set in one is invisible in the other. Setting it at start therefore left the web
# process with an empty baseline, so every row repeated the label — safe, but not
# the deduplication it was meant to be, and measured only after a real service.
#
# Deriving it from the first caption needs no cross-process channel and says the
# same thing: the first row carries the label, every identical row after it is
# NULL, and a mid-session change reasserts itself. Reset per session by
# start_transcription so one session's model cannot become the next one's baseline.
_mt_baseline_label = {"value": ""}


_translation_backfill = BackfillAttempts()
# Offloaded caption calls in flight beside emit_translated_entries.
_offload_jobs = _OffloadJobs()
# Keeps emit_translated_entries' caption list append-only (stt/caption_order.py).
_caption_order = _caption_order_mod.EmissionOrder()


# Captions the live loop could not translate: retried on a cooldown, given up on after
# a few tries, and never written into the database as their own translation.
_live_translate_attempts = _LiveTranslationAttempts()
_translation_backfill_session = {"id": None}


# =============================================================================
# Audio Streaming Background Tasks
# =============================================================================

# Which segments have already been voiced. A set, not a high-water mark: the
# translation loop drains newest-first under backlog, so a lower id can be
# translated after a higher one and must still get spoken (see stt/tts_queue.py).
_tts_spoken = SpokenTracker()
# Separate from _session_caches: this loop must act on the rollover too, and a
# tracker reports a given change to exactly one caller.
_tts_session = SessionTracker()

# Text-processing helpers live in stt/text_utils.py (importable, unit-tested);
# names are re-imported here so the pipeline call sites below stay unchanged.
from stt.disposition_stats import DispositionStats as _DispositionStats
from stt.music_gate import MusicGate as _MusicGate


_disposition_stats = _DispositionStats()
_music_gate = _MusicGate()
_disposition_pushed_at = 0.0


_diag_installed = False
_faulthandler_fh = None  # kept open for the whole process so native crashes dump


# How long the startup sweep waits before its one retry. Longer than the
# min_age guard below it, so a session interrupted by this very restart is old
# enough to retire by the time the second pass runs.
SIDECAR_SWEEP_MIN_AGE_S = 120
SIDECAR_SWEEP_RETRY_S = 300


# Loopback port used only as a single-instance lock for the server process
# (never serves traffic). Distinct from the watchdog's own lock port (57337 in
# stt/watchdog.py) so the watchdog and its managed server don't collide.
_SERVER_LOCK_PORT = 57338
_server_lock_socket = None  # module global: keeps the bound socket alive for the process lifetime


# Every route and event handler defined in stt/server.
attach_route_groups()
_server_parts.register(app, socketio)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_server()
