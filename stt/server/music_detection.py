"""Telling music from speech.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any
import os
import shutil
import threading
import time

from stt import segments as _segments
from stt.segments import effective_music_prob, panns_label_from_prob

srv: Any = None


def panns_checkpoint_path(cfg=None):
    """Resolve the CNN14 checkpoint path (config override or the default location)."""
    cfg = cfg if cfg is not None else srv.config.get("speech_type_detection", {})
    custom = (cfg.get("checkpoint_path", "") or "").strip()
    return custom or srv.PANNS_CHECKPOINT


def panns_checkpoint_ok(path=None):
    """True when the checkpoint is present and big enough to be real."""
    ckpt = path or panns_checkpoint_path()
    try:
        return os.path.getsize(ckpt) >= srv._PANNS_CKPT_MIN_BYTES
    except OSError:
        return False


def panns_labels_home_path():
    """The path panns_inference.config hardcodes for the AudioSet label CSV."""
    return os.path.join(os.path.expanduser("~"), "panns_data", srv.PANNS_LABELS_FILENAME)


def ensure_panns_labels_csv():
    """Guarantee a valid class_labels_indices.csv exists where panns_inference expects
    it, BEFORE the library is imported (it hardcodes ~/panns_data at import time).
    All PANNs data lives in APP_DIR/panns_data; ~/panns_data is kept as a symlink
    into it so nothing real is stored outside the app folder. Best-effort: never
    raises."""
    if srv._panns_labels_ready:
        return
    try:
        home_csv = panns_labels_home_path()
        home_dir = os.path.dirname(home_csv)
        app_dir = os.path.dirname(srv.PANNS_LABELS_BUNDLED)

        # The app-folder copy is the real storage — make sure it's valid first
        # (https download; the library itself only tries plain http, often blocked).
        if not (os.path.exists(srv.PANNS_LABELS_BUNDLED) and os.path.getsize(srv.PANNS_LABELS_BUNDLED) >= srv._PANNS_LABELS_MIN_BYTES):
            os.makedirs(app_dir, exist_ok=True)
            import urllib.request
            urllib.request.urlretrieve(srv.PANNS_LABELS_URL, srv.PANNS_LABELS_BUNDLED)
            print(f"[PANNS] Downloaded AudioSet labels -> {srv.PANNS_LABELS_BUNDLED}")
        if not (os.path.exists(srv.PANNS_LABELS_BUNDLED) and os.path.getsize(srv.PANNS_LABELS_BUNDLED) >= srv._PANNS_LABELS_MIN_BYTES):
            print("[PANNS] AudioSet labels unavailable; music detection will be unavailable")
            return

        # Point ~/panns_data at the app folder. Migrate a stale real directory
        # only when it holds nothing but the label CSV (never delete unknown data).
        if os.path.islink(home_dir):
            if os.path.realpath(home_dir) != os.path.realpath(app_dir):
                os.unlink(home_dir)
        elif os.path.isdir(home_dir):
            if all(name == srv.PANNS_LABELS_FILENAME for name in os.listdir(home_dir)):
                shutil.rmtree(home_dir)
        if not os.path.lexists(home_dir):
            try:
                os.symlink(app_dir, home_dir)
                print(f"[PANNS] Linked {home_dir} -> {app_dir}")
            except OSError:
                pass

        # Fallback when the symlink couldn't be made (or a real dir with other
        # content remains): copy the CSV like before.
        if not (os.path.exists(home_csv) and os.path.getsize(home_csv) >= srv._PANNS_LABELS_MIN_BYTES):
            os.makedirs(home_dir, exist_ok=True)
            shutil.copyfile(srv.PANNS_LABELS_BUNDLED, home_csv)
            print(f"[PANNS] Installed AudioSet labels from bundled copy -> {home_csv}")

        if os.path.exists(home_csv) and os.path.getsize(home_csv) >= srv._PANNS_LABELS_MIN_BYTES:
            srv._panns_labels_ready = True
        else:
            print("[PANNS] AudioSet labels still missing after repair attempt; music detection will be unavailable")
    except Exception as e:
        print(f"[PANNS] Could not install AudioSet labels: {e}")


def get_audio_tagger(cfg):
    """Lazy-load the PANNs CNN14 tagger for the given speech_type_detection cfg.
    Reloads if device/checkpoint changed. Returns None if unavailable (missing
    package or checkpoint). MUST be called off the audio-drain path (it can block
    for seconds on first load)."""
    # Make sure the AudioSet label CSV is valid before panns_inference is imported
    # below (it loads labels once at import time). Without this the checkpoint fails
    # to load and detection silently degrades to energy-only.
    ensure_panns_labels_csv()
    ckpt = panns_checkpoint_path(cfg)
    device = cfg.get("device", "cpu") or "cpu"
    key = (device, ckpt)
    if srv._audio_tagger is not None and srv._audio_tagger_key == key:
        return srv._audio_tagger
    if srv._audio_tagger_failed_key == key:
        return None
    # Missing checkpoint is *transient* (a download in the main process may produce
    # it later) — recheck cheaply each call instead of failing permanently.
    # A short file counts as missing: it is an interrupted download, and handing
    # it to AudioTagging buys a confusing failure instead of the honest fallback.
    if not panns_checkpoint_ok(ckpt):
        if not srv._panns_missing_logged:
            _why = "incomplete" if os.path.exists(ckpt) else "not found"
            print(f"[PANNS] Checkpoint {_why} at {ckpt}; music detection falls back "
                  f"to energy-based until it's downloaded")
            srv._panns_missing_logged = True
        return None
    # Config changed (device/checkpoint) or first load: drop any stale model.
    srv._audio_tagger = None
    srv._audio_tagger_key = None
    try:
        from panns_inference import AudioTagging, labels
        tagger = AudioTagging(checkpoint_path=ckpt, device=device)
        music_idx = [i for i, l in enumerate(labels) if l in ("Music", "Singing")]
        srv._panns_label_idx = (music_idx, None)
        srv._audio_tagger = tagger
        srv._audio_tagger_key = key
        srv._audio_tagger_failed_key = None
        srv._panns_missing_logged = False
        print(f"[PANNS] Audio tagger loaded on {device} from {ckpt}")
        return srv._audio_tagger
    except Exception as e:
        srv._audio_tagger_failed_key = key
        print(f"[PANNS] Could not load audio tagger: {e}; falling back to energy-based")
        return None


def unload_audio_tagger():
    """Release the tagger (called when transcription stops/unloads to free VRAM).
    The detector reloads it lazily if detection is used again."""
    srv._audio_tagger = None
    srv._audio_tagger_key = None
    srv._audio_tagger_failed_key = None
    srv._panns_missing_logged = False


def compute_music_prob(audio_np, sr, cfg):
    """Return (music_prob, dominant_tag) for an audio buffer using PANNs, or
    (None, None) when the tagger is unavailable. audio_np: float32 mono in [-1, 1]."""
    tagger = get_audio_tagger(cfg)
    if tagger is None or audio_np is None or len(audio_np) == 0:
        return None, None
    try:
        from panns_inference import labels
        wav = srv.np.asarray(audio_np, dtype=srv.np.float32)
        if sr != 32000:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=32000)
        clipwise, _ = tagger.inference(wav[None, :])
        clip = clipwise[0]
        music_idx, _ = srv._panns_label_idx
        music_prob = float(max((clip[i] for i in music_idx), default=0.0))
        return music_prob, labels[int(srv.np.argmax(clip))]
    except Exception as e:
        print(f"[PANNS] inference error: {e}")
        return None, None


def classify_audio_type(audio_db, cfg=None):
    """Energy-based fallback label (no PANNs): audible => Speaking, else Quiet.
    We never claim Music without the PANNs detector."""
    return _segments.classify_audio_type(audio_db, cfg if cfg is not None else srv.config.get("speech_type_detection", {}))


class MusicDetector:
    """Runs PANNs inference on a dedicated daemon thread so the audio-drain loop
    never blocks. Latest-buffer / drop-stale: submit() just hands off the newest
    buffer; the thread loads the model (off the hot path), throttles, smooths, and
    writes music_prob / audio_tag / audio_type into the shared transcription state.
    Reads speech_type_detection live from process_config each iteration -> hot-reload."""

    def __init__(self):
        self.cfg_root = {}      # live process_config (refreshed on each submit)
        self.state = None       # shared transcription_state
        self._buf = None
        self._sr = 16000
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._history = []      # instance-local smoothing buffer (no cross-thread race)
        self._last_ts = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True, name="panns-detector")
        self._thread.start()

    def submit(self, process_config, state, audio_np, sr):
        """Non-blocking hand-off of the latest raw (pre-VAD) buffer."""
        self.cfg_root = process_config
        self.state = state
        with self._lock:
            self._buf = audio_np
            self._sr = sr
        self._event.set()

    def _run(self):
        while True:
            self._event.wait(timeout=1.0)
            self._event.clear()
            cfg = (self.cfg_root or {}).get("speech_type_detection", {})
            if not cfg.get("enabled", True) or cfg.get("method", "panns") != "panns":
                self._history.clear()
                # Clear stale PANNs state so the live monitor doesn't keep showing
                # the last music label after detection is disabled mid-session.
                st = self.state
                if st is not None:
                    st["detection_mode"] = "energy"
                    if st.get("music_prob") is not None:
                        st["music_prob"] = None
                        st["audio_tag"] = None
                        st["audio_type"] = None
                continue
            now = time.time()
            if now - self._last_ts < 0.4:  # throttle to ~2-3 runs/sec
                continue
            with self._lock:
                buf = self._buf
                sr = self._sr
                self._buf = None  # consume: don't re-run on a stale buffer once audio stops
            if buf is None:
                continue
            self._last_ts = now
            try:
                music_prob, tag = compute_music_prob(buf, sr, cfg)
            except Exception as e:
                print(f"[PANNS] detector error: {e}")
                continue
            if music_prob is None:
                # PANNs enabled but the tagger is unavailable (missing/failed load):
                # finalized_audio_type falls back to the energy-based label.
                st = self.state
                if st is not None:
                    st["detection_mode"] = "energy"
                continue
            window = max(1, int(cfg.get("smoothing_window", 4) or 1))
            self._history.append(effective_music_prob(float(music_prob), tag, cfg))
            del self._history[:-window]
            smoothed = sum(self._history) / len(self._history)
            st = self.state
            if st is not None:
                st["detection_mode"] = "panns"
                st["music_prob"] = music_prob
                st["audio_tag"] = tag
                # Live TYPE for the monitor, even when this audio isn't transcribed.
                st["audio_type"] = panns_label_from_prob(smoothed, st.get("audio_db"), cfg)


def submit_music_detection(process_config, state, audio_np, sr):
    """Hand the latest pre-VAD buffer to the background detector (non-blocking).
    Creates/starts the detector thread on first use."""
    if srv._music_detector is None:
        srv._music_detector = MusicDetector()
    srv._music_detector.submit(process_config, state, audio_np, sr)


def finalized_audio_type(process_config, state):
    """Label for a finalized (transcribed) segment: the detector's live PANNs
    label when active, else the energy-based fallback."""
    cfg = process_config.get("speech_type_detection", {})
    if (cfg.get("enabled", True) and cfg.get("method", "panns") == "panns"
            and state.get("music_prob") is not None):
        return state.get("audio_type") or "Speaking"
    return classify_audio_type(state.get("audio_db"), cfg)
