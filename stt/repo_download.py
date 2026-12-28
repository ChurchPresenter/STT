"""Downloading a Hugging Face repo whole: which files, how big, and whether they arrived.

Moved out of speech_to_text.py unchanged. stt/downloads.py moves one file; this decides which
files a model needs, repairs the ones that are short, and records what a finished one weighs.
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, Iterable, Optional

from stt import model_files as _model_files
from stt.downloads import (
    active_downloads,
    active_downloads_lock,
    call_with_retry,
    cancelled_downloads,
    download_url_to_file,
    save_download_progress,
    select_repo_files,
)
from stt.model_disk import model_presence


def hf_file_expectations(repo_id: str, log: Callable[[str], Any] = print) -> Dict[str, Any]:
    """What each file in ``repo_id`` should weigh, keyed by filename.

    The Hub reports a size for every file and a sha256 for the LFS ones. The app
    already fetched exactly this for the progress bar's denominator and then threw
    it away — which is why an interrupted transfer could not be told from a
    finished one. Here it becomes the thing that decides whether a file is done.

    Best-effort by design: a Hub that will not answer must not block a download
    that would otherwise work. Returning ``{}`` degrades to the old behaviour
    (any non-empty file counts) rather than failing.
    """
    try:
        from huggingface_hub import HfApi

        info = call_with_retry(
            lambda: HfApi().model_info(repo_id, files_metadata=True),
            description=f"File sizes for {repo_id}", log=log,
        )
    except Exception as e:
        log(f"[DOWNLOAD] No file sizes available for {repo_id} ({e}); "
            f"falling back to presence checks")
        return {}

    expectations = {}
    for sibling in getattr(info, "siblings", None) or []:
        name = getattr(sibling, "rfilename", None)
        if not name:
            continue
        lfs = getattr(sibling, "lfs", None)
        expectations[name] = _model_files.FileExpectation(
            size=getattr(sibling, "size", None),
            sha256=getattr(lfs, "sha256", None) if lfs else None,
        )
    return expectations


def download_hf_repo_files(repo_id: str, local_dir: str, download_key: str,
                           log: Callable[[str], Any] = print, include: Optional[Iterable[str]] = None) -> str:
    """Download a HuggingFace repo's files with resume, verification and cancellation.

    ``include`` restricts the download to matching filenames (fnmatch patterns, or
    exact names). Needed for GGUF repos, which publish a dozen quantisations of the
    same model in one repo — downloading them all would pull 40+ GB to obtain the one
    file the user picked.

    Every file is checked against the size the Hub reports for it, both before
    (should we fetch this?) and after (did we get all of it?). The old rule was
    ``os.path.getsize(dest) > 0``, which meant a truncated file counted as
    "already exists" — so re-downloading could never repair one, and the only cure
    was deleting the folder by hand.

    Returns "ok" or "cancelled"; raises on failure after retries."""
    from huggingface_hub import list_repo_files, hf_hub_url

    os.makedirs(local_dir, exist_ok=True)
    local_root = os.path.abspath(local_dir)
    # Retried: the file list is one HTTPS request, and losing it aborts a
    # download that has not yet fetched a byte (the transfers below already retry).
    files = call_with_retry(lambda: list_repo_files(repo_id=repo_id),
                            description=f"File list for {repo_id}", log=log)
    if include:
        selected = select_repo_files(files, include)
        if not selected:
            raise ValueError(f"No file in {repo_id} matches {include}")
        log(f"[DOWNLOAD] {len(selected)} of {len(files)} files match {include}")
        files = selected
    log(f"[DOWNLOAD] Found {len(files)} files to download for {repo_id}")

    all_expectations = hf_file_expectations(repo_id, log=log)
    expectations = {name: all_expectations.get(name, _model_files.FileExpectation(None, None))
                    for name in files}

    for idx, filename in enumerate(files):
        if download_key in cancelled_downloads:
            return "cancelled"

        dest_path = os.path.abspath(os.path.join(local_root, filename))
        if not dest_path.startswith(local_root + os.sep):
            raise ValueError(f"Unsafe filename in repo {repo_id}: {filename}")
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        want = expectations[filename]
        # "Already exists" now means "exists and is the right size", so a repeat
        # download repairs a truncated file instead of skipping past it.
        if _model_files.verify_file(dest_path, want.size):
            log(f"[DOWNLOAD] Already exists: {filename}")
            continue
        if os.path.exists(dest_path):
            log(f"[DOWNLOAD] Incomplete on disk, re-fetching: {filename}")

        log(f"[DOWNLOAD] Downloading file {idx + 1}/{len(files)}: {filename}")

        # File-count progress only when no byte total is known (a directory
        # size monitor provides byte-accurate progress otherwise)
        with active_downloads_lock:
            entry = active_downloads.get(download_key)
            if entry and entry.get("status") == "downloading" and not entry.get("total"):
                entry["percentage"] = int((idx / len(files)) * 100)
                entry["last_update"] = time.time()
        save_download_progress()

        url = hf_hub_url(repo_id=repo_id, filename=filename)
        outcome = download_url_to_file(
            url, dest_path,
            cancel_check=lambda: download_key in cancelled_downloads,
            log=log,
            expected_size=want.size,
            expected_sha256=want.sha256,
        )
        if outcome == "cancelled":
            return "cancelled"
        log(f"[OK] Downloaded: {filename}")

    # Written last, so the sidecar's presence is itself the claim "this finished".
    #
    # Only when we actually learned the sizes. If the metadata call failed, every
    # expectation is (None, None) and verify_file degrades to "non-empty passes" —
    # so a manifest written from it would assert this directory was verified while
    # being incapable of ever detecting a truncated file in it, permanently. That
    # is the pre-staging bug restored under a new name, and it is reachable exactly
    # on the flaky connections the verification exists for. Better to leave no
    # manifest: the directory then falls back to presence checks, which is where we
    # were, rather than claiming a guarantee it cannot give.
    if any(want.size is not None for want in expectations.values()):
        _model_files.write_manifest(local_dir, repo_id, expectations)
    else:
        log(f"[DOWNLOAD] No sizes were available for {repo_id}; leaving no manifest "
            f"rather than recording one that could never detect a short file")
    return "ok"


def _annotate_download_state(model: Dict[str, Any], models_dir: str) -> Dict[str, Any]:
    """Set `downloaded` (and `converted`) on a catalog entry from what is on disk.

    A model whose weights were reclaimed after being converted to CTranslate2
    is still usable — the CT2 path needs the HF directory only for its
    tokenizer — so the conversion counts as downloaded. Reporting it missing
    told the operator to re-download several GB they already had.
    """
    presence = model_presence(models_dir, model["model_id"].replace("/", "--"))
    model["downloaded"] = presence.downloaded
    model["converted"] = presence.ct2_variants
    # Only meaningful when the HF weights are gone; the UI labels those so a
    # CT2-only entry is not mistaken for a full download.
    model["converted_only"] = presence.downloaded and not presence.has_weights

    # Whether the bytes on disk still match what was downloaded. The loader
    # already refuses a directory that contradicts its manifest and tells the
    # operator to download it again — but the Model Manager keyed its buttons off
    # presence alone, so a truncated model showed "Remove" and no way to do what
    # the error had just asked for. There was no repair path for translation at
    # all.
    _dir = os.path.join(models_dir, model["model_id"].replace("/", "--"))
    _mismatched = _model_files.manifest_mismatches(_dir) if presence.has_weights else []
    model["state"] = ("incomplete" if _mismatched
                      else "complete" if presence.downloaded else "absent")
    model["missing"] = _mismatched
    model["missing_text"] = _model_files.describe_missing(_mismatched)
    model["on_disk_text"] = (_model_files.describe_bytes(_model_files.bytes_on_disk(_dir))
                             if presence.downloaded or _mismatched else "")
    return model
