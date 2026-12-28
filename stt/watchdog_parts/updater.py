"""Looking for updates and applying them.

Moved out of stt/watchdog.py unchanged. See stt/watchdog_parts/__init__.py for ``wd``.
"""
from typing import Any
import datetime
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

wd: Any = None


class AutoUpdater:
    def __init__(self, state, pm):
        self.state = state
        self.pm = pm
        self._pending_update = None  # (remote_version, assets) when update detected but not yet applied
        self._unsupported_reported = False  # report a permanently-unsupported machine once per process

    def _transcription_active(self):
        """True if a transcription is currently running on the local server.

        Used to defer updates until idle. Fails open: if the server is
        unreachable (down means nothing is transcribing) we return False so
        updates are never blocked forever.

        Reads the *status* string, not the boolean `running`. `running` only goes
        true once the worker has finished loading its model, so a start still in
        progress read as idle here — and an auto-update would then restart STT
        part-way through a model load, on the machine least able to afford it. A
        start that is genuinely wedged is not held open by this: the server's own
        stalled-start check moves it to "error" first."""
        try:
            cfg = wd.load_config()
            port = cfg.get("web_server", {}).get("port", wd.DEFAULT_PORT)
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/transcription/status", timeout=2
            ) as r:
                data = json.loads(r.read())
            state = data.get("state", {})
            if state.get("status") in ("starting", "running", "stopping"):
                return True
            return bool(state.get("running", False))
        except Exception:
            return False

    # -- GitHub API ----------------------------------------------------------

    def _api_get(self, url):
        headers = {
            "User-Agent": f"STT-Watchdog/{wd.read_version()}",
            "Accept": "application/vnd.github.v3+json",
        }
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15, context=wd._SSL_CTX) as resp:
            return json.loads(resp.read().decode())

    def get_latest_release(self, channel):
        """Return (tag_name, zipball_url, assets) or (None, None, {}) if no releases exist.

        Any non-'main' channel (including a legacy 'beta' left in old configs)
        resolves to the latest full release."""
        try:
            release = self._api_get(f"{wd.GITHUB_API_BASE}/releases/latest")
            assets = {a["name"]: a["browser_download_url"]
                      for a in release.get("assets", [])}
            return release.get("tag_name"), release.get("zipball_url"), assets
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None, {}   # no releases yet
            raise

    # -- Check & update ------------------------------------------------------

    def _updates_paused(self):
        """True when this machine can never install an update, so the updater
        must not start one.

        Without this the permanent condition reads as a transient dependency
        failure: apply stops the server, resets the checkout, fails on uv, rolls
        back and restarts — every boot and every check, forever. Checked here
        rather than in Provisioner._preflight() alone because preflight only
        runs once the server is already down and the checkout already moved."""
        reason = wd._unsupported_platform_reason()
        if not reason:
            return False
        self._pending_update = None
        self.state.set(last_update_result=f"Updates paused: {reason}")
        if not getattr(self, "_unsupported_reported", False):
            self._unsupported_reported = True
            # warning, not error: an error log is itself a Sentry event, and one
            # per hourly check is what made this a recurring issue. Report once.
            logging.warning(f"[AU] Updates paused — {reason}")
            wd._sentry_capture(wd.UnsupportedPlatformError(reason))
        return True

    def check_for_update(self):
        """Detect an available update and store it as pending. Does not download or apply.

        Channel 'main' tracks the repo's main branch via git (the default);
        'stable' remains release-pinned via the GitHub Releases API."""
        if self._updates_paused():
            return
        cfg = wd.load_config()
        channel = cfg.get("watchdog", {}).get("update_channel", "main")
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        self.state.set(last_update_check=now)
        logging.info(f"[AU] Checking for updates (channel: {channel})...")

        if channel == "main":
            if wd._have_git_checkout():
                self._check_for_branch_update()
                return
            # Archive-provisioned install (no usable git): branch tracking has
            # no archive equivalent, so follow tagged releases rather than never
            # updating at all — the default channel is 'main', and a headless
            # box has nobody to notice it has gone stale.
            logging.info("[AU] no git checkout; main channel following stable releases")
            channel = "stable"

        self._check_for_release_update(channel)

    def _check_for_release_update(self, channel):
        """Release-pinned check: latest GitHub release vs the local version."""
        try:
            tag, zipball_url, assets = self.get_latest_release(channel)
        except Exception as e:
            result = f"Check failed: {e}"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return

        if tag is None:
            self.state.set(last_update_result="No releases yet")
            return

        current = wd.read_version()
        remote = tag.lstrip("v")

        if wd.parse_version(current) >= wd.parse_version(remote):
            self._pending_update = None
            result = f"Up to date ({current})"
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return

        logging.info(f"[AU] Update available: {current} → {remote}")
        self._pending_update = (remote, zipball_url, assets)
        self.state.set(last_update_result=f"Update available: {remote}")

    _BRANCH_TARGET = "origin/main"  # sentinel remote for branch-tracking updates

    def _check_for_branch_update(self):
        """'main' channel: update available iff local HEAD != origin/main.

        Pure git — no GitHub REST call, so no API quota. Requires the managed
        source to be a git checkout (the normal provisioned state)."""
        if not wd._have_git_checkout():
            # Safety net: check_for_update routes git-less installs to the
            # release path before reaching here.
            result = "Main channel needs a git checkout; switch update_channel to 'stable' or reprovision"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        try:
            # --tags keeps `git describe` (version display) accurate on main.
            self._git("fetch", "--tags", "--force", "origin", "main", check=False)
            local = self._git("rev-parse", "HEAD", check=False).stdout.strip()
            remote = self._git("rev-parse", self._BRANCH_TARGET, check=False).stdout.strip()
        except Exception as e:
            result = f"Check failed: {e}"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if not local or not remote:
            result = "Check failed: could not resolve HEAD/origin/main"
            logging.warning(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if local == remote:
            self._pending_update = None
            result = f"Up to date (main @ {local[:9]})"
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        logging.info(f"[AU] Update available: main {local[:9]} → {remote[:9]}")
        self._pending_update = (self._BRANCH_TARGET, None, {})
        self.state.set(last_update_result=f"Update available: main @ {remote[:9]}")

    def apply_pending_update(self):
        """Apply the pending update (if any) via git; fall back to source archive."""
        if not self._pending_update:
            return
        # Insurance for the callers that apply without checking first (the
        # control-channel 'update' command, the GUI's Update Now).
        if self._updates_paused():
            return
        remote, zipball_url, _assets = self._pending_update
        self._pending_update = None
        self._apply_git_update(remote, zipball_url)

    def check_and_update(self):
        """Check for update and immediately apply if one is found (manual update)."""
        self.check_for_update()
        self.apply_pending_update()

    def _git(self, *args, check=True):
        # _which: bare 'git' won't spawn when git was installed (MinGit,
        # winget) after this process started — see _run for the semantics.
        # As the checkout's owner under a root service (stt/owner_exec); check= is
        # applied here, after any fallback to root, so the retry is not cut short.
        r = wd._owner_exec.run([wd._which("git") or "git", "-C", wd.SOURCE_DIR, *args],
                            owned_by=wd.SOURCE_DIR, reclaim_dirs=(wd.SOURCE_DIR,),
                            capture_output=True, text=True,
                            check=False, creationflags=wd._CREATE_NO_WINDOW)
        if check:
            r.check_returncode()
        return r

    def _resolve_target(self, remote):
        """Fetch, then resolve `remote` to (git ref, commit sha) for the reset."""
        logging.info(f"[AU] Fetching {remote}...")
        self._git("fetch", "--tags", "--force", "origin", check=False)
        if remote == self._BRANCH_TARGET:
            # 'main' channel: track the branch head directly.
            target = self._BRANCH_TARGET
        else:
            # Reset to the release tag (with or without a leading 'v'); else default branch.
            target = None
            for ref in (f"v{remote}", remote):
                if self._git("rev-parse", "--verify", "--quiet", ref, check=False).returncode == 0:
                    target = ref
                    break
            if target is None:
                # Fall back to the fetched default branch head
                self._git("fetch", "--depth", "1", "origin", check=False)
                target = "origin/HEAD"
        sha = self._git("rev-parse", "--verify", "--quiet", target, check=False).stdout.strip()
        return target, sha

    def _record_dep_failure(self, target_sha):
        """Remember that this commit's dependencies could not be installed."""
        if not target_sha:
            return
        try:
            with open(wd._dep_failure_marker(), "w", encoding="utf-8") as f:
                f.write(target_sha)
        except OSError as e:
            logging.warning(f"[AU] Could not record the failed update ({e})")

    def _clear_dep_failure(self):
        try:
            os.remove(wd._dep_failure_marker())
        except OSError:
            pass

    def _dep_failure_blocks(self, remote, target_sha):
        """True when this exact commit already failed its dependency install.

        One attempt per release, not one per launch. A dependency failure is
        usually a property of the machine (a wheel that does not exist for its
        platform), not of the moment, so retrying the same commit on every boot
        and every check buys nothing and costs a stop/reset/rollback/restart each
        time. Any new commit on the channel clears the block and is tried
        normally — the next release is exactly what might fix it.
        """
        if not target_sha:
            return False
        try:
            with open(wd._dep_failure_marker(), encoding="utf-8") as f:
                failed = f.read().strip()
        except OSError:
            return False
        if failed != target_sha:
            return False
        self._pending_update = None
        result = (f"Update to {remote} skipped: its dependencies failed to install "
                  f"here. Waiting for a newer version.")
        if not getattr(self, "_dep_block_reported", False):
            self._dep_block_reported = True
            logging.warning(f"[AU] {result}")
        self.state.set(last_update_result=result)
        return True

    def _apply_git_update(self, remote, zipball_url):
        """Update the managed checkout: git fetch + reset to the release, reinstall
        dependencies (deps may have changed), then restart. Data dir is untouched."""
        if not wd._have_git_checkout():
            if remote == self._BRANCH_TARGET:
                # Branch tracking has no archive equivalent (no zipball URL).
                result = "Main-channel update needs a git checkout; skipped"
                logging.warning(f"[AU] {result}")
                self.state.set(last_update_result=result)
                return
            logging.info("[AU] git unavailable; using source-archive update")
            self._apply_update(remote, zipball_url)
            return

        # Fetch and resolve the target *before* stopping the server: the guard
        # below needs the target's commit, and a refused update must cost the
        # operator no downtime at all.
        try:
            target, target_sha = self._resolve_target(remote)
        except Exception as e:
            result = f"Update failed: {e}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)
            return
        if self._dep_failure_blocks(remote, target_sha):
            return

        self.state.set(status="updating")
        self.pm.stop(timeout=20)
        try:
            prev = self._git("rev-parse", "HEAD", check=False).stdout.strip() or None
            logging.info(f"[AU] Resetting to {target}")
            self._git("reset", "--hard", target)
            self._git("clean", "-fd", check=False)

            try:
                logging.info("[AU] Reinstalling dependencies...")
                wd._fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
            except Exception as e:
                # Remember the commit that failed so the next launch does not
                # repeat the whole stop/reset/fail/roll-back/restart cycle for it.
                self._record_dep_failure(target_sha)
                # New source with old/broken deps won't run — put the old source
                # back so the restarted app matches the venv it has.
                if prev:
                    # warning, not error: the summary logged below is the one
                    # Sentry issue this failure should raise, and these two lines
                    # group separately.
                    logging.warning(f"[AU] Dependency install failed; rolling back to {prev[:12]}")
                    self._git("reset", "--hard", prev, check=False)
                    self._git("clean", "-fd", check=False)
                    if wd._is_resolution_failure(str(e)):
                        # uv never reached the venv, so there is nothing to repair
                        # — and repairing it would fail again the same way.
                        logging.info("[AU] Dependencies untouched (resolution failed); "
                                     "skipping the repair reinstall")
                    else:
                        try:
                            wd._fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
                        except Exception as e2:
                            wd._log_grouped(logging.WARNING,
                                         f"[AU] Dep reinstall after rollback also failed: {e2}",
                                         wd._dep_failure_fingerprint("repair", str(e2)))
                    result = f"Update to {remote} failed (deps); rolled back: {e}"
                else:
                    result = f"Update to {remote} failed (deps): {e}"
                wd._log_grouped(logging.ERROR, f"[AU] {result}",
                             wd._dep_failure_fingerprint("update", str(e)))
                self.state.set(last_update_result=result)
                return

            self._clear_dep_failure()
            if remote != self._BRANCH_TARGET:
                wd.write_version(remote)
            # Branch mode: leave the VERSION file at the last release so
            # parse_version comparisons stay sane if the install switches back
            # to 'stable'; read_display_version reports the true main state.
            result = (f"Updated to {wd.read_display_version()} "
                      f"({datetime.datetime.now().strftime('%Y-%m-%d %H:%M')})")
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)
        except Exception as e:
            # CalledProcessError's own str() drops stderr, which is the only
            # place git says *why* (locked index, missing ref, disk/AV
            # interference) — without it every failure here is unactionable.
            stderr = getattr(e, "stderr", None)
            detail = f"{e}: {stderr.strip()}" if stderr else str(e)
            result = f"Update failed: {detail}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)
        finally:
            self.pm.start()

    def _apply_update(self, remote, zipball_url):
        # git-less fallback: refresh the SOURCE checkout from a release/source archive.
        # Download BEFORE stopping the app so it keeps running during the transfer
        tmpdir = tempfile.mkdtemp(prefix="stt-update-", dir=wd.DATA_DIR)
        zip_path = os.path.join(tmpdir, "update.zip")
        extract_dir = os.path.join(tmpdir, "extracted")

        try:
            logging.info(f"[AU] Downloading {remote}...")
            headers = {"User-Agent": f"STT-Watchdog/{wd.read_version()}"}
            req = urllib.request.Request(zipball_url, headers=headers)
            with urllib.request.urlopen(req, timeout=120, context=wd._SSL_CTX) as resp:
                with open(zip_path, "wb") as f:
                    shutil.copyfileobj(resp, f)

            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                # Guard against zip-slip: no absolute paths or traversal outside extract_dir
                extract_root = os.path.abspath(extract_dir)
                for member in zf.infolist():
                    target = os.path.abspath(os.path.join(extract_root, member.filename))
                    if not target.startswith(extract_root + os.sep):
                        raise ValueError(f"Unsafe path in update zip: {member.filename}")
                zf.extractall(extract_dir)

            # GitHub source zips contain one top-level dir, e.g. "ChurchPresenter-STT-<sha>/"
            dirs = [e for e in os.listdir(extract_dir)
                    if os.path.isdir(os.path.join(extract_dir, e))]
            src_root = os.path.join(extract_dir, dirs[0]) if dirs else extract_dir

        except Exception as e:
            logging.error(f"[AU] Download/extract failed: {e}")
            shutil.rmtree(tmpdir, ignore_errors=True)
            self.state.set(last_update_result=f"Download failed: {e}")
            return

        # Stop the app (pm.stop() sets _no_restart so crash thread stays quiet),
        # swap SOURCE items with the staged tree (preserving .venv), reinstall
        # deps, restart. Old items are parked in a backup dir so any failure
        # restores the previous version instead of leaving a mixed tree.
        self.state.set(status="updating")
        self.pm.stop(timeout=20)
        backup_dir = os.path.join(tmpdir, "backup")
        os.makedirs(backup_dir, exist_ok=True)
        moved: "list[tuple[str, bool]]" = []  # (item, had_backup) in swap order

        def _restore():
            for item, had_backup in reversed(moved):
                dst = os.path.join(wd.SOURCE_DIR, item)
                bak = os.path.join(backup_dir, item)
                try:
                    if os.path.lexists(dst):
                        if os.path.isdir(dst) and not os.path.islink(dst):
                            shutil.rmtree(dst, ignore_errors=True)
                        else:
                            os.remove(dst)
                    if had_backup:
                        shutil.move(bak, dst)
                except OSError as re:
                    logging.error(f"[AU] Rollback of {item} failed: {re}")

        try:
            try:
                for item in wd._iter_update_items(src_root):
                    src = os.path.join(src_root, item)
                    dst = os.path.join(wd.SOURCE_DIR, item)
                    bak = os.path.join(backup_dir, item)
                    had_backup = os.path.lexists(dst)
                    if had_backup:
                        os.makedirs(os.path.dirname(bak), exist_ok=True)
                        shutil.move(dst, bak)
                    moved.append((item, had_backup))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)

                logging.info("[AU] Reinstalling dependencies...")
                wd._fresh_provisioner(lambda m: logging.info(f"[AU] {m}")).install_deps_only()
            except Exception:
                _restore()
                raise

            wd.write_version(remote)
            result = (
                f"Updated to {wd.read_version()} "
                f"({datetime.datetime.now().strftime('%Y-%m-%d %H:%M')})"
            )
            logging.info(f"[AU] {result}")
            self.state.set(last_update_result=result)

        except Exception as e:
            result = f"Update to {remote} failed; previous version restored: {e}"
            logging.error(f"[AU] {result}")
            self.state.set(last_update_result=result)

        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
            self.pm.start()   # clears _no_restart, starts fresh process

    # -- Scheduler -----------------------------------------------------------

    def run_scheduler(self):
        t = threading.Thread(
            target=self._scheduler_loop, daemon=True, name="UpdateScheduler"
        )
        t.start()

    def _scheduler_loop(self):
        # Grace first so pm.start() (which runs right after run_scheduler) has
        # launched the server before we might restart it.
        for _ in range(wd.STARTUP_UPDATE_DELAY_S // 5):
            if self.state.get("stop_requested"):
                return
            time.sleep(5)

        # An update applies after the server has been idle for CATCHUP_IDLE_SETTLE_S,
        # whatever the hour; the channel is re-checked every UPDATE_CHECK_INTERVAL_S.
        idle = wd._DeferredCatchup()
        next_check = 0.0
        while not self.state.get("stop_requested"):
            now = time.monotonic()
            if now >= next_check:
                self.check_for_update()
                next_check = now + wd.UPDATE_CHECK_INTERVAL_S
            if self._pending_update:
                if not idle.armed:
                    idle.arm()
                    logging.info("[AU] Update pending — applying once idle for %d min",
                                 wd.CATCHUP_IDLE_SETTLE_S // 60)
                if idle.due(self._transcription_active(), time.monotonic()):
                    logging.info("[AU] idle auto-apply triggered")
                    self.apply_pending_update()
                    idle.disarm()
            else:
                idle.disarm()  # applied, or nothing newer on the channel
            time.sleep(wd.CATCHUP_POLL_S)
