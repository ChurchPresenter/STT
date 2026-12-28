"""The pinned uv release: one version everywhere, and refusal of anything that is not it."""
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stt import uv_release

ROOT = Path(__file__).resolve().parent.parent
SH = (ROOT / "install.sh").read_text(encoding="utf-8")
PS1 = (ROOT / "install.ps1").read_text(encoding="utf-8-sig")


def test_the_installers_pin_the_same_release():
    assert f'UV_VERSION="{uv_release.VERSION}"' in SH
    assert f'UV_INSTALLER_SHA256="{uv_release.SHA256[uv_release.INSTALLER]}"' in SH
    assert f'$uvVersion = "{uv_release.VERSION}"' in PS1
    for arch in ("x86_64", "aarch64"):
        digest = uv_release.SHA256[f"uv-{arch}-pc-windows-msvc.zip"]
        assert re.search(rf'"{arch}"\s*= "{digest}"', PS1), arch


def test_nothing_pipes_a_download_into_a_shell():
    for text in (SH, PS1, (ROOT / "stt" / "watchdog.py").read_text(encoding="utf-8")):
        code = "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))
        assert not re.search(r"astral\.sh[^\n]*\|\s*(sh|bash|iex|Invoke-Expression)", code)


def test_only_the_exact_file_is_accepted(tmp_path, monkeypatch):
    f = tmp_path / "x"
    f.write_bytes(b"right")
    monkeypatch.setitem(uv_release.SHA256, uv_release.INSTALLER, hashlib.sha256(b"right").hexdigest())
    uv_release.verify(str(f), uv_release.INSTALLER)
    f.write_bytes(b"right.")
    with pytest.raises(ValueError, match="was not used"):
        uv_release.verify(str(f), uv_release.INSTALLER)


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("shasum"), reason="needs a POSIX shasum")
def test_a_machine_without_sha256sum_still_gets_its_downloads_checked(tmp_path):
    tools, folder = tmp_path / "tools", tmp_path / "folder"
    tools.mkdir()
    folder.mkdir()
    (tools / "shasum").symlink_to(shutil.which("shasum"))
    env = uv_release.checksum_env(str(folder), str(tools))
    assert env is not None
    target = tmp_path / "f"
    target.write_bytes(b"x")
    out = subprocess.run([str(folder / "sha256sum"), "-b", str(target)], capture_output=True, text=True,
                         env={"PATH": env["PATH"] + os.pathsep + os.environ["PATH"]}, check=True).stdout
    assert out.split()[0] == hashlib.sha256(b"x").hexdigest()
    assert uv_release.checksum_env(str(folder), env["PATH"]) is None, "nothing to add once it is there"


@pytest.mark.skipif(sys.platform != "win32", reason="runs the PowerShell installer's own code")
@pytest.mark.parametrize("altered", [False, True])
def test_the_windows_installer_checks_the_zip(tmp_path, altered):
    """Install-Uv as shipped, on a local zip in place of the download."""
    import zipfile
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as zf:
        zf.writestr("uv.exe", "uv")
    digest = "0" * 64 if altered else hashlib.sha256(source.read_bytes()).hexdigest()
    body = PS1[PS1.index("function Install-Uv {"):PS1.index("# --- Create virtual environment")]
    for real in uv_release.SHA256.values():
        body = body.replace(real, digest)
    script = tmp_path / "t.ps1"
    script.write_text(
        '$ErrorActionPreference = "Stop"\n'
        "function Print-Status($m) {}\nfunction Print-Success($m) {}\nfunction Print-Error($m) {}\n"
        "function Refresh-Path {}\nfunction Test-Command($n) { return $false }\n"
        f"function Invoke-WebRequest {{ param([switch]$UseBasicParsing, $Uri, $OutFile) Copy-Item '{source}' $OutFile }}\n"
        + body + "\nInstall-Uv\n", encoding="utf-8")
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                          capture_output=True, text=True, timeout=120,
                          env={**os.environ, "USERPROFILE": str(tmp_path)})
    assert (tmp_path / ".local" / "bin" / "uv.exe").exists() is not altered, done.stderr
    assert (done.returncode == 0) is not altered, done.stderr
