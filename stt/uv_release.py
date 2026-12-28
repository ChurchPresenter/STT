"""The one uv release this project installs, and how a download of it is checked.

uv installs everything else, so an altered copy could change any of it. Installing whatever
the vendor's site serves that day leaves nothing to compare it with; naming a release and
its sha256 does. A download that does not match is refused, with no unchecked way round.

The shell installer carries the sha256 of every archive it fetches, so checking the script
covers the program. The PowerShell installer carries none, so Windows takes the zip itself.

To move to a newer uv, change ``VERSION`` and ``SHA256`` here and the copies in install.sh
and install.ps1, which run before any of this exists. A test holds the three together. The
values are the digests GitHub publishes for each file of the release.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from typing import Dict, Optional

VERSION = "0.14.0"
INSTALLER = "uv-installer.sh"
SHA256 = {
    INSTALLER: "1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3",
    "uv-x86_64-pc-windows-msvc.zip": "4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f",
    "uv-aarch64-pc-windows-msvc.zip": "8499027486706f43a068b484e8ff22cc2eafe84d9207da46de848832544ff404",
}


def installer_url() -> str:
    """The shell installer, from the vendor's own site."""
    return f"https://astral.sh/uv/{VERSION}/install.sh"


def windows_zip(machine: str) -> str:
    """The zip for a Windows machine, as ``platform.machine()`` names it."""
    arch = "aarch64" if machine.lower() in ("arm64", "aarch64") else "x86_64"
    return f"uv-{arch}-pc-windows-msvc.zip"


def zip_url(name: str) -> str:
    return f"https://github.com/astral-sh/uv/releases/download/{VERSION}/{name}"


def verify(path: str, name: str) -> None:
    """Raise ValueError unless the file at ``path`` is exactly the release's ``name``."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256[name]:
        raise ValueError(f"The uv download ({name}) is not the file uv {VERSION} was released with, "
                         "so it was not used. Check the network connection and try again.")


def checksum_env(folder: str, path: str) -> Optional[Dict[str, str]]:
    """The PATH the shell installer needs so that it checks what it downloads.

    It checks with ``sha256sum`` and skips the check, saying so and carrying on, where that
    is missing: Apple Silicon on macOS 12 to 14, which has ``shasum`` instead. This puts a
    ``sha256sum`` that calls ``shasum`` in ``folder``. None when nothing is needed.
    """
    if shutil.which("sha256sum", path=path) or not shutil.which("shasum", path=path):
        return None
    shim = os.path.join(folder, "sha256sum")
    with open(shim, "w", encoding="utf-8") as f:
        f.write('#!/bin/sh\nexec shasum -a 256 "$@"\n')
    os.chmod(shim, 0o755)
    return {"PATH": folder + os.pathsep + path}
