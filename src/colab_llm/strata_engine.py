"""Strata (niko1221/strata) as a headless inference engine: install, launch, and lifecycle."""

from __future__ import annotations

import re
import subprocess
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

STRATA_REPO_URL = "https://github.com/Niko1221/Strata"
STRATA_API_KEY_ENV = "STRATA_API_KEY"
DEFAULT_STRATA_BIN = Path.home() / ".local/bin/strata"
STRATA_DATA_HOME = Path.home() / ".local/share/strata"
_STRATA_TAG_RE = re.compile(r"^v?\d+\.\d+\.\d+(\.\d+)?$")


def strata_install_url(version: str) -> str:
    """Return the upstream install.sh URL for 'latest' or a release tag like 'v0.2.29'."""
    if version == "latest":
        return f"{STRATA_REPO_URL}/releases/latest/download/install.sh"
    if not _STRATA_TAG_RE.fullmatch(version):
        raise ValueError(
            f"Invalid STRATA_VERSION {version!r}: expected 'latest' or a tag like 'v0.2.29'"
        )
    return f"{STRATA_REPO_URL}/releases/download/{version}/install.sh"


def strata_version(
    binary: Path,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str | None:
    """Return `strata --version` output, or None when the binary is missing or broken."""
    try:
        proc = runner([str(binary), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or "").strip() or None


def _default_install(version: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "install.sh"
        urllib.request.urlretrieve(strata_install_url(version), script)
        subprocess.run(["sh", str(script)], stdin=subprocess.DEVNULL, check=True, timeout=900)


def _version_matches(reported: str, version: str) -> bool:
    return version == "latest" or version.lstrip("v") in reported


def resolve_strata_binary(
    version: str,
    drive_bin_dir: Path,
    bin_path: Path = DEFAULT_STRATA_BIN,
    data_home: Path = STRATA_DATA_HOME,
    home: Path | None = None,
    install_fn: Callable[[str], None] | None = None,
    version_fn: Callable[[Path], str | None] = strata_version,
) -> tuple[Path, str]:
    """Return (strata binary, reported version), reusing it, restoring from Drive, or installing."""
    strata_install_url(version)  # validate before touching anything
    home = home or Path.home()
    cache = drive_bin_dir / "strata" / f"{version}.tar.gz"

    reported = version_fn(bin_path)
    if reported is not None and _version_matches(reported, version):
        return bin_path, reported

    # shortcut: "latest" is never cached because its key is unknown before install;
    # pin STRATA_VERSION to reuse the Drive cache.
    if version != "latest" and cache.is_file():
        try:
            with tarfile.open(cache, "r:gz") as tf:
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(home, filter="data")
                else:
                    tf.extractall(home)
        except (OSError, tarfile.TarError):
            pass
        reported = version_fn(bin_path)
        if reported is not None:
            return bin_path, reported

    try:
        (install_fn or _default_install)(version)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Strata install failed for version {version!r}: {exc}") from exc
    reported = version_fn(bin_path)
    if reported is None:
        raise RuntimeError(
            f"Strata install failed for version {version!r}: {bin_path} does not run"
        )

    if version != "latest":
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(cache, "w:gz") as tf:
                for path in (bin_path, data_home):
                    if path.exists():
                        tf.add(path, arcname=path.relative_to(home).as_posix())
        except (OSError, ValueError, tarfile.TarError):
            pass  # best effort: a missing cache only costs a reinstall next session
    return bin_path, reported
