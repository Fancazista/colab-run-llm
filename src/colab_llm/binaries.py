"""Binary resolution, CUDA validation, and Drive caching for llama-server and cloudflared."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from colab_llm.hardware import GpuInfo

CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
LLAMA_RELEASES_API_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
DEFAULT_LLAMA_RELEASE_TAG = "b13023"
_LLAMA_TAG_RE = re.compile(r"^b\d+$")


def _make_executable(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def resolve_latest_llama_release_tag(
    api_url: str = LLAMA_RELEASES_API_URL,
    timeout_s: float = 10.0,
    fallback_tag: str = DEFAULT_LLAMA_RELEASE_TAG,
) -> str:
    """Resolve the latest ggml-org/llama.cpp b* release tag through the GitHub Releases API."""
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "colab-run-llm",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        tag = str(payload.get("tag_name", "")).strip()
        if _LLAMA_TAG_RE.match(tag):
            return tag
    except (OSError, ValueError):
        pass
    return fallback_tag


def _copy_binary_bundle(src_dir: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    preserve_symlinks = os.name == "posix"
    for item in src_dir.iterdir():
        is_bundle_file = (item.is_symlink() or item.is_file()) and (
            item.name == "llama-server" or ".so" in item.name
        )
        if not is_bundle_file:
            continue
        dst = dst_dir / item.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(item, dst, follow_symlinks=not preserve_symlinks)
        if item.name == "llama-server" and not dst.is_symlink():
            _make_executable(dst)
    return dst_dir / "llama-server"


def validate_llama_server_binary(binary_path: Path, timeout_s: int = 15) -> bool:
    """Return True when llama-server exists, runs --version, and reports a CUDA backend."""
    if not binary_path.is_file():
        return False
    _make_executable(binary_path)
    env = os.environ.copy()
    lib_dir = str(binary_path.parent)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing_ld}" if existing_ld else lib_dir
    try:
        version_proc = subprocess.run(
            [str(binary_path), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        if version_proc.returncode != 0:
            return False

        devices_proc = subprocess.run(
            [str(binary_path), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        combined_output = "\n".join(
            [
                version_proc.stdout or "",
                version_proc.stderr or "",
                devices_proc.stdout or "" if devices_proc.returncode == 0 else "",
                devices_proc.stderr or "" if devices_proc.returncode == 0 else "",
            ]
        )
        return "cuda" in combined_output.lower()
    except (OSError, subprocess.SubprocessError):
        return False


def _extract_archive(archive: Path, extract_dir: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(extract_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(extract_dir, filter="data")
            else:
                tf.extractall(extract_dir)


def _default_download_precompiled(release_tag: str, dest_dir: Path) -> Path | None:
    """Download official precompiled Ubuntu CUDA 12.8 llama.cpp release archives, or return None on failure."""
    base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{release_tag}"
    main_asset = f"llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    cudart_asset = f"cudart-llama-{release_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    dest_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        main_archive = tmp_path / main_asset
        try:
            urllib.request.urlretrieve(f"{base_url}/{main_asset}", main_archive)
        except OSError:
            return None

        extract_dir = tmp_path / "extracted"
        _extract_archive(main_archive, extract_dir)

        llama_bin: Path | None = None
        for found in extract_dir.rglob("llama-server"):
            llama_bin = _copy_binary_bundle(found.parent, dest_dir)
            break
        if llama_bin is None:
            return None

        cudart_archive = tmp_path / cudart_asset
        try:
            urllib.request.urlretrieve(f"{base_url}/{cudart_asset}", cudart_archive)
        except OSError:
            return llama_bin

        cudart_extract_dir = tmp_path / "cudart_extracted"
        try:
            _extract_archive(cudart_archive, cudart_extract_dir)
            seen_dirs: set[Path] = set()
            for so_file in cudart_extract_dir.rglob("*.so*"):
                if so_file.parent not in seen_dirs:
                    seen_dirs.add(so_file.parent)
                    _copy_binary_bundle(so_file.parent, dest_dir)
        except (OSError, tarfile.TarError, zipfile.BadZipFile):
            pass

        return llama_bin


def _default_build_cmake(cuda_arch: str, release_tag: str, dest_dir: Path) -> Path:
    """Build llama-server from official ggml-org/llama.cpp sources for a specific sm_XX CUDA architecture."""
    arch_num = cuda_arch.removeprefix("sm_")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = Path(tmp) / "llama.cpp"
        build_dir = repo_dir / "build"
        clone_cmd = [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            release_tag,
            "https://github.com/ggml-org/llama.cpp.git",
            str(repo_dir),
        ]
        subprocess.run(clone_cmd, check=True)
        subprocess.run(
            [
                "cmake",
                "-S",
                str(repo_dir),
                "-B",
                str(build_dir),
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={arch_num}",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-server",
                "-j",
            ],
            check=True,
        )
        bin_dir = build_dir / "bin"
        return _copy_binary_bundle(bin_dir, dest_dir)


def _iter_cached_llama_tags(drive_bin_dir: Path) -> list[str]:
    root = drive_bin_dir / "llama-cpp"
    if not root.is_dir():
        return []
    tags = [d.name for d in root.iterdir() if d.is_dir() and _LLAMA_TAG_RE.match(d.name)]
    return sorted(tags, key=lambda t: int(t[1:]), reverse=True)


def resolve_llama_server_binary(
    gpu: GpuInfo,
    release_tag: str,
    drive_bin_dir: Path,
    local_bin_dir: Path,
    download_fn: Callable[[str, Path], Path | None] | None = None,
    build_fn: Callable[[str, str, Path], Path] | None = None,
    validator: Callable[[Path], bool] = validate_llama_server_binary,
    latest_tag_fn: Callable[[], str] = resolve_latest_llama_release_tag,
) -> Path:
    """Resolve a validated llama-server binary from the Drive cache, a precompiled release, or a CMake build."""
    if release_tag == "cached_or_latest":
        for cached_tag in _iter_cached_llama_tags(drive_bin_dir):
            cached_dir = drive_bin_dir / "llama-cpp" / cached_tag / gpu.cuda_arch
            if (cached_dir / "llama-server").is_file():
                local_bin = _copy_binary_bundle(cached_dir, local_bin_dir)
                if validator(local_bin):
                    return local_bin
        resolved_tag = latest_tag_fn()
    else:
        resolved_tag = latest_tag_fn() if release_tag == "latest" else release_tag
    cache_dir = drive_bin_dir / "llama-cpp" / resolved_tag / gpu.cuda_arch
    cached_bin = cache_dir / "llama-server"
    if cached_bin.is_file():
        local_bin = _copy_binary_bundle(cache_dir, local_bin_dir)
        if validator(local_bin):
            return local_bin

    downloader = download_fn or _default_download_precompiled
    builder = build_fn or _default_build_cmake

    candidate = downloader(resolved_tag, local_bin_dir)
    if candidate is not None and validator(candidate):
        _copy_binary_bundle(candidate.parent, cache_dir)
        return candidate

    built = builder(gpu.cuda_arch, resolved_tag, local_bin_dir)
    if not validator(built):
        raise RuntimeError(
            f"Built llama-server binary failed validation for {gpu.cuda_arch}: {built}"
        )
    _copy_binary_bundle(built.parent, cache_dir)
    return built


def ensure_cloudflared_binary(
    drive_bin_dir: Path,
    local_bin_dir: Path,
    url: str = CLOUDFLARED_URL,
) -> Path:
    """Copy the cloudflared binary from the Drive cache when present, or download it to local_bin_dir."""
    cache_path = drive_bin_dir / "cloudflared" / "cloudflared-linux-amd64"
    local_bin_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_bin_dir / "cloudflared"

    # Write to a sibling file and rename it into place. A tunnel from an earlier run may
    # still execute local_path. Overwriting a running binary fails with ETXTBSY, while renaming replaces the directory entry.
    staged = local_path.with_name(local_path.name + ".new")
    if cache_path.is_file():
        shutil.copy2(cache_path, staged)
        _make_executable(staged)
        os.replace(staged, local_path)
        return local_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, staged)
    _make_executable(staged)
    os.replace(staged, local_path)
    shutil.copy2(local_path, cache_path)
    return local_path
