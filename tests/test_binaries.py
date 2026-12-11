import io
import json
import subprocess
import tarfile
from pathlib import Path

from colab_llm.binaries import (
    DEFAULT_LLAMA_RELEASE_TAG,
    _default_download_precompiled,
    ensure_cloudflared_binary,
    resolve_latest_llama_release_tag,
    resolve_llama_server_binary,
    validate_llama_server_binary,
)
from colab_llm.hardware import GpuInfo


def test_reuses_valid_cached_binary_for_matching_cuda_arch(tmp_path):
    gpu = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    cached = tmp_path / "drive_bin" / "llama-cpp" / "b5000" / "sm_89" / "llama-server"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"ELF_FAKE")
    local_dir = tmp_path / "local_bin"

    out = resolve_llama_server_binary(
        gpu=gpu,
        release_tag="b5000",
        drive_bin_dir=tmp_path / "drive_bin",
        local_bin_dir=local_dir,
        validator=lambda p: p.exists(),
    )
    assert out == local_dir / "llama-server"
    assert out.exists()


def test_falls_back_to_cmake_when_precompiled_fails_validation(tmp_path):
    gpu = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    drive_bin = tmp_path / "drive_bin"
    local_dir = tmp_path / "local_bin"
    events: list[str] = []

    def fake_download(release_tag: str, dest_dir: Path) -> Path:
        events.append("download")
        dest_dir.mkdir(parents=True, exist_ok=True)
        bad_bin = dest_dir / "llama-server"
        bad_bin.write_bytes(b"BAD_CUDA_ABI")
        return bad_bin

    def fake_build(cuda_arch: str, release_tag: str, dest_dir: Path) -> Path:
        events.append(f"build:{cuda_arch}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        good_bin = dest_dir / "llama-server"
        good_bin.write_bytes(b"GOOD_BUILT_BIN")
        return good_bin

    def fake_validator(binary: Path) -> bool:
        return binary.read_bytes() == b"GOOD_BUILT_BIN"

    out = resolve_llama_server_binary(
        gpu=gpu,
        release_tag="b5000",
        drive_bin_dir=drive_bin,
        local_bin_dir=local_dir,
        download_fn=fake_download,
        build_fn=fake_build,
        validator=fake_validator,
    )
    assert events == ["download", "build:sm_75"]
    assert out == local_dir / "llama-server"
    cached_drive = drive_bin / "llama-cpp" / "b5000" / "sm_75" / "llama-server"
    assert cached_drive.exists()
    assert cached_drive.read_bytes() == b"GOOD_BUILT_BIN"


def test_validate_llama_server_binary_verifies_version_and_cuda_backend(tmp_path, monkeypatch):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_bytes(b"bin")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "--version":
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="version: b13023", stderr=""
            )
        if cmd[1] == "--list-devices":
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="Available devices:\n  CUDA0: Tesla T4\n", stderr=""
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr("subprocess.run", fake_run)
    assert validate_llama_server_binary(fake_bin) is True
    assert calls == [[str(fake_bin), "--version"], [str(fake_bin), "--list-devices"]]


def test_validate_llama_server_binary_rejects_cpu_only_build(tmp_path, monkeypatch):
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_bytes(b"bin")

    def fake_run(cmd, **kwargs):
        if cmd[1] == "--version":
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout="version: b13023", stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, returncode=0, stdout="Available devices:\n  CPU\n", stderr=""
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    assert validate_llama_server_binary(fake_bin) is False


def test_resolve_latest_llama_release_tag_parses_api_and_falls_back(monkeypatch):
    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=10.0: _FakeResp(json.dumps({"tag_name": "b13099"}).encode("utf-8")),
    )
    assert resolve_latest_llama_release_tag() == "b13099"

    def _raise(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", _raise)
    assert resolve_latest_llama_release_tag() == DEFAULT_LLAMA_RELEASE_TAG


def test_resolve_llama_server_binary_resolves_latest_tag(tmp_path):
    gpu = GpuInfo("Tesla T4", 15360, "7.5", "sm_75", "t4_16gb")
    seen_tags: list[str] = []

    def fake_download(release_tag: str, dest_dir: Path) -> Path:
        seen_tags.append(release_tag)
        dest_dir.mkdir(parents=True, exist_ok=True)
        bin_path = dest_dir / "llama-server"
        bin_path.write_bytes(b"CUDA_BIN")
        return bin_path

    out = resolve_llama_server_binary(
        gpu=gpu,
        release_tag="latest",
        drive_bin_dir=tmp_path / "drive_bin",
        local_bin_dir=tmp_path / "local_bin",
        download_fn=fake_download,
        validator=lambda p: p.exists(),
        latest_tag_fn=lambda: "b13023",
    )
    assert seen_tags == ["b13023"]
    assert out.exists()
    assert (tmp_path / "drive_bin" / "llama-cpp" / "b13023" / "sm_75" / "llama-server").exists()


def _make_tar_gz(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_default_download_precompiled_extracts_cuda_tar_gz_and_cudart(tmp_path, monkeypatch):
    downloaded_urls: list[str] = []

    def fake_urlretrieve(url: str, filename):
        downloaded_urls.append(url)
        dst = Path(filename)
        if "cudart-llama-" in url:
            _make_tar_gz(dst, {"cudart/libcudart.so.12": b"CUDART"})
        else:
            _make_tar_gz(
                dst,
                {
                    "build/bin/llama-server": b"ELF_CUDA",
                    "build/bin/libggml-cuda.so": b"GGML_CUDA",
                },
            )
        return str(dst), None

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)
    dest = tmp_path / "dest"
    out = _default_download_precompiled("b13023", dest)

    assert out == dest / "llama-server"
    assert (dest / "llama-server").read_bytes() == b"ELF_CUDA"
    assert (dest / "libggml-cuda.so").read_bytes() == b"GGML_CUDA"
    assert (dest / "libcudart.so.12").read_bytes() == b"CUDART"
    assert any(u.endswith("llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz") for u in downloaded_urls)
    assert any(
        u.endswith("cudart-llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz") for u in downloaded_urls
    )


def test_ensure_cloudflared_reuses_drive_cache(tmp_path):
    drive_bin = tmp_path / "drive_bin"
    cached = drive_bin / "cloudflared" / "cloudflared-linux-amd64"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"CF_BIN")

    local_dir = tmp_path / "local_bin"
    out = ensure_cloudflared_binary(drive_bin, local_dir)
    assert out == local_dir / "cloudflared"
    assert out.read_bytes() == b"CF_BIN"


def test_resolve_llama_server_binary_cached_or_latest_reuses_newest_cached_tag_offline(tmp_path):
    gpu = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    drive_bin = tmp_path / "drive_bin"
    old_bin = drive_bin / "llama-cpp" / "b12000" / "sm_89" / "llama-server"
    new_bin = drive_bin / "llama-cpp" / "b13050" / "sm_89" / "llama-server"
    old_bin.parent.mkdir(parents=True)
    new_bin.parent.mkdir(parents=True)
    old_bin.write_bytes(b"OLD_BIN")
    new_bin.write_bytes(b"NEW_BIN")

    def _fail_latest_tag() -> str:
        raise AssertionError(
            "GitHub Releases API should not be called when a valid cached tag exists"
        )

    local_dir = tmp_path / "local_bin"
    out = resolve_llama_server_binary(
        gpu=gpu,
        release_tag="cached_or_latest",
        drive_bin_dir=drive_bin,
        local_bin_dir=local_dir,
        validator=lambda p: p.exists(),
        latest_tag_fn=_fail_latest_tag,
    )
    assert out == local_dir / "llama-server"
    assert out.read_bytes() == b"NEW_BIN"


def test_resolve_llama_server_binary_cached_or_latest_falls_back_to_latest_when_empty(tmp_path):
    gpu = GpuInfo("NVIDIA L4", 23034, "8.9", "sm_89", "l4_24gb")
    drive_bin = tmp_path / "drive_bin"
    local_dir = tmp_path / "local_bin"
    seen_tags: list[str] = []

    def fake_download(release_tag: str, dest_dir: Path) -> Path:
        seen_tags.append(release_tag)
        dest_dir.mkdir(parents=True, exist_ok=True)
        bin_path = dest_dir / "llama-server"
        bin_path.write_bytes(b"LATEST_BIN")
        return bin_path

    out = resolve_llama_server_binary(
        gpu=gpu,
        release_tag="cached_or_latest",
        drive_bin_dir=drive_bin,
        local_bin_dir=local_dir,
        download_fn=fake_download,
        validator=lambda p: p.exists(),
        latest_tag_fn=lambda: "b13099",
    )
    assert seen_tags == ["b13099"]
    assert out.read_bytes() == b"LATEST_BIN"
    assert (drive_bin / "llama-cpp" / "b13099" / "sm_89" / "llama-server").exists()


def test_ensure_cloudflared_replaces_a_running_binary(tmp_path, monkeypatch):
    # Colab re-run of Cell 3: the old tunnel still runs /content/bin/cloudflared, and
    # writing over a running executable fails with ETXTBSY (errno 26)
    import shutil as _shutil

    drive_bin = tmp_path / "drive_bin"
    cached = drive_bin / "cloudflared" / "cloudflared-linux-amd64"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"CF_NEW")
    local_dir = tmp_path / "local_bin"
    local_dir.mkdir()
    running = local_dir / "cloudflared"
    running.write_bytes(b"CF_OLD")
    real_copy2 = _shutil.copy2

    def copy2(src, dst, *args, **kwargs):
        if Path(dst) == running:
            raise OSError(26, "Text file busy")
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(_shutil, "copy2", copy2)
    out = ensure_cloudflared_binary(drive_bin, local_dir)
    assert out.read_bytes() == b"CF_NEW"
