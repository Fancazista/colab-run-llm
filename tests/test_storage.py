import os
from pathlib import Path
import sys
import types

import pytest

from colab_llm.storage import (
    ModelPathResult,
    download_gguf_to_drive,
    ensure_drive_layout,
    prepare_model_for_serving,
    resolve_gguf_files,
)


def test_resolve_gguf_files_matches_single_file_and_ignores_mmproj():
    repo_files = [
        "README.md",
        "mmproj-model-f16.gguf",
        "Inkling-2-Mini-26B-Q4_K_M.gguf",
        "Inkling-2-Mini-26B-Q8_0.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M", fallback_quant="IQ4_XS")
    assert resolved == ("Inkling-2-Mini-26B-Q4_K_M.gguf",)


def test_resolve_gguf_files_matches_multishard_and_orders_shards():
    repo_files = [
        "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Q4_K_M.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q8_0")
    assert resolved == (
        "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
    )


def test_resolve_gguf_files_uses_fallback_quant():
    repo_files = ["Qwen3.8-27B-IQ4_XS.gguf", "Qwen3.8-27B-Q8_0.gguf"]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M", fallback_quant="IQ4_XS")
    assert resolved == ("Qwen3.8-27B-IQ4_XS.gguf",)


def test_resolve_gguf_files_filters_by_filename_contains():
    repo_files = [
        "Qwen3.8-27B-CODER-IQ3_M.gguf",
        "Qwen3.8-27B-CODER-MAX-MTP-IQ3_M.gguf",
        "Qwen3.8-27B-CODER-MAX-MTP-IQ2_M.gguf",
    ]
    resolved = resolve_gguf_files(
        repo_files,
        quant="IQ3_M",
        fallback_quant="IQ2_M",
        filename_contains="MAX-MTP",
    )
    assert resolved == ("Qwen3.8-27B-CODER-MAX-MTP-IQ3_M.gguf",)


def test_resolve_gguf_files_disambiguates_turbofcfusion_from_tbrill():
    repo_files = [
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-IQ3_M.gguf",
        "Qwen3.8-27B-TBrill-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
    ]
    resolved = resolve_gguf_files(
        repo_files,
        quant="IQ3_M",
        fallback_quant="IQ2_M",
        filename_contains="27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP",
    )
    assert resolved == (
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ3_M.gguf",
    )


def test_resolve_gguf_files_raises_when_neither_quant_found():
    with pytest.raises(FileNotFoundError, match="No GGUF files found"):
        resolve_gguf_files(["README.md"], quant="Q4_K_M", fallback_quant="IQ4_XS")


def test_ensure_drive_layout_creates_expected_directories(tmp_path):
    layout = ensure_drive_layout(tmp_path / "colab-llm")
    assert layout["models"].is_dir()
    assert layout["bin"].is_dir()
    assert layout["logs"].is_dir()


def test_stages_multishard_to_local_ssd_when_enough_free_space(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model-00001-of-00002.gguf"
    shard2 = drive_dir / "model-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 1024)
    shard2.write_bytes(b"2" * 1024)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res = prepare_model_for_serving([shard1, shard2], ssd_dir, prefer_local_ssd=True)
    assert isinstance(res, ModelPathResult)
    assert res.source == "local_ssd"
    assert res.use_no_mmap is False
    assert res.model_path == ssd_dir / shard1.name
    assert len(res.shard_paths) == 2
    assert all(p.exists() for p in res.shard_paths)


def test_falls_back_to_drive_no_mmap_when_ssd_low(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model.gguf"
    shard1.write_bytes(b"0" * 1024)

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 9_500, 500))
    res = prepare_model_for_serving([shard1], ssd_dir, prefer_local_ssd=True)
    assert res.source == "drive_direct"
    assert res.use_no_mmap is True
    assert res.model_path == shard1


def test_prepare_model_for_serving_creates_nested_missing_ssd_dir_before_disk_usage(
    tmp_path, monkeypatch
):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard1 = drive_dir / "model.gguf"
    shard1.write_bytes(b"0" * 1024)

    ssd_dir = tmp_path / "missing_parent" / "models" / "m1"
    probed_paths: list[Path] = []

    def fake_disk_usage(path):
        p = Path(path)
        assert p.exists(), f"disk_usage called on non-existent path: {p}"
        probed_paths.append(p)
        return (10_000, 1_000, 9_000)

    monkeypatch.setattr("shutil.disk_usage", fake_disk_usage)
    res = prepare_model_for_serving([shard1], ssd_dir, prefer_local_ssd=True)
    assert probed_paths == [ssd_dir]
    assert ssd_dir.is_dir()
    assert res.source == "local_ssd"
    assert res.model_path == ssd_dir / shard1.name


def test_prepare_model_for_serving_skips_copy_when_already_on_local_ssd(tmp_path):
    local_dir = tmp_path / "colab-llm" / "models"
    local_dir.mkdir(parents=True)
    shard1 = local_dir / "model-00001-of-00002.gguf"
    shard2 = local_dir / "model-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 1024)
    shard2.write_bytes(b"2" * 1024)

    ssd_dir = tmp_path / "ssd_staging"
    res = prepare_model_for_serving(
        [shard1, shard2],
        ssd_dir,
        prefer_local_ssd=True,
        already_on_local_ssd=True,
    )
    assert isinstance(res, ModelPathResult)
    assert res.source == "local_ssd"
    assert res.use_no_mmap is False
    assert res.model_path == shard1
    assert res.shard_paths == (shard1, shard2)
    assert not ssd_dir.exists()


def test_download_gguf_sets_hf_xet_high_performance_and_skips_sha256_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE", raising=False)
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)

    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Qwen4-35B-A3B-Mix-31G.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"GGUF_DATA")
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    paths = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
    )
    assert os.environ.get("HF_XET_HIGH_PERFORMANCE") == "1"
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ
    assert len(paths) == 1
    assert not paths[0].with_suffix(paths[0].suffix + ".sha256").exists()

    paths_verified = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
        verify_sha256=True,
        skip_hub_check_if_cached=False,
    )
    assert paths_verified[0].with_suffix(paths_verified[0].suffix + ".sha256").exists()


def test_download_gguf_cache_hit_skips_hub_calls(tmp_path, monkeypatch):
    repo_dir = tmp_path / "orcarouter--Qwen4-35B-A3B-abliterated-GGUF"
    repo_dir.mkdir(parents=True)
    cached = repo_dir / "Qwen4-35B-A3B-abliterated-Mix-31G.gguf"
    cached.write_bytes(b"CACHED_WEIGHTS")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local cache hit")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download should not be called on local cache hit")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    paths = download_gguf_to_drive(
        hf_repo="orcarouter/Qwen4-35B-A3B-abliterated-GGUF",
        quant="Mix-31G",
        fallback_quant="Mix-33G",
        drive_models_dir=tmp_path,
    )
    assert paths == (cached,)
