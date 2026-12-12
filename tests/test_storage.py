import os
import sys
import types
from pathlib import Path

import pytest

from colab_llm.storage import (
    ModelPathResult,
    download_gguf_to_drive,
    download_mmproj_to_drive,
    download_mtp_to_drive,
    ensure_drive_layout,
    prepare_model_for_serving,
    resolve_gguf_files,
    resolve_mmproj_file,
    resolve_mtp_file,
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


def test_resolve_gguf_files_ignores_mtp_sidecars():
    repo_files = [
        "README.md",
        "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    ]
    resolved = resolve_gguf_files(repo_files, quant="Q4_K_M")
    assert resolved == ("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",)

    with pytest.raises(FileNotFoundError, match="No GGUF files found"):
        resolve_gguf_files(repo_files, quant="Q8_0")


def test_resolve_openuncensored_qwen4_real_repo_layout_zero_collisions():
    repo_files = [
        ".gitattributes",
        "README.md",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
        "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    ]
    assert resolve_gguf_files(repo_files, quant="Q4_K_M") == (
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
    )
    assert resolve_gguf_files(repo_files, quant="Q6_K", fallback_quant="Q4_K_M") == (
        "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
    )
    assert resolve_gguf_files(repo_files, quant="Q8_0", fallback_quant="Q6_K") == (
        "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    )
    assert (
        resolve_mmproj_file(repo_files, "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf")
        == "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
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


def test_download_gguf_sets_hf_xet_high_performance_and_skips_sha256_by_default(
    tmp_path, monkeypatch
):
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


def test_resolve_mmproj_file_exact_match_and_missing():
    repo_files = [
        "Model-Q4_K_M.gguf",
        "mmproj-model-bf16.gguf",
        "subdir/mmproj-Q8_0.gguf",
    ]
    assert resolve_mmproj_file(repo_files, "mmproj-model-bf16.gguf") == "mmproj-model-bf16.gguf"
    assert resolve_mmproj_file(repo_files, "mmproj-Q8_0.gguf") == "subdir/mmproj-Q8_0.gguf"
    assert resolve_gguf_files(repo_files, quant="Q4_K_M") == ("Model-Q4_K_M.gguf",)
    with pytest.raises(FileNotFoundError, match="mmproj-missing.gguf"):
        resolve_mmproj_file(repo_files, "mmproj-missing.gguf")


def test_download_and_stage_mmproj_with_model(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Model-Q4_K_M.gguf", "mmproj-model-bf16.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"DATA" * 256)
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    drive_models = tmp_path / "drive_models"
    model_paths = download_gguf_to_drive("org/repo", "Q4_K_M", None, drive_models)
    mmproj_drive = download_mmproj_to_drive("org/repo", "mmproj-model-bf16.gguf", drive_models)
    assert mmproj_drive.name == "mmproj-model-bf16.gguf"
    assert mmproj_drive.exists()

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (100_000, 1_000, 99_000))
    res = prepare_model_for_serving(
        model_paths, ssd_dir, prefer_local_ssd=True, mmproj_path=mmproj_drive
    )
    assert res.source == "local_ssd"
    assert res.mmproj_path == ssd_dir / "mmproj-model-bf16.gguf"
    assert res.mmproj_path.exists()

    res_direct = prepare_model_for_serving(
        model_paths, ssd_dir, prefer_local_ssd=False, mmproj_path=mmproj_drive
    )
    assert res_direct.source == "drive_direct"
    assert res_direct.mmproj_path == mmproj_drive


def test_resolve_gguf_files_matches_four_new_hf_repo_layouts():
    glm47_files = [
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ2_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ3_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-Q4_K_M.gguf",
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-Q8_0.gguf",
    ]
    assert resolve_gguf_files(glm47_files, quant="IQ3_M", fallback_quant="IQ2_M") == (
        "GLM-4.7-Flash-Uncen-Hrt-NEO-CODE-MAX-imat-D_AU-IQ3_M.gguf",
    )

    qwen35_files = [
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.f16.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf",
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-f16.gguf",
    ]
    assert resolve_gguf_files(qwen35_files, quant="Q8_0") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf",
    )
    assert resolve_gguf_files(qwen35_files, quant="f16") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.f16.gguf",
    )
    assert resolve_mmproj_file(qwen35_files, "mmproj-Q8_0.gguf") == (
        "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf"
    )

    glm53_files = [
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf",
        "mmproj-model-bf16.gguf",
    ]
    assert resolve_gguf_files(glm53_files, quant="UD-IQ1_S") == (
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf",
        "UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf",
    )

    ds_v4_vision_files = [
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q3_K.gguf",
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q4_K.gguf",
        "mmproj-model-bf16.gguf",
    ]
    assert resolve_gguf_files(ds_v4_vision_files, quant="Q3_K") == (
        "Huihui-DeepSeek-V4-Flash-Vision-Exp-abliterated-Q3_K.gguf",
    )


def test_resolve_mtp_file_exact_suffix_and_missing():
    repo_files = [
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "subdir/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
    ]
    assert (
        resolve_mtp_file(repo_files, "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
        == "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
    )
    assert (
        resolve_mtp_file(repo_files, "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf")
        == "subdir/mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf"
    )
    with pytest.raises(FileNotFoundError, match="mtp-missing.gguf"):
        resolve_mtp_file(repo_files, "mtp-missing.gguf")


def test_download_mtp_to_drive_cache_hit_and_download(tmp_path, monkeypatch):
    fake_hub = types.ModuleType("huggingface_hub")
    download_calls: list[str] = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_files(self, repo_id: str):
            return ["Model-Q4_K_M.gguf", "mtp-Model-Q8_0.gguf"]

    def _fake_download(repo_id: str, filename: str, local_dir: str, token=None):
        download_calls.append(filename)
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"MTP_WEIGHTS" * 64)
        return str(dst)

    fake_hub.HfApi = _FakeHfApi
    fake_hub.hf_hub_download = _fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    drive_models = tmp_path / "drive_models"
    mtp_path = download_mtp_to_drive(
        "org/repo", "mtp-Model-Q8_0.gguf", drive_models, verify_sha256=True
    )
    assert mtp_path.name == "mtp-Model-Q8_0.gguf"
    assert mtp_path.exists()
    assert mtp_path.with_suffix(mtp_path.suffix + ".sha256").exists()
    assert download_calls == ["mtp-Model-Q8_0.gguf"]

    # Local cache hit must skip Hub calls
    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local MTP cache hit")

    fake_hub.HfApi = _FailHfApi
    cached_mtp = download_mtp_to_drive("org/repo", "mtp-Model-Q8_0.gguf", drive_models)
    assert cached_mtp == mtp_path


def test_prepare_model_for_serving_stages_mtp_and_counts_space(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    mtp = drive_dir / "mtp-model-Q8_0.gguf"
    shard.write_bytes(b"A" * 1000)
    mtp.write_bytes(b"B" * 1000)

    ssd_dir = tmp_path / "ssd"
    # Total = 2000 B; with safety_factor=1.2 need 2400 B -> 2000 B free must fall back to drive_direct
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 8_000, 2_000))
    res_low = prepare_model_for_serving([shard], ssd_dir, prefer_local_ssd=True, mtp_path=mtp)
    assert res_low.source == "drive_direct"
    assert res_low.use_no_mmap is True
    assert res_low.mtp_path == mtp

    # Enough free space -> stages both model and MTP sidecar to local SSD
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res_ssd = prepare_model_for_serving([shard], ssd_dir, prefer_local_ssd=True, mtp_path=mtp)
    assert res_ssd.source == "local_ssd"
    assert res_ssd.use_no_mmap is False
    assert res_ssd.mtp_path == ssd_dir / mtp.name
    assert res_ssd.mtp_path.exists()

    # already_on_local_ssd preserves mtp_path directly
    res_local = prepare_model_for_serving(
        [shard], tmp_path / "unused_ssd", already_on_local_ssd=True, mtp_path=mtp
    )
    assert res_local.source == "local_ssd"
    assert res_local.mtp_path == mtp


def test_match_quant_files_ignores_ngram_and_ple_sidecars() -> None:
    files = [
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "Qwen4-35B-A3B-ple-Q8_0.gguf",
        "Qwen4-35B-A3B-Q8_0.gguf",
    ]
    assert resolve_gguf_files(files, "Q8_0") == ("Qwen4-35B-A3B-Q8_0.gguf",)


def test_resolve_and_stage_ple_sidecar(tmp_path: Path) -> None:
    from colab_llm.storage import resolve_ple_file

    repo_files = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ]
    assert (
        resolve_ple_file(repo_files, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        == "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
    )

    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model-00001-of-00002.gguf"
    ple = drive_dir / "ngram-Q8_0.gguf"
    shard.write_bytes(b"123456")
    ple.write_bytes(b"abcdef")

    ssd_dir = tmp_path / "ssd"
    res = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=True,
        ple_path=ple,
    )
    assert res.source == "local_ssd"
    assert res.ple_path == ssd_dir / "ngram-Q8_0.gguf"
    assert res.ple_path.exists()


def test_prewarm_ple_page_cache_respects_ram_budget(tmp_path) -> None:
    from colab_llm.storage import prewarm_ple_page_cache

    ple_file = tmp_path / "ngram.gguf"
    ple_file.write_bytes(b"0" * 4096)

    assert prewarm_ple_page_cache(ple_file, system_ram_gb=53.0) is True
    assert prewarm_ple_page_cache(ple_file, system_ram_gb=12.7) is False
    assert prewarm_ple_page_cache(None, system_ram_gb=53.0) is False


def test_ensure_drive_layout_creates_nv_cache(tmp_path):
    layout = ensure_drive_layout(tmp_path)
    assert "nv_cache" in layout
    assert layout["nv_cache"] == tmp_path / "nv-cache"
    assert layout["nv_cache"].is_dir()


def test_resolve_gguf_files_ignores_control_vector():
    repo_files = [
        "a-cvec-IQ3_XXS.gguf",
        "a-control-vector-IQ3_XXS.gguf",
        "a-control_vector-IQ3_XXS.gguf",
        "z-model-IQ3_XXS.gguf",
    ]
    assert resolve_gguf_files(repo_files, quant="IQ3_XXS") == ("z-model-IQ3_XXS.gguf",)


def test_resolve_control_vector_file_exact_and_missing():
    from colab_llm.storage import resolve_control_vector_file

    repo_files = [
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "qwen4-35b-a3b-cvec-nht.gguf",
    ]
    assert (
        resolve_control_vector_file(repo_files, "qwen4-35b-a3b-cvec-nht.gguf")
        == "qwen4-35b-a3b-cvec-nht.gguf"
    )
    with pytest.raises(FileNotFoundError, match="missing-cvec.gguf"):
        resolve_control_vector_file(repo_files, "missing-cvec.gguf")


def test_download_control_vector_to_drive_cached(tmp_path, monkeypatch):
    from colab_llm.storage import download_control_vector_to_drive

    repo_dir = tmp_path / "alesha-pro--Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    repo_dir.mkdir(parents=True)
    cached = repo_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    cached.write_bytes(b"CVEC_DATA")

    fake_hub = types.ModuleType("huggingface_hub")

    class _FailHfApi:
        def __init__(self, token=None):
            raise AssertionError("HfApi should not be called on local cache hit")

    def _fail_download(*args, **kwargs):
        raise AssertionError("hf_hub_download should not be called on local cache hit")

    fake_hub.HfApi = _FailHfApi
    fake_hub.hf_hub_download = _fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    path = download_control_vector_to_drive(
        hf_repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        control_vector_filename="qwen4-35b-a3b-cvec-nht.gguf",
        drive_models_dir=tmp_path,
    )
    assert path == cached


def test_prepare_model_for_serving_stages_control_vector(tmp_path, monkeypatch):
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model-IQ3_XXS.gguf"
    cvec = drive_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    shard.write_bytes(b"123456")
    cvec.write_bytes(b"cvec_payload")

    ssd_dir = tmp_path / "ssd"
    monkeypatch.setattr("shutil.disk_usage", lambda _: (100_000, 1_000, 99_000))
    res = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=True,
        control_vector_path=cvec,
    )
    assert res.source == "local_ssd"
    assert res.control_vector_path == ssd_dir / "qwen4-35b-a3b-cvec-nht.gguf"
    assert res.control_vector_path.exists()

    res_direct = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        prefer_local_ssd=False,
        control_vector_path=cvec,
    )
    assert res_direct.source == "drive_direct"
    assert res_direct.control_vector_path == cvec

    res_already = prepare_model_for_serving(
        drive_gguf_paths=[shard],
        local_ssd_dir=ssd_dir,
        already_on_local_ssd=True,
        control_vector_path=cvec,
    )
    assert res_already.source == "local_ssd"
    assert res_already.control_vector_path == cvec


def test_prepare_model_keeps_reserve_free_for_engine_prepare(tmp_path, monkeypatch):
    # 1 KiB shard fits in 9,000 B, but not with 8,000 B kept for strata's prepared pack
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    shard.write_bytes(b"0" * 1024)
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 1_000, 9_000))
    res = prepare_model_for_serving([shard], tmp_path / "ssd", reserve_bytes=8_000)
    assert res.source == "drive_direct"


def test_prepare_model_counts_already_staged_files_on_rerun(tmp_path, monkeypatch):
    # a Cell 3 re-run: the 1 KiB shard is already on the SSD, so 500 B free is enough
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    shard = drive_dir / "model.gguf"
    shard.write_bytes(b"0" * 1024)
    ssd = tmp_path / "ssd"
    ssd.mkdir()
    (ssd / "model.gguf").write_bytes(b"0" * 1024)
    monkeypatch.setattr("shutil.disk_usage", lambda _: (10_000, 9_500, 500))
    res = prepare_model_for_serving([shard], ssd)
    assert res.source == "local_ssd"
    assert res.model_path == ssd / "model.gguf"
